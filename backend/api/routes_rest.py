"""REST endpoints: health, info, stateless chat, TTS, memory and lifecycle."""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response

from ..llm import LLMError
from ..tts import TTSError
from .context import _ACTIVE_SESSIONS, services, settings
from .runtime import request_server_shutdown
from .schemas import ChatRequest, ModelActionRequest, TTSRequest

log = logging.getLogger("hikasha.main")
router = APIRouter()


@router.get("/")
async def root():
    return {
        "name": "Hikasha AI VTuber Backend",
        "ready": services.ready,
        "health": "/health",
        "info": "/api/info",
        "websocket": settings.ws_path,
        "docs": "/docs",
        "integration_guide": "docs/BACKEND_API.md",
    }


@router.get("/health")
async def health():
    data = services.health_dict()
    if not services.ready:
        raise HTTPException(status_code=503, detail=data)
    return data


@router.get("/api/info")
async def api_info():
    return services.info_dict()


@router.post("/api/chat")
async def api_chat(req: ChatRequest):
    if not services.ready:
        raise HTTPException(status_code=503, detail="models are still loading")
    if not services.llm_loaded:
        raise HTTPException(
            status_code=503,
            detail={"error": "model_unloaded", "model": "llm", "message": "Brain model is unloaded. Load it from Settings → Models."},
        )
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    try:
        result = await services.brain.generate(req.history, text)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {
        "reply": result.reply,
        "thought": result.thought,
        "raw": result.raw,
        "llm_ms": round(result.elapsed_ms, 1),
        "llm_first_reply_ms": None if result.first_reply_ms is None else round(result.first_reply_ms, 1),
        "tokens_predicted": result.tokens_predicted,
        "finish_reason": result.finish_reason,
        "attempts": result.attempts,
        "dropped_sentences": result.dropped_sentences,
        "fallback_used": bool(getattr(result, "fallback_used", False)),
        "speech_tag": str(getattr(result, "speech_tag", "neutral")),
        "persona_source": str(services.brain._persona_path) if services.brain._persona_path else "builtin",
    }


@router.post("/api/tts")
async def api_tts(req: TTSRequest):
    if not services.ready:
        raise HTTPException(status_code=503, detail="backend is still loading")
    if not services.tts.loaded:
        raise HTTPException(
            status_code=503,
            detail={"error": "model_unloaded", "model": "tts", "message": "Voice model is unloaded. Load it from Settings → Models."},
        )
    voice = req.voice or services.voice_manager.default_id()
    try:
        services.voice_manager.get(voice)
    except (KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    try:
        wav = await asyncio.to_thread(
            services.tts.synthesize_wav_bytes,
            text,
            voice,
            req.language or settings.tts_language,
            speech_tag=req.tag,
        )
    except TTSError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return Response(
        content=wav,
        media_type="audio/wav",
        headers={
            "X-Audio-Sample-Rate": str(services.tts.sample_rate),
            "X-Voice-Id": voice,
            "Cache-Control": "no-store",
        },
    )


def _any_active_turn() -> bool:
    for session in list(_ACTIVE_SESSIONS):
        try:
            if getattr(session, "active_turn", None) is not None:
                return True
        except Exception:
            continue
    return False


@router.get("/api/models")
async def api_models():
    """Runtime model load state (for the Settings → Models panel)."""
    return {"models": services.model_status_dict(), "busy": _any_active_turn(), "ready": services.ready}


@router.post("/api/models/load")
async def api_models_load(req: ModelActionRequest):
    """Load one model (llm/tts/asr/embeddings) or all at runtime."""
    if not services.ready:
        raise HTTPException(status_code=503, detail="backend is still loading")
    try:
        name = services.normalize_model_name(req.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if _any_active_turn():
        raise HTTPException(
            status_code=409,
            detail={"error": "busy", "message": "Finish or stop the current call turn before loading models."},
        )
    result = await services.load_model(name)
    log.info("[Models] load request model=%s ok=%s", name, result.get("ok"))
    return result


@router.post("/api/models/unload")
async def api_models_unload(req: ModelActionRequest):
    """Unload one model (llm/tts/asr/embeddings) or all at runtime to free VRAM/RAM."""
    if not services.ready:
        raise HTTPException(status_code=503, detail="backend is still loading")
    try:
        name = services.normalize_model_name(req.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if _any_active_turn():
        raise HTTPException(
            status_code=409,
            detail={"error": "busy", "message": "Finish or stop the current call turn before unloading models."},
        )
    result = await services.unload_model(name)
    log.info("[Models] unload request model=%s ok=%s", name, result.get("ok"))
    return result


@router.post("/api/shutdown")
async def api_shutdown(request: Request):
    """Gracefully stop this local backend (used when the desktop app closes)."""
    log.info("shutdown requested via API")

    async def _stop_soon() -> None:
        await asyncio.sleep(0.15)
        request_server_shutdown(request.app)

    asyncio.create_task(_stop_soon())
    return {"status": "shutting_down"}


@router.post("/api/voices/reload")
async def api_reload_voices():
    """Re-read reference files (e.g. after replacing hikasha-voice.wav)."""
    if not services.ready:
        raise HTTPException(status_code=503, detail="models are still loading")
    try:
        await asyncio.to_thread(services.tts.reload_voices)
    except Exception as exc:
        log.exception("voice reload failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
    return {
        "voices": services.voice_manager.list_voices(),
        "default_voice": services.voice_manager.default_id(),
        "encoded_voices": sorted(services.tts._encodings.keys()),
    }


@router.get("/api/memory")
async def api_memory(recent_episodes: int = 20, viewer_id: str = "local"):
    """Inspect viewer-scoped persistent memory (facts + recent episodes + embeddings)."""
    recent = max(0, min(int(recent_episodes), 100))
    return services.memory.summary(recent_episodes=recent, viewer_id=viewer_id)


@router.post("/api/memory/clear")
async def api_memory_clear(viewer_id: Optional[str] = None, reseed: bool = False):
    """Forget stored facts/episodes; without viewer_id clears everything (legacy).

    ``reseed=1`` re-seeds Hikasha/Sara core identity + core self facts after
    the wipe (used by the desktop "Forget everything & clear chat" action so
    Sara still knows who she is and who Hikasha is; learned memories stay gone).
    """
    if not services.ready:
        raise HTTPException(status_code=503, detail="models are still loading")
    from ..memory.store import sanitize_viewer_id

    target = sanitize_viewer_id(viewer_id) if viewer_id is not None else None
    for session in list(_ACTIVE_SESSIONS):
        try:
            if target is not None and getattr(session, "viewer_id", "local") != target:
                continue
            if session.active_turn is not None:
                await session.cancel_active_turn("memory_clear")
            session.history.clear()
            session._tail_uses.clear()
            session._pending_audio = None
            if session.vad is not None:
                session.vad.reset()
            session._last_vad_prob = 0.0
        except Exception:
            pass
    stats = await asyncio.to_thread(services.memory.clear, viewer_id=target)
    if reseed and (target is None or target == "local"):
        try:
            await asyncio.to_thread(services.seed_core_memory)
            stats = services.memory.stats()
        except Exception as exc:  # pragma: no cover
            log.warning("core memory reseed after clear failed: %s", type(exc).__name__)
    log.info(
        "persistent conversation memory cleared via REST (scope=%s, reseed=%s)",
        "all" if target is None else target,
        bool(reseed),
    )
    return {"status": "cleared", "viewer_id": target, "reseeded": bool(reseed), "memory": stats}


@router.post("/api/memory/reindex")
async def api_memory_reindex(force: bool = False, viewer_id: Optional[str] = None):
    """Explicitly re-embed missing/stale memories with hs-embed-1 on CPU."""
    if not services.ready:
        raise HTTPException(status_code=503, detail="models are still loading")
    if not services.embeddings.loaded:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "embedding service unavailable",
                "load_error": services.embeddings.load_error,
                "model_id": services.embeddings.model_id,
                "revision": services.embeddings.revision,
                "model_dir": str(services.embeddings.model_dir),
            },
        )
    stats = await asyncio.to_thread(
        services.memory.reindex_embeddings,
        force=bool(force),
        viewer_id=viewer_id,
    )
    log.info(
        "memory reindex requested via REST (force=%s viewer=%s): facts_indexed=%s episodes_indexed=%s failed=%s",
        bool(force),
        viewer_id or "all",
        stats.get("facts_indexed"),
        stats.get("episodes_indexed"),
        stats.get("failed"),
    )
    return stats


@router.get("/api/memory/history")
async def api_memory_history(viewer_id: str = "local", key: Optional[str] = None):
    """Inspect active + superseded fact versions (correction history/provenance)."""
    return {
        "viewer_id": viewer_id,
        "items": services.memory.get_fact_history(viewer_id=viewer_id, key=key, include_inactive=True),
    }


@router.get("/api/memory/retrieval-debug")
async def api_memory_retrieval_debug(viewer_id: str = "local"):
    """Last retrieval candidate scores, selected IDs, rejection reasons and latency."""
    return services.memory.get_retrieval_debug(viewer_id=viewer_id)
