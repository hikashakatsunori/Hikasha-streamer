"""Application service container and model lifecycle."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Optional

from . import gpu_memory
from .asr import Audio8ASR
from .config import Settings
from .llm import HikaBrain, LlamaServerManager
from .memory import ConversationMemory
from .memory.embeddings import EmbeddingService
from .tts import TTSService
from .vad import FireRedVADEngine
from .voice import VoiceManager

log = logging.getLogger("hikasha.services")


class AppServices:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        # Process-wide CPU-only FireRedVAD engine; loaded once in startup().
        self.vad_engine: Optional[FireRedVADEngine] = None
        # CPU-only hs-embed-1 ONNX embedding service (loaded once at startup).
        self.embeddings = EmbeddingService(
            settings.embedding_model_dir,
            enabled=settings.embedding_enabled,
            required=settings.embedding_required,
            max_tokens=settings.embedding_max_tokens,
            intra_threads=settings.embedding_intra_threads,
            inter_threads=settings.embedding_inter_threads,
            batch_size=settings.embedding_batch_size,
            max_concurrent=settings.embedding_max_concurrent,
            queue_size=settings.embedding_queue_size,
            timeout_ms=settings.embedding_timeout_ms,
            index_timeout_ms=settings.embedding_index_timeout_ms,
            shutdown_timeout_ms=settings.embedding_shutdown_timeout_ms,
            verify_hashes=True,
            warmup=True,
            idle_unload_seconds=settings.embedding_idle_unload_seconds,
        )
        # Persistent conversation memory (SQLite; opened once at startup).
        self.memory = ConversationMemory(
            Path(settings.memory_db_path),
            enabled=settings.memory_enabled,
            max_facts_in_prompt=settings.memory_max_facts_in_prompt,
            max_episodes_in_prompt=settings.memory_max_episodes_in_prompt,
            max_episodes_stored=settings.memory_max_episodes_stored,
            max_topic_memories=settings.memory_max_topic_memories,
            embedding_service=self.embeddings,
            hybrid_enabled=settings.embedding_hybrid_enabled,
            semantic_weight=settings.embedding_semantic_weight,
            lexical_weight=settings.embedding_lexical_weight,
            recency_half_life_days=settings.embedding_recency_half_life_days,
            min_similarity=settings.embedding_min_similarity,
            min_hybrid_score=settings.embedding_min_hybrid_score,
            relative_score_cutoff=settings.embedding_relative_score_cutoff,
            auto_index=settings.embedding_auto_index,
        )
        self.voice_manager = VoiceManager(settings)
        self.llama_manager = LlamaServerManager(settings)
        self.brain = HikaBrain(settings, embedder=self.embeddings)
        self.asr = Audio8ASR(
            settings.audio8_model_dir,
            device=settings.asr_device,
            quant=settings.asr_quant,
            max_new_tokens=settings.asr_max_new_tokens,
            audio_max_seconds=settings.asr_audio_max_seconds,
        )
        self.tts = TTSService(settings, self.voice_manager)
        self.ready = False
        self.startup_seconds: Optional[float] = None
        self.startup_error: Optional[str] = None
        self.started_at_wall: Optional[float] = None
        self.active_ws: int = 0
        self.total_sessions: int = 0
        self._gpu_guard_task: Optional[asyncio.Task] = None
        self._model_op_lock: Optional[asyncio.Lock] = None
        gpu_memory.configure(
            enabled=settings.gpu_memory_trim_enabled,
            cache_trim_threshold_mb=settings.gpu_cache_trim_threshold_mb,
            low_free_mb=settings.gpu_low_free_mb,
            critical_free_mb=settings.gpu_critical_free_mb,
            min_trim_interval_s=settings.gpu_trim_min_interval_s,
        )

    @staticmethod
    def _flush_cuda_cache(reason: str = "model_load") -> None:
        try:
            gpu_memory.maybe_trim(reason, force=True)
        except Exception:
            pass

    CORE_IDENTITY_FACTS = (
        {
            "key": "profile:name",
            "text": "Their name is Hikasha.",
            "value": "Hikasha",
            "importance": 0.99,
        },
        {
            "key": "profile:location",
            "text": "They are from Nantan, Kyoto, Japan.",
            "value": "Nantan, Kyoto, Japan",
            "importance": 0.95,
        },
        {
            "key": "profile:developer",
            "text": "They created and developed Sara.",
            "value": "Hikasha",
            "importance": 0.95,
        },
        {
            "key": "profile:companion",
            "text": "Sara is their closest friend and only ever talks to them.",
            "value": "Hikasha",
            "importance": 0.95,
        },
    )

    CORE_SELF_FACTS = (
        {
            "key": "self:core:rain",
            "text": "Sara likes cozy rainy days.",
            "value": "cozy rainy days",
            "importance": 0.75,
        },
        {
            "key": "self:core:snacks",
            "text": "Sara likes sweet snacks.",
            "value": "sweet snacks",
            "importance": 0.75,
        },
        {
            "key": "self:core:cats",
            "text": "Sara likes cats.",
            "value": "cats",
            "importance": 0.75,
        },
        {
            "key": "self:core:favorite_food",
            "text": "Sara's favorite food is ramen.",
            "value": "ramen",
            "importance": 0.8,
        },
        {
            "key": "self:core:tea",
            "text": "Sara likes warm tea.",
            "value": "warm tea",
            "importance": 0.7,
        },
    )

    def _seed_core_identity(self) -> None:
        if not getattr(self.memory, "enabled", True):
            return
        for item in self.CORE_IDENTITY_FACTS:
            try:
                self.memory.record_structured_memory(
                    viewer_id="local",
                    scope="viewer",
                    category="profile",
                    key=item["key"],
                    text=item["text"],
                    value=item["value"],
                    confidence=0.99,
                    importance=item["importance"],
                    session_id="core-identity",
                    turn_id="core-identity",
                    singleton=True,
                )
            except Exception as exc:  # pragma: no cover
                log.warning("could not seed core identity fact %s: %s", item["key"], exc)
        for item in self.CORE_SELF_FACTS:
            try:
                self.memory.record_structured_memory(
                    viewer_id="hikasha",
                    scope="self",
                    category="self",
                    key=item["key"],
                    text=item["text"],
                    value=item["value"],
                    confidence=0.99,
                    importance=item["importance"],
                    session_id="core-self",
                    turn_id="core-self",
                    singleton=True,
                )
            except Exception as exc:  # pragma: no cover
                log.warning("could not seed core self fact %s: %s", item["key"], exc)
        try:
            self.memory.cleanup_core_self_facts({item["key"] for item in self.CORE_SELF_FACTS})
        except Exception as exc:  # pragma: no cover
            log.warning("core self memory cleanup failed: %s", type(exc).__name__)
        try:
            self.memory.cleanup_low_value_facts()
        except Exception as exc:  # pragma: no cover
            log.warning("memory cleanup failed: %s", type(exc).__name__)

    def seed_core_memory(self) -> None:
        """(Re)seed Hikasha/Sara core identity + core self facts (idempotent).

        Called at startup and after an in-app memory clear ("Forget everything
        & clear chat") so learned user facts/preferences/episodes are erased
        while Hikasha's name/location/creator and Sara's few own traits stay.
        """
        self._seed_core_identity()

    def _load_vad_engine_sync(self) -> FireRedVADEngine:
        s = self.settings
        engine = FireRedVADEngine(
            str(s.firered_stream_vad_dir),
            threshold=s.vad_threshold,
            smooth_window_size=s.vad_smooth_window,
            min_speech_frame=s.vad_min_speech_frames,
            pad_start_frame=s.vad_pad_start_frames,
            min_silence_frame=s.vad_min_silence_frames,
            max_speech_frame=s.vad_max_speech_frames,
            speech_min_rms=s.vad_min_rms,
            warmup=True,
        )
        self.vad_engine = engine
        return engine

    async def startup(self) -> None:
        self.settings.ensure_dirs()
        log.info("starting Hikasha backend; runtime home: %s", self.settings.hikasha_home)
        problems = self.settings.validate_paths()
        if problems:
            msg = "Missing model files:\n  - " + "\n  - ".join(problems)
            self.startup_error = msg
            raise RuntimeError(msg)

        t0 = time.perf_counter()
        try:
            # 1. CPU-only FireRedVAD engine: loaded once at startup.  This runs
            #    before any CUDA model so its status can assert that VAD never
            #    initialized the GPU.
            await asyncio.to_thread(self._load_vad_engine_sync)
            # 1b. CPU-only hs-embed-1 ONNX model (never uses CUDA/GPU VRAM).
            #     A missing/invalid model degrades to lexical memory retrieval
            #     unless EMBEDDING_REQUIRED=1.
            await asyncio.to_thread(self.embeddings.load)
            # 2. Persistent conversation memory (SQLite) opens once here too.
            await asyncio.to_thread(self.memory.initialize)
            # Core identity facts (name/creator/home/audience) for Hikasha's
            # default profile so Sara always knows who she is and who she's
            # talking to (idempotent upserts; scoped to the local viewer).
            await asyncio.to_thread(self._seed_core_identity)
            # 3. Voice references + CPU batch VAD validation (also once).
            await asyncio.to_thread(self.voice_manager.prepare_all)
            self.tts.default_voice_id = self.voice_manager.default_id()
            # 3. GPU speech stack loaded SEQUENTIALLY so peak VRAM stays low:
            #    VoXtream3 (+ prompt-encoder CPU offload + cache clear), then
            #    Audio8-ASR (int8 quantization + cache clear), then llama-server.
            #    Loading all three concurrently could peak > card size and OOM
            #    when another GPU app is open.
            await asyncio.to_thread(self.brain.prewarm)
            await asyncio.to_thread(self.tts.load)
            self._flush_cuda_cache()
            await asyncio.to_thread(self.asr.load)
            self._flush_cuda_cache()
            await asyncio.to_thread(self.llama_manager.start_sync)
        except Exception as exc:
            self.startup_error = str(exc)
            log.exception("backend startup failed: %s", exc)
            self.llama_manager.stop()
            raise

        self.ready = True
        self.started_at_wall = time.time()
        self.startup_seconds = time.perf_counter() - t0
        # Return any leftover allocator cache after startup loading/quantizing.
        try:
            gpu_memory.maybe_trim("startup", force=True)
        except Exception:
            pass
        if self.settings.gpu_memory_guard_interval_s > 0:
            self._gpu_guard_task = asyncio.create_task(self._gpu_memory_guard_loop(), name="gpu-memory-guard")
        log.info("Hikasha backend ready in %.2fs", self.startup_seconds)

    async def _gpu_memory_guard_loop(self) -> None:
        """Periodic automatic VRAM maintenance (idle/low-headroom cleanup)."""
        interval = max(5.0, float(self.settings.gpu_memory_guard_interval_s))
        while True:
            try:
                await asyncio.sleep(interval)
                await asyncio.to_thread(gpu_memory.maybe_trim, "periodic")
            except asyncio.CancelledError:
                raise
            except Exception:
                continue

    # ------------------------------------------------------- runtime models
    MODEL_NAMES = ("llm", "tts", "asr", "embeddings")
    _MODEL_ALIASES = {
        "brain": "llm",
        "llama": "llm",
        "voice": "tts",
        "speech": "tts",
        "transcription": "asr",
        "asr_model": "asr",
        "embedding": "embeddings",
        "embed": "embeddings",
    }
    _MODEL_LOAD_ORDER = ("embeddings", "tts", "asr", "llm")
    _MODEL_UNLOAD_ORDER = ("llm", "tts", "asr", "embeddings")

    def normalize_model_name(self, model: object) -> str:
        name = str(model or "all").strip().lower()
        name = self._MODEL_ALIASES.get(name, name)
        if name == "all" or name in self.MODEL_NAMES:
            return name
        raise ValueError(f"unknown model {model!r}; expected one of {', '.join(self.MODEL_NAMES)} or all")

    @property
    def llm_loaded(self) -> bool:
        return bool(self.llama_manager.is_available())

    @property
    def tts_loaded(self) -> bool:
        return bool(self.tts.loaded)

    @property
    def asr_loaded(self) -> bool:
        return bool(self.asr.loaded)

    def chat_models_loaded(self) -> bool:
        return bool(self.llm_loaded and self.tts_loaded)

    def missing_chat_models(self) -> list[str]:
        missing = []
        if not self.llm_loaded:
            missing.append("llm")
        if not self.tts_loaded:
            missing.append("tts")
        return missing

    def _is_model_loaded(self, name: str) -> bool:
        if name == "llm":
            return self.llm_loaded
        if name == "tts":
            return self.tts_loaded
        if name == "asr":
            return self.asr_loaded
        if name == "embeddings":
            return bool(self.embeddings.loaded)
        return False

    def _get_model_op_lock(self) -> asyncio.Lock:
        if self._model_op_lock is None:
            self._model_op_lock = asyncio.Lock()
        return self._model_op_lock

    def model_status_dict(self) -> dict:
        return {
            "llm": {
                "label": "Brain (Qwen3.5-4B base · Sara)",
                "loaded": self.llm_loaded,
                "status": self.llama_manager.status,
                "device": "cuda",
                "controllable": True,
            },
            "tts": {
                "label": "Voice (VoXtream3)",
                "loaded": self.tts_loaded,
                "device": self.settings.tts_device,
                "precision": self.tts.precision_label,
                "controllable": True,
            },
            "asr": {
                "label": "Speech recognition (Audio8)",
                "loaded": self.asr_loaded,
                "device": self.asr.device,
                "controllable": True,
            },
            "embeddings": {
                "label": "Memory embeddings (hs-embed-1)",
                "loaded": bool(self.embeddings.loaded),
                "model_resident": bool(getattr(self.embeddings, "model_resident", False)),
                "idle_unloaded": bool(getattr(self.embeddings, "_idle_unloaded", False)),
                "idle_unload_seconds": int(getattr(self.embeddings, "idle_unload_seconds", 0) or 0),
                "device": "cpu",
                "controllable": True,
            },
            "vad": {
                "label": "Voice activity detection (FireRedVAD)",
                "loaded": self.vad_engine is not None,
                "device": "cpu",
                "controllable": False,
            },
        }

    async def load_model(self, model: str) -> dict:
        """Load one controllable model (or all) at runtime; returns per-model results."""
        name = self.normalize_model_name(model)
        names = [n for n in self._MODEL_LOAD_ORDER if name == "all" or n == name]
        async with self._get_model_op_lock():
            results: dict = {}
            errors: list[str] = []
            for n in names:
                if self._is_model_loaded(n):
                    results[n] = {"ok": True, "loaded": True, "already": True}
                    continue
                t0 = time.perf_counter()
                try:
                    if n == "embeddings":
                        ok = await asyncio.to_thread(self.embeddings.load)
                        if not ok:
                            raise RuntimeError(self.embeddings.load_error or "embedding model unavailable")
                    elif n == "tts":
                        await asyncio.to_thread(self.tts.load)
                        self.tts.default_voice_id = self.voice_manager.default_id()
                    elif n == "asr":
                        await asyncio.to_thread(self.asr.load)
                    elif n == "llm":
                        await asyncio.to_thread(self.brain.prewarm)
                        await asyncio.to_thread(self.llama_manager.start_sync)
                    self._flush_cuda_cache(f"model_load_{n}")
                    took = round((time.perf_counter() - t0) * 1000.0, 1)
                    results[n] = {"ok": True, "loaded": self._is_model_loaded(n), "took_ms": took}
                    log.info("[Models] loaded %s in %.2fs", n, took / 1000.0)
                except Exception as exc:  # noqa: BLE001
                    took = round((time.perf_counter() - t0) * 1000.0, 1)
                    results[n] = {"ok": False, "loaded": self._is_model_loaded(n), "error": str(exc), "took_ms": took}
                    errors.append(f"{n}: {exc}")
                    log.exception("[Models] failed to load %s: %s", n, exc)
            return {
                "ok": not errors,
                "action": "load",
                "model": name,
                "results": results,
                "error": "; ".join(errors) if errors else None,
                "models": self.model_status_dict(),
            }

    async def unload_model(self, model: str) -> dict:
        """Unload one controllable model (or all) at runtime, freeing VRAM/RAM."""
        name = self.normalize_model_name(model)
        names = [n for n in self._MODEL_UNLOAD_ORDER if name == "all" or n == name]
        async with self._get_model_op_lock():
            results: dict = {}
            errors: list[str] = []
            for n in names:
                if not self._is_model_loaded(n):
                    results[n] = {"ok": True, "loaded": False, "already": True}
                    continue
                t0 = time.perf_counter()
                try:
                    if n == "llm":
                        await asyncio.to_thread(self.llama_manager.stop)
                    elif n == "tts":
                        await asyncio.to_thread(self.tts.unload)
                    elif n == "asr":
                        await asyncio.to_thread(self.asr.unload)
                    elif n == "embeddings":
                        await asyncio.to_thread(self.embeddings.close)
                    self._flush_cuda_cache(f"model_unload_{n}")
                    took = round((time.perf_counter() - t0) * 1000.0, 1)
                    results[n] = {"ok": True, "loaded": self._is_model_loaded(n), "took_ms": took}
                    log.info("[Models] unloaded %s in %.2fs", n, took / 1000.0)
                except Exception as exc:  # noqa: BLE001
                    took = round((time.perf_counter() - t0) * 1000.0, 1)
                    results[n] = {"ok": False, "loaded": self._is_model_loaded(n), "error": str(exc), "took_ms": took}
                    errors.append(f"{n}: {exc}")
                    log.exception("[Models] failed to unload %s: %s", n, exc)
            return {
                "ok": not errors,
                "action": "unload",
                "model": name,
                "results": results,
                "error": "; ".join(errors) if errors else None,
                "models": self.model_status_dict(),
            }

    async def shutdown(self) -> None:
        self.ready = False
        task = self._gpu_guard_task
        self._gpu_guard_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.llama_manager.stop()
        for fn in (self.tts.unload, self.asr.unload):
            try:
                await asyncio.to_thread(fn)
            except Exception:
                pass
        self.embeddings.close()
        self.memory.close()

    @staticmethod
    def _gpu_dict() -> Optional[dict]:
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            free, total = torch.cuda.mem_get_info()
            return {
                "device": torch.cuda.get_device_name(0),
                "total_mb": round(total / (1024 * 1024)),
                "used_mb": round((total - free) / (1024 * 1024)),
                "free_mb": round(free / (1024 * 1024)),
                "process_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024)),
                "process_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024)),
                "cache_manager": gpu_memory.stats_dict(),
            }
        except Exception:
            return None

    # ------------------------------------------------------------- reporting
    def health_dict(self) -> dict:
        return {
            "status": "ok" if self.ready else "starting" if self.startup_error is None else "error",
            "ready": self.ready,
            "startup_seconds": self.startup_seconds,
            "startup_error": self.startup_error,
            "uptime_seconds": round(time.time() - self.started_at_wall, 1) if self.started_at_wall else 0.0,
            "active_connections": self.active_ws,
            "total_sessions": self.total_sessions,
            "gpu": self._gpu_dict(),
            "components": {
                "llm_server": self.llama_manager.status_dict(),
                "llm": self.brain.status_dict(),
                "asr": self.asr.status_dict(),
                "tts": self.tts.status_dict(),
                "vad": self.vad_engine.status_dict()
                if self.vad_engine is not None
                else {"engine": "FireRedVAD Stream-VAD", "loaded": False, "device": "cpu", "uses_gpu": False},
                "embeddings": self.embeddings.status_dict(),
                "memory": self.memory.status_dict(),
                "voices": self.voice_manager.list_voices(),
                "default_voice": self.voice_manager.default_id(),
            },
        }

    def info_dict(self) -> dict:
        info = self.settings.public_dict()
        # Report effective precision/device state.
        info["models"]["asr"] = {
            "name": "Audio8-ASR-0.1B",
            "repo": "Edge0/Audio8-ASR-0.1B",
            "device": self.asr.device,
            "dtype": self.asr.dtype_name,
            "quantization": self.asr.quantization,
            "quantized_linear_layers": self.asr.quantized_modules,
            "weight_bits": self.asr.weights_bits,
            "loaded": self.asr_loaded,
            "controllable": True,
        }
        info["models"]["tts"].update(
            {
                "dtype": self.tts.dtype_name,
                "precision": self.tts.precision_label,
                "quantized": bool(self.tts.quantized),
                "quantization": self.tts.quantization,
                "quantized_linear_layers": int(self.tts.quantized_modules),
                "weight_bits": int(self.tts.weights_bits),
                "loaded": self.tts_loaded,
                "controllable": True,
                "temperature": float(getattr(self.tts, "temperature", self.settings.tts_temperature)),
                "speaking_rate": float(getattr(self.tts, "speaking_rate", self.settings.tts_speaking_rate)),
                "gain": float(self.tts.gain),
            }
        )
        info["models"]["vad"].update(
            {
                "device": "cpu",
                "uses_gpu": False,
                "loaded": self.vad_engine is not None,
                "loaded_at_startup": True,
                "shared_across_sessions": True,
                "controllable": False,
            }
        )
        info["models"]["llm"].update(
            {
                "dtype": "Q4_K_M",
                "note": "Qwen3.5-4B base GGUF Q4_K_M (unsloth) - Sara brain, model chat template via llama-server",
                "loaded": self.llm_loaded,
                "controllable": True,
            }
        )
        info["models"]["tts"].update(
            {
                "loaded_at_startup": True,
                "voice_encodings_prewarmed": True,
            }
        )
        info["models"]["asr"].update({"loaded_at_startup": True})
        emb_status = self.embeddings.status_dict()
        info["models"]["embeddings"] = {
            "name": "hs-embed-1 (INT8 ONNX, CPU)",
            "repo": "hindsight-ai/hs-embed-1",
            "revision": "241c31fa81801ed1fedc5370a008b89d8ccba025",
            "device": "cpu",
            "execution_provider": emb_status.get("execution_provider"),
            "precision": "int8 ONNX (CPU)",
            "dtype": "float32",
            "dimension": 384,
            "max_tokens": int(self.settings.embedding_max_tokens),
            "pooling": "mean",
            "normalized": True,
            "license": "MIT",
            "enabled": bool(self.settings.embedding_enabled),
            "loaded": bool(self.embeddings.loaded),
            "model_resident": bool(emb_status.get("model_resident")),
            "idle_unloaded": bool(emb_status.get("idle_unloaded")),
            "idle_unload_seconds": int(self.settings.embedding_idle_unload_seconds),
            "load_error": self.embeddings.load_error,
            "loaded_at_startup": bool(self.embeddings.loaded),
            "controllable": True,
        }
        info["memory"] = {
            "enabled": bool(self.settings.memory_enabled),
            "persistent": True,
            "facts_persisted": True,
            "transcripts_persisted": False,
            "episodes_storage": "ram_memory_only",
            "tts_output_persisted": False,
            "db_path": str(self.settings.memory_db_path),
            "schema_version": int(getattr(self.memory, "schema_version", 2) or 2),
            "max_facts_in_prompt": self.settings.memory_max_facts_in_prompt,
            "max_episodes_in_prompt": self.settings.memory_max_episodes_in_prompt,
            "injected_into_prompt": True,
            "extraction": "rule-based facts/memories (SQLite schema v2) + hs-embed-1 hybrid semantic/BM25 retrieval; episodes RAM-only",
            "hybrid_retrieval": bool(self.embeddings.loaded),
            "ws_clear_message": {"type": "memory_clear"},
        }
        info.update(
            {
                "name": "Hikasha AI VTuber Backend",
                "protocol_version": 1,
                "websocket_path": self.settings.ws_path,
                "ready": self.ready,
                "voices": self.voice_manager.list_voices(),
                "default_voice": self.voice_manager.default_id(),
                "defaults": {
                    "barge_in": self.settings.barge_in,
                    "thinking": bool(getattr(self.settings, "llm_thinking", False)),
                    "language": self.settings.tts_language,
                },
                "rest_endpoints": {
                    "health": "GET /health",
                    "info": "GET /api/info",
                    "chat": "POST /api/chat",
                    "tts": "POST /api/tts",
                    "reload_voices": "POST /api/voices/reload",
                    "memory": "GET /api/memory",
                    "clear_memory": "POST /api/memory/clear",
                    "reindex_memory": "POST /api/memory/reindex",
                    "memory_history": "GET /api/memory/history",
                    "memory_retrieval_debug": "GET /api/memory/retrieval-debug",
                    "models": "GET /api/models",
                    "load_model": "POST /api/models/load",
                    "unload_model": "POST /api/models/unload",
                    "shutdown": "POST /api/shutdown",
                },
                "websocket": self.settings.ws_path,
            }
        )
        return info
