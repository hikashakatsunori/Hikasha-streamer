"""Live end-to-end test for runtime model load/unload controls.

Requires a running backend with all models loaded:
    python tests/model_controls_e2e_test.py

Exercises REST ``/api/models`` + ``/api/models/load`` + ``/api/models/unload``,
verifies each controllable model (llm, tts, asr, embeddings) really unloads
and reloads, checks safe busy guards (409 while a turn is active), WS errors
when required models are unloaded, TTS audio quality/format through REST + WS,
and finally restores every model to the loaded state.

This test uses the isolated viewer id ``modeltest_viewer`` and short typed
turns; back up the runtime memory DB before running destructive suites.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import sys
import time
import wave
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, FIXTURES_DIR, TestClient  # noqa: E402

REST_DEFAULT = "http://127.0.0.1:8765"
VIEWER = "modeltest_viewer"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(("PASS" if ok else "FAIL"), "-", name, ("| " + detail) if detail else "", flush=True)


def rest_json(method: str, base: str, path: str, body: dict | None = None, timeout: float = 180.0):
    try:
        r = requests.request(method, base.rstrip("/") + path, json=body, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return 0, {"_error": str(exc)}
    try:
        data = r.json()
    except Exception:  # noqa: BLE001
        data = None
    return r.status_code, data


def ws_url(ws: str, viewer: str) -> str:
    return ws + ("&" if "?" in ws else "?") + f"viewer_id={viewer}"


def wav_metrics(raw: bytes) -> dict:
    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    a = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    dur = len(a) / max(1, sr)
    fr = int(sr * 0.02)
    n = len(a) // fr
    rms = np.sqrt(np.mean(a[: n * fr].reshape(n, fr) ** 2, axis=1)) if n else np.zeros(1)
    thr = 0.006
    voiced = np.where(rms >= thr)[0]
    max_pause_ms = 0
    if voiced.size:
        run = 0
        for i in range(int(voiced[0]), int(voiced[-1]) + 1):
            if rms[i] < thr:
                run += 1
                max_pause_ms = max(max_pause_ms, run * 20)
            else:
                run = 0
    return {
        "sr": sr,
        "ch": ch,
        "sampwidth": sw,
        "dur": dur,
        "peak": float(np.max(np.abs(a))) if a.size else 0.0,
        "rms_db": float(20 * np.log10(max(float(np.sqrt(np.mean(a**2))) if a.size else 0.0, 1e-9))),
        "max_pause_ms": max_pause_ms,
        "sil_pct": float(100.0 * (rms < thr).mean()) if rms.size else 0.0,
    }


def pcm_metrics(chunks: list[bytes], sr: int = 24000) -> dict:
    raw = b"".join(chunks)
    a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    dur = len(a) / sr
    fr = int(sr * 0.02)
    n = len(a) // fr
    rms = np.sqrt(np.mean(a[: n * fr].reshape(n, fr) ** 2, axis=1)) if n else np.zeros(1)
    thr = 0.006
    voiced = np.where(rms >= thr)[0]
    max_pause_ms = 0
    if voiced.size:
        run = 0
        for i in range(int(voiced[0]), int(voiced[-1]) + 1):
            if rms[i] < thr:
                run += 1
                max_pause_ms = max(max_pause_ms, run * 20)
            else:
                run = 0
    return {
        "bytes": len(raw),
        "frames": len(raw) // 3840,
        "dur": dur,
        "peak": float(np.max(np.abs(a))) if a.size else 0.0,
        "rms_db": float(20 * np.log10(max(float(np.sqrt(np.mean(a**2))) if a.size else 0.0, 1e-9))),
        "max_pause_ms": max_pause_ms,
        "sil_pct": float(100.0 * (rms < thr).mean()) if rms.size else 0.0,
    }


def model_loaded(base: str, name: str) -> bool:
    code, models = rest_json("GET", base, "/api/models")
    if code != 200 or not isinstance(models, dict):
        return False
    return bool(models.get("models", {}).get(name, {}).get("loaded"))


def action(base: str, act: str, model: str, timeout: float = 180.0):
    return rest_json("POST", base, f"/api/models/{act}", {"model": model}, timeout=timeout)


async def expect_event(client: TestClient, pred, timeout: float = 30.0, since: int = 0) -> dict:
    return await client.wait_for(pred, timeout=timeout, since=since)


async def typed_turn(client: TestClient, text: str, timeout: float = 120.0) -> tuple[dict, dict]:
    since = len(client.events)
    await client.send_json({"type": "text", "text": text})
    final = await expect_event(client, lambda e: e.get("type") == "assistant_final", timeout=timeout, since=since)
    metrics = await expect_event(
        client,
        lambda e: e.get("type") == "metrics" and e.get("turn_id") == final.get("turn_id"),
        timeout=timeout,
        since=since,
    )
    return final, metrics


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--rest", default=REST_DEFAULT)
    args = ap.parse_args()
    base = args.rest
    ws = ws_url(args.url, VIEWER)

    # ---------------------------------------------------------- baseline ---
    code, data = rest_json("GET", base, "/api/models")
    check("/api/models returns model states", code == 200 and isinstance(data, dict) and set(data.get("models", {})) >= {"llm", "tts", "asr", "embeddings", "vad"}, str(data)[:200])
    if code != 200:
        return 1
    models = data["models"]
    check(
        "baseline: all controllable models loaded, vad fixed on cpu",
        all(models[k].get("loaded") for k in ("llm", "tts", "asr", "embeddings"))
        and models["vad"].get("controllable") is False
        and models["vad"].get("loaded") is True
        and not data.get("busy"),
        str({k: v.get("loaded") for k, v in models.items()}),
    )
    # Ensure a clean known starting point (in case a prior run left something unloaded).
    for name in ("embeddings", "tts", "asr", "llm"):
        if not model_loaded(base, name):
            action(base, "load", name)
    check("baseline: models loaded after any repair", all(model_loaded(base, k) for k in ("llm", "tts", "asr", "embeddings")))

    code, bad = rest_json("POST", base, "/api/models/load", {"model": "nope"})
    check("unknown model -> 400", code == 400, f"code={code} body={bad}")
    code, bad = rest_json("POST", base, "/api/models/unload", {"model": "vad"})
    check("vad is not unloadable -> 400", code == 400, f"code={code} body={bad}")

    try:
        # ----------------------------------------------------- TTS unload ---
        code, res = action(base, "unload", "tts")
        check("unload tts succeeds", code == 200 and res.get("ok") is True and res.get("results", {}).get("tts", {}).get("loaded") is False and model_loaded(base, "tts") is False, str(res)[:240])
        code, info = rest_json("GET", base, "/api/info")
        check("info reflects tts unloaded", code == 200 and info["models"]["tts"].get("loaded") is False)
        code, health = rest_json("GET", base, "/health")
        check("health reflects tts unloaded", code == 200 and health["components"]["tts"].get("loaded") is False)
        code, tts_err = rest_json("POST", base, "/api/tts", {"text": "Hello there."})
        detail = (tts_err or {}).get("detail") if isinstance(tts_err, dict) else None
        check("REST /api/tts -> 503 model_unloaded", code == 503 and isinstance(detail, dict) and detail.get("error") == "model_unloaded", f"code={code} detail={detail}")

        async with TestClient(ws) as c:
            c.verbose = False
            n = len(c.events)
            await c.send_json({"type": "text", "text": "Hello there, please say something short."})
            err = await expect_event(c, lambda e: e.get("type") == "error" and e.get("code") == "models_unloaded", timeout=20, since=n)
            types = [e.get("type") for e in c.events[n:]]
            check("WS text turn while tts unloaded -> models_unloaded error, no tts_start", "tts_start" not in types and err.get("model") in (None, "tts"), f"types={types}")

        code, res = action(base, "load", "tts")
        check("load tts succeeds", code == 200 and res.get("ok") is True and model_loaded(base, "tts") is True, str(res)[:200])
        t0 = time.perf_counter()
        r = requests.post(base + "/api/tts", json={"text": "Hey, how's it going? I hope you're having a really nice day today."}, timeout=60)
        tts_ms = (time.perf_counter() - t0) * 1000.0
        ok_tts = r.status_code == 200 and r.headers.get("content-type", "").startswith("audio/")
        m = wav_metrics(r.content) if ok_tts else {}
        check(
            "REST /api/tts after reload produces smooth neutral PCM",
            ok_tts
            and m.get("sr") == 24000
            and m.get("ch") == 1
            and m.get("sampwidth") == 2
            and 2.0 <= m.get("dur", 0) <= 8.0
            and 0.15 <= m.get("peak", 0) <= 0.95
            and -30.0 <= m.get("rms_db", 0) <= -16.0
            and m.get("max_pause_ms", 9999) <= 700,
            f"ms={tts_ms:.0f} metrics={m}",
        )
        wav_path = Path(__file__).resolve().parent / "fixtures" / "user_turn_1.wav"

        # ----------------------------------------------------- ASR unload ---
        code, res = action(base, "unload", "asr")
        check("unload asr succeeds", code == 200 and res.get("ok") is True and res.get("results", {}).get("asr", {}).get("loaded") is False and model_loaded(base, "asr") is False, str(res)[:200])
        async with TestClient(ws) as c:
            c.verbose = False
            n = len(c.events)
            await c.stream_wav(wav_path, pre_silence=0.1, post_silence=1.2, realtime=False)
            err = await expect_event(c, lambda e: e.get("type") == "error" and e.get("code") == "models_unloaded", timeout=25, since=n)
            check("WS voice turn while asr unloaded -> models_unloaded (asr)", err.get("model") == "asr", str(err))
        code, res = action(base, "load", "asr")
        check("load asr succeeds", code == 200 and res.get("ok") is True and model_loaded(base, "asr") is True, str(res)[:200])

        # ---------------------------------------------- embeddings unload ---
        code, res = action(base, "unload", "embeddings")
        check("unload embeddings succeeds", code == 200 and res.get("ok") is True and res.get("results", {}).get("embeddings", {}).get("loaded") is False and model_loaded(base, "embeddings") is False, str(res)[:200])
        code, mem = rest_json("GET", base, f"/api/memory?viewer_id={VIEWER}&recent_episodes=3")
        check("memory REST still works with embeddings unloaded (lexical fallback)", code == 200 and isinstance(mem, dict) and "facts" in mem, f"code={code}")
        code, res = action(base, "load", "embeddings")
        check("load embeddings succeeds", code == 200 and res.get("ok") is True and model_loaded(base, "embeddings") is True, str(res)[:200])

        # ----------------------------------------------------- LLM unload ---
        code, res = action(base, "unload", "llm")
        check("unload llm succeeds", code == 200 and res.get("ok") is True and res.get("results", {}).get("llm", {}).get("loaded") is False and model_loaded(base, "llm") is False, str(res)[:200])
        code, chat_err = rest_json("POST", base, "/api/chat", {"text": "Hello.", "history": []})
        detail = (chat_err or {}).get("detail") if isinstance(chat_err, dict) else None
        check("REST /api/chat -> 503 model_unloaded", code == 503 and isinstance(detail, dict) and detail.get("error") == "model_unloaded", f"code={code} detail={detail}")
        async with TestClient(ws) as c:
            c.verbose = False
            n = len(c.events)
            await c.send_json({"type": "text", "text": "Hello there, say hi."})
            err = await expect_event(c, lambda e: e.get("type") == "error" and e.get("code") == "models_unloaded", timeout=20, since=n)
            check("WS text turn while llm unloaded -> models_unloaded, no tts_start", err.get("model") in (None, "llm") and not any(e.get("type") == "tts_start" for e in c.events[n:]), str(err))
        code, res = action(base, "load", "llm")
        check("load llm succeeds", code == 200 and res.get("ok") is True and model_loaded(base, "llm") is True, str(res)[:220])
        code, chat = rest_json("POST", base, "/api/chat", {"text": "Say hello in one short sentence.", "history": []})
        check("REST /api/chat works after llm reload", code == 200 and bool((chat or {}).get("reply", "").strip()), f"code={code} reply={(chat or {}).get('reply')!r}")

        # ------------------------------------------- busy guard + WS TTS ---
        async with TestClient(ws) as c:
            c.verbose = False
            since = len(c.events)
            await c.send_json({"type": "text", "text": "Tell me a short fun fact about cats."})
            await asyncio.sleep(0.15)
            code, busy = rest_json("POST", base, "/api/models/unload", {"model": "llm"}, timeout=30)
            detail = (busy or {}).get("detail") if isinstance(busy, dict) else None
            check("unload during active turn is rejected with 409 busy", code == 409 and isinstance(detail, dict) and detail.get("error") == "busy", f"code={code} body={str(busy)[:180]}")
            final = await expect_event(c, lambda e: e.get("type") == "assistant_final", timeout=120, since=since)
            turn_id = final["turn_id"]
            metrics = await expect_event(c, lambda e: e.get("type") == "metrics" and e.get("turn_id") == turn_id, timeout=120, since=since)
            await expect_event(c, lambda e: e.get("type") == "state" and e.get("state") == "listening", timeout=30, since=since)
            ta = c.audio.get(turn_id)
            pm = pcm_metrics(list(ta.chunks) if ta else [])
            check("WS turn after reload: assistant text + metrics", bool(str(final.get("text", "")).strip()) and metrics.get("tts_audio_ms", 0) > 0, f"reply={final.get('text')!r} tts_audio_ms={metrics.get('tts_audio_ms')}")
            check(
                "WS TTS audio: 24kHz s16le frames, smooth pauses, no clipping",
                bool(ta)
                and ta.sample_rate == 24000
                and pm["bytes"] > 0
                and pm["bytes"] % 2 == 0
                and pm["dur"] >= 0.8
                and 0.12 <= pm["peak"] <= 0.97
                and -32.0 <= pm["rms_db"] <= -15.0
                and pm["max_pause_ms"] <= 700
                and "tts_start" in [e.get("type") for e in c.events[since:]]
                and "tts_end" in [e.get("type") for e in c.events[since:]],
                f"metrics={pm}",
            )
            check("busy guard left llm loaded", model_loaded(base, "llm"))

        # ------------------------------------------------- unload/load all ---
        code, res = action(base, "unload", "all")
        loaded_after_unload = {k: model_loaded(base, k) for k in ("llm", "tts", "asr", "embeddings")}
        check("unload all frees every controllable model", code == 200 and res.get("ok") is True and not any(loaded_after_unload.values()), f"loaded={loaded_after_unload}")
        code, res = action(base, "load", "all", timeout=240)
        loaded_after_load = {k: model_loaded(base, k) for k in ("llm", "tts", "asr", "embeddings")}
        check("load all restores every controllable model", code == 200 and res.get("ok") is True and all(loaded_after_load.values()), f"loaded={loaded_after_load} took={ {k: res.get('results', {}).get(k, {}).get('took_ms') for k in loaded_after_load} }")

        code, data = rest_json("GET", base, "/api/models")
        check("final /api/models: all loaded, not busy", code == 200 and not data.get("busy") and all(data["models"][k].get("loaded") for k in ("llm", "tts", "asr", "embeddings")), str(data.get("busy")))

        async with TestClient(ws) as c:
            c.verbose = False
            final, metrics = await typed_turn(c, "Say one short friendly sentence.")
            ta = c.audio.get(final["turn_id"])
            pm = pcm_metrics(list(ta.chunks) if ta else [])
            check("post-reload-all WS turn speaks cleanly", bool(final.get("text")) and ta is not None and pm["dur"] >= 0.6 and pm["peak"] <= 0.97 and pm["max_pause_ms"] <= 700, f"reply={final.get('text')!r} audio={pm}")
    finally:
        # Always leave the backend in the fully loaded state.
        missing = [n for n in ("embeddings", "tts", "asr", "llm") if not model_loaded(base, n)]
        if missing:
            print("[cleanup] reloading models still unloaded:", missing, flush=True)
            action(base, "load", "all", timeout=240)

    failed = [name for name, ok, _ in results if not ok]
    print(f"\nModel controls tests: {len(results) - len(failed)}/{len(results)} PASS" + (f" | FAILED: {failed}" if failed else ""))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
