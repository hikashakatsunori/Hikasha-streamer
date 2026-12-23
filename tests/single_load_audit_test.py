"""Single-load audit: prove models load once and never reload per connection/API call.

Run against a live backend right after it became ready (so the backend log
contains exactly one startup sequence):

    python tests/single_load_audit_test.py

Checks:
  1. Snapshot /health (load times, llama-server start time/URL, encoded voices)
     and backend/llama log load markers + llama-server.exe PID.
  2. Exercise the backend through many API/WebSocket calls:
       - 3 WebSocket sessions (new app/reconnect sessions)
       - typed LLM+TTS turn + one realtime voice ASR+LLM+TTS turn
       - REST /health, /api/info, /api/memory, /api/chat, /api/tts, /api/voices/reload
  3. Re-snapshot: no model load marker appeared again, llama-server PID is
     unchanged and there is still exactly one llama-server process, all
     load_seconds/encoded voices are identical, session counter increased by 3.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, FIXTURES_DIR, HIKASHA_HOME, TestClient  # noqa: E402

REST_DEFAULT = "http://127.0.0.1:8765"
LOAD_MARKERS = [
    "Hikasha backend process starting",
    "FireRedVAD Stream-VAD engine loaded once",
    "[MemoryEmbedding] hs-embed-1 loaded successfully",
    "[MemoryEmbedding] Execution provider: CPUExecutionProvider",
    "[MemoryEmbedding] Output dimension: 384",
    "VoXtream3 loaded in",
    "VoXtream3 warmup done",
    "Audio8-ASR loaded in",
    "Audio8-ASR warmup done",
    "starting llama-server",
    "llama-server ready in",
    "Hikasha backend ready in",
]


def http_json(url: str, *, method: str = "GET", body: dict | None = None, timeout: float = 90.0):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def count_markers(text: str) -> dict[str, int]:
    return {m: len(re.findall(re.escape(m), text)) for m in LOAD_MARKERS}


def llama_processes() -> list[str]:
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except Exception:
        return []
    pids: list[str] = []
    for line in out.splitlines():
        line = line.strip()
        if not line or "INFO:" in line or "llama-server" not in line.lower():
            continue
        cols = [c.strip().strip('"') for c in line.split(",")]
        if len(cols) >= 2 and cols[1].isdigit():
            pids.append(cols[1])
    return sorted(set(pids))


async def run(args: argparse.Namespace) -> int:
    rest = args.rest.rstrip("/")
    home = Path(os.environ.get("HIKASHA_HOME", str(HIKASHA_HOME)))
    backend_log = home / "logs" / "backend.log"
    llama_log = home / "logs" / "llama_server.log"
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        print(("PASS" if ok else "FAIL"), "-", name, "|", detail)

    def log_text(p: Path) -> str:
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    _, body = http_json(f"{rest}/health")
    before_health = json.loads(body.decode("utf-8"))
    before_markers = count_markers(log_text(backend_log))
    before_llama_loads = len(re.findall(r"load_model:\s+loading model", log_text(llama_log)))
    before_pids = llama_processes()

    # Preconditions: this audit expects a backend that already booted once.
    check("backend ready", bool(before_health.get("ready")), f"uptime={before_health.get('uptime_seconds')}s")
    check("exactly one llama-server.exe process", len(before_pids) == 1, f"pids={before_pids}")
    check(
        "one startup sequence in backend log",
        before_markers["Hikasha backend process starting"] == 1
        and before_markers["VoXtream3 loaded in"] == 1
        and before_markers["Audio8-ASR loaded in"] == 1
        and before_markers["FireRedVAD Stream-VAD engine loaded once"] == 1
        and before_markers["starting llama-server"] == 1
        and before_markers["[MemoryEmbedding] hs-embed-1 loaded successfully"] == 1
        and before_markers["[MemoryEmbedding] Execution provider: CPUExecutionProvider"] == 1,
        json.dumps(before_markers),
    )
    be = before_health.get("components", {}).get("embeddings", {})
    check(
        "hs-embed-1 loaded once on CPU at startup (INT8 ONNX, 384-dim)",
        be.get("loaded") is True
        and be.get("execution_provider") == "CPUExecutionProvider"
        and be.get("model_id") == "hindsight-ai/hs-embed-1"
        and be.get("dimension") == 384
        and be.get("artifact_verified") is True,
        json.dumps({k: be.get(k) for k in ("model_id", "revision", "execution_provider", "dimension", "load_seconds", "artifact_verified")}),
    )

    # ---- exercise the live system ------------------------------------------
    # 1) WebSocket session A: ping + typed text turn + realtime voice turn.
    async with TestClient(args.url) as a:
        a.verbose = False
        since = len(a.events)
        await a.send_json({"type": "ping"})
        await a.wait_for(lambda e: e.get("type") == "pong", timeout=10, since=since)
        since = len(a.events)
        await a.send_json({"type": "text", "text": "Hi Hikasha! Say one short sentence about your day."})
        final = await a.wait_for(lambda e: e.get("type") == "assistant_final", timeout=120, since=since)
        await a.wait_turn_metrics(final["turn_id"], timeout=120)
        since = len(a.events)
        wav = FIXTURES_DIR / "user_turn_1.wav"
        await a.stream_wav(wav, post_silence=1.2)
        tr, metrics = await a.wait_final_voice_turn(since, timeout=120)
        check(
            "voice ASR+LLM+TTS turn completed (session A)",
            bool(tr.get("text")) and metrics.get("tts_audio_ms", 0) > 0,
            f"asr_ms={metrics.get('asr_ms')} llm_ms={metrics.get('llm_ms')} tts_ms={metrics.get('tts_audio_ms')}",
        )

    # 2) WebSocket sessions B and C: connect/ready/ping/close only.
    for label in ("B", "C"):
        async with TestClient(args.url) as c:
            c.verbose = False
            since = len(c.events)
            await c.send_json({"type": "ping"})
            await c.wait_for(lambda e: e.get("type") == "pong", timeout=10, since=since)

    # 3) REST endpoints (stateless chat + TTS preview + info + voices reload).
    for _ in range(3):
        http_json(f"{rest}/health")
        http_json(f"{rest}/api/info")
        http_json(f"{rest}/api/memory?recent_episodes=5")
    _, chat_body = http_json(f"{rest}/api/chat", method="POST", body={"text": "Say hi in one short sentence."})
    check("REST /api/chat returned reply", bool(json.loads(chat_body.decode("utf-8")).get("reply")), f"bytes={len(chat_body)}")
    status, wav_bytes = http_json(
        f"{rest}/api/tts", method="POST", body={"text": "This is a memory-only voice check.", "voice": "hikasha"}
    )
    check("REST /api/tts returned WAV", status == 200 and wav_bytes[:4] == b"RIFF", f"bytes={len(wav_bytes)}")
    status, reload_body = http_json(f"{rest}/api/voices/reload", method="POST", body={})
    check("POST /api/voices/reload reused the loaded model", status == 200, f"bytes={len(reload_body)}")

    await asyncio.sleep(1.0)

    # ---- compare snapshots ---------------------------------------------------
    _, body = http_json(f"{rest}/health")
    after_health = json.loads(body.decode("utf-8"))
    after_markers = count_markers(log_text(backend_log))
    after_llama_loads = len(re.findall(r"load_model:\s+loading model", log_text(llama_log)))
    after_pids = llama_processes()

    new_markers = {m: after_markers[m] - before_markers[m] for m in LOAD_MARKERS if after_markers[m] != before_markers[m]}
    check("no model/voice/llama load markers added by traffic", not new_markers, f"changed={new_markers}")
    check("no second llama.cpp model load in llama_server.log", after_llama_loads == before_llama_loads, f"{before_llama_loads} -> {after_llama_loads}")
    check("llama-server PID unchanged and single instance", before_pids == after_pids and len(after_pids) == 1, f"{before_pids} -> {after_pids}")
    check(
        "backend + llama-server not restarted",
        before_health.get("startup_seconds") == after_health.get("startup_seconds")
        and before_health.get("components", {}).get("llm_server", {}).get("start_seconds")
        == after_health.get("components", {}).get("llm_server", {}).get("start_seconds"),
        f"startup={after_health.get('startup_seconds')}",
    )
    bc, ac = before_health["components"], after_health["components"]
    check(
        "model load durations unchanged (no reload)",
        (bc["tts"]["load_seconds"], bc["asr"]["load_seconds"], bc["vad"]["load_seconds"])
        == (ac["tts"]["load_seconds"], ac["asr"]["load_seconds"], ac["vad"]["load_seconds"]),
        f"tts={ac['tts']['load_seconds']} asr={ac['asr']['load_seconds']} vad={ac['vad']['load_seconds']} embeddings={(bc['embeddings'].get('load_seconds'), ac['embeddings'].get('load_seconds'))}",
    )
    check(
        "embedding model not reloaded (CPU-only, load time & artifact state unchanged)",
        bc["embeddings"].get("load_seconds") == ac["embeddings"].get("load_seconds")
        and ac["embeddings"].get("execution_provider") == "CPUExecutionProvider"
        and ac["embeddings"].get("loaded") is True
        and ac["embeddings"].get("artifact_verified") is True,
        f"load={ac['embeddings'].get('load_seconds')}s provider={ac['embeddings'].get('execution_provider')}",
    )
    check(
        "VAD still CPU-only / loaded once / shared",
        ac["vad"].get("device") == "cpu"
        and ac["vad"].get("uses_gpu") is False
        and ac["vad"].get("loaded_once") is True
        and ac["vad"].get("shared_across_sessions") is True,
        json.dumps({k: ac["vad"].get(k) for k in ("device", "uses_gpu", "loaded_once", "shared_across_sessions", "cuda_initialized_by_vad")}),
    )
    check(
        "prewarmed voice encodings unchanged",
        bc["tts"].get("encoded_voices") == ac["tts"].get("encoded_voices") == ["builtin_female", "builtin_male", "hikasha"],
        str(ac["tts"].get("encoded_voices")),
    )
    check(
        "3 new WebSocket sessions counted (no hidden extra connections)",
        int(after_health.get("total_sessions", 0)) - int(before_health.get("total_sessions", 0)) == 3,
        f"{before_health.get('total_sessions')} -> {after_health.get('total_sessions')}",
    )
    check(
        "no lingering active connection",
        int(after_health.get("active_connections", -1)) == 0,
        str(after_health.get("active_connections")),
    )

    failures = [r for r in results if not r[1]]
    print(f"\nSingle-load audit: {len(results) - len(failures)}/{len(results)} checks passed")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--rest", default=REST_DEFAULT)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
