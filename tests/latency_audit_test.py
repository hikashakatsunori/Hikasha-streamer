"""Latency audit: measure transport/API overhead vs model pipeline time.

Runs on the live local backend:
  * REST /health and /api/info round-trip latency (pure local HTTP overhead).
  * Local llama-server /health round-trip latency.
  * WebSocket connect -> ready handshake latency.
  * WebSocket ping -> pong round-trip latency (50 samples).
  * One typed turn: send -> assistant_final -> first binary TTS message,
    coalesced binary message count/bytes, and comparison against server-side
    metrics (pipeline_first_audio_ms).
  * One voice turn: VAD endpoint 400 ms + ASR/LLM/TTS breakdown from metrics.

Usage: python tests/latency_audit_test.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import httpx
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, FIXTURES_DIR, TestClient  # noqa: E402

REST_DEFAULT = "http://127.0.0.1:8765"
LLAMA_DEFAULT = "http://127.0.0.1:8080"


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def summarize(name: str, samples_ms: list[float]) -> str:
    avg = statistics.mean(samples_ms) if samples_ms else 0.0
    return (
        f"{name:<38s} n={len(samples_ms):<3d} avg={avg:6.2f} ms  p50={pct(samples_ms, 50):6.2f} ms  "
        f"p95={pct(samples_ms, 95):6.2f} ms  max={max(samples_ms) if samples_ms else 0:6.2f} ms"
    )


def http_latencies(url: str, n: int) -> list[float]:
    out: list[float] = []
    with httpx.Client(timeout=10.0) as client:
        # warm one request (connection pool)
        client.get(url)
        for _ in range(n):
            t0 = time.perf_counter()
            r = client.get(url)
            r.raise_for_status()
            out.append((time.perf_counter() - t0) * 1000.0)
    return out


async def ws_latencies(ws_url: str, pings: int) -> dict:
    t0 = time.perf_counter()
    ws = await websockets.connect(ws_url, max_size=32 * 1024 * 1024, ping_interval=None)
    ready = None
    while ready is None:
        msg = await ws.recv()
        if isinstance(msg, str):
            obj = json.loads(msg)
            if obj.get("type") == "ready":
                ready = obj
    connect_ready_ms = (time.perf_counter() - t0) * 1000.0

    ping_ms: list[float] = []
    for i in range(pings):
        t = time.perf_counter()
        await ws.send(json.dumps({"type": "ping", "ts": i}))
        while True:
            msg = await ws.recv()
            if isinstance(msg, str):
                obj = json.loads(msg)
                if obj.get("type") == "pong":
                    ping_ms.append((time.perf_counter() - t) * 1000.0)
                    break

    # ---- typed turn: transport timing vs server metrics --------------------
    t_send = time.perf_counter()
    await ws.send(json.dumps({"type": "text", "text": "Tell me one small thing that made you smile today."}))
    first_binary_t = None
    assistant_final_t = None
    tts_start_t = None
    binary_sizes: list[int] = []
    metrics = None
    final = None
    listener_timeout = time.perf_counter() + 150.0
    while time.perf_counter() < listener_timeout:
        try:
            msg = await asyncio.wait_for(ws.recv(), timeout=60.0)
        except asyncio.TimeoutError:
            break
        now = time.perf_counter()
        if isinstance(msg, (bytes, bytearray)):
            if tts_start_t is not None:
                if first_binary_t is None:
                    first_binary_t = now
                binary_sizes.append(len(msg))
            continue
        obj = json.loads(msg)
        et = obj.get("type")
        if et == "assistant_final":
            assistant_final_t = now
            final = obj
        elif et == "tts_start":
            tts_start_t = now
        elif et == "tts_end" and tts_start_t is not None:
            pass
        elif et == "metrics":
            metrics = obj
        elif et == "state" and obj.get("state") == "listening" and metrics is not None:
            break
    await ws.close()

    # ---- voice turn (realtime fixture) for full pipeline breakdown ---------
    async with TestClient(ws_url) as vc:
        vc.verbose = False
        since = len(vc.events)
        await vc.stream_wav(FIXTURES_DIR / "user_turn_1.wav", post_silence=1.2)
        tr, vmetrics = await vc.wait_final_voice_turn(since, timeout=150)

    send_to_final_ms = None if assistant_final_t is None else (assistant_final_t - t_send) * 1000.0
    send_to_first_binary_ms = None if first_binary_t is None else (first_binary_t - t_send) * 1000.0
    total_binary_bytes = sum(binary_sizes)
    return {
        "connect_ready_ms": connect_ready_ms,
        "ping_ms": ping_ms,
        "typed": {
            "send_to_final_ms": send_to_final_ms,
            "send_to_first_binary_ms": send_to_first_binary_ms,
            "metrics": metrics,
            "final": final,
            "binary_messages": len(binary_sizes),
            "binary_sizes": binary_sizes,
            "binary_bytes": total_binary_bytes,
        },
        "voice": {"transcript": tr, "metrics": vmetrics},
    }


async def run(args: argparse.Namespace) -> int:
    rest = args.rest.rstrip("/")
    llama = args.llama.rstrip("/")
    print("Hikasha latency audit (local loopback transport + model pipeline)")
    print("=" * 92)

    health_ms = http_latencies(f"{rest}/health", args.rest_samples)
    info_ms = http_latencies(f"{rest}/api/info", 10)
    llama_ms = http_latencies(f"{llama}/health", 20)
    print(summarize("GET /health (REST)", health_ms))
    print(summarize("GET /api/info (REST)", info_ms))
    print(summarize("GET llama-server /health (local HTTP)", llama_ms))

    ws = await ws_latencies(args.url, args.pings)
    print(f"WebSocket connect -> ready: {ws['connect_ready_ms']:.2f} ms")
    print(summarize("WS ping -> pong round trip", ws["ping_ms"]))

    typed = ws["typed"]
    m = typed["metrics"] or {}
    frames = int(m.get("tts_audio_ms", 0) / 80.0 + 0.5) if m else 0
    expected_bytes = int(round(float(m.get("tts_audio_ms", 0)) * 48)) if m else 0
    print("\nTyped turn (TTS/LLM only, no mic):")
    print(f"  send -> assistant_final           : {typed['send_to_final_ms']:.2f} ms  (server llm_ms={m.get('llm_ms')})")
    print(f"  send -> first binary TTS message  : {typed['send_to_first_binary_ms']} ms  (server pipeline_first_audio_ms={m.get('pipeline_first_audio_ms')})")
    overhead = None
    if typed["send_to_first_binary_ms"] is not None and m.get("pipeline_first_audio_ms") is not None:
        overhead = typed["send_to_first_binary_ms"] - float(m["pipeline_first_audio_ms"])
        print(f"  client transport overhead (first): {overhead:+.2f} ms (WS + client dispatch + timer jitter)")
    audio_ms = float(m.get("tts_audio_ms", 0) or 0)
    msg_count = typed["binary_messages"]
    print(f"  TTS audio duration                : {audio_ms:.0f} ms ({frames} source 80 ms frames)")
    print(f"  binary messages received          : {msg_count} ({typed['binary_bytes']} bytes; expected ~{expected_bytes} bytes)")
    print(f"  avg binary message size           : {(typed['binary_bytes'] / msg_count if msg_count else 0):.0f} bytes (~{(typed['binary_bytes'] / msg_count / 48 if msg_count else 0):.0f} ms audio)")
    print(f"  llm_ms={m.get('llm_ms')} tts_first_frame_ms={m.get('tts_first_frame_ms')} tts_total_ms={m.get('tts_total_ms')} total_turn_ms={m.get('total_turn_ms')}")

    v = ws["voice"]
    vm = v["metrics"] or {}
    print("\nVoice turn (full chain, endpoint silence fixed 400 ms):")
    print(f"  transcript                       : {v['transcript'].get('text')!r}")
    print(
        f"  asr_ms={vm.get('asr_ms')} llm_ms={vm.get('llm_ms')} tts_first_frame_ms={vm.get('tts_first_frame_ms')} "
        f"pipeline_first_audio_ms={vm.get('pipeline_first_audio_ms')} voice_to_first_audio_est_ms={vm.get('voice_to_first_audio_est_ms')}"
    )

    # ---- assertions (loose; local loopback should be far below these) ------
    checks = []
    checks.append(("REST /health p95 < 100 ms", pct(health_ms, 95) < 100.0, f"{pct(health_ms, 95):.2f} ms"))
    checks.append(("REST /api/info p95 < 100 ms", pct(info_ms, 95) < 100.0, f"{pct(info_ms, 95):.2f} ms"))
    checks.append(("WS ping->pong p95 < 25 ms", pct(ws["ping_ms"], 95) < 25.0, f"{pct(ws['ping_ms'], 95):.2f} ms"))
    checks.append(("WS connect->ready < 1000 ms", ws["connect_ready_ms"] < 1000.0, f"{ws['connect_ready_ms']:.2f} ms"))
    checks.append(("typed turn produced TTS audio + metrics", bool(m) and msg_count > 0 and audio_ms > 0, f"messages={msg_count} audio_ms={audio_ms}"))
    if expected_bytes:
        checks.append(("binary byte count matches metrics audio_ms", abs(typed["binary_bytes"] - expected_bytes) <= 8, f"{typed['binary_bytes']} vs {expected_bytes}"))
    if frames and msg_count:
        checks.append(("frames coalesced into fewer WS/IPC messages", msg_count <= frames, f"{frames} frames -> {msg_count} messages"))
    if overhead is not None:
        checks.append(("transport overhead on first TTS message < 300 ms", overhead < 300.0, f"{overhead:+.2f} ms"))
    checks.append(("voice turn produced metrics", bool(vm) and bool(v["transcript"].get("text")), f"voice_to_first_audio_est_ms={vm.get('voice_to_first_audio_est_ms')}"))

    print("\nChecks:")
    failed = 0
    for name, ok, detail in checks:
        print(("PASS" if ok else "FAIL"), "-", name, "|", detail)
        if not ok:
            failed += 1
    print(f"\nLatency audit: {len(checks) - failed}/{len(checks)} checks passed")
    print("Interpretation: model inference (ASR/LLM/TTS first frame) dominates; local WS/REST transport is sub-millisecond to a few ms.")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--rest", default=REST_DEFAULT)
    ap.add_argument("--llama", default=LLAMA_DEFAULT)
    ap.add_argument("--pings", type=int, default=50)
    ap.add_argument("--rest-samples", type=int, default=30)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
