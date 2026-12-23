"""Live VRAM stability audit over a realistic mixed conversation.

Verifies the automatic GPU cache-maintenance policy keeps reserved/allocated
VRAM flat across repeated typed + realtime voice turns (no monotonic growth).

Requires a running backend and a CUDA GPU. Destructive: clears memory at start
and end, so --confirm-clear is required.

    python tests/vram_stability_test.py --confirm-clear
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, FIXTURES_DIR, TestClient  # noqa: E402

REST_DEFAULT = "http://127.0.0.1:8765"
TYPED_TURNS = [
    "Hi Hikasha! My name is Alex. I'm building a big Minecraft castle with a redstone drawbridge.",
    "Today I went hiking near Mount Rainier with my sister Elena; we saw deer near the lake and ate sandwiches while it rained.",
    "I'm learning to play the piano and I practice every evening after dinner, usually for about thirty minutes.",
]


def get_json(base: str, path: str) -> dict:
    r = requests.get(base.rstrip("/") + path, timeout=20)
    r.raise_for_status()
    return r.json()


def snap(base: str) -> dict:
    h = get_json(base, "/health")
    g = h.get("gpu") or {}
    cm = g.get("cache_manager") or {}
    st = cm.get("stats") or {}
    return {
        "used_mb": g.get("used_mb"),
        "free_mb": g.get("free_mb"),
        "allocated_mb": g.get("process_allocated_mb"),
        "reserved_mb": g.get("process_reserved_mb"),
        "gap_mb": int(g.get("process_reserved_mb") or 0) - int(g.get("process_allocated_mb") or 0),
        "configured": bool(cm.get("configured")),
        "trims": int(st.get("trims") or 0),
        "skips": int(st.get("skips") or 0),
        "failures": int(st.get("failures") or 0),
        "total_freed_mb": int(st.get("total_freed_mb") or 0),
        "last_reason": st.get("last_trim_reason"),
    }


async def open_session(ws: str) -> TestClient:
    c = TestClient(ws)
    await c.__aenter__()
    c.verbose = False
    since = len(c.events)
    await c.send_json({"type": "start", "config": {"barge_in": True, "voice": "hikasha", "language": "en", "thinking": False}})
    await c.wait_for(lambda e: e.get("type") == "started", timeout=15, since=since)
    return c


async def typed(c: TestClient, text: str) -> dict:
    since = len(c.events)
    await c.send_json({"type": "text", "text": text})
    final = await c.wait_for(lambda e: e.get("type") == "assistant_final", timeout=120, since=since)
    return await c.wait_for(lambda e: e.get("type") == "metrics" and e.get("turn_id") == final["turn_id"], timeout=120, since=since)


async def voice(ws: str) -> dict:
    c = await open_session(ws)
    try:
        since = len(c.events)
        await c.stream_wav(FIXTURES_DIR / "user_turn_1.wav", post_silence=1.2)
        _tr, metrics = await c.wait_final_voice_turn(since, timeout=150)
        return metrics
    finally:
        await c.__aexit__(None, None, None)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--rest", default=REST_DEFAULT)
    ap.add_argument("--confirm-clear", action="store_true")
    args = ap.parse_args()
    if not args.confirm_clear:
        print("Refusing to run: pass --confirm-clear (this clears runtime memory).")
        return 2
    base = args.rest.rstrip("/")
    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        print(("PASS" if ok else "FAIL"), "-", name, "|", detail, flush=True)

    requests.post(base + "/api/memory/clear", timeout=20)
    base_snap = snap(base)
    record(
        "CUDA GPU + automatic cache manager available",
        base_snap["reserved_mb"] is not None and base_snap["configured"] and base_snap["failures"] == 0,
        f"used={base_snap['used_mb']} free={base_snap['free_mb']} alloc={base_snap['allocated_mb']} reserved={base_snap['reserved_mb']} gap={base_snap['gap_mb']}",
    )
    samples: list[tuple[str, dict, dict]] = []
    turn_ok = True
    fail_detail = ""

    c = await open_session(args.url)
    try:
        for i, text in enumerate(TYPED_TURNS, 1):
            m = await typed(c, text)
            await asyncio.sleep(0.6)
            s = snap(base)
            samples.append((f"typed{i}", m, s))
            print(f"  typed{i}: llm={m.get('llm_ms')}ms tts={m.get('tts_audio_ms')}ms audio mem={m.get('memory_retrieval_mode')} -> alloc={s['allocated_mb']} reserved={s['reserved_mb']} gap={s['gap_mb']} free={s['free_mb']} trims={s['trims']} freed={s['total_freed_mb']}MB", flush=True)
            if not (float(m.get("tts_audio_ms") or 0) > 0 and int(m.get("tts_errors", 1)) == 0 and m.get("memory_retrieval_mode") == "hybrid"):
                turn_ok = False
                fail_detail = f"typed{i} metrics={m}"
    finally:
        await c.__aexit__(None, None, None)

    for i in range(1, 6):
        m = await voice(args.url)
        await asyncio.sleep(0.6)
        s = snap(base)
        samples.append((f"voice{i}", m, s))
        print(f"  voice{i}: asr={m.get('asr_ms')}ms llm={m.get('llm_ms')}ms tts={m.get('tts_audio_ms')}ms audio mem={m.get('memory_retrieval_mode')} -> alloc={s['allocated_mb']} reserved={s['reserved_mb']} gap={s['gap_mb']} free={s['free_mb']} trims={s['trims']} freed={s['total_freed_mb']}MB last={s['last_reason']}", flush=True)
        if not (float(m.get("tts_audio_ms") or 0) > 0 and int(m.get("tts_errors", 1)) == 0 and m.get("memory_retrieval_mode") == "hybrid"):
            turn_ok = False
            fail_detail = f"voice{i} metrics={m}"

    record("all mixed typed/voice turns completed with hybrid memory + audio", turn_ok, fail_detail or f"turns={len(samples)}")
    reserved = [s["reserved_mb"] for _, _, s in samples if s["reserved_mb"] is not None]
    alloc = [s["allocated_mb"] for _, _, s in samples if s["allocated_mb"] is not None]
    gaps = [s["gap_mb"] for _, _, s in samples]
    frees = [s["free_mb"] for _, _, s in samples if s["free_mb"] is not None]
    final = samples[-1][2]
    record(
        "reserved VRAM stays bounded (no monotonic growth over conversation)",
        bool(reserved)
        and max(reserved) <= base_snap["reserved_mb"] + 256
        and final["reserved_mb"] <= base_snap["reserved_mb"] + 128,
        f"baseline={base_snap['reserved_mb']} max={max(reserved) if reserved else None} final={final['reserved_mb']} (allowed +256/+128 MB)",
    )
    record(
        "allocated VRAM (live tensors/weights) stable -> no GPU tensor leak",
        bool(alloc) and max(alloc) <= base_snap["allocated_mb"] + 64,
        f"baseline={base_snap['allocated_mb']} max={max(alloc) if alloc else None} final={final['allocated_mb']}",
    )
    record(
        "cache gap bounded below policy threshold band",
        bool(gaps) and max(gaps) <= max(384, base_snap["gap_mb"]) + 128,
        f"baseline_gap={base_snap['gap_mb']} max_gap={max(gaps) if gaps else None} threshold=384MB",
    )
    record(
        "free VRAM never drops into critical zone and recovers",
        bool(frees) and min(frees) >= 400 and final["free_mb"] >= 400,
        f"min_free={min(frees) if frees else None}MB final_free={final['free_mb']}MB",
    )
    record(
        "automatic trims ran during voice work with zero failures",
        final["trims"] > base_snap["trims"]
        and final["total_freed_mb"] > base_snap["total_freed_mb"]
        and final["failures"] == 0,
        f"trims {base_snap['trims']}->{final['trims']} freed {base_snap['total_freed_mb']}->{final['total_freed_mb']}MB skips={final['skips']} last={final['last_reason']} failures={final['failures']}",
    )

    # cleanup memory created by these turns
    requests.post(base + "/api/memory/clear", timeout=20)
    after = get_json(base, "/api/memory?recent_episodes=5")
    record(
        "test cleanup: runtime memory cleared",
        int(after.get("facts", -1)) == 0 and int(after.get("episodes", -1)) == 0,
        f"facts={after.get('facts')} episodes={after.get('episodes')}",
    )

    failed = [r for r in results if not r[1]]
    print(f"\nVRAM stability audit: {len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        for n, _, d in failed:
            print(" -", n, "|", d)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
