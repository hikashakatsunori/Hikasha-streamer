"""WebSocket control-plane and edge-case checks.

Covers: ping, bad JSON, unknown type, config/voice validation, commit on silence,
barge-in disabled (mic ignored while assistant active), text turn, explicit
interrupt, push-to-talk commit, reset and stop.
Run with the backend up:
    python tests/ws_control_test.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, FIXTURES_DIR, TestClient  # noqa: E402


async def send_wav_fast(client: TestClient, path: Path, pre_silence: float = 0.05, post_silence: float = 0.0) -> None:
    pcm, sr = sf.read(str(path), dtype="int16")
    assert sr == 16000
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1).astype(np.int16)
    stream = np.concatenate(
        [
            np.zeros(int(16000 * pre_silence), dtype=np.int16),
            pcm,
            np.zeros(int(16000 * post_silence), dtype=np.int16),
        ]
    )
    chunk = 640
    for i in range(0, len(stream), chunk):
        await client.ws.send(stream[i : i + chunk].astype("<i2").tobytes())
        await asyncio.sleep(0.003)


async def expect(client: TestClient, etype: str, timeout: float = 15.0, since: int = 0, extra=None) -> dict:
    def pred(e: dict) -> bool:
        if e.get("type") != etype:
            return False
        if extra:
            return all(e.get(k) == v for k, v in extra.items())
        return True

    return await client.wait_for(pred, timeout=timeout, since=since)


async def main() -> int:
    errors: list[str] = []
    async with TestClient(DEFAULT_URL) as c:
        c.verbose = False
        u1 = FIXTURES_DIR / "user_turn_1.wav"
        u2 = FIXTURES_DIR / "user_turn_2.wav"
        log = []

        # 1. ping / bad control messages
        n = len(c.events)
        await c.send_json({"type": "ping"})
        await expect(c, "pong", since=n)
        log.append("ping -> pong")

        n = len(c.events)
        await c.ws.send("not json")
        e = await expect(c, "error", since=n, extra={"code": "invalid_json"})
        log.append(f"bad json -> {e['code']}")

        n = len(c.events)
        await c.send_json({"type": "bogus"})
        e = await expect(c, "error", since=n, extra={"code": "unknown_message_type"})
        log.append(f"unknown type -> {e['code']}")

        # 2. config validation
        n = len(c.events)
        await c.send_json({"type": "config", "config": {"barge_in": False, "voice": "nope"}})
        await expect(c, "config_updated", since=n, extra={"barge_in": False, "voice": "hikasha"})
        await expect(c, "error", since=n, extra={"code": "invalid_voice"})
        log.append("config barge_in=false accepted; invalid voice rejected")

        # 3. commit with no speech
        n = len(c.events)
        silence = np.zeros(16000, dtype=np.int16).tobytes()
        for _ in range(5):
            await c.ws.send(silence[:6400])
        await c.send_json({"type": "commit"})
        await expect(c, "commit_ack", since=n, extra={"utterance": False})
        log.append("commit with silence -> commit_ack utterance=false")

        # 4. text turn normal
        n = len(c.events)
        await c.send_json({"type": "text", "text": "What are you up to right now?"})
        fin = await expect(c, "assistant_final", timeout=90, since=n)
        m = await c.wait_turn_metrics(fin["turn_id"], timeout=120)
        log.append(f"text turn -> {fin['text']!r} (llm {m['llm_ms']}ms, tts {m['tts_audio_ms']}ms)")
        await expect(c, "state", since=n, extra={"state": "listening"})

        # 5. barge_in disabled: fast mic audio during assistant turn is ignored
        n = len(c.events)
        await c.send_json({"type": "text", "text": "Tell me how your day went today."})
        await send_wav_fast(c, u1)
        fin = await expect(c, "assistant_final", timeout=90, since=n)
        await c.wait_turn_metrics(fin["turn_id"], timeout=120)
        await expect(c, "state", since=n, extra={"state": "listening"})
        await asyncio.sleep(0.3)
        bad = [e for e in c.events[n:] if e.get("type") in ("transcript", "turn_cancelled", "tts_cancel")]
        if bad:
            errors.append(f"barge_in=false should ignore mic audio, got {bad}")
        log.append("barge_in=false -> mic audio ignored while assistant active")

        # 6. re-enable barge_in; explicit interrupt during TTS
        n = len(c.events)
        await c.send_json({"type": "config", "config": {"barge_in": True}})
        await expect(c, "config_updated", since=n, extra={"barge_in": True})
        n = len(c.events)
        await c.send_json({"type": "text", "text": "Tell me a little story about your day."})
        tts_start = await expect(c, "tts_start", timeout=90, since=n)
        await c.send_json({"type": "interrupt"})
        await expect(c, "turn_cancelled", timeout=30, since=n, extra={"reason": "user_interrupt"})
        log.append(f"interrupt during TTS -> turn_cancelled (turn {tts_start['turn_id']})")
        await expect(c, "state", timeout=30, since=n, extra={"state": "listening"})

        # 7. push-to-talk: fast stream then commit
        n = len(c.events)
        await send_wav_fast(c, u2)
        await c.send_json({"type": "commit"})
        tr, m = await c.wait_final_voice_turn(n, timeout=120)
        ta = c.audio.get(tr["turn_id"])
        nbytes = sum(len(x) for x in ta.chunks) if ta else 0
        log.append(
            f"commit voice turn -> {tr['text']!r} tts={m['tts_audio_ms']}ms in-memory audio={nbytes}B (not written to disk)"
        )

        # 8. reset / stop / ping after stop
        n = len(c.events)
        await c.send_json({"type": "reset"})
        await expect(c, "reset_done", since=n)
        await expect(c, "state", since=n, extra={"state": "listening"})
        log.append("reset -> reset_done")

        n = len(c.events)
        await c.send_json({"type": "stop"})
        await expect(c, "stopped", since=n)
        n = len(c.events)
        await c.send_json({"type": "ping"})
        await expect(c, "pong", since=n)
        log.append("stop + ping -> pong (socket stays open)")

        ws_errors = [e for e in c.events if e.get("type") == "error"]
        expected_codes = {"invalid_json", "unknown_message_type", "invalid_voice"}
        seen_codes = {e.get("code") for e in ws_errors}
        print("\n".join("  OK  " + line for line in log))
        print(f"  event errors observed: {sorted(seen_codes)} (expected {sorted(expected_codes)})")
        if seen_codes != expected_codes or len(ws_errors) != len(expected_codes):
            errors.append(f"unexpected error events: {ws_errors}")
        if errors:
            print("\nFAILURES:")
            for e in errors:
                print("  -", e)
            return 1
        print("\nAll control-plane checks passed.")
        return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
