"""End-to-end WebSocket smoke test / reference client.

Streams 16 kHz mono WAV files as realtime microphone PCM into the backend,
collects transcripts, assistant text, TTS audio frames and latency metrics.

Usage (backend must already be running):
    python tests/ws_e2e_test.py
    python tests/ws_e2e_test.py --utterance C:\\path\\to\\speech16k.wav
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import soundfile as sf
import websockets

DEFAULT_URL = "ws://127.0.0.1:8765/ws/chat"
HIKASHA_HOME = Path(os.environ.get("HIKASHA_HOME", str(Path.home() / "HikashaAI")))
TMP_DIR = HIKASHA_HOME / "tmp"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@dataclass
class TurnAudio:
    turn_id: str
    chunks: List[bytes] = field(default_factory=list)
    sample_rate: int = 24000
    cancelled: bool = False


class TestClient:
    def __init__(self, url: str) -> None:
        self.url = url
        self.ws = None
        self.events: List[dict] = []
        self.audio: Dict[str, TurnAudio] = {}
        self._active_tts: Optional[TurnAudio] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._event_signal = asyncio.Event()
        self._wall_start = 0.0
        self.verbose = True

    async def __aenter__(self) -> "TestClient":
        self.ws = await websockets.connect(self.url, max_size=32 * 1024 * 1024, ping_interval=20)
        self._wall_start = time.perf_counter()
        self._reader_task = asyncio.create_task(self._reader())
        ready = await self.wait_for(lambda e: e.get("type") == "ready", timeout=10)
        if self.verbose:
            print(
                f"[ready] session={ready['session_id']} voice={ready['voice']['id']} "
                f"({ready['voice']['quality']}, {ready['voice']['duration_sec']}s) "
                f"barge_in={ready['barge_in']} output={ready['output']['sample_rate']}Hz"
            )
            if ready["voice"].get("warning"):
                print(f"[voice warning] {ready['voice']['warning']}")
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass

    def _t(self) -> float:
        return time.perf_counter() - self._wall_start

    async def _reader(self) -> None:
        try:
            async for msg in self.ws:
                if isinstance(msg, (bytes, bytearray)):
                    if self._active_tts is not None:
                        self._active_tts.chunks.append(bytes(msg))
                    continue
                event = json.loads(msg)
                event["_t"] = self._t()
                self.events.append(event)
                etype = event.get("type")
                if etype == "tts_start":
                    turn_id = event["turn_id"]
                    ta = TurnAudio(turn_id=turn_id, sample_rate=int(event.get("sample_rate", 24000)))
                    self.audio[turn_id] = ta
                    self._active_tts = ta
                elif etype == "tts_end":
                    if self._active_tts is not None:
                        self._active_tts = None
                elif etype == "tts_cancel":
                    turn_id = event.get("turn_id")
                    if turn_id in self.audio:
                        self.audio[turn_id].cancelled = True
                    self._active_tts = None
                if self.verbose and etype not in ("vad", "assistant_delta"):
                    short = {k: v for k, v in event.items() if k not in ("thought", "raw")}
                    print(f"  << {short}")
                self._event_signal.set()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if self.verbose:
                print(f"  [reader closed: {exc}]")
        finally:
            self._event_signal.set()

    async def wait_for(self, predicate: Callable[[dict], bool], timeout: float = 30.0, since: int = 0) -> dict:
        deadline = time.perf_counter() + timeout
        while True:
            for ev in self.events[since:]:
                if predicate(ev):
                    return ev
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for event; recent events: {self.events[-6:]}")
            self._event_signal.clear()
            try:
                await asyncio.wait_for(self._event_signal.wait(), timeout=min(0.5, remaining))
            except asyncio.TimeoutError:
                pass

    async def send_json(self, obj: dict) -> None:
        await self.ws.send(json.dumps(obj))

    async def stream_wav(
        self,
        path: Path,
        *,
        pre_silence: float = 0.25,
        post_silence: float = 1.4,
        chunk_ms: int = 20,
        realtime: bool = True,
    ) -> None:
        pcm, sr = sf.read(str(path), dtype="int16")
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1).astype(np.int16)
        assert sr == 16000, f"expected 16 kHz WAV, got {sr}"
        chunk = 16000 * chunk_ms // 1000
        silence_pre = np.zeros(int(16000 * pre_silence), dtype=np.int16)
        silence_post = np.zeros(int(16000 * post_silence), dtype=np.int16)
        stream = np.concatenate([silence_pre, pcm, silence_post])
        for i in range(0, len(stream), chunk):
            data = stream[i : i + chunk].astype("<i2").tobytes()
            await self.ws.send(data)
            if realtime:
                await asyncio.sleep(chunk_ms / 1000.0)

    def save_turn_audio(self, turn_id: str, out_path: Path) -> Optional[Path]:
        import wave

        ta = self.audio.get(turn_id)
        if ta is None or not ta.chunks:
            return None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(ta.sample_rate)
            wf.writeframes(b"".join(ta.chunks))
        return out_path

    async def wait_turn_metrics(self, turn_id: str, timeout: float = 120.0) -> dict:
        return await self.wait_for(
            lambda e: e.get("type") == "metrics" and e.get("turn_id") == turn_id, timeout=timeout
        )

    async def wait_final_voice_turn(self, since: int, timeout: float = 120.0) -> tuple[dict, dict]:
        """Wait until a voice utterance settles (continued/merged turns included)."""
        deadline = time.perf_counter() + timeout
        cursor = since
        while time.perf_counter() < deadline:
            metrics = await self.wait_for(lambda e: e.get("type") == "metrics", timeout=90.0, since=cursor)
            idx = self.events.index(metrics)
            cursor = idx + 1
            # If another turn was started/cancelled right after this metrics
            # event, the utterance was split and continued; wait for the final one.
            await asyncio.sleep(0.12)
            tail = self.events[cursor:]
            if any(e.get("type") in ("transcript", "turn_cancelled", "assistant_final") for e in tail):
                continue
            # find the latest non-empty transcript for this turn_id
            transcripts = [
                e
                for e in self.events[since:]
                if e.get("type") == "transcript"
                and e.get("final")
                and not e.get("empty")
                and e.get("turn_id") == metrics["turn_id"]
            ]
            if transcripts:
                return transcripts[-1], metrics
        raise TimeoutError("timed out waiting for a settled voice turn")


async def run_conversation(
    url: str, utterances: List[Path], typed_turns: List[str], barge_in_test: bool, save_audio: bool = False
) -> int:
    async with TestClient(url) as client:
        def report_audio(turn_id: str, metrics: dict, out_name: str) -> None:
            ta = client.audio.get(turn_id)
            chunks = len(ta.chunks) if ta else 0
            nbytes = sum(len(c) for c in ta.chunks) if ta else 0
            if save_audio:
                # Opt-in developer debugging only: by default TTS output stays
                # in memory and is never written to disk.
                saved = client.save_turn_audio(turn_id, TMP_DIR / out_name)
                print(f"  >> saved TTS audio (opt-in --save-audio): {saved} ({metrics['tts_audio_ms']} ms)")
            else:
                print(f"  >> TTS audio in memory only: {nbytes} bytes in {chunks} message(s) ({metrics['tts_audio_ms']} ms)")

        for idx, wav in enumerate(utterances, start=1):
            print(f"\n=== voice turn {idx}: {wav.name} ===")
            since = len(client.events)
            await client.stream_wav(wav, post_silence=1.2)
            transcript, metrics = await client.wait_final_voice_turn(since, timeout=120)
            turn_id = transcript["turn_id"]
            print(f"  >> final transcript: {transcript['text']!r}")
            report_audio(turn_id, metrics, f"e2e_voice_reply_{idx}.wav")

        for idx, text in enumerate(typed_turns, start=1):
            print(f"\n=== typed turn {idx}: {text!r} ===")
            since = len(client.events)
            await client.send_json({"type": "text", "text": text})
            final = await client.wait_for(
                lambda e: e.get("type") == "assistant_final", timeout=90, since=since
            )
            turn_id = final["turn_id"]
            metrics = await client.wait_turn_metrics(turn_id, timeout=120)
            report_audio(turn_id, metrics, f"e2e_text_reply_{idx}.wav")

        if barge_in_test:
            # Barge-in is OFF by default (half-duplex). Opt in explicitly to
            # exercise the interruption path; with a real headset this is the
            # "Allow interruptions (barge-in)" setting.
            since = len(client.events)
            await client.send_json({"type": "config", "config": {"barge_in": True}})
            await client.wait_for(
                lambda e: e.get("type") == "config_updated" and e.get("barge_in") is True,
                timeout=10,
                since=since,
            )
            print("\n=== barge-in test: assistant starts, user interrupts with voice ===")
            since = len(client.events)
            await client.send_json({"type": "text", "text": "Tell me what you did today, in a bit more detail."})
            tts_start = await client.wait_for(
                lambda e: e.get("type") == "tts_start", timeout=90, since=since
            )
            old_turn = tts_start["turn_id"]
            print(f"  assistant turn {old_turn} started speaking; interrupting with mic audio now")
            # Stream the first utterance as an interrupting microphone signal.
            await client.stream_wav(utterances[0], pre_silence=0.05, post_silence=1.2)
            cancel_ev = await client.wait_for(
                lambda e: e.get("type") == "turn_cancelled" and e.get("turn_id") == old_turn,
                timeout=30,
                since=since,
            )
            print(f"  >> old turn cancelled: {cancel_ev}")
            transcript = await client.wait_for(
                lambda e: e.get("type") == "transcript"
                and e.get("final")
                and e.get("source") == "voice"
                and not e.get("empty")
                and e.get("turn_id") != old_turn,
                timeout=90,
                since=since,
            )
            new_turn = transcript["turn_id"]
            metrics = await client.wait_turn_metrics(new_turn, timeout=120)
            ta = client.audio.get(new_turn)
            nbytes = sum(len(c) for c in ta.chunks) if ta else 0
            saved = None
            if save_audio:
                saved = client.save_turn_audio(new_turn, TMP_DIR / "e2e_bargein_reply.wav")
            print(
                f"  >> new turn {new_turn} replied; in-memory audio={nbytes} bytes"
                + (f"; saved={saved}" if saved else " (not saved to disk)")
                + f"; metrics={metrics}"
            )

        print("\n=== session history state summary ===")
        counts: Dict[str, int] = {}
        for ev in client.events:
            counts[ev.get("type", "?")] = counts.get(ev.get("type", "?"), 0) + 1
        print("  event counts:", counts)
        errors = [e for e in client.events if e.get("type") == "error"]
        print("  errors:", errors)
        return 0 if not errors else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--utterance", action="append", type=Path, help="16 kHz mono WAV to stream as mic input")
    ap.add_argument("--typed", action="append", default=[], help="typed user message")
    ap.add_argument("--no-barge-in-test", action="store_true")
    ap.add_argument(
        "--save-audio",
        action="store_true",
        help="opt-in: write received TTS replies as WAV files under HIKASHA_HOME/tmp (off by default)",
    )
    args = ap.parse_args()
    utterances = args.utterance or [
        FIXTURES_DIR / "user_turn_1.wav",
        FIXTURES_DIR / "user_turn_2.wav",
        FIXTURES_DIR / "user_turn_3.wav",
    ]
    utterances = [p for p in utterances if p.is_file()]
    if not utterances:
        print("No utterance WAVs found; pass --utterance")
        return 2
    typed = args.typed or ["What are you up to right now?"]
    return asyncio.run(run_conversation(args.url, utterances, typed, not args.no_barge_in_test, args.save_audio))


if __name__ == "__main__":
    raise SystemExit(main())
