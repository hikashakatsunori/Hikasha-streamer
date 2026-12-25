"""Hermetic tests for the sentence-streamed LLM -> TTS session pipeline.

Uses fake memory/brain/TTS services (no models, no GPU, no network) and runs
the real ``CallSession._run_reply`` coroutine to verify:

  * TTS is called with cleaned sentences while the brain is still generating
  * events arrive in the right order (delta -> tts_start -> ... -> final -> end)
  * metrics/byte accounting matches the synthesized frames
  * a deterministic follow-up question is appended if cleanup dropped it
  * cancellation mid-stream stops the turn cleanly (no metrics/tts_end/history)
  * low GPU memory headroom falls back to non-streaming (reply first, then TTS)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.llm import LLMCancelled, LLMResult  # noqa: E402
import backend.session as session_mod  # noqa: E402
from backend.session import ActiveTurn, CallSession  # noqa: E402

FRAME_BYTES = 3840  # 80 ms @ 24 kHz s16le
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} - {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


class FakeMemory:
    def __init__(self) -> None:
        self.recorded: list[dict] = []
        self.context_calls: list[dict] = []
        self.direct_calls: list[dict] = []
        self.direct_result: dict | None = None

    def build_context(self, user_text, *, session_id=None, current_history=None):
        self.context_calls.append(
            {"user_text": user_text, "session_id": session_id, "current_history": current_history}
        )
        return "", {"facts": 0, "episodes": 0, "chars": 0}

    def direct_recall(self, user_text, *, current_history=None):
        self.direct_calls.append({"user_text": user_text, "current_history": current_history})
        return self.direct_result

    def record_turn(self, **kwargs):
        self.recorded.append(kwargs)
        return {"episode_recorded": True}

    def close(self):
        pass


class FakeVoices:
    def default_id(self):
        return "hikasha"


class FakeBrain:
    def __init__(self, sentences, reply: str | None = None, think: bool = False) -> None:
        self.sentences = list(sentences)
        self.reply = reply
        self.calls: list[dict] = []
        self.finished_at: float | None = None
        self.started_at: float | None = None

    async def generate(
        self,
        history,
        user_text,
        *,
        cancel_event=None,
        on_token=None,
        memory_context="",
        recall_mode=False,
        thinking=False,
        on_sentence=None,
        on_style=None,
        **kwargs,
    ):
        self.started_at = time.perf_counter()
        self.calls.append(
            {
                "user_text": user_text,
                "history": history,
                "streaming": on_sentence is not None,
                "recall_mode": recall_mode,
                "thinking": thinking,
                "memory_context": memory_context,
                **kwargs,
            }
        )
        if on_style is not None:
            on_style("playful")
        if on_sentence is None:
            # Non-streaming path: wait a bit, then return the whole reply.
            await asyncio.sleep(0.05)
            if cancel_event is not None and cancel_event.is_set():
                raise LLMCancelled()
            reply = self.reply if self.reply is not None else " ".join(self.sentences)
            self.finished_at = time.perf_counter()
            return LLMResult(
                reply=reply,
                thought="1. INTENT: x" if thinking else "",
                raw=reply,
                elapsed_ms=(self.finished_at - self.started_at) * 1000.0,
                first_reply_ms=20.0,
                attempts=1,
                speech_tag="playful",
            )
        # Streaming path: yield sentences with pauses; the last one is delayed
        # so TTS clearly has time to start before generation finishes.
        for idx, sentence in enumerate(self.sentences):
            await asyncio.sleep(0.18 if idx == len(self.sentences) - 1 else 0.01)
            if cancel_event is not None and cancel_event.is_set():
                raise LLMCancelled()
            on_sentence(sentence)
        self.finished_at = time.perf_counter()
        reply = self.reply if self.reply is not None else " ".join(self.sentences)
        return LLMResult(
            reply=reply,
            thought="1. INTENT: x" if thinking else "",
            raw=reply,
            elapsed_ms=(self.finished_at - self.started_at) * 1000.0,
            first_reply_ms=5.0,
            first_sentence_ms=10.0,
            attempts=1,
            streamed=True,
            speech_tag="playful",
        )


class FakeTTS:
    sample_rate = 24000

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._first_started = None
        self.first_started_event: asyncio.Event | None = None
        self._loop = None

    def synthesize(self, text, voice_id, language, cancel_event, on_frame, speech_tag=None):
        # Runs in a worker thread (asyncio.to_thread).
        t = time.perf_counter()
        self.calls.append({"text": text, "t": t, "cancelled": False, "speech_tag": speech_tag})
        if self._first_started is None:
            self._first_started = t
        frames = 0
        first_ms = None
        for _ in range(2):
            if cancel_event is not None and cancel_event.is_set():
                self.calls[-1]["cancelled"] = True
                break
            if first_ms is None:
                first_ms = (time.perf_counter() - t) * 1000.0
            on_frame(b"\x01\x00" * (FRAME_BYTES // 2))
            if frames == 0 and self.first_started_event is not None and self._loop:
                # Signal after the first frame has been scheduled (so tts_start
                # has been emitted) to exercise a true mid-audio cancellation.
                self._loop.call_soon_threadsafe(self.first_started_event.set)
            frames += 1
            time.sleep(0.03)
        total_ms = (time.perf_counter() - t) * 1000.0
        return SimpleNamespace(
            frames=frames,
            audio_ms=frames * 80.0,
            first_frame_ms=first_ms,
            total_ms=total_ms,
            cancelled=bool(cancel_event is not None and cancel_event.is_set()),
        )


class ScriptedTTS(FakeTTS):
    """FakeTTS that fails or returns zero frames for selected chunks.

    ``partial_fail_texts`` emits one 80 ms frame and then raises, simulating a
    generator failure mid-synthesis after audio was already streamed.
    """

    def __init__(self, fail_texts=None, retry_fail_texts=None, zero_texts=None, partial_fail_texts=None) -> None:
        super().__init__()
        self.fail_texts = set(fail_texts or [])
        self.retry_fail_texts = set(retry_fail_texts or [])
        self.zero_texts = set(zero_texts or [])
        self.partial_fail_texts = set(partial_fail_texts or [])
        self.attempts: dict[str, int] = {}

    def synthesize(self, text, voice_id, language, cancel_event, on_frame, speech_tag=None):
        n = self.attempts.get(text, 0) + 1
        self.attempts[text] = n
        if text in self.fail_texts or (text in self.retry_fail_texts and n == 1):
            self.calls.append({"text": text, "t": time.perf_counter(), "cancelled": False, "failed": True})
            raise RuntimeError("synthetic TTS failure")
        if text in self.partial_fail_texts:
            self.calls.append({"text": text, "t": time.perf_counter(), "cancelled": False, "partial_failed": True})
            on_frame(b"\x05\x00" * (FRAME_BYTES // 2))
            raise RuntimeError("synthetic TTS failure after partial audio")
        if text in self.zero_texts:
            self.calls.append({"text": text, "t": time.perf_counter(), "cancelled": False, "zero": True})
            return SimpleNamespace(
                frames=0,
                audio_ms=0.0,
                first_frame_ms=None,
                total_ms=1.0,
                cancelled=False,
            )
        return super().synthesize(text, voice_id, language, cancel_event, on_frame, speech_tag=speech_tag)


def make_session(brain: FakeBrain, tts: FakeTTS, memory: FakeMemory | None = None) -> CallSession:
    settings = Settings()
    services = SimpleNamespace(
        settings=settings,
        memory=memory or FakeMemory(),
        brain=brain,
        tts=tts,
        vad_engine=None,
        voice_manager=FakeVoices(),
        active_ws=0,
        total_sessions=0,
    )
    s = CallSession(ws=None, services=services, session_id="testsess")
    s.loop = asyncio.get_running_loop()
    s.vad = None
    tts._loop = s.loop
    return s


def drain(session: CallSession):
    events, audio = [], []
    while not session.out_queue.empty():
        kind, data = session.out_queue.get_nowait()
        if kind == "json":
            events.append(data)
        elif kind == "bytes":
            audio.append(data)
    return events, audio


async def run_streaming_ok() -> None:
    brain = FakeBrain(["Hey, you made it!", "I just spilled tea on my shirt.", "How's your afternoon going?"])
    tts = FakeTTS()
    memory = FakeMemory()
    s = make_session(brain, tts, memory)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    s.history = [{"role": "user", "content": "hey hikasha"}, {"role": "assistant", "content": "Hey there!"}]
    await s._run_reply(turn, "hey hikasha")
    await asyncio.sleep(0)
    events, audio = drain(s)
    etypes = [e["type"] for e in events]
    check("streaming: TTS called for each sentence", [c["text"] for c in tts.calls] == brain.sentences, str([c["text"] for c in tts.calls]))
    check(
        "streaming: first TTS call starts before brain finishes generating",
        tts._first_started is not None and brain.finished_at is not None and tts._first_started < brain.finished_at,
        f"tts={tts._first_started} brain_done={brain.finished_at}",
    )
    check("streaming: tts_start emitted before assistant_final", "tts_start" in etypes and etypes.index("tts_start") < etypes.index("assistant_final"), ",".join(etypes))
    deltas = [e["delta"] for e in events if e["type"] == "assistant_delta"]
    final = next(e for e in events if e["type"] == "assistant_final")
    check("streaming: deltas assemble into final text", "".join(deltas).strip() == final["text"], repr("".join(deltas)))
    check("streaming: assistant_final flags streaming + tail intact", final["streaming_tts"] is True and final["text"].endswith("?"), final["text"])
    check("streaming: metrics after tts_end with streaming flag", "metrics" in etypes and "tts_end" in etypes and etypes.index("tts_end") < etypes.index("metrics"), ",".join(etypes))
    metrics = next(e for e in events if e["type"] == "metrics")
    check(
        "streaming: speech tag propagated to assistant_final/metrics/TTS",
        final.get("speech_tag") == "playful"
        and metrics.get("speech_tag") == "playful"
        and tts.calls
        and all(c.get("speech_tag") == "playful" for c in tts.calls),
        f"final={final.get('speech_tag')} metrics={metrics.get('speech_tag')} tts={[c.get('speech_tag') for c in tts.calls]}",
    )
    tts_end = next(e for e in events if e["type"] == "tts_end")
    total_audio = sum(len(b) for b in audio)
    check(
        "streaming: byte/frame/duration accounting exact",
        tts_end["frames"] == 6 and tts_end["audio_ms"] == 480.0 and metrics["tts_audio_ms"] == 480.0 and total_audio == 6 * FRAME_BYTES,
        f"frames={tts_end['frames']} audio_ms={tts_end['audio_ms']} bytes={total_audio}",
    )
    check("streaming: metrics streaming_tts + pipeline measured", metrics.get("streaming_tts") is True and metrics["llm_ms"] > 0 and metrics["pipeline_first_audio_ms"] >= 0, json.dumps({k: metrics[k] for k in ("llm_ms", "llm_first_sentence_ms", "tts_first_frame_ms", "tts_total_ms", "pipeline_first_audio_ms")}))
    check("streaming: history + memory recorded with final reply", s.history[-1] == {"role": "assistant", "content": final["text"]} and memory.recorded and memory.recorded[0]["assistant_text"] == final["text"], str(s.history[-2:]))
    check("streaming: state returns to listening", any(e.get("state") == "listening" for e in events if e["type"] == "state"))
    check("streaming: active turn cleared", s.active_turn is None and turn.reply == final["text"], str(turn.reply))


async def run_tail_question() -> None:
    brain = FakeBrain(["I had a weird dream about jellyfish.", "I'll tell you about it later, though."], reply="I had a weird dream about jellyfish. I'll tell you about it later, though.")
    tts = FakeTTS()
    s = make_session(brain, tts)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    await s._run_reply(turn, "tell me something fun")
    await asyncio.sleep(0)
    events, _ = drain(s)
    final = next(e for e in events if e["type"] == "assistant_final")
    tail_calls = [c["text"] for c in tts.calls]
    check(
        "no canned follow-up question appended when reply lacks '?'",
        "?" not in final["text"]
        and final["text"] == "I had a weird dream about jellyfish. I'll tell you about it later, though.",
        final["text"],
    )
    check(
        "statement reply is synthesized as-is by TTS",
        " ".join(c["text"] for c in tts.calls) == final["text"] and all("?" not in c["text"] for c in tts.calls),
        str(tail_calls),
    )


async def run_farewell_no_question_tail() -> None:
    brain = FakeBrain(["Take care, catch you tomorrow."], reply="Take care, catch you tomorrow.")
    tts = FakeTTS()
    s = make_session(brain, tts)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    await s._run_reply(turn, "Okay, I'll talk to you later. Thanks for the chat!")
    await asyncio.sleep(0)
    events, _ = drain(s)
    final = next(e for e in events if e["type"] == "assistant_final")
    check(
        "farewell reply is not given a generic follow-up question",
        final["text"] == "Take care, catch you tomorrow." and all("?" not in c["text"] for c in tts.calls),
        final["text"],
    )


async def run_cancel_mid_stream() -> None:
    brain = FakeBrain(["First sentence here.", "Second sentence here.", "Third question here?"])
    tts = FakeTTS()
    tts.first_started_event = asyncio.Event()
    s = make_session(brain, tts)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    task = asyncio.create_task(s._run_reply(turn, "tell me a story"))
    await asyncio.wait_for(tts.first_started_event.wait(), timeout=2.0)
    cancelled = await s.cancel_active_turn("user_interrupt")
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
    await asyncio.sleep(0)
    events, _ = drain(s)
    etypes = [e["type"] for e in events]
    check("cancel: cancel_active_turn reported active turn", cancelled is True)
    check("cancel: tts_cancel + turn_cancelled emitted", "tts_cancel" in etypes and "turn_cancelled" in etypes and "user_interrupt" in [e.get("reason") for e in events], ",".join(etypes))
    check("cancel: no assistant_final / tts_end / metrics after cancel", not any(e["type"] in ("assistant_final", "tts_end", "metrics") for e in events), ",".join(etypes))
    check("cancel: no history/memory write for cancelled turn", s.history == [] and s.services.memory.recorded == [], str(s.history))
    check("cancel: active turn cleared", s.active_turn is None)


async def run_low_headroom_fallback() -> None:
    original = session_mod._gpu_streaming_headroom_ok
    session_mod._gpu_streaming_headroom_ok = lambda *a, **k: False
    try:
        brain = FakeBrain(["Hey there, I had a quiet afternoon.", "What about you?"], reply="Hey there, I had a quiet afternoon. What about you?")
        tts = FakeTTS()
        s = make_session(brain, tts)
        turn = s._begin_turn("text")
        turn.pipeline_started_at = time.perf_counter()
        s.active_turn = turn
        await s._run_reply(turn, "how was your day?")
        await asyncio.sleep(0)
        events, _ = drain(s)
        etypes = [e["type"] for e in events]
        final = next(e for e in events if e["type"] == "assistant_final")
        metrics = next(e for e in events if e["type"] == "metrics")
        check("low VRAM: brain called without streaming", brain.calls and brain.calls[0]["streaming"] is False, str(brain.calls))
        check("low VRAM: assistant_final before tts_start", etypes.index("assistant_final") < etypes.index("tts_start"), ",".join(etypes))
        check(
            "low VRAM: full reply synthesized as per-sentence TTS chunks",
            " ".join(c["text"] for c in tts.calls) == final["text"] and len(tts.calls) >= 1,
            str([c["text"] for c in tts.calls]),
        )
        check("low VRAM: metrics streaming_tts False", metrics.get("streaming_tts") is False, str(metrics.get("streaming_tts")))
    finally:
        session_mod._gpu_streaming_headroom_ok = original


async def run_recall_nonstream() -> None:
    brain = FakeBrain(["Your name is Sam."], reply="Your name is Sam. What's up?")
    tts = FakeTTS()
    s = make_session(brain, tts)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    await s._run_reply(turn, "tell me what my name is")
    await asyncio.sleep(0)
    check("streaming: brain called with recall_mode + non-streaming", brain.calls and brain.calls[0]["recall_mode"] is True and brain.calls[0]["streaming"] is False, str(brain.calls))


async def run_direct_recall_llm_phrased() -> None:
    brain = FakeBrain(
        ["Sara, obviously - did you forget my name already?"],
        reply="Sara, obviously - did you forget my name already?",
    )
    tts = FakeTTS()
    memory = FakeMemory()
    memory.direct_result = {
        "text": "Your name is Sara. You are his closest friend. Answer with your name in your own voice.",
        "fallback": "Sara.",
        "kind": "identity",
        "facts_used": [],
        "facts_used_ids": [],
        "episodes_used": [],
    }
    s = make_session(brain, tts, memory)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    await s._run_reply(turn, "what's your name?")
    await asyncio.sleep(0)
    events, _ = drain(s)
    final = next(e for e in events if e["type"] == "assistant_final")
    metrics = next(e for e in events if e["type"] == "metrics")
    call = brain.calls[0] if brain.calls else {}
    check(
        "direct recall: facts are retrieved deterministically but wording goes through the LLM",
        bool(brain.calls)
        and call.get("recall_mode") is True
        and call.get("streaming") is False
        and "Your name is Sara" in str(call.get("direct_note") or "")
        and final["text"] == "Sara, obviously - did you forget my name already?"
        and metrics.get("direct_recall") is True
        and final.get("speech_tag") == "playful",
        f"call={{k: call.get(k) for k in ('recall_mode', 'streaming', 'direct_note')}} final={final.get('text')!r} tag={final.get('speech_tag')}",
    )

    from backend.brain.brain import LLMError

    class FailingBrain(FakeBrain):
        async def generate(self, *args, **kwargs):
            raise LLMError("synthetic LLM failure")

    brain_fail = FailingBrain([])
    tts2 = FakeTTS()
    memory2 = FakeMemory()
    memory2.direct_result = {
        "text": "Your sister is Mia.",
        "fallback": "Your sister is Mia.",
        "kind": "person",
        "facts_used": ["Their sister is Mia."],
        "facts_used_ids": [1],
        "episodes_used": [],
    }
    s2 = make_session(brain_fail, tts2, memory2)
    turn2 = s2._begin_turn("text")
    turn2.pipeline_started_at = time.perf_counter()
    s2.active_turn = turn2
    await s2._run_reply(turn2, "who is my sister?")
    await asyncio.sleep(0)
    events2, _ = drain(s2)
    final2 = next(e for e in events2 if e["type"] == "assistant_final")
    metrics2 = next(e for e in events2 if e["type"] == "metrics")
    check(
        "direct recall: LLM failure uses minimal plain factual fallback with neutral tag",
        final2["text"] == "Your sister is Mia."
        and final2.get("speech_tag") == "neutral"
        and metrics2.get("direct_recall") is True,
        f"text={final2.get('text')!r} tag={final2.get('speech_tag')}",
    )


async def run_thinking_thought_never_spoken() -> None:
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = _Capture()
    root_logger = logging.getLogger()
    old_level = root_logger.level
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)
    try:
        brain = FakeBrain(
            ["Hey, you made it!", "I just spilled tea on my shirt.", "How's your afternoon going?"],
            think=True,
        )
        tts = FakeTTS()
        memory = FakeMemory()
        s = make_session(brain, tts, memory)
        s.thinking = True
        turn = s._begin_turn("text")
        turn.pipeline_started_at = time.perf_counter()
        s.active_turn = turn
        await s._run_reply(turn, "hey hikasha")
        await asyncio.sleep(0)
        events, _ = drain(s)
        final = next(e for e in events if e["type"] == "assistant_final")
        spoken = " ".join(c["text"] for c in tts.calls)
        check("thinking ON: thought is exposed but never passed to TTS", bool(final.get("thought")) and "INTENT" not in spoken and spoken.strip() == final["text"], spoken)
        check("thinking ON: thought not appended to assistant_delta", all("INTENT" not in (e.get("delta") or "") for e in events if e["type"] == "assistant_delta"), "deltas clean")
        other_events = [e for e in events if not (e["type"] == "assistant_final" and e is final)]
        payload_without_thought = {k: v for k, v in final.items() if k != "thought"}
        check(
            "thinking ON: thought only in private assistant_final.thought",
            "INTENT" in final.get("thought", "")
            and "INTENT" not in json.dumps(payload_without_thought)
            and "INTENT" not in json.dumps(other_events),
            "isolated",
        )
        check(
            "thinking ON: thought never in history or memory",
            all("INTENT" not in json.dumps(m) for m in s.history)
            and all("INTENT" not in json.dumps(r) for r in memory.recorded),
            "isolated",
        )
        check("thinking ON: thought never logged", all("INTENT" not in m for m in records), f"records={len(records)}")

        # Thinking OFF (default): no planning boundary, no thought field at all.
        brain_off = FakeBrain(["Hey, you made it!", "How's your afternoon going?"], think=True)
        tts_off = FakeTTS()
        s_off = make_session(brain_off, tts_off)
        s_off.thinking = False
        turn_off = s_off._begin_turn("text")
        turn_off.pipeline_started_at = time.perf_counter()
        s_off.active_turn = turn_off
        await s_off._run_reply(turn_off, "hey hikasha")
        await asyncio.sleep(0)
        events_off, _ = drain(s_off)
        final_off = next(e for e in events_off if e["type"] == "assistant_final")
        check(
            "thinking OFF: no thought field or plan anywhere",
            "thought" not in final_off
            and "INTENT" not in json.dumps(events_off)
            and "INTENT" not in json.dumps(s_off.history),
            str(final_off.get("thought")),
        )
    finally:
        root_logger.removeHandler(handler)
        root_logger.setLevel(old_level)


async def run_cancel_drops_queued_audio() -> None:
    s = make_session(FakeBrain(["Hi there?"]), FakeTTS())
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s._queue_turn_audio(turn.turn_id, b"\x02\x00" * (FRAME_BYTES // 2))
    s._queue_json({"type": "assistant_delta", "turn_id": turn.turn_id, "delta": "stale"})
    s._queue_turn_audio(turn.turn_id, b"\x03\x00" * (FRAME_BYTES // 2))
    await s.cancel_active_turn("barge_in")
    events, audio = drain(s)
    etypes = [e["type"] for e in events]
    check(
        "cancel: queued stale audio frames dropped before cancel events",
        audio == [] and "assistant_delta" in etypes and "turn_cancelled" in etypes,
        f"audio={len(audio)} events={etypes}",
    )

    # A new turn must not inherit queued PCM left by a finished/superseded turn.
    s2 = make_session(FakeBrain(["Fresh reply?"]), FakeTTS())
    old_turn = s2._begin_turn("text")
    s2._queue_turn_audio(old_turn.turn_id, b"\x04\x00" * (FRAME_BYTES // 2))
    s2.active_turn = None
    new_turn = s2._begin_turn("text")
    _, leftover_audio = drain(s2)
    check(
        "new turn drops leftover queued audio from previous turn",
        leftover_audio == [] and new_turn.turn_id != old_turn.turn_id,
        f"leftover_audio={len(leftover_audio)}",
    )


async def run_tts_transient_retry() -> None:
    brain = FakeBrain(["First good sentence?"])
    tts = ScriptedTTS(retry_fail_texts={"First good sentence?"})
    s = make_session(brain, tts)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    await s._run_reply(turn, "hello")
    await asyncio.sleep(0)
    events, audio = drain(s)
    etypes = [e["type"] for e in events]
    metrics = next(e for e in events if e["type"] == "metrics")
    check("tts retry: transient failure retried and succeeds", tts.attempts.get("First good sentence?") == 2 and metrics["tts_audio_ms"] == 160.0 and sum(len(b) for b in audio) == 2 * FRAME_BYTES, f"attempts={tts.attempts} metrics={metrics.get('tts_audio_ms')} bytes={sum(len(b) for b in audio)}")
    check("tts retry: no error event or tts_errors when retry succeeds", "error" not in etypes and metrics.get("tts_errors") == 0, f"errors={metrics.get('tts_errors')} etypes={etypes}")


async def run_tts_partial_failure() -> None:
    sentences = ["First good sentence.", "Second bad sentence.", "Third good sentence?"]
    brain = FakeBrain(sentences)
    tts = ScriptedTTS(fail_texts={"Second bad sentence."})
    s = make_session(brain, tts)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    await s._run_reply(turn, "hello")
    await asyncio.sleep(0)
    events, audio = drain(s)
    etypes = [e["type"] for e in events]
    metrics = next(e for e in events if e["type"] == "metrics")
    check("tts partial failure: turn completes with remaining sentences", "assistant_final" in etypes and "metrics" in etypes and "tts_end" in etypes, ",".join(etypes))
    check("tts partial failure: good chunks synthesized (2x2 frames)", metrics["tts_audio_ms"] == 320.0 and sum(len(b) for b in audio) == 4 * FRAME_BYTES, f"audio_ms={metrics['tts_audio_ms']} bytes={sum(len(b) for b in audio)}")
    check("tts partial failure: error counted, no fatal error event", metrics.get("tts_errors") == 1 and not any(e["type"] == "error" for e in events), f"tts_errors={metrics.get('tts_errors')}")


async def run_tts_partial_frame_failure() -> None:
    sentences = ["First sentence.", "Second sentence fails mid-stream.", "Third sentence?"]
    brain = FakeBrain(sentences)
    tts = ScriptedTTS(partial_fail_texts={"Second sentence fails mid-stream."})
    s = make_session(brain, tts)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    await s._run_reply(turn, "hello")
    await asyncio.sleep(0)
    events, audio = drain(s)
    etypes = [e["type"] for e in events]
    metrics = next(e for e in events if e["type"] == "metrics")
    check(
        "tts partial-frame failure: chunk with streamed audio is not retried (no duplicate)",
        tts.attempts.get("Second sentence fails mid-stream.") == 1
        and tts.attempts.get("First sentence.") == 1
        and tts.attempts.get("Third sentence?") == 1,
        f"attempts={tts.attempts}",
    )
    check(
        "tts partial-frame failure: spoken prefix + later sentences kept, tts_end emitted",
        "tts_end" in etypes
        and "assistant_final" in etypes
        and metrics["tts_audio_ms"] == 400.0
        and sum(len(b) for b in audio) == 5 * FRAME_BYTES,
        f"audio_ms={metrics['tts_audio_ms']} bytes={sum(len(b) for b in audio)} etypes={etypes}",
    )
    check(
        "tts partial-frame failure: partial prefix counts as success (no extra tts_error)",
        not any(e["type"] == "error" for e in events) and metrics.get("tts_errors") == 0,
        f"tts_errors={metrics.get('tts_errors')}",
    )


class _FakeVad:
    def __init__(self) -> None:
        self.in_speech = False
        self.calls: list[dict] = []

    def process(self, pcm, *, min_start_rms=None):
        self.calls.append({"samples": int(pcm.size), "min_start_rms": min_start_rms})
        return SimpleNamespace(starts=[], ends=[], dropped_noise=0, last_smoothed=0.0, max_smoothed=0.0)


async def run_tts_echo_guard() -> None:
    import numpy as np

    s = make_session(FakeBrain(["Hi there?"]), FakeTTS())
    vad = _FakeVad()
    s.vad = vad
    s.barge_in = True
    pcm = np.zeros(320, dtype=np.int16)

    # No playback yet: normal VAD energy gate.
    await s.process_pcm(pcm)
    # Right after sent TTS audio: echo-guard gate applies.
    s._note_tts_audio(b"\x01\x00" * 24000)  # 1.0 s @ 24 kHz
    await s.process_pcm(pcm)
    guarded = [c["min_start_rms"] for c in vad.calls]
    check(
        "echo guard: sent TTS audio enables the stricter start gate",
        guarded[0] is None
        and guarded[1] is not None
        and abs(float(guarded[1]) - float(s.settings.barge_min_rms)) < 1e-9,
        str(guarded),
    )

    # While an active turn has started TTS, the guard stays on.
    s._clear_playback()
    turn = s._begin_turn("text")
    turn.tts_started = True
    s.active_turn = turn
    await s.process_pcm(pcm)
    check("echo guard: active TTS turn keeps stricter gate", vad.calls[-1]["min_start_rms"] is not None, str(vad.calls[-1]))

    # Cancelling the speaking turn clears the playback estimate.
    await s.cancel_active_turn("barge_in")
    await s.process_pcm(pcm)
    check(
        "echo guard: cancel clears playback timeline and guard",
        vad.calls[-1]["min_start_rms"] is None and s._playback_until == 0.0,
        str(vad.calls[-1]),
    )

    # Typed turns flush old playback immediately.
    s._note_tts_audio(b"\x01\x00" * 24000)
    await s._start_text_turn("typed message")
    if s.active_turn and s.active_turn.task:
        s.active_turn.task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await s.active_turn.task
    check("echo guard: typed turn clears playback timeline", s._playback_until == 0.0, str(s._playback_until))


async def run_tts_total_failure() -> None:
    brain = FakeBrain(["Only bad sentence?"])
    tts = ScriptedTTS(fail_texts={"Only bad sentence?"})
    s = make_session(brain, tts)
    turn = s._begin_turn("text")
    turn.pipeline_started_at = time.perf_counter()
    s.active_turn = turn
    await s._run_reply(turn, "hello")
    await asyncio.sleep(0)
    events, audio = drain(s)
    etypes = [e["type"] for e in events]
    metrics = next(e for e in events if e["type"] == "metrics")
    err = next((e for e in events if e["type"] == "error"), None)
    check("tts total failure: tts_error event without fake tts_start/end", bool(err) and err.get("code") == "tts_error" and "tts_start" not in etypes and "tts_end" not in etypes, ",".join(etypes))
    check("tts total failure: metrics reports errors + active turn clears", metrics.get("tts_errors") == 1 and metrics["tts_audio_ms"] == 0.0 and s.active_turn is None and not audio, f"tts_errors={metrics.get('tts_errors')} active={s.active_turn}")


def run_tts_text_helpers() -> None:
    import numpy as np

    from backend.tts import _SilenceSmoother, sanitize_tts_text, split_tts_text

    check("tts sanitizer strips emoticons and stray apostrophes", sanitize_tts_text("Hello :)") == "Hello" and sanitize_tts_text("I'.") == "I.", repr(sanitize_tts_text("Hello :)")))
    check("tts sanitizer rejects punctuation-only text", sanitize_tts_text("!!! ...") == "", repr(sanitize_tts_text("!!! ...")))
    chunks = split_tts_text("Dogs, definitely! They're so loyal and goofy. Do you have any pets?", max_chars=30)
    check("tts splitter chunks long multi-sentence replies", len(chunks) >= 3 and all(len(c) <= 30 for c in chunks), str(chunks))
    check("tts splitter handles long unpunctuated text", len(split_tts_text("word " * 80, max_chars=120)) >= 4, "ok")
    grouped = split_tts_text("Dogs are great. Cats are wonderful too. They are so soft!", max_chars=320)
    check(
        "tts splitter groups consecutive sentences for continuous prosody",
        len(grouped) == 1 and grouped[0] == "Dogs are great. Cats are wonderful too. They are so soft!",
        str(grouped),
    )

    # Streaming pause smoother: voiced frames untouched, natural short pauses
    # kept, dead air capped, long leading/trailing silence trimmed.
    sr = 24000
    n = int(sr * 0.08)  # 80 ms frame
    t = np.arange(n, dtype=np.float32) / sr

    def speech(freq: float) -> np.ndarray:
        return (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)

    def silence() -> np.ndarray:
        return np.zeros(n, dtype=np.float32)

    sp = [speech(220.0), speech(240.0), speech(260.0), speech(280.0), speech(300.0)]
    sm = _SilenceSmoother(frame_ms=80.0, silence_rms=0.006, max_pause_ms=480.0, lead_ms=80.0, tail_ms=160.0, fade_ms=4.0, sample_rate=sr)
    emitted: list[np.ndarray] = []
    for fr in [silence(), silence(), sp[0], sp[1], sp[2]] + [silence()] * 20 + [sp[3], sp[4]] + [silence()] * 10:
        emitted.extend(sm.feed(fr))
    emitted.extend(sm.finish())
    fade_n = int(sr * 0.004)
    check(
        "tts smoother keeps lead 1 frame, cap pause 6 frames, tail 2 frames",
        len(emitted) == 14 and not emitted[0].any() and not emitted[4].any() and not emitted[9].any() and not emitted[12].any(),
        f"frames={len(emitted)}",
    )
    check(
        "tts smoother leaves voiced audio intact (only edge fades)",
        np.array_equal(emitted[1][fade_n:], sp[0][fade_n:])
        and np.array_equal(emitted[2], sp[1])
        and np.array_equal(emitted[3], sp[2])
        and np.array_equal(emitted[10][fade_n:], sp[3][fade_n:])
        and np.array_equal(emitted[11], sp[4])
        and abs(float(emitted[9][-1])) < 1e-6
        and abs(float(emitted[13][-1])) < 1e-6,
        "voiced frames preserved",
    )
    short = _SilenceSmoother(frame_ms=80.0, max_pause_ms=480.0, lead_ms=80.0, tail_ms=160.0, fade_ms=4.0, sample_rate=sr)
    out_short: list[np.ndarray] = []
    for fr in [sp[0], silence(), silence(), sp[1]]:
        out_short.extend(short.feed(fr))
    out_short.extend(short.finish())
    check(
        "tts smoother preserves natural short pauses",
        len(out_short) == 4 and not out_short[1].any() and not out_short[2].any(),
        f"frames={len(out_short)}",
    )
    silent_only = _SilenceSmoother(frame_ms=80.0, sample_rate=sr)
    for _ in range(25):
        silent_only.feed(silence())
    check("tts smoother drops an entirely silent stream", silent_only.finish() == [], "empty")


async def main() -> int:
    await run_streaming_ok()
    await run_tail_question()
    await run_farewell_no_question_tail()
    await run_cancel_mid_stream()
    await run_cancel_drops_queued_audio()
    await run_low_headroom_fallback()
    await run_recall_nonstream()
    await run_direct_recall_llm_phrased()
    await run_thinking_thought_never_spoken()
    await run_tts_transient_retry()
    await run_tts_partial_failure()
    await run_tts_partial_frame_failure()
    await run_tts_total_failure()
    await run_tts_echo_guard()
    run_tts_text_helpers()
    print("\nStreaming pipeline tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
