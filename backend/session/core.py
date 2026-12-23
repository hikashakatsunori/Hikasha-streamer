"""CallSession: WebSocket session lifecycle, VAD/audio input and control messages."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from typing import Optional

import numpy as np

from ..emotion import user_emotion_payload
from ..vad import SAMPLE_RATE, StreamingVAD
from .models import (
    INPUT_SAMPLE_RATE,
    ActiveTurn,
    _gpu_streaming_headroom_ok,
)
from .controls import ControlMixin
from .pipeline import ReplyPipelineMixin

log = logging.getLogger("hikasha.session")


class CallSession(ReplyPipelineMixin, ControlMixin):
    def __init__(self, ws, services, session_id: str, viewer_id: Optional[str] = None) -> None:
        self.ws = ws
        self.services = services
        self.settings = services.settings
        self.session_id = session_id
        try:
            from ..memory.store import sanitize_viewer_id
            self.viewer_id = sanitize_viewer_id(viewer_id or "local")
        except Exception:
            self.viewer_id = "local"
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.vad: Optional[StreamingVAD] = None

        self.history: list[dict] = []
        self._tail_uses: dict[str, int] = {}
        self.active_turn: Optional[ActiveTurn] = None
        self.state = "connecting"
        self.barge_in = bool(self.settings.barge_in)
        self.thinking = bool(getattr(self.settings, "llm_thinking", False))
        self.voice_id = self.services.voice_manager.default_id()
        self.language = self.settings.tts_language

        self.closed = False
        self.out_queue: asyncio.Queue = asyncio.Queue()
        self.writer_task: Optional[asyncio.Task] = None
        self._turn_counter = 0
        self._last_vad_emit = 0.0
        self._last_vad_prob = 0.0
        self._connect_time = time.perf_counter()
        # Audio from an utterance that VAD cut at a natural pause while the
        # assistant had not started speaking yet (see process_pcm).
        self._pending_audio: Optional[np.ndarray] = None
        # Monotonic estimate of when client-side TTS playback of sent PCM ends.
        # Used as a backend echo guard independent of the frontend gate.
        self._playback_until = 0.0

    # ------------------------------------------------------------- utilities
    def _new_turn_id(self) -> str:
        self._turn_counter += 1
        return f"{self.session_id}-t{self._turn_counter}"

    def _queue_json(self, obj: dict) -> None:
        if self.closed:
            return
        self.out_queue.put_nowait(("json", obj))

    def _queue_turn_audio(self, turn_id: str, data: bytes) -> None:
        # Ignore late worker-thread frames from a turn that was cancelled or
        # superseded, even if the callback was already scheduled on the loop.
        turn = self.active_turn
        if self.closed or turn is None or turn.turn_id != turn_id or turn.cancelled:
            return
        self.out_queue.put_nowait(("bytes", data))

    def set_state(self, state: str, *, force: bool = False, **extra) -> None:
        if not force and state == self.state and not extra:
            return
        self.state = state
        payload = {"type": "state", "state": state, "ts": round(time.time(), 3)}
        payload.update(extra)
        self._queue_json(payload)

    def emit_error(self, code: str, message: str, **extra) -> None:
        payload = {"type": "error", "code": code, "message": message}
        payload.update(extra)
        self._queue_json(payload)

    # ----------------------------------------------------- TTS echo guard
    def _note_tts_audio(self, payload: bytes) -> None:
        """Extend the estimated client playback timeline by sent PCM duration."""
        if not payload:
            return
        sample_rate = float(getattr(self.services.tts, "sample_rate", 24000) or 24000)
        seconds = (len(payload) / 2.0) / sample_rate
        if seconds <= 0:
            return
        self._playback_until = max(time.monotonic(), self._playback_until) + seconds

    def _clear_playback(self) -> None:
        self._playback_until = 0.0

    def _tts_echo_guard_active(self) -> bool:
        """True while TTS is being generated or may still be audible to the mic."""
        if self.active_turn is not None and self.active_turn.tts_started:
            return True
        return time.monotonic() < self._playback_until + 0.35

    # ---------------------------------------------------------------- writer
    async def _writer_loop(self) -> None:
        try:
            while True:
                kind, data = await self.out_queue.get()
                if kind is None:
                    break
                try:
                    if kind == "json":
                        await self.ws.send_text(json.dumps(data, ensure_ascii=False))
                    else:
                        await self.ws.send_bytes(data)
                except Exception as exc:
                    log.debug("[%s] websocket send failed: %s", self.session_id, exc)
                    self.closed = True
                    break
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log.debug("[%s] writer stopped: %s", self.session_id, exc)
            self.closed = True

    def _create_vad_session(self) -> StreamingVAD:
        """Create fresh per-session VAD state; model weights are shared and
        were loaded once at backend startup (CPU-only)."""
        engine = self.services.vad_engine
        if engine is None:
            raise RuntimeError("FireRedVAD engine has not been loaded at startup")
        return engine.new_session()

    # ---------------------------------------------------------------- lifecycle
    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.services.active_ws += 1
        self.services.total_sessions += 1
        try:
            try:
                # Lightweight: allocate per-session buffers/postprocessor/caches
                # only.  The FireRedVAD weights are shared from startup and are
                # never loaded per connection.
                self.vad = self._create_vad_session()
            except Exception as exc:
                log.exception("could not create FireRedVAD session state: %s", exc)
                with contextlib.suppress(Exception):
                    await self.ws.send_text(
                        json.dumps({"type": "error", "code": "vad_load_failed", "message": str(exc)})
                    )
                with contextlib.suppress(Exception):
                    await self.ws.close(code=1011)
                return

            self.writer_task = asyncio.create_task(self._writer_loop(), name=f"writer-{self.session_id}")
            self.set_state("listening", force=True)
            voice_info = self.services.voice_manager.get(self.voice_id).to_dict()
            self._queue_json(
                {
                    "type": "ready",
                    "session_id": self.session_id,
                    "protocol_version": 1,
                    "input": {"sample_rate": INPUT_SAMPLE_RATE, "channels": 1, "format": "s16le"},
                    "output": {"sample_rate": self.services.tts.sample_rate, "channels": 1, "format": "s16le"},
                    "barge_in": self.barge_in,
                    "thinking": self.thinking,
                    "voice": voice_info,
                    "voices": [v["id"] for v in self.services.voice_manager.list_voices()],
                    "default_voice": self.services.voice_manager.default_id(),
                    "language": self.language,
                    "endpoint_ms": self.settings.vad_min_silence_frames * 10,
                }
            )

            while not self.closed:
                try:
                    message = await self.ws.receive()
                except Exception as exc:
                    log.debug("[%s] websocket receive ended: %s", self.session_id, exc)
                    break
                mtype = message.get("type")
                if mtype == "websocket.disconnect":
                    break
                data_bytes = message.get("bytes")
                data_text = message.get("text")
                if data_bytes is not None:
                    try:
                        await self.feed_audio_bytes(data_bytes)
                    except Exception as exc:
                        log.exception("[%s] audio handling error: %s", self.session_id, exc)
                        self.emit_error("audio_error", str(exc))
                elif data_text is not None:
                    try:
                        await self.handle_control(data_text)
                    except Exception as exc:
                        log.exception("[%s] control handling error: %s", self.session_id, exc)
                        self.emit_error("control_error", str(exc))
        finally:
            await self.close()
            self.services.active_ws = max(0, self.services.active_ws - 1)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        turn = self.active_turn
        self.active_turn = None
        if turn is not None:
            turn.cancelled = True
            turn.cancel_event.set()
            if turn.task is not None and not turn.task.done():
                turn.task.cancel()
        with contextlib.suppress(Exception):
            self.out_queue.put_nowait((None, None))
        if self.writer_task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.writer_task, timeout=1.0)
            if not self.writer_task.done():
                self.writer_task.cancel()

    # -------------------------------------------------------------- audio in
    async def feed_audio_bytes(self, data: bytes) -> None:
        if not data:
            return
        usable = len(data) - (len(data) % 2)
        if usable <= 0:
            return
        pcm = np.frombuffer(data[:usable], dtype="<i2")
        await self.process_pcm(pcm, force=False)

    async def process_pcm(self, pcm: np.ndarray, force: bool = False) -> None:
        if self.vad is None or self.closed:
            return
        # When barge-in is disabled, ignore microphone audio while the
        # assistant is thinking/speaking.  (Explicit /commit calls pass force.)
        if self.active_turn is not None and not self.barge_in and not force:
            return

        # Echo guard: while Hikasha is speaking (or her sent audio is still
        # playing locally) require sustained loud near-field speech before a
        # VAD start counts.  Speaker echo / room noise therefore can neither
        # cancel the reply nor be transcribed back as a user turn.
        if self._tts_echo_guard_active() and not force:
            step = self.vad.process(
                pcm,
                min_start_rms=float(getattr(self.settings, "barge_min_rms", 0.05)),
            )
        else:
            step = self.vad.process(pcm)
        now = time.monotonic()
        if step.starts or step.ends:
            self._last_vad_emit = now
            self._last_vad_prob = step.last_smoothed
            self._queue_json(
                {
                    "type": "vad",
                    "speech": bool(self.vad.in_speech),
                    "prob": round(float(step.last_smoothed), 3),
                }
            )
        elif now - self._last_vad_emit >= 0.1 and (
            self.vad.in_speech or step.max_smoothed >= 0.08 or self._last_vad_prob >= 0.08
        ):
            self._last_vad_emit = now
            self._last_vad_prob = step.last_smoothed
            self._queue_json(
                {
                    "type": "vad",
                    "speech": bool(self.vad.in_speech),
                    "prob": round(float(step.last_smoothed), 3),
                }
            )

        # Speech start (new utterance, continuation, or barge-in).
        for _start in step.starts:
            if self.active_turn is not None:
                turn = self.active_turn
                if turn.tts_started or turn.source != "voice" or turn.audio is None:
                    # Assistant is already speaking (or this was a typed turn):
                    # a genuine barge-in. Drop its speech and start fresh.
                    await self.cancel_active_turn("barge_in")
                    self._pending_audio = None
                    log.info("[%s] barge-in: cancelled active assistant turn", self.session_id)
                else:
                    # The user resumed talking after a short pause before the
                    # assistant started speaking.  Keep their earlier audio and
                    # merge it with the continuation when the endpoint arrives.
                    self._pending_audio = turn.audio
                    await self.cancel_active_turn("user_continued")
                    log.info("[%s] user continued speaking before reply; merging utterance audio", self.session_id)
            self.set_state("user_speaking")

        # Endpoint(s): hand utterance audio to ASR -> LLM -> TTS.
        for end in step.ends:
            audio = end.audio
            if self._pending_audio is not None:
                audio = np.concatenate((self._pending_audio, audio))
                self._pending_audio = None
            min_samples = int(self.settings.vad_min_utterance_seconds * SAMPLE_RATE)
            if audio.size < min_samples:
                log.debug(
                    "[%s] dropping short VAD segment (%.3fs < %.3fs)",
                    self.session_id,
                    audio.size / SAMPLE_RATE,
                    self.settings.vad_min_utterance_seconds,
                )
                if self.active_turn is None:
                    self.set_state("user_speaking" if self.vad.in_speech else "listening")
                continue
            await self._start_audio_turn(audio)

        # An acoustic VAD start that failed the human-speech energy gate is
        # ignored by StreamingVAD (no state change); if an utterance was started
        # and its end was dropped as noise, make sure the session returns to
        # listening instead of hanging in "user_speaking".
        if step.dropped_noise and not step.ends and self.active_turn is None and not self.vad.in_speech:
            self.set_state("listening")

    # -------------------------------------------------------------- turns
    def _track_task(self, task: asyncio.Task) -> None:
        def _done(t: asyncio.Task) -> None:
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                log.error("[%s] turn task failed: %r", self.session_id, exc)

        task.add_done_callback(_done)

    def _begin_turn(self, source: str) -> ActiveTurn:
        # Never let leftover queued PCM from a previous completed turn precede
        # the new turn's events/audio.
        self._drop_queued_audio()
        turn = ActiveTurn(turn_id=self._new_turn_id(), source=source)
        self.active_turn = turn
        return turn

    async def _start_audio_turn(self, audio: np.ndarray) -> None:
        if not bool(getattr(self.services, "asr_loaded", True)):
            self.emit_error(
                "models_unloaded",
                "Speech recognition (ASR) is unloaded. Load it in Settings → Models or type a message.",
                model="asr",
            )
            self.set_state("listening", force=True)
            return
        chat_ready = getattr(self.services, "chat_models_loaded", None)
        if callable(chat_ready) and not chat_ready():
            missing_fn = getattr(self.services, "missing_chat_models", None)
            missing = list(missing_fn()) if callable(missing_fn) else []
            self.emit_error(
                "models_unloaded",
                f"Model(s) unloaded ({', '.join(missing)}). Load them in Settings → Models before talking.",
                missing=missing,
            )
            self.set_state("listening", force=True)
            return
        if self.active_turn is not None:
            await self.cancel_active_turn("new_utterance")
        turn = self._begin_turn("voice")
        turn.pipeline_started_at = time.perf_counter()
        turn.audio = audio
        # Voice turns only enter UI "thinking" after ASR finds real words; a
        # noise/echo segment that transcribes empty never flickers the UI or
        # produces a "thinking" state for an empty turn.
        turn.task = asyncio.create_task(self._audio_turn(turn, audio), name=f"turn-{turn.turn_id}")
        self._track_task(turn.task)

    async def _start_text_turn(self, text: str) -> None:
        chat_ready = getattr(self.services, "chat_models_loaded", None)
        if callable(chat_ready) and not chat_ready():
            missing_fn = getattr(self.services, "missing_chat_models", None)
            missing = list(missing_fn()) if callable(missing_fn) else []
            self.emit_error(
                "models_unloaded",
                f"Model(s) unloaded ({', '.join(missing)}). Load them in Settings → Models before chatting.",
                missing=missing,
            )
            self.set_state("listening", force=True)
            return
        if self.active_turn is not None:
            await self.cancel_active_turn("new_text")
        turn = self._begin_turn("text")
        self._clear_playback()
        turn.pipeline_started_at = time.perf_counter()
        turn.user_text = text
        self.set_state("thinking", turn_id=turn.turn_id, source="text")
        turn.task = asyncio.create_task(self._text_turn(turn, text), name=f"turn-{turn.turn_id}")
        self._track_task(turn.task)

    async def _audio_turn(self, turn: ActiveTurn, audio: np.ndarray) -> None:
        try:
            if not bool(getattr(self.services, "asr_loaded", True)):
                self.emit_error("models_unloaded", "Speech recognition (ASR) is unloaded. Load it in Settings → Models.", turn_id=turn.turn_id, model="asr")
                self.set_state("listening", force=True)
                return
            result = await asyncio.to_thread(self.services.asr.transcribe, audio)
            turn.asr_ms = float(result.elapsed_ms)
            if turn.cancelled or self.active_turn is not turn:
                return
            if not result.text:
                log.info(
                    "[%s] ASR found no speech (raw_chars=%d, %.0f ms); ignoring segment",
                    turn.turn_id,
                    len(result.raw_text or ""),
                    result.elapsed_ms,
                )
                self._queue_json(
                    {
                        "type": "transcript",
                        "role": "user",
                        "text": "",
                        "final": True,
                        "empty": True,
                        "turn_id": turn.turn_id,
                        "source": "voice",
                        "asr_ms": round(result.elapsed_ms, 1),
                    }
                )
                if self.active_turn is turn:
                    self.active_turn = None
                self.set_state("user_speaking" if (self.vad and self.vad.in_speech) else "listening")
                return

            turn.user_text = result.text
            self.set_state("thinking", turn_id=turn.turn_id, source="voice")
            self._queue_json(
                {
                    "type": "transcript",
                    "role": "user",
                    "text": result.text,
                    "final": True,
                    "empty": False,
                    "turn_id": turn.turn_id,
                    "source": "voice",
                    "asr_ms": round(result.elapsed_ms, 1),
                    "audio_ms": round(audio.size * 1000.0 / SAMPLE_RATE, 1),
                    **user_emotion_payload(result.text),
                }
            )
            await self._run_reply(turn, result.text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("[%s] voice turn failed: %s", turn.turn_id, exc)
            self.emit_error("pipeline_error", str(exc), turn_id=turn.turn_id)
            self.set_state("user_speaking" if (self.vad and self.vad.in_speech) else "listening")
        finally:
            if self.active_turn is turn:
                self.active_turn = None

    async def _text_turn(self, turn: ActiveTurn, text: str) -> None:
        try:
            await self._run_reply(turn, text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("[%s] text turn failed: %s", turn.turn_id, exc)
            self.emit_error("pipeline_error", str(exc), turn_id=turn.turn_id)
            self.set_state("user_speaking" if (self.vad and self.vad.in_speech) else "listening")
        finally:
            if self.active_turn is turn:
                self.active_turn = None

    def _streaming_headroom_ok(self) -> bool:
        """Resolve the low-VRAM streaming gate (kept patchable on backend.session)."""
        import sys

        pkg = sys.modules.get("backend.session")
        fn = getattr(pkg, "_gpu_streaming_headroom_ok", None) if pkg is not None else None
        if fn is None:
            fn = _gpu_streaming_headroom_ok
        return bool(fn())
