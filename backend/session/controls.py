"""Session control-plane mixin: history, cancellation, config and JSON messages."""
from __future__ import annotations

import asyncio
import json
import logging
import time

import numpy as np

from ..vad import SAMPLE_RATE

log = logging.getLogger("hikasha.session")


class ControlMixin:
    def _append_history(self, user_text: str, raw_assistant: str) -> None:
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": raw_assistant})
        # Keep a longer detection window than the prompt window (prompt history
        # is trimmed separately in HikaBrain._trim_history).
        if len(self.history) > 80:
            self.history = self.history[-80:]
            while self.history and self.history[0]["role"] != "user":
                self.history.pop(0)

    def _drop_queued_audio(self) -> int:
        """Drop binary PCM frames still waiting in the writer queue.

        Called when a turn is cancelled/superseded or a new turn begins so the
        previous turn's audio can never be sent ahead of, or bleed into, the
        next turn's events/audio.  JSON control/event ordering is preserved.
        """
        kept = []
        dropped = 0
        while True:
            try:
                item = self.out_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item[0] == "bytes":
                dropped += 1
            else:
                kept.append(item)
        for item in kept:
            self.out_queue.put_nowait(item)
        return dropped

    async def cancel_active_turn(self, reason: str) -> bool:
        self._drop_queued_audio()
        turn = self.active_turn
        if turn is None:
            return False
        self.active_turn = None
        turn.cancelled = True
        turn.cancel_event.set()
        if turn.task is not None and not turn.task.done():
            turn.task.cancel()
        if turn.tts_started:
            self._clear_playback()
            self._queue_json({"type": "tts_cancel", "turn_id": turn.turn_id, "reason": reason})
        self._queue_json({"type": "turn_cancelled", "turn_id": turn.turn_id, "reason": reason})
        log.info("[%s] cancelled turn %s (reason=%s)", self.session_id, turn.turn_id, reason)
        return True

    # ------------------------------------------------------------ control in
    def _apply_config(self, cfg: dict) -> None:
        if not isinstance(cfg, dict):
            return
        if "barge_in" in cfg:
            self.barge_in = bool(cfg["barge_in"])
        if "thinking" in cfg:
            self.thinking = bool(cfg["thinking"])
        if "language" in cfg and isinstance(cfg["language"], str):
            self.language = cfg["language"]
        if "viewer_id" in cfg and isinstance(cfg["viewer_id"], str) and cfg["viewer_id"].strip():
            try:
                from ..memory.store import sanitize_viewer_id
                self.viewer_id = sanitize_viewer_id(cfg["viewer_id"])
            except Exception:
                pass
        if "voice" in cfg and isinstance(cfg["voice"], str):
            wanted = cfg["voice"]
            if wanted in self.services.voice_manager.voices and self.services.voice_manager.voices[wanted].quality != "error":
                self.voice_id = wanted
            else:
                self.emit_error("invalid_voice", f"unknown or unusable voice id {wanted!r}")

    async def handle_control(self, raw_text: str) -> None:
        try:
            msg = json.loads(raw_text)
        except json.JSONDecodeError:
            self.emit_error("invalid_json", "control message must be a JSON object")
            return
        if not isinstance(msg, dict):
            self.emit_error("invalid_message", "control message must be a JSON object")
            return
        mtype = msg.get("type")

        if mtype == "ping":
            self._queue_json({"type": "pong", "ts": round(time.time(), 3)})
            return

        if mtype == "start":
            cfg = dict(msg.get("config") or {})
            if "viewer_id" in msg and "viewer_id" not in cfg:
                cfg["viewer_id"] = msg.get("viewer_id")
            self._apply_config(cfg)
            self.set_state("listening", force=True)
            self._queue_json(
                {
                    "type": "started",
                    "session_id": self.session_id,
                    "barge_in": self.barge_in,
                    "thinking": self.thinking,
                    "voice": self.voice_id,
                    "language": self.language,
                }
            )
            return

        if mtype == "config":
            self._apply_config(msg.get("config") or {})
            self._queue_json(
                {
                    "type": "config_updated",
                    "barge_in": self.barge_in,
                    "thinking": self.thinking,
                    "voice": self.voice_id,
                    "language": self.language,
                }
            )
            return

        if mtype == "text":
            text = str(msg.get("text", "")).strip()
            if not text:
                self.emit_error("empty_text", "text message requires non-empty 'text'")
                return
            if len(text) > 2000:
                text = text[:2000]
            await self.cancel_active_turn("new_text")
            self._clear_playback()
            self._pending_audio = None
            if self.vad is not None:
                self.vad.reset()
            self._last_vad_prob = 0.0
            await self._start_text_turn(text)
            return

        if mtype == "interrupt":
            had = await self.cancel_active_turn("user_interrupt")
            self._clear_playback()
            self._pending_audio = None
            if not had:
                self._queue_json({"type": "interrupted", "had_active_turn": False})
            if self.vad is not None and not self.vad.in_speech:
                self.set_state("listening")
            return

        if mtype == "commit":
            # Push-to-talk helper: feed enough silence for FireRedVAD to close
            # the current utterance immediately.
            if self.vad is not None:
                silence_sec = max(0.8, (self.settings.vad_min_silence_frames + 10) * 0.01)
                silence = np.zeros(int(SAMPLE_RATE * silence_sec), dtype=np.int16)
                had_active = self.active_turn is not None
                if had_active and not self.barge_in:
                    await self.cancel_active_turn("commit")
                await self.process_pcm(silence, force=True)
                if not self.vad.in_speech and self.active_turn is None:
                    # Nothing was being spoken; acknowledge so callers know.
                    self._queue_json({"type": "commit_ack", "utterance": False})
                elif self.vad.in_speech:
                    end = self.vad.force_end()
                    if end is not None and end.audio.size >= int(
                        self.settings.vad_min_utterance_seconds * SAMPLE_RATE
                    ):
                        await self._start_audio_turn(end.audio)
            return

        if mtype == "reset":
            await self.cancel_active_turn("reset")
            self._clear_playback()
            self.history.clear()
            self._tail_uses.clear()
            self._pending_audio = None
            if self.vad is not None:
                self.vad.reset()
            self._last_vad_prob = 0.0
            self.set_state("listening", force=True)
            self._queue_json({"type": "reset_done", "session_id": self.session_id})
            return

        if mtype == "stop":
            await self.cancel_active_turn("call_stopped")
            self._clear_playback()
            self._pending_audio = None
            if self.vad is not None:
                self.vad.reset()
            self._last_vad_prob = 0.0
            self.set_state("listening", force=True)
            self._queue_json({"type": "stopped", "session_id": self.session_id})
            return

        if mtype == "memory_clear":
            # Forget persistent facts/episodes and clear this call's history too.
            await self.cancel_active_turn("memory_clear")
            self._clear_playback()
            self._pending_audio = None
            self.history.clear()
            self._tail_uses.clear()
            if self.vad is not None:
                self.vad.reset()
            self._last_vad_prob = 0.0
            stats = await asyncio.to_thread(self.services.memory.clear, self.viewer_id)
            # In-app "forget everything" keeps Sara's static identity: re-seed
            # core identity + core self facts for the default viewer so she
            # still knows her own name/likes and who Hikasha is; learned
            # memories/preferences/episodes remain erased.
            if self.viewer_id == "local" and hasattr(self.services, "seed_core_memory"):
                try:
                    await asyncio.to_thread(self.services.seed_core_memory)
                    stats = self.services.memory.stats()
                except Exception:
                    pass
            self.set_state("listening", force=True)
            self._queue_json(
                {
                    "type": "memory_cleared",
                    "session_id": self.session_id,
                    "viewer_id": self.viewer_id,
                    "stats": stats,
                }
            )
            return

        self.emit_error("unknown_message_type", f"unsupported control message type: {mtype!r}")
