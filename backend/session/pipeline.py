"""Per-turn reply pipeline: memory recall, brain streaming, TTS batching, events."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Optional

from .. import gpu_memory
from ..llm import LLMCancelled, LLMError, LLMResult
from ..speech_style import tag_emotion_payload
from ..memory import is_recall_question
from ..tts import split_tts_text
from .models import ActiveTurn

log = logging.getLogger("hikasha.session")


class ReplyPipelineMixin:
    async def _run_reply(self, turn: ActiveTurn, user_text: str) -> None:
        # Retrieve persistent facts + relevant earlier episodes and inject them
        # into the prompt as a compact memory note.  Done before generation and
        # recorded only after the brain successfully produces a reply.
        viewer_id = getattr(self, "viewer_id", "local")
        viewer_kw = {"viewer_id": viewer_id} if viewer_id != "local" else {}
        memory_context, memory_meta = self.services.memory.build_context(
            user_text,
            session_id=self.session_id,
            current_history=self.history,
            **viewer_kw,
        )
        turn.memory_meta = memory_meta
        # Direct memory questions ("what's my name?", "do you remember what my
        # boss did?") retrieve their verified fact deterministically from stored
        # facts/RAM episodes (accurate pronouns, no retrieval mistakes), then the
        # LLM still words the reply and chooses its own emotion tag.
        direct = self.services.memory.direct_recall(
            user_text,
            current_history=self.history,
            **viewer_kw,
        )
        direct_note = ""
        prompt_user_text = user_text
        brain_history = self.history

        # ---------- shared per-turn TTS streaming state ----------
        voice_id = self.voice_id
        tts_queue: asyncio.Queue = asyncio.Queue()
        tts_stats = {
            "started": False,
            "frames": 0,
            "audio_ms": 0.0,
            "first_frame_ms": None,
            "synth_ms": 0.0,
            "first_audio_perf": None,
            "errors": 0,
        }
        frame_batch: list[bytes] = []
        buffered_bytes = 0
        first_batch_sent = False
        batch_limit_bytes = 3 * 3840

        def start_tts_stream() -> None:
            if tts_stats["started"]:
                return
            tts_stats["started"] = True
            turn.tts_started = True
            emo_now = turn.emotion or {"emotion": "curious", "emotion_intensity": 0.5}
            self.set_state(
                "speaking",
                turn_id=turn.turn_id,
                emotion=emo_now.get("emotion", "curious"),
                emotion_intensity=emo_now.get("emotion_intensity", 0.5),
            )
            self._queue_json(
                {
                    "type": "tts_start",
                    "turn_id": turn.turn_id,
                    "sample_rate": self.services.tts.sample_rate,
                    "format": "s16le",
                    "channels": 1,
                    "voice": voice_id,
                }
            )

        def deliver_batch(payload: bytes) -> None:
            # Runs on the event loop; emits tts_start + state:speaking only when
            # the first real audio frame exists, strictly before the binary bytes.
            if turn.cancelled or self.active_turn is not turn:
                return
            start_tts_stream()
            self._note_tts_audio(payload)
            self._queue_turn_audio(turn.turn_id, payload)

        def schedule_batch(payload: bytes) -> None:
            if self.loop is not None and not self.closed:
                self.loop.call_soon_threadsafe(deliver_batch, payload)

        # Stream TTS PCM to the client in batches: the very first 80 ms frame is
        # sent immediately (low time-to-first-audio), then up to 3 consecutive
        # frames (~240 ms) are coalesced per WebSocket binary message / IPC hop.
        # Runs in the TTS worker thread; only schedules loop callbacks.
        # Frame/audio accounting happens here (per emitted frame) so partial
        # streams from a failed/guarded attempt are still counted accurately.
        tts_sample_rate = float(getattr(self.services.tts, "sample_rate", 24000) or 24000)

        def on_frame(pcm_bytes: bytes) -> None:
            nonlocal buffered_bytes, first_batch_sent
            if turn.cancelled or self.active_turn is not turn:
                return
            tts_stats["frames"] += 1
            tts_stats["audio_ms"] += (len(pcm_bytes) / 2.0) * 1000.0 / tts_sample_rate
            if tts_stats["first_audio_perf"] is None:
                tts_stats["first_audio_perf"] = time.perf_counter()
            frame_batch.append(pcm_bytes)
            buffered_bytes += len(pcm_bytes)
            if (not first_batch_sent) or buffered_bytes >= batch_limit_bytes:
                payload = b"".join(frame_batch)
                frame_batch.clear()
                buffered_bytes = 0
                first_batch_sent = True
                schedule_batch(payload)

        async def tts_worker() -> None:
            pending_items: list[str] = []
            max_chars = max(80, int(getattr(self.settings, "tts_max_chars", 320)))
            while True:
                if pending_items:
                    item = pending_items.pop(0)
                else:
                    item = await tts_queue.get()
                if item is None:
                    break
                if turn.cancelled or self.active_turn is not turn:
                    break
                # Coalesce sentences that arrived while previous audio was
                # synthesizing (up to tts_max_chars) so multi-sentence replies
                # get continuous prosody instead of resetting every sentence.
                items = [str(item)]
                total_len = len(items[0])
                saw_end = False
                while total_len < max_chars:
                    try:
                        nxt = tts_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if nxt is None:
                        saw_end = True
                        break
                    s = str(nxt)
                    if not s.strip():
                        continue
                    if total_len + 1 + len(s) <= max_chars:
                        items.append(s)
                        total_len += 1 + len(s)
                    else:
                        pending_items.append(nxt)
                        break
                combined = " ".join(x for x in items if x.strip())
                try:
                    chunks = split_tts_text(combined, max_chars=max_chars)
                except Exception:
                    chunks = []
                if not chunks:
                    log.info("[%s] TTS skipped unspeakable text (%d chars)", turn.turn_id, len(combined))
                    tts_stats["errors"] += 1
                    if saw_end:
                        break
                    continue
                for chunk in chunks:
                    if turn.cancelled or self.active_turn is not turn:
                        return
                    before_frames = int(tts_stats["frames"])
                    res = None
                    for attempt in range(2):
                        if turn.cancelled or self.active_turn is not turn or turn.cancel_event.is_set():
                            return
                        try:
                            res = await asyncio.to_thread(
                                self.services.tts.synthesize,
                                chunk,
                                voice_id,
                                self.language,
                                turn.cancel_event,
                                on_frame,
                                speech_tag=turn.speech_tag,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            res = None
                            log.warning(
                                "[%s] TTS chunk attempt %d failed (chars=%d, error=%s)",
                                turn.turn_id,
                                attempt + 1,
                                len(chunk),
                                type(exc).__name__,
                            )
                            if int(tts_stats["frames"]) > before_frames:
                                # Partial audio was already streamed; retrying
                                # the whole chunk would duplicate it. Keep the
                                # spoken prefix and move on.
                                log.warning(
                                    "[%s] TTS chunk attempt %d failed after streaming %d frame(s); keeping partial audio",
                                    turn.turn_id,
                                    attempt + 1,
                                    int(tts_stats["frames"]) - before_frames,
                                )
                                break
                            continue
                        if res is not None and getattr(res, "cancelled", False):
                            return
                        if res is not None and res.frames > 0 and res.audio_ms > 0:
                            break
                        log.warning(
                            "[%s] TTS chunk attempt %d produced no audio (chars=%d%s)",
                            turn.turn_id,
                            attempt + 1,
                            len(chunk),
                            f", guard={getattr(res, 'guard', None)}" if res is not None and getattr(res, "guard", None) else "",
                        )
                        res = None
                    if res is None:
                        if int(tts_stats["frames"]) > before_frames:
                            # Partial audio already emitted for this chunk: it
                            # is not a failure and must not be retried.
                            continue
                        tts_stats["errors"] += 1
                        continue
                    tts_stats["synth_ms"] += float(res.total_ms)
                    if res.first_frame_ms is not None and tts_stats["first_frame_ms"] is None:
                        tts_stats["first_frame_ms"] = float(res.first_frame_ms)
                if saw_end:
                    break

        tts_task: Optional[asyncio.Task] = None

        async def stop_tts_worker() -> None:
            nonlocal tts_task
            if tts_task is None:
                return
            if not tts_task.done():
                with contextlib.suppress(Exception):
                    tts_queue.put_nowait(None)
                # Wake any thread still inside synthesize at its next frame.
                turn.cancel_event.set()
                tts_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await tts_task
            tts_task = None

        try:
            streaming = False
            recall_turn = is_recall_question(user_text)
            headroom_ok = self._streaming_headroom_ok() if not direct else True
            if direct is not None:
                memory_meta["direct_recall"] = True
                memory_meta["direct_kind"] = direct.get("kind", "")
                memory_meta["direct_phrased_by_llm"] = True
                direct_ids = [f"fact:{int(fid)}" for fid in direct.get("facts_used_ids", [])]
                direct_ids += [f"episode:{int(eid)}" for eid in direct.get("episodes_used", [])]
                if direct_ids:
                    memory_meta["selected_ids"] = direct_ids
                    memory_meta["fact_ids"] = [int(fid) for fid in direct.get("facts_used_ids", [])]
                    memory_meta["episode_ids"] = [int(eid) for eid in direct.get("episodes_used", [])]
                    if direct.get("kind") in ("episode",):
                        memory_meta["episodes"] = len(direct.get("episodes_used", []))
                        memory_meta["episode_ids"] = [int(eid) for eid in direct.get("episodes_used", [])]
                memory_meta["retrieval_mode"] = "direct_recall"
                direct_kind = str(direct.get("kind") or "")
                raw_note = str(direct.get("text") or "").strip()
                if direct_kind in ("identity", "clarify"):
                    direct_note = "Guidance for your reply: " + raw_note
                else:
                    direct_note = (
                        "Verified fact for your reply (already phrased as your answer to Hikasha; "
                        "'you/your' in it means Hikasha, not you): " + raw_note
                    )
                try:
                    llm_res = await self.services.brain.generate(
                        brain_history,
                        prompt_user_text,
                        cancel_event=turn.cancel_event,
                        memory_context="",
                        recall_mode=True,
                        thinking=False,
                        direct_note=direct_note,
                        on_style=lambda tag: setattr(turn, "speech_tag", tag),
                    )
                except LLMCancelled:
                    return
                except LLMError as exc:
                    fallback = str(direct.get("fallback") or direct.get("text") or "").strip()
                    log.warning(
                        "[%s] direct-recall LLM phrasing failed (%s); using minimal factual fallback",
                        turn.turn_id,
                        exc,
                    )
                    memory_meta["direct_llm_fallback"] = True
                    turn.speech_tag = "neutral"
                    llm_res = LLMResult(
                        reply=fallback,
                        thought="",
                        raw=fallback,
                        elapsed_ms=0.05,
                        first_reply_ms=0.05,
                        attempts=1,
                        dropped_sentences=0,
                        speech_tag="neutral",
                    )
            elif recall_turn or not headroom_ok:
                # Non-streaming path: focused memory recall, or low GPU memory
                # headroom where overlapping LLM + TTS would thrash the GPU.
                if not headroom_ok:
                    log.info(
                        "[%s] GPU memory headroom low; waiting for the full reply before TTS",
                        turn.turn_id,
                    )
                try:
                    llm_res = await self.services.brain.generate(
                        brain_history,
                        prompt_user_text,
                        cancel_event=turn.cancel_event,
                        memory_context=memory_context,
                        recall_mode=recall_turn,
                        thinking=self.thinking,
                        on_style=lambda tag: setattr(turn, "speech_tag", tag),
                    )
                except LLMCancelled:
                    return
            else:
                # ---------- streaming: LLM sentences -> TTS immediately ----------
                streaming = True
                tts_task = asyncio.create_task(tts_worker(), name=f"tts-{turn.turn_id}")
                streamed_parts: list[str] = []

                def on_style(tag: str) -> None:
                    if not tag:
                        return
                    turn.speech_tag = tag
                    turn.emotion = tag_emotion_payload(tag, "", user_text)

                def on_sentence(sentence: str) -> None:
                    if turn.cancelled or self.active_turn is not turn:
                        return
                    if not sentence:
                        return
                    first = not streamed_parts
                    if first:
                        if not turn.assistant_started:
                            turn.assistant_started = True
                            self._queue_json({"type": "assistant_start", "turn_id": turn.turn_id})
                        if not turn.emotion:
                            turn.emotion = tag_emotion_payload(turn.speech_tag, sentence, user_text)
                    streamed_parts.append(sentence)
                    self._queue_json(
                        {
                            "type": "assistant_delta",
                            "turn_id": turn.turn_id,
                            "delta": sentence if first else " " + sentence,
                        }
                    )
                    tts_queue.put_nowait(sentence)

                try:
                    llm_res = await self.services.brain.generate(
                        brain_history,
                        prompt_user_text,
                        cancel_event=turn.cancel_event,
                        memory_context=memory_context,
                        recall_mode=False,
                        thinking=self.thinking,
                        on_sentence=on_sentence,
                        on_style=on_style,
                    )
                except LLMCancelled:
                    return
                llm_res.streamed = bool(streamed_parts)
                if turn.cancelled or self.active_turn is not turn:
                    return
                # Fallback replies are emitted through on_sentence as well; this
                # guard only covers a reply that somehow never reached the UI.
                if not turn.assistant_started:
                    turn.assistant_started = True
                    self._queue_json({"type": "assistant_start", "turn_id": turn.turn_id})
                    self._queue_json({"type": "assistant_delta", "turn_id": turn.turn_id, "delta": llm_res.reply})
                    tts_queue.put_nowait(llm_res.reply)

            if turn.cancelled or self.active_turn is not turn:
                return
            turn.llm_ms = float(llm_res.elapsed_ms)
            turn.first_sentence_ms = llm_res.first_sentence_ms
            turn.reply = llm_res.reply
            turn.streamed_reply = llm_res.reply
            turn.streaming_tts = streaming
            if getattr(llm_res, "speech_tag", None):
                turn.speech_tag = str(llm_res.speech_tag)
            emo = tag_emotion_payload(turn.speech_tag, llm_res.reply, user_text)
            turn.emotion = emo

            if not streaming:
                # Non-streaming paths: publish the reply, then synthesize it.
                if not turn.assistant_started:
                    turn.assistant_started = True
                    self._queue_json({"type": "assistant_start", "turn_id": turn.turn_id})
                self._queue_json({"type": "assistant_delta", "turn_id": turn.turn_id, "delta": llm_res.reply})

            self._queue_json(
                {
                    "type": "assistant_final",
                    "turn_id": turn.turn_id,
                    "text": llm_res.reply,
                    "llm_ms": round(llm_res.elapsed_ms, 1),
                    "llm_first_reply_ms": None
                    if llm_res.first_reply_ms is None
                    else round(llm_res.first_reply_ms, 1),
                    "llm_first_sentence_ms": None
                    if llm_res.first_sentence_ms is None
                    else round(llm_res.first_sentence_ms, 1),
                    "streaming_tts": bool(streaming),
                    "attempts": int(llm_res.attempts),
                    "fallback_used": bool(getattr(llm_res, "fallback_used", False)),
                    "speech_tag": turn.speech_tag,
                    "source": turn.source,
                    **({"thought": llm_res.thought} if self.thinking and llm_res.thought else {}),
                    **emo,
                }
            )
            log.info(
                "[%s] reply ready: user_chars=%d assistant_chars=%d (llm %.0f ms, attempts=%d, dropped=%d, streaming=%s, memory facts=%d episodes=%d)",
                turn.turn_id,
                len(user_text),
                len(llm_res.reply),
                llm_res.elapsed_ms,
                llm_res.attempts,
                llm_res.dropped_sentences,
                streaming,
                memory_meta.get("facts", 0),
                memory_meta.get("episodes", 0),
            )
            # Store the cleaned spoken reply (never raw thinking/gibberish
            # tokens) so history never teaches the model to loop.
            self._append_history(user_text, llm_res.reply)
            # Persist this completed exchange + extracted facts to long-term memory.
            try:
                await asyncio.to_thread(
                    self.services.memory.record_turn,
                    session_id=self.session_id,
                    turn_id=turn.turn_id,
                    user_text=user_text,
                    assistant_text=llm_res.reply,
                    source=turn.source,
                    **viewer_kw,
                )
            except Exception as exc:  # pragma: no cover
                log.warning("[%s] memory write failed: %s", turn.turn_id, exc)

            if turn.cancelled or self.active_turn is not turn:
                return

            # ------------------------------------------------------------- TTS
            if not streaming:
                tts_task = asyncio.create_task(tts_worker(), name=f"tts-{turn.turn_id}")
                tts_queue.put_nowait(llm_res.reply)
            tts_queue.put_nowait(None)
            # A worker crash must never skip the final audio flush/tts_end or
            # leave the session stuck in "speaking"; keep the emitted prefix.
            try:
                await tts_task
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("[%s] TTS worker crashed: %s", turn.turn_id, exc)
                tts_stats["errors"] += 1
            tts_task = None
            # Let any already-scheduled first-frame callbacks run on the loop.
            await asyncio.sleep(0)
            if turn.cancelled or self.active_turn is not turn:
                return
            # Flush the final partial batch before tts_end so the byte count
            # always matches the generated audio.
            if frame_batch:
                deliver_batch(b"".join(frame_batch))
                frame_batch.clear()
                buffered_bytes = 0
            turn.tts_total_ms = float(tts_stats["synth_ms"])
            if tts_stats["errors"] and tts_stats["frames"] == 0:
                log.warning(
                    "[%s] TTS produced no audio for this reply (errors=%d)",
                    turn.turn_id,
                    tts_stats["errors"],
                )
                self.emit_error(
                    "tts_error",
                    "Voice audio failed for that reply. Please try again.",
                    turn_id=turn.turn_id,
                )
            tts_end_sent = bool(tts_stats["started"])
            if tts_end_sent:
                self._queue_json(
                    {
                        "type": "tts_end",
                        "turn_id": turn.turn_id,
                        "audio_ms": round(float(tts_stats["audio_ms"]), 1),
                        "frames": int(tts_stats["frames"]),
                        "sample_rate": self.services.tts.sample_rate,
                    }
                )
            asr_ms = turn.asr_ms or 0.0
            first_ms = float(tts_stats["first_frame_ms"] or 0.0)
            if tts_stats["first_audio_perf"] is not None:
                pipeline_ms = max(0.0, (tts_stats["first_audio_perf"] - turn.pipeline_started_at) * 1000.0)
            else:
                pipeline_ms = asr_ms + turn.llm_ms + first_ms
            endpoint_ms = self.settings.vad_min_silence_frames * 10.0
            self._queue_json(
                {
                    "type": "metrics",
                    "turn_id": turn.turn_id,
                    "source": turn.source,
                    "asr_ms": None if turn.asr_ms is None else round(turn.asr_ms, 1),
                    "llm_ms": round(turn.llm_ms, 1),
                    "llm_first_sentence_ms": None
                    if turn.first_sentence_ms is None
                    else round(turn.first_sentence_ms, 1),
                    "tts_first_frame_ms": round(first_ms, 1),
                    "tts_total_ms": round(float(tts_stats["synth_ms"]), 1),
                    "tts_audio_ms": round(float(tts_stats["audio_ms"]), 1),
                    "tts_errors": int(tts_stats["errors"]),
                    "endpoint_silence_ms": endpoint_ms,
                    "pipeline_first_audio_ms": round(pipeline_ms, 1),
                    "voice_to_first_audio_est_ms": round(pipeline_ms + endpoint_ms, 1),
                    "total_turn_ms": round((time.perf_counter() - turn.created_at) * 1000.0, 1),
                    "streaming_tts": bool(streaming),
                    "memory_facts": int(turn.memory_meta.get("facts", 0)),
                    "memory_episodes": int(turn.memory_meta.get("episodes", 0)),
                    "memory_chars": int(turn.memory_meta.get("chars", 0)),
                    "memory_ids": list(turn.memory_meta.get("selected_ids", [])),
                    "memory_self_facts": int(turn.memory_meta.get("self_facts", 0)),
                    "memory_retrieval_mode": str(turn.memory_meta.get("mode", "lexical")),
                    "memory_query_embedding_ms": turn.memory_meta.get("query_embedding_ms"),
                    "direct_recall": bool(turn.memory_meta.get("direct_recall", False)),
                    "thinking": bool(self.thinking),
                    "speech_tag": turn.speech_tag,
                    "emotion": emo["emotion"],
                    "emotion_intensity": emo["emotion_intensity"],
                }
            )
            if self.active_turn is turn:
                self.active_turn = None
            self.set_state("user_speaking" if (self.vad and self.vad.in_speech) else "listening")
        finally:
            await stop_tts_worker()
            # If the turn aborted abnormally while a synthesis thread was still
            # running, make it stop at the next frame instead of lingering.
            turn.cancel_event.set()
            # Automatic, policy-driven VRAM cleanup after each turn (debounced,
            # non-blocking; TTS/ASR also check before/after their GPU work).
            try:
                asyncio.get_running_loop().run_in_executor(None, gpu_memory.maybe_trim, "turn_end")
            except Exception:
                pass

