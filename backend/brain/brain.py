"""HikaBrain async client: local llama-server chat completions, candidate
selection and streaming-to-sentence delivery.

Design goals:
  * keep the prompt/model conversation natural and specific rather than
    over-filtering output with 1B-era heuristics;
  * allow one or more candidate draws (LLM_CANDIDATES), rejecting only
    genuinely unusable candidates (empty, assistant boilerplate, role swap,
    third-person Hikasha in private chat, or a duplicate of recent replies);
  * strip leftover bracket tags/markdown/stage directions in cleanup; the LLM
    emits one leading emotion tag that drives the avatar.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import httpx
import numpy as np

from ..config import Settings
from ..prompts import (
    DEFAULT_PERSONA_PROMPT,
    FEWSHOT_EXAMPLES,
    select_fewshot_examples,
)
from .cleanup import _finalize_reply, parse_raw_response
from .fallbacks import (
    _HIKASHA_THIRD_PERSON_RE,
    _reply_is_conversational,
    _reply_is_incoherent,
    _reply_is_repetitive,
    _retry_hint,
)
from .prompting import _sanitize_plan, plan_messages

log = logging.getLogger("hikasha.brain")


class LLMError(RuntimeError):
    pass


class LLMCancelled(Exception):
    pass


@dataclass
class LLMResult:
    reply: str
    thought: str
    raw: str
    elapsed_ms: float
    first_reply_ms: Optional[float]
    tokens_predicted: Optional[int] = None
    finish_reason: Optional[str] = None
    attempts: int = 1
    dropped_sentences: int = 0
    streamed: bool = False
    first_sentence_ms: Optional[float] = None
    fallback_used: bool = False
    speech_tag: str = "neutral"


# Narrow LLM self-review: the same local model checks its own draft for two
# concrete problems only - mocking genuine serious/sad distress, or replying to
# an earlier/different topic instead of Hikasha's latest message. This is
# LLM-owned judgment (no keyword rules or mood regexes in code); the offline
# calibration over 60 drafts took ~0.2 s per check and flagged exactly the
# mocking/off-topic drafts. Normal rude/roast banter and everyday complaints are
# explicitly fine.
_REVIEW_SYSTEM_PROMPT = (
    "You review one draft reply from Sara, a rude, sarcastic, tsundere friend, to Hikasha's latest message.\n"
    "Sara being rude, swearing, roasting, insulting or sarcastic is NORMAL and FINE by itself - do not flag that.\n"
    "Flag ONLY these two problems:\n"
    "1. MOCK: Hikasha's latest message is CLEARLY genuine personal distress (he says he is seriously sad, lonely, "
    "depressed, overwhelmed, hurting, feels like a failure, or says 'i'm serious' / 'i really feel like shit' / "
    "'i had a really rough day'). Ordinary chat - jokes, affection like 'love u' or 'i appreciate you', everyday "
    "complaints (tired, nervous about a presentation, scared of a movie, annoying friends, saving money or snacks, "
    "noisy dog, thunderstorm, busy work, laundry, cooking mistakes), questions or plans - is NOT genuine distress. "
    "If the latest message IS genuine distress AND the draft mocks or belittles him (calls him an idiot, lazy, "
    "pathetic, broken record, child; tells him to stop acting, stop whining or get over it; jokes about it), "
    "reply: MOCK: <short instruction to drop insults and sarcasm, be blunt, honest and on his side, ask what's going on>.\n"
    "2. OFFTOPIC: The draft clearly responds to a different or earlier topic, or ignores his latest question or "
    "request (for example he asks for dinner ideas and the draft talks about his dog; he says he made pancakes and "
    "the draft argues about a 'weird idea'; he asks a direct question and the draft only insults him or asks him "
    "something else instead of answering). If so, reply: OFFTOPIC: <short instruction to answer his latest "
    "message instead>.\n"
    "If neither problem is clear, reply exactly: OK\n"
    "Reply with ONE short line only."
)


def _parse_review_verdict(raw: str) -> Tuple[str, str]:
    """Parse the self-review verdict -> (kind, detail): kind is ok/mock/offtopic/fix."""
    text = (raw or "").strip()
    if not text:
        return "ok", ""
    text = re.sub(r"^\s*\[[a-z]+\]\s*", "", text, flags=re.IGNORECASE)
    if re.match(r"^(?:ok|okay|pass|accept(?:ed)?)\b", text, re.IGNORECASE):
        return "ok", ""
    m = re.search(r"\b(mock(?:ing|ed|s)?|off[\s\-_]?topic)\b\s*[:\-]?\s*(.*)$", text, re.IGNORECASE | re.DOTALL)
    if m:
        kind = "mock" if m.group(1).lower().startswith("mock") else "offtopic"
        detail = re.sub(r"\s+", " ", m.group(2)).strip().strip("\"'<>")
        if detail.lower().startswith("short instruction"):
            detail = ""
        return kind, detail[:240]
    m = re.search(r"\b(?:fix|rewrite|reject(?:ed)?)\s*[:\-]\s*(.+)$", text, re.IGNORECASE | re.DOTALL)
    if m:
        detail = re.sub(r"\s+", " ", m.group(1)).strip().strip("\"'<>")
        if detail.lower().startswith("short instruction"):
            detail = ""
        return "fix", detail[:240]
    # Unknown judge output: accept the draft (never fail a turn on judge noise).
    return "ok", ""


class HikaBrain:
    """Async chat client for Sara via llama-server's OpenAI-compatible API."""

    # Appended to every per-turn situation directive: one thought only, tied to
    # the latest message, consistent with memory/history, fresh wording.
    _FOCUS_DIRECTIVE = (
        "Focus: answer ONLY the last raw message Hikasha sent (just before this context block), never an earlier "
        "message in the history. Reply with ONE clear thought in 1-2 short sentences. Read his tone and mood "
        "yourself and pick ONE reaction: if he is genuinely serious or down, drop the sarcasm and insults, be blunt, "
        "honest and on his side (not sweet) - if he says he's serious, wonders what he's doing with his life, or "
        "sounds stuck/empty/hurt, that is NOT banter: no insults, no sarcasm, no 'stop whining', take him seriously "
        "and ask what's going on; if he is jabbing or cursing, clap back raw; if he is greeting, asking "
        "or saying goodnight, answer that directly. Start with exactly ONE emotion tag in square brackets from "
        "[teasing], [annoyed], [playful], [happy], [excited], [curious], [sympathetic], [sad], [neutral] that "
        "matches your own reply and triggers your avatar - vary it, don't default to [annoyed]. Do not mix two "
        "unrelated subjects or two moods in one reply. Recall and connect your memory notes naturally to fill gaps "
        "and keep your story straight: never contradict what you or Hikasha said earlier or your memory notes. "
        "Write fresh wording - no stock or template line, vary your opening word, don't start every reply with "
        "the same word, and don't repeat a phrase, shape or insult from recent replies. Earlier messages in the "
        "history are context only: never reply to them or drag in an old topic unless Hikasha just brought it up; "
        "his earlier mood does not carry over, so react to his latest message only. If his latest message is a "
        "greeting, question or goodnight, answer only that; never dodge a real question. Don't open reply after "
        "reply with the same word such as 'stop', 'fuck', 'shut up' or 'you're an idiot'."
    )

    def __init__(self, settings: Settings, embedder: object = None) -> None:
        self.settings = settings
        self._embedder = embedder
        self._embed_cache: Dict[str, np.ndarray] = {}
        self._persona_cache: Optional[str] = None
        self._persona_mtime: Optional[float] = None
        self._persona_path = Path(settings.persona_file) if settings.persona_file else None
        self.request_count = 0
        self._recent_tags: Deque[str] = deque(maxlen=10)

    # ------------------------------------------------------------- prompting
    def prewarm(self) -> None:
        """Load persona text once at startup (no model weights here)."""
        self.system_prompt()

    def system_prompt(self) -> str:
        path = self._persona_path
        if path is not None and path.is_file():
            try:
                mtime = path.stat().st_mtime
                if self._persona_cache is None or self._persona_mtime != mtime:
                    text = path.read_text(encoding="utf-8").strip()
                    self._persona_cache = text or DEFAULT_PERSONA_PROMPT
                    self._persona_mtime = mtime
                return self._persona_cache or DEFAULT_PERSONA_PROMPT
            except Exception as exc:
                log.warning("could not read persona file %s: %s", path, exc)
        return DEFAULT_PERSONA_PROMPT

    @staticmethod
    def _valid_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        return [
            dict(m)
            for m in history
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]

    def _trim_history(self, history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        hist = self._valid_history(history)
        max_messages = max(2, int(self.settings.llm_max_history_messages))
        budget = max(500, int(self.settings.llm_max_history_chars))

        def total_chars(items: List[Dict[str, str]]) -> int:
            return sum(len(m["content"]) for m in items)

        if len(hist) <= max_messages and total_chars(hist) <= budget:
            return hist
        # Hysteresis: when the window overflows, drop only to ~80% of the budget
        # (not half) so a long conversation keeps far more of its earlier
        # context. The prompt prefix stays stable between trims so llama-server
        # KV prefix reuse still works, and each trim discards only a few turns.
        target_messages = max(2, int(max_messages * 0.8))
        target_chars = max(400, int(budget * 0.8))
        while len(hist) > 1 and (len(hist) > target_messages or total_chars(hist) > target_chars):
            hist.pop(0)
            while hist and hist[0]["role"] != "user":
                hist.pop(0)
        while hist and hist[0]["role"] != "user":
            hist.pop(0)
        return hist

    @staticmethod
    def _wrap_user_turn(
        user_text: str,
        *,
        memory_context: str = "",
        recall: bool = False,
        direct_note: str = "",
        extra_directive: str = "",
    ) -> str:
        """Attach dynamic per-turn context AFTER the raw user text.

        Keeping the persona system message static and storing raw user turns in
        history keeps the prompt prefix stable across turns, so llama-server can
        reuse its KV cache and only evaluate the new tail instead of re-reading
        the whole conversation every turn. The dynamic block stays small
        (memory notes / direct-recall fact / retry hint only) because it is
        re-evaluated each turn.
        """
        blocks: List[str] = []
        if memory_context and memory_context.strip():
            mem = memory_context.strip()
            if recall:
                blocks.append(
                    "What you remember about Hikasha (the person you are talking to; use 'you/your' for him; "
                    "never invent extra memories):\n" + mem + "\n"
                    "Hikasha is asking what you remember. Answer directly and accurately from these notes in one or two "
                    "short casual sentences as Sara, using 'you/your' for him. Never claim you don't remember when a note "
                    "already answers it."
                )
            else:
                blocks.append(
                    "What you remember about Hikasha - your real memories (true and consistent facts, preferences, "
                    "shared moments and earlier topics). Use them like an actual memory: recall and connect related "
                    "things naturally, fill gaps when he refers to something from before, and bring up relevant "
                    "memories when they fit. Never recite or mention this block; never invent memories beyond it; "
                    "never contradict it:\n" + mem
                )
        if direct_note and direct_note.strip():
            blocks.append(
                "Use the verified note below to answer Hikasha's last message. It is authoritative: follow "
                "guidance exactly, or if it is a fact your reply must clearly state that fact (do not dodge it). "
                "You may add attitude in your own voice as Sara, but do not change the fact or invent extra "
                "details, events or memories. Reply in 1-2 short sentences. Never mention this block, memory, "
                "notes or prompts; never use scripted filler or sweet phrases like 'of course I remember':\n"
                + direct_note.strip()
            )
        if extra_directive:
            blocks.append(extra_directive)
        if not blocks:
            return user_text
        return (
            user_text
            + "\n\n(Context for you, Sara - use silently, never mention or quote this block)\n"
            + "\n\n".join(blocks)
        )

    def build_messages(
        self,
        history: List[Dict[str, str]],
        user_text: str,
        memory_context: str = "",
        recall: bool = False,
        thinking: bool = False,
        extra_directive: str = "",
        direct_note: str = "",
        *,
        include_next_move: bool = True,
    ) -> List[Dict[str, str]]:
        # Many chat templates (Qwen3.5, Gemma 3, etc.) require a single system
        # message at the very beginning of the conversation. Keep it static and
        # put per-turn dynamic context (memory notes, retry hints) after the raw
        # user text in the final user message so the server's prompt prefix
        # cache stays valid turn to turn.
        sys_text = (
            self.system_prompt().strip()
            + "\n\n"
            + "Who is who: you are Sara, talking directly TO Hikasha. Hikasha is the user, and Hikasha is 'you/your' "
            "in your reply (never 'he/him/his' or 'Hikasha is/has...'); you are 'I/me/my'. Hikasha built you; you did "
            "not build or create him or his projects. Never swap who said what: if Hikasha says 'you go first', he "
            "means YOU, Sara. Answer his latest message as yourself, follow his newest detail, never say you forgot or "
            "ask to start over. Write plain ASCII text only: no emojis, no markdown, no asterisks. Start every reply with exactly ONE leading emotion tag in square brackets from the allowed list in your persona, then the spoken words."
        )
        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_text}]
        fewshot_k = max(0, min(8, int(getattr(self.settings, "llm_fewshot_examples", 0) or 0)))
        if fewshot_k:
            for ex_user, ex_assistant in select_fewshot_examples(user_text, k=fewshot_k, salt=self.request_count):
                messages.append({"role": "user", "content": ex_user})
                messages.append({"role": "assistant", "content": ex_assistant})
        trimmed = self._trim_history(history)
        messages.extend(trimmed)
        messages.append(
            {
                "role": "user",
                "content": self._wrap_user_turn(
                    user_text,
                    memory_context=memory_context,
                    recall=recall,
                    direct_note=direct_note,
                    extra_directive=extra_directive,
                ),
            }
        )
        return messages

    async def _generate_plan(self, user_text: str, cancel_event: Optional[threading.Event]) -> str:
        """Generate the private 3-line plan shown only when Thinking is ON."""
        if cancel_event is not None and cancel_event.is_set():
            raise LLMCancelled()
        try:
            raw, _ms, _tokens, _finish = await self._generate_once(
                plan_messages(user_text),
                0.5,
                cancel_event,
                None,
                n_predict=180,
                top_k=40,
            )
        except LLMCancelled:
            raise
        except Exception as exc:
            log.warning("private plan generation failed; continuing without thought: %s", exc)
            return ""
        return _sanitize_plan(raw)

    async def _generate_once(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        cancel_event: Optional[threading.Event],
        on_token: Optional[Callable[[str], None]],
        grammar: Optional[str] = None,
        n_predict: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[str, Optional[float], Optional[int], Optional[str]]:
        """One streaming chat completion via llama-server's OpenAI-compatible API.

        The server renders the model's own chat template (for example Qwen3.5)
        and disables native thinking; ``grammar`` is accepted only for
        backwards compatibility with old callers and is ignored.
        """
        s = self.settings
        payload = {
            "model": "hika-brain",
            "messages": messages,
            "max_tokens": int(n_predict if n_predict is not None else s.llm_n_predict),
            "temperature": float(temperature),
            "top_p": float(s.llm_top_p),
            "top_k": int(top_k if top_k is not None else s.llm_top_k),
            "min_p": float(s.llm_min_p),
            "repeat_penalty": float(s.llm_repeat_penalty),
            "repeat_last_n": int(getattr(s, "llm_repeat_last_n", 128)),
            "typical_p": float(getattr(s, "llm_typical_p", 1.0)),
            "xtc_probability": float(getattr(s, "llm_xtc_probability", 0.0)),
            "xtc_threshold": float(getattr(s, "llm_xtc_threshold", 0.1)),
            "frequency_penalty": float(getattr(s, "llm_frequency_penalty", 0.0)),
            "presence_penalty": float(getattr(s, "llm_presence_penalty", 0.0)),
            "dry_multiplier": float(getattr(s, "llm_dry_multiplier", 0.0)),
            "dry_base": float(getattr(s, "llm_dry_base", 1.75)),
            "dry_allowed_length": int(getattr(s, "llm_dry_allowed_length", 2)),
            "dry_penalty_last_n": int(getattr(s, "llm_dry_penalty_last_n", 512)),
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": bool(getattr(s, "llm_enable_thinking", False))},
        }
        seed = int(getattr(s, "llm_seed", -1))
        if seed >= 0:
            payload["seed"] = seed
        url = s.llm_base_url + "/v1/chat/completions"
        t0 = time.perf_counter()
        raw = ""
        first_reply_ms: Optional[float] = None
        tokens_predicted: Optional[int] = None
        finish_reason: Optional[str] = None

        timeout = httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code != 200:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        raise LLMError(f"llama-server returned HTTP {resp.status_code}: {body[:400]}")
                    async for line in resp.aiter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            raise LLMCancelled()
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        usage = obj.get("usage") or {}
                        if usage.get("completion_tokens") is not None:
                            tokens_predicted = int(usage["completion_tokens"])
                        for ch in obj.get("choices") or []:
                            delta = ch.get("delta") or {}
                            piece = delta.get("content") or ""
                            if piece:
                                raw += piece
                                if first_reply_ms is None and raw.strip():
                                    first_reply_ms = (time.perf_counter() - t0) * 1000.0
                                if on_token is not None:
                                    try:
                                        on_token(piece)
                                    except Exception:
                                        pass
                            if ch.get("finish_reason"):
                                finish_reason = str(ch["finish_reason"])
        except LLMCancelled:
            raise
        except LLMError:
            raise
        except httpx.HTTPError as exc:
            raise LLMError(f"could not reach llama-server at {url}: {exc}") from exc
        return raw, first_reply_ms, tokens_predicted, finish_reason

    @staticmethod
    def _split_reply_sentences(reply: str) -> List[str]:
        parts = [p.strip() for p in re.findall(r"[^.!?]+[.!?]+|[^.!?]+$", reply or "") if p.strip()]
        return parts or ([reply.strip()] if (reply or "").strip() else [])

    def _candidate_offsets(self, *, recall_mode: bool = False) -> Tuple[float, ...]:
        if recall_mode:
            return (0.0,)
        n = max(1, min(5, int(getattr(self.settings, "llm_candidates", 1) or 1)))
        step = max(0.0, float(getattr(self.settings, "llm_candidate_temp_step", 0.06) or 0.0))
        return tuple(round(i * step, 3) for i in range(n))

    async def _draw_candidates(
        self,
        *,
        messages: List[Dict[str, str]],
        base_temp: float,
        offsets: Tuple[float, ...],
        cancel_event: Optional[threading.Event],
        grammar: Optional[str],
        context: str,
        context_bonus: str,
        user_text: str,
        recent_assistants: List[str],
    ) -> Tuple[List[dict], str]:
        """Draw ``len(offsets)`` replies; clean + validate each."""
        cands: List[dict] = []
        last_raw = ""
        for off in offsets:
            raw_i, first_i, tokens_i, finish_i = await self._generate_once(
                messages, base_temp + off, cancel_event, None, grammar
            )
            if cancel_event is not None and cancel_event.is_set():
                raise LLMCancelled()
            last_raw = raw_i
            clean_i, _thought, info_i = parse_raw_response(raw_i, context_text=context)
            if not clean_i:
                continue
            tag = str(info_i.get("tag") or "")
            reject_reason = ""
            if not _reply_is_conversational(clean_i, user_text, context):
                reject_reason = "unusable"
            elif not tag:
                reject_reason = "missing_tag"
            elif _HIKASHA_THIRD_PERSON_RE.search(clean_i):
                reject_reason = "third_person"
            elif _reply_is_incoherent(clean_i, user_text, context):
                reject_reason = "incoherent"
            elif _reply_is_repetitive(clean_i, recent_assistants, user_text):
                reject_reason = "repetitive"
            valid = not reject_reason
            cands.append(
                {
                    "reply": clean_i,
                    "raw": raw_i,
                    "first_reply_ms": first_i,
                    "tokens_predicted": tokens_i,
                    "finish_reason": finish_i,
                    "info": info_i,
                    "tag": tag,
                    "valid": valid,
                    "reject_reason": reject_reason,
                }
            )
        return cands, last_raw

    @staticmethod
    def _best_candidate(
        cands: List[dict], user_text: str, recall_mode: bool, context_text: str = ""
    ) -> Optional[dict]:
        """Return the first valid candidate (or None if all were rejected)."""
        for c in cands:
            reply = c.get("reply")
            if not reply or c.get("valid") is False:
                continue
            if not _reply_is_conversational(reply, user_text, context_text):
                continue
            if not c.get("tag"):
                continue
            if not recall_mode and _HIKASHA_THIRD_PERSON_RE.search(reply):
                continue
            if _reply_is_incoherent(reply, user_text, context_text):
                continue
            return c
        return None

    def _finish_result(
        self,
        *,
        reply: str,
        thought: str,
        raw: str,
        t_start: float,
        first_reply_ms: Optional[float],
        tokens_predicted: Optional[int],
        finish_reason: Optional[str],
        attempts: int,
        info: dict,
        fallback_used: bool,
        speech_tag: str,
        on_style: Optional[Callable[[str], None]],
    ) -> LLMResult:
        self._recent_tags.append(speech_tag)
        if on_style is not None:
            try:
                on_style(speech_tag)
            except Exception:
                log.exception("on_style callback failed")
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        if info.get("dropped_sentences"):
            log.info(
                "reply cleanup dropped %d degenerate sentence(s) (reply_chars=%d)",
                info["dropped_sentences"],
                len(reply),
            )
        return LLMResult(
            reply=reply,
            thought=thought,
            raw=raw,
            elapsed_ms=elapsed_ms,
            first_reply_ms=first_reply_ms,
            tokens_predicted=tokens_predicted,
            finish_reason=finish_reason,
            attempts=attempts,
            dropped_sentences=int(info.get("dropped_sentences", 0)),
            fallback_used=fallback_used,
            speech_tag=speech_tag,
        )

    def _self_review_enabled(self) -> bool:
        return bool(getattr(self.settings, "llm_self_review", True))

    def _topic_guard_enabled(self) -> bool:
        return (
            bool(getattr(self.settings, "llm_topic_guard", True))
            and self._embedder is not None
            and bool(getattr(self._embedder, "available", False))
        )

    def _embed_for_topic(self, text: str) -> Optional[np.ndarray]:
        """Normalized CPU embedding for topic-drift checks (cached, best-effort)."""
        t = (text or "").strip()
        if not t:
            return None
        cached = self._embed_cache.get(t)
        if cached is not None:
            return cached
        try:
            vec = self._embedder.embed_query(t[:600])
        except Exception:
            vec = None
        if vec is None:
            return None
        try:
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if arr.shape != (384,):
            return None
        norm = float(np.linalg.norm(arr))
        if norm <= 0:
            return None
        arr = arr / norm
        if len(self._embed_cache) >= 256:
            self._embed_cache.clear()
        self._embed_cache[t] = arr
        return arr

    def _topic_guard_prepare(
        self,
        history: List[Dict[str, str]],
        user_text: str,
        recall_mode: bool,
        direct_note: str,
    ) -> Optional[dict]:
        """Pre-embed the latest user message + up to 4 recent user messages."""
        if recall_mode or (direct_note or "").strip() or not self._topic_guard_enabled():
            return None
        latest_text = (user_text or "").strip()
        if len(re.findall(r"[A-Za-z']+", latest_text)) < 2:
            return None
        latest_vec = self._embed_for_topic(latest_text)
        if latest_vec is None:
            return None
        prev: List[Tuple[str, np.ndarray]] = []
        seen = {latest_text.lower()}
        for m in reversed(history or []):
            if m.get("role") != "user":
                continue
            t = str(m.get("content") or "").strip()
            if not t or t.lower() in seen:
                continue
            if len(re.findall(r"[A-Za-z']+", t)) < 3:
                continue
            vec = self._embed_for_topic(t)
            if vec is None:
                continue
            seen.add(t.lower())
            prev.append((t, vec))
            if len(prev) >= 4:
                break
        if not prev:
            return None
        return {"latest_text": latest_text, "latest_vec": latest_vec, "prev": prev}

    def _topic_drift_reason(self, reply: str, ctx: Optional[dict]) -> str:
        """Return the earlier user message a reply drifted toward, or ''."""
        if not ctx:
            return ""
        rvec = self._embed_for_topic(reply)
        if rvec is None:
            return ""
        sim_latest = float(np.dot(rvec, ctx["latest_vec"]))
        best_prev = None
        best_sim = -1.0
        for t, v in ctx["prev"]:
            s = float(np.dot(rvec, v))
            if s > best_sim:
                best_sim = s
                best_prev = t
        if best_prev is None:
            return ""
        if best_sim >= 0.42 and best_sim >= sim_latest + 0.12:
            log.info(
                "topic drift detected: sim_latest=%.2f sim_prev=%.2f prev=%r reply=%r",
                sim_latest,
                best_sim,
                best_prev[:80],
                (reply or "")[:90],
            )
            return best_prev
        return ""

    async def _review_candidate(
        self,
        user_text: str,
        reply: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        reference: str = "",
    ) -> Tuple[str, str]:
        """LLM rubric check of one draft reply; returns (kind, detail) with kind ok/mock/offtopic/fix."""
        if not self._self_review_enabled():
            return "ok", ""
        text = (user_text or "").strip()
        draft = (reply or "").strip()
        if not text or not draft:
            return "ok", ""
        lines = [f"Hikasha's latest message: {text[:600]}"]
        ref = (reference or "").strip()
        if ref:
            lines.append(f"Verified note available to Sara: {ref[:900]}")
        lines.append(f"Sara's draft reply: {draft[:600]}")
        messages = [
            {"role": "system", "content": _REVIEW_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ]
        try:
            raw, _first, _tokens, _finish = await self._generate_once(
                messages,
                0.0,
                cancel_event,
                None,
                n_predict=max(24, int(getattr(self.settings, "llm_review_max_tokens", 80) or 80)),
                top_k=20,
            )
        except LLMCancelled:
            raise
        except Exception as exc:
            log.debug("self-review call failed; accepting draft: %s", exc)
            return "ok", ""
        return _parse_review_verdict(raw)

    async def _draw_with_retries(
        self,
        *,
        history: List[Dict[str, str]],
        user_text: str,
        memory_context: str,
        recall_mode: bool,
        thinking: bool,
        base_messages: List[Dict[str, str]],
        base_temp: float,
        offsets: Tuple[float, ...],
        cancel_event: Optional[threading.Event],
        grammar: Optional[str],
        context: str,
        context_bonus: str,
        recent_assistants: List[str],
        situation_directive: str = "",
        direct_note: str = "",
    ) -> Tuple[Optional[dict], str, int]:
        """Run up to three LLM attempts; returns (best candidate, last raw, attempts)."""
        best: Optional[dict] = None
        last_raw = ""
        attempt = 0
        soft_best: Optional[dict] = None
        feedback_for_retry = ""
        review_ref = (direct_note or memory_context or "").strip()
        topic_ctx = self._topic_guard_prepare(history, user_text, recall_mode, direct_note)
        for attempt in range(1, 4):
            if cancel_event is not None and cancel_event.is_set():
                raise LLMCancelled()
            if attempt == 1:
                attempt_messages = base_messages
                retry_add = 0.0
            else:
                retry_hint = _retry_hint(user_text, history)
                if feedback_for_retry:
                    retry_hint = retry_hint + "\n" + feedback_for_retry
                retry_extra = (situation_directive + "\n" + retry_hint).strip() if situation_directive else retry_hint
                attempt_messages = self.build_messages(
                    history,
                    user_text,
                    memory_context=memory_context,
                    recall=recall_mode,
                    thinking=thinking,
                    extra_directive=retry_extra,
                    direct_note=direct_note,
                )
                retry_add = 0.06 * (attempt - 1)
                feedback_for_retry = ""
            cands, last_raw = await self._draw_candidates(
                messages=attempt_messages,
                base_temp=base_temp + retry_add,
                offsets=offsets,
                cancel_event=cancel_event,
                grammar=grammar,
                context=context,
                context_bonus=context_bonus,
                user_text=user_text,
                recent_assistants=recent_assistants,
            )
            best = self._best_candidate(cands, user_text, recall_mode, context_text=context)
            review_rejected = False
            if best is not None and self._self_review_enabled():
                verdict, detail = await self._review_candidate(
                    user_text,
                    best.get("reply") or "",
                    cancel_event=cancel_event,
                    reference=review_ref,
                )
                if verdict != "ok":
                    review_rejected = True
                    if verdict == "mock":
                        review_feedback = (
                            "Hikasha's latest message is genuinely serious or sad, and your previous draft mocked or "
                            "belittled him. Rewrite it: drop the insults and sarcasm completely, be blunt, honest and "
                            "on his side (not sweet), and ask what's going on."
                        )
                    elif verdict == "offtopic":
                        latest_snip = (user_text or "").strip()[:180]
                        review_feedback = (
                            "Your previous draft responded to an earlier or different topic, or ignored Hikasha's "
                            f"latest message. Reply ONLY to his latest message (\"{latest_snip}\"): answer his question "
                            "or react to what he just said directly, and do not bring up older topics unless he just "
                            "mentioned them."
                        )
                    else:
                        review_feedback = detail or "The draft failed the quality review; rewrite it fresh."
                    feedback_for_retry = (
                        "Reviewer feedback on your previous draft (fix this in the new reply): " + review_feedback
                    )
                    log.warning(
                        "Sara self-review rejected attempt %d draft (%s%s); draft=%r",
                        attempt,
                        verdict,
                        f": {detail[:120]}" if detail else "",
                        str(best.get("reply") or "")[:160],
                    )
                    soft_best = dict(best)
                    soft_best["reject_reason"] = "review"
                    best = None
            topic_rejected = False
            if best is not None and topic_ctx is not None:
                drifted_from = self._topic_drift_reason(best.get("reply") or "", topic_ctx)
                if drifted_from:
                    topic_rejected = True
                    latest_snip = str(topic_ctx.get("latest_text") or "")[:180]
                    feedback_for_retry = (
                        "Your previous draft drifted to an earlier topic instead of answering Hikasha's latest "
                        f"message. Reply ONLY to his latest message (\"{latest_snip}\") and do not bring up older "
                        "topics unless he just mentioned them."
                    )
                    log.warning(
                        "Sara topic-drift rejected attempt %d draft (closer to earlier message %r); draft=%r",
                        attempt,
                        drifted_from[:100],
                        str(best.get("reply") or "")[:160],
                    )
                    soft_best = dict(best)
                    soft_best["reject_reason"] = "topic_drift"
                    best = None
            if best is not None:
                break
            # Keep the LLM's own reply as a soft last resort when it only failed
            # a style check (slightly long / repeated wording), the self-review
            # rubric or the topic-drift guard - never replace it with a
            # predefined template, and never accept role/tag/safety failures.
            for c in cands:
                if (
                    c.get("valid") is False
                    and c.get("reject_reason") in ("incoherent", "repetitive")
                    and c.get("tag")
                    and _reply_is_conversational(c.get("reply") or "", user_text, context)
                    and (recall_mode or not _HIKASHA_THIRD_PERSON_RE.search(c.get("reply") or ""))
                ):
                    if soft_best is None or (
                        soft_best.get("reject_reason") not in ("review", "topic_drift")
                        and c.get("reject_reason") == "incoherent"
                    ):
                        soft_best = c
                    break
            reasons = [c.get("reject_reason") or "other" for c in cands] or ["empty"]
            if review_rejected:
                reasons.append("self_review")
            if topic_rejected:
                reasons.append("topic_drift")
            log.warning(
                "Sara attempt %d produced no usable candidate (reasons=%s, raw_chars=%d, raw=%r); retrying",
                attempt,
                ",".join(reasons),
                len(last_raw),
                last_raw[:160],
            )
        if best is None and soft_best is not None:
            log.warning("Using the LLM's soft-rejected reply after retries (reason=%s)", soft_best.get("reject_reason"))
            best = soft_best
        return best, last_raw, attempt

    async def _generate_streaming(
        self,
        *,
        history: List[Dict[str, str]],
        user_text: str,
        cancel_event: Optional[threading.Event],
        on_sentence: Callable[[str], None],
        on_style: Optional[Callable[[str], None]],
        memory_context: str,
        recall_mode: bool,
        thinking: bool,
        base_messages: List[Dict[str, str]],
        context: str,
        context_bonus: str,
        recent_assistants: List[str],
        base_temp: float,
        grammar: Optional[str],
        t_start: float,
        thought: str,
        situation_directive: str = "",
        direct_note: str = "",
    ) -> LLMResult:
        offsets = self._candidate_offsets(recall_mode=recall_mode)
        best, raw, attempt = await self._draw_with_retries(
            history=history,
            user_text=user_text,
            memory_context=memory_context,
            recall_mode=recall_mode,
            thinking=thinking,
            base_messages=base_messages,
            base_temp=base_temp,
            offsets=offsets,
            cancel_event=cancel_event,
            grammar=grammar,
            context=context,
            context_bonus=context_bonus,
            recent_assistants=recent_assistants,
            situation_directive=situation_directive,
            direct_note=direct_note,
        )
        if best is None:
            raise LLMError("Sara could not produce a usable tagged reply after retries")
        reply = best["reply"]
        raw = best["raw"]
        info = best["info"]
        speech_tag = best["tag"]
        first_reply_ms = best["first_reply_ms"]
        tokens_predicted = best["tokens_predicted"]
        finish_reason = best["finish_reason"]
        fallback_used = False

        first_sentence_ms: Optional[float] = None
        emitted: List[str] = []
        for sentence in self._split_reply_sentences(reply):
            if cancel_event is not None and cancel_event.is_set():
                raise LLMCancelled()
            if first_sentence_ms is None:
                first_sentence_ms = (time.perf_counter() - t_start) * 1000.0
            try:
                on_sentence(sentence)
            except Exception:
                log.exception("on_sentence callback failed")
            emitted.append(sentence)
        if emitted:
            reply = _finalize_reply(emitted)

        result = self._finish_result(
            reply=reply,
            thought=thought,
            raw=raw,
            t_start=t_start,
            first_reply_ms=first_reply_ms,
            tokens_predicted=tokens_predicted,
            finish_reason=finish_reason,
            attempts=attempt,
            info=info,
            fallback_used=fallback_used,
            speech_tag=speech_tag,
            on_style=on_style,
        )
        result.streamed = bool(emitted)
        result.first_sentence_ms = first_sentence_ms
        return result

    async def generate(
        self,
        history: List[Dict[str, str]],
        user_text: str,
        cancel_event: Optional[threading.Event] = None,
        on_token: Optional[Callable[[str], None]] = None,
        memory_context: str = "",
        recall_mode: bool = False,
        thinking: bool = False,
        on_sentence: Optional[Callable[[str], None]] = None,
        on_style: Optional[Callable[[str], None]] = None,
        direct_note: str = "",
    ) -> LLMResult:
        """Generate a cleaned Sara reply (plain text; leading emotion tag chosen by the LLM)."""
        situation_directive = self._FOCUS_DIRECTIVE if (user_text or "").strip() else ""
        base_messages = self.build_messages(
            history,
            user_text,
            memory_context=memory_context,
            recall=recall_mode,
            thinking=thinking,
            extra_directive=situation_directive,
            direct_note=direct_note,
        )
        context = " ".join(m["content"] for m in base_messages if m["role"] == "user")
        if memory_context:
            context = context + " " + memory_context
        if direct_note:
            context = context + " " + direct_note
        context_bonus = memory_context or direct_note or ""
        recent_assistants = [
            str(m.get("content", ""))
            for m in history
            if m.get("role") == "assistant" and m.get("content")
        ][-30:]
        self.request_count += 1
        t_start = time.perf_counter()

        if recall_mode:
            base_temp = min(0.45, float(self.settings.llm_temperature_memory))
        else:
            base_temp = float(self.settings.llm_temperature_memory if memory_context else self.settings.llm_temperature)
        thought = ""
        if thinking:
            thought = await self._generate_plan(user_text, cancel_event)

        if on_sentence is not None:
            return await self._generate_streaming(
                history=history,
                user_text=user_text,
                cancel_event=cancel_event,
                on_sentence=on_sentence,
                on_style=on_style,
                memory_context=memory_context,
                recall_mode=recall_mode,
                thinking=thinking,
                base_messages=base_messages,
                context=context,
                context_bonus=context_bonus,
                recent_assistants=recent_assistants,
                base_temp=base_temp,
                grammar=None,
                t_start=t_start,
                thought=thought,
                situation_directive=situation_directive,
                direct_note=direct_note,
            )

        offsets = self._candidate_offsets(recall_mode=recall_mode)
        best, raw, attempt = await self._draw_with_retries(
            history=history,
            user_text=user_text,
            memory_context=memory_context,
            recall_mode=recall_mode,
            thinking=thinking,
            base_messages=base_messages,
            base_temp=base_temp,
            offsets=offsets,
            cancel_event=cancel_event,
            grammar=None,
            context=context,
            context_bonus=context_bonus,
            recent_assistants=recent_assistants,
            situation_directive=situation_directive,
            direct_note=direct_note,
        )
        if best is None:
            raise LLMError("Sara could not produce a usable tagged reply after retries")
        reply = best["reply"]
        raw = best["raw"]
        info = best["info"]
        speech_tag = best["tag"]
        first_reply_ms = best["first_reply_ms"]
        tokens_predicted = best["tokens_predicted"]
        finish_reason = best["finish_reason"]
        fallback_used = False
        if on_token is not None:
            try:
                on_token(reply)
            except Exception:
                pass
        return self._finish_result(
            reply=reply,
            thought=thought,
            raw=raw,
            t_start=t_start,
            first_reply_ms=first_reply_ms,
            tokens_predicted=tokens_predicted,
            finish_reason=finish_reason,
            attempts=attempt,
            info=info,
            fallback_used=fallback_used,
            speech_tag=speech_tag,
            on_style=on_style,
        )

    def status_dict(self) -> dict:
        return {
            "base_url": self.settings.llm_base_url,
            "model": str(self.settings.llm_model_path),
            "dtype": "Q4_K_M (GGUF - Qwen3.5-4B base - Sara brain)",
            "fewshot_examples": len(FEWSHOT_EXAMPLES),
            "fewshot_enabled": int(getattr(self.settings, "llm_fewshot_examples", 0) or 0),
            "self_review": self._self_review_enabled(),
            "topic_guard": self._topic_guard_enabled(),
            "candidates_per_turn": len(self._candidate_offsets()),
            "temperature": self.settings.llm_temperature,
            "sampling": {
                "temperature_memory": self.settings.llm_temperature_memory,
                "candidate_temp_step": float(getattr(self.settings, "llm_candidate_temp_step", 0.06)),
                "top_p": self.settings.llm_top_p,
                "top_k": self.settings.llm_top_k,
                "min_p": self.settings.llm_min_p,
                "repeat_penalty": self.settings.llm_repeat_penalty,
                "repeat_last_n": int(getattr(self.settings, "llm_repeat_last_n", 128)),
                "frequency_penalty": float(getattr(self.settings, "llm_frequency_penalty", 0.0)),
                "presence_penalty": float(getattr(self.settings, "llm_presence_penalty", 0.0)),
                "dry_multiplier": float(getattr(self.settings, "llm_dry_multiplier", 0.0)),
                "dry_base": float(getattr(self.settings, "llm_dry_base", 1.75)),
                "dry_allowed_length": int(getattr(self.settings, "llm_dry_allowed_length", 2)),
                "dry_penalty_last_n": int(getattr(self.settings, "llm_dry_penalty_last_n", 512)),
                "n_predict": self.settings.llm_n_predict,
            },
            "history_max_messages": self.settings.llm_max_history_messages,
            "history_max_chars": self.settings.llm_max_history_chars,
            "persona_file": str(self._persona_path) if self._persona_path else None,
            "recent_tags": list(self._recent_tags),
            "requests": self.request_count,
        }


__all__ = ["LLMError", "LLMCancelled", "LLMResult", "HikaBrain"]
