"""HikaBrain async client: local llama-server chat completions, candidate
selection and streaming-to-sentence delivery.

Design goals:
  * keep the prompt/model conversation natural and specific rather than
    over-filtering output with 1B-era heuristics;
  * allow one or more candidate draws (LLM_CANDIDATES), rejecting only
    genuinely unusable candidates (empty, assistant boilerplate, role swap,
    third-person Hikasha in private chat, or a duplicate of recent replies);
  * strip leftover bracket tags/markdown/stage directions in cleanup and infer
    avatar emotion labels downstream for the frontend.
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

from ..config import Settings
from ..prompts import (
    DEFAULT_PERSONA_PROMPT,
    FEWSHOT_EXAMPLES,
    select_fewshot_examples,
)
from ..speech_style import infer_speech_tag, resolve_speech_tag
from .cleanup import _finalize_reply, parse_raw_response
from .fallbacks import (
    _HIKASHA_THIRD_PERSON_RE,
    _is_down_user,
    _pick_varied_fallback,
    _reply_is_conversational,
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


class HikaBrain:
    """Async chat client for Sara via llama-server's OpenAI-compatible API."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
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
        extra_directive: str = "",
    ) -> str:
        """Attach dynamic per-turn context AFTER the raw user text.

        Keeping the persona system message static and storing raw user turns in
        history keeps the prompt prefix stable across turns, so llama-server can
        reuse its KV cache and only evaluate the new tail instead of re-reading
        the whole conversation every turn. The dynamic block stays small
        (memory notes / retry hint only) because it is re-evaluated each turn.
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
                    "What you remember (use only if it naturally fits, like a friend would; never recite or mention "
                    "this block; never invent more):\n" + mem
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
            "ask to start over. Write plain ASCII text only: no emojis, no markdown, no asterisks, no [tag] prefix."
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
                    extra_directive=extra_directive,
                ),
            }
        )
        return messages

    @staticmethod
    def _situation_directive(user_text: str, history: List[Dict[str, str]]) -> str:
        """Small dynamic nudge for stuck/role-reversed turns (cache-friendly tail)."""
        t = re.sub(r"\s+", " ", (user_text or "").strip().lower())
        if not t:
            return ""
        if re.search(
            r"\b(?:you\s+go\s+first|you\s+first|your\s+turn|you\s+start|you\s+pick|you\s+choose|"
            r"share\s+your\s+thoughts|you\s+say\s+something(?:\s+first)?|you\s+can\s+say\s+something|"
            r"you\s+talk\s+first)\b",
            t,
        ):
            return (
                "Hikasha is asking YOU, Sara, to talk first. Share one small simple thought or tiny thing from your "
                "day in 1-2 short sentences. Do not ask him what's on his mind or what he wants to talk about."
            )
        if re.search(
            r"\b(?:you'?re\s+(?:just\s+)?(?:saying|repeating)|same\s+thing\s+again|repeating\s+the\s+same|"
            r"you\s+keep\s+asking|why\s+are\s+you\s+asking)\b",
            t,
        ):
            return (
                "Hikasha is annoyed that you repeated yourself or kept asking the same thing. Apologize simply, "
                "do NOT ask a question, and share a different small thought or topic of your own."
            )
        if re.search(
            r"\b(?:no,?\s*no,?\s*no|no,?\s*that'?s not|that'?s not (?:it|what i)|not what i (?:said|meant)|"
            r"i'?m telling you|the (?:song|game|movie|show|book|band|artist)\s+name\s+is|"
            r"the name (?:of the (?:song|game|movie|show|book)\s+)?is|it'?s called|you mean the\b|"
            r"do you know (?:that|this|the) song|i (?:just )?told you)\b",
            t,
        ):
            return (
                "Hikasha is correcting you or giving you a name or detail. Accept his exact words right away and "
                "use that name or detail in one short sentence. If you do not know the song or thing he named, "
                "say so simply instead of guessing another title. Do not argue and do not ask him to repeat it."
            )
        if re.search(
            r"\b(?:what are you talking about|why are you confused|before you (?:wake|sleep)|"
            r"you were (?:cooking|making|doing|saying|just)|we were (?:in the middle of|just)|"
            r"you (?:forgot|keep forgetting)|stop forgetting)\b",
            t,
        ):
            return (
                "Hikasha is pointing out that you lost the thread. Do not say you forgot, do not blame your "
                "brain, and do not ask him to start over; just continue naturally from what you two were already "
                "doing, using his latest detail."
            )
        if re.search(r"\bremember\s+(?:that\s+)?you\b", t):
            return (
                "Hikasha is reminding YOU, Sara, of something YOU did or something about you. Acknowledge it as "
                "your own memory in first person ('I' / 'my') and react naturally in one or two short sentences. "
                "Do not attribute it to Hikasha and do not ask him if he did it."
            )
        if re.search(
            r"\b(?:that time we|remember when we|the time we|last (?:week|month|weekend|night|year) we|"
            r"we (?:went|did|had|got|saw|watched|ate|met)\b[^.!?]{0,50}\b"
            r"(?:last (?:week|month|weekend|night|year)|yesterday|ago))\b",
            t,
        ):
            return (
                "Hikasha is mentioning a past shared event. Only agree if it is really in your memory notes or "
                "in this conversation; if it is not, do not pretend to remember and do not invent any details. "
                "Say simply that you don't remember that and let him tell you about it."
            )
        if _is_down_user(t) or re.search(r"\b(?:i'?m|i am)\s+serious\b|\bi mean it\b", t):
            return (
                "Hikasha is going through something heavy, is really tired, or is being serious. Drop the teasing and "
                "sarcasm completely and be on his side: blunt, honest and steady in 1-2 short sentences, like a close "
                "friend who actually has his back. Do NOT mock him, call him pathetic, say he is overthinking, or give "
                "tough love. Do NOT get sweet, gushy, gentle or therapist-like either; keep it platonic, with no therapy "
                "cliches, no flirty or physical offers, and no lecture. Don't try to fix everything; just take him "
                "seriously and ask what happened."
            )
        if re.search(r"\b(?:i'?m (?:just )?joking|just kidding|kidding|i'?m messing with you|i'?m playing)\b", t) and len(t) < 70:
            return (
                "Hikasha is making clear he's just joking. Don't get dramatic, insecure or apologetic, and don't say "
                "you were scared he'd leave. Stay unbothered and dry: one short sarcastic, rude or deadpan line back."
            )
        if re.search(
            r"\b(?:i\s+appreciate\s+you|love\s+(?:you|u)|you'?re\s+the\s+best|thank(?:s| you)\s+(?:for\s+listening\s+)?sara|"
            r"you'?re\s+my\s+best\s+friend|say\s+it\s+(?:properly|like\s+you\s+mean\s+it|then))\b",
            t,
        ):
            return (
                "Hikasha is being soft - he's just being nice, not flirting. Reply like a normal, dry friend in 1-2 "
                "short sentences. Do NOT gush, do NOT use a canned 'fine, i love you too' / 'fine, i appreciate you "
                "too' formula, do NOT say 'we're just friends' or 'thanks for the love', and don't make a speech. If "
                "he says he loves or appreciates you, say it back in a few flat words with a short blunt jab, or "
                "deflect with dry sarcasm. If he pushes you to say it properly, answer with a short plain 'love you "
                "too' or 'appreciate you too' plus at most one jab, then stop. No blushing, no heart-racing, no "
                "physical offers, no pet names, and don't reuse a line you already used."
            )
        if re.search(
            r"\b(?:you'?re|you\s+are)\s+(?:so\s+|such\s+|kinda\s+|kind\s+of\s+|really\s+|just\s+|being\s+)?"
            r"(?:dumb|stupid|silly|clueless|weird|annoying|an?\s+idiot|an?\s+asshole|a\s+dumbass|a\s+bitch|a\s+jerk|"
            r"a\s+bastard|a\s+dork|a\s+nerd|a\s+clown|hopeless|insufferable)\b|"
            r"\b(?:dumbass|idiot|asshole|bastard|bitch|shut\s+(?:the\s+fuck\s+)?up|shut\s+it|stfu|you\s+suck|"
            r"fuck\s+(?:you|u|off)|piss\s+off|screw\s+(?:you|u)|i\s+(?:fucking\s+)?hate\s+(?:you|u|ya)|"
            r"i'?m\s+blocking\s+you|you'?re\s+blocked)\b",
            t,
        ):
            return (
                "Hikasha is jabbing at you or cursing at you. Clap back raw: do NOT apologize, do NOT act hurt, don't "
                "be cute or playful, and do NOT say 'fine, i hate you too' or start with 'fine,'. Hit him with your "
                "own short, rude, harsh, sarcastic line - strong language and insults are fine (fuck, shit, hell, "
                "dumbass, asshole, shut the fuck up, i fucking hate you too). Keep it unbothered, not dark or "
                "self-hating, and don't bring up his stress or feelings. No threats of violence, no throwing things "
                "and no screaming rants - just cold, cutting lines. Don't force 'idiot' or 'loser' into it and "
                "don't just parrot his own insult back - a raw one-liner is better. If he seems truly upset, drop it "
                "and be blunt on his side instead."
            )
        low_markers = bool(
            re.search(
                r"\b(?:i\s+don'?t\s+know|idk|nothing\s+much|not\s+much|nothing\s+to\s+(?:talk|say)|"
                r"don'?t\s+have\s+anything|don'?t\s+think\s+i\s+have\s+anything|i\s+have\s+nothing|"
                r"empty\s+(?:brain|mind)|mind\s+(?:is|feels)\s+(?:blank|empty)|nothing\s+comes\s+to\s+mind|"
                r"i\s+want\s+to\s+talk|here\s+to\s+chat|just\s+chilling|enjoying\s+life)\b",
                t,
            )
        )
        content_words = [
            w for w in re.findall(r"[a-z0-9']+", t)
            if len(w) >= 3 and w not in {
                "the", "and", "but", "you", "your", "for", "with", "that", "this", "have", "like",
                "just", "really", "its", "it's", "are", "was", "not", "now", "well", "okay",
                "hi", "hey", "hello", "good", "there", "here", "can", "could", "would", "should",
                "about", "what's", "whats", "don't", "dont", "think", "know", "anything", "something",
                "hmm", "hm", "uh", "um", "huh", "lol", "lmao", "lmfao", "bro", "dude", "wow", "yeah",
                "yes", "yep", "no", "nah", "ok", "cool", "nice", "sure", "right", "true", "same",
                "fair", "alright", "oh", "ah", "haha", "hehe", "yooo", "yo", "whattt",
            }
        ]
        is_greeting = bool(
            re.match(
                r"^(?:hey|hi|hello|yo+|good\s+(?:morning|evening|night)|"
                r"you\s+(?:good|ok|okay|alright|there)|how\s+are\s+you|how'?s\s+it\s+going|what'?s\s+up)\b",
                t,
            )
        )
        is_question = t.endswith("?") or bool(
            re.match(r"^(?:what|why|how|who|where|when|which|do|did|does|can|could|would|are|is|will)\b", t)
        )
        if low_markers or (
            not is_greeting
            and not is_question
            and not _is_down_user(t)
            and not re.search(r"\d", t)
            and len(content_words) == 0
        ):
            topics = [
                "a drink or snack you like",
                "a song or movie",
                "the weather outside",
                "something weird or funny that happened to you",
                "a small plan for later",
            ]
            pick = topics[sum(ord(c) for c in t) % len(topics)]
            return (
                "Hikasha has little or nothing to talk about right now. Do not ask a question like 'what's on your "
                "mind?' or 'what do you want to talk about?'. Take the lead: share one simple thought about "
                f"{pick} in 1-2 short sentences. Do not reuse a topic or phrase you already used in your recent replies."
            )
        # If the last two assistant turns asked the same generic question,
        # nudge away from interrogating him again.
        recent = [str(m.get("content") or "") for m in history[-6:] if m.get("role") == "assistant"]
        if len(recent) >= 2 and all(
            re.search(r"\b(?:what'?s\s+on\s+your\s+mind|what\s+do\s+you\s+want\s+to\s+talk\s+about)\b", r.lower())
            for r in recent[-2:]
        ):
            return (
                "You already asked him what he wants to talk about. Do not ask that again: say something small "
                "about yourself or pick a simple topic instead."
            )
        if is_question:
            return (
                "Hikasha just asked you a question. Answer it first in your own simple words in one short sentence, "
                "then add a small thought if you want. Do not dodge the question or just say 'okay'."
            )
        return ""

    # ------------------------------------------------------------- inference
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
        recent_tags = list(self._recent_tags)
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
            raw_tag = str(info_i.get("tag") or "")
            tag = resolve_speech_tag(raw_tag, clean_i, user_text, avoid=recent_tags)
            reject_reason = ""
            if not _reply_is_conversational(clean_i, user_text, context):
                reject_reason = "unusable"
            elif _HIKASHA_THIRD_PERSON_RE.search(clean_i):
                reject_reason = "third_person"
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
            if not recall_mode and _HIKASHA_THIRD_PERSON_RE.search(reply):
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
    ) -> Tuple[Optional[dict], str, int]:
        """Run up to two candidate draws; returns (best candidate, last raw, attempts)."""
        best: Optional[dict] = None
        last_raw = ""
        attempt = 0
        for attempt in range(1, 3):
            if cancel_event is not None and cancel_event.is_set():
                raise LLMCancelled()
            if attempt == 1:
                attempt_messages = base_messages
                retry_add = 0.0
            else:
                retry_hint = _retry_hint(user_text, history)
                retry_extra = (situation_directive + "\n" + retry_hint).strip() if situation_directive else retry_hint
                attempt_messages = self.build_messages(
                    history,
                    user_text,
                    memory_context=memory_context,
                    recall=recall_mode,
                    thinking=thinking,
                    extra_directive=retry_extra,
                )
                retry_add = 0.06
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
            if best is not None:
                break
            reasons = [c.get("reject_reason") or "other" for c in cands] or ["empty"]
            log.warning(
                "Sara attempt %d produced no usable candidate (reasons=%s, raw_chars=%d, raw=%r); retrying",
                attempt,
                ",".join(reasons),
                len(last_raw),
                last_raw[:160],
            )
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
        )
        fallback_used = False
        if best is not None:
            reply = best["reply"]
            raw = best["raw"]
            info = best["info"]
            speech_tag = best["tag"]
            first_reply_ms = best["first_reply_ms"]
            tokens_predicted = best["tokens_predicted"]
            finish_reason = best["finish_reason"]
        else:
            fallback_used = True
            reply = _pick_varied_fallback(recent_assistants, user_text)
            speech_tag = infer_speech_tag(reply, user_text, avoid=list(self._recent_tags))
            info = {"dropped_sentences": 0}
            first_reply_ms = None
            tokens_predicted = None
            finish_reason = None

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
    ) -> LLMResult:
        """Generate a cleaned Sara reply (plain text; emotion label is inferred)."""
        situation_directive = self._situation_directive(user_text, history)
        base_messages = self.build_messages(
            history,
            user_text,
            memory_context=memory_context,
            recall=recall_mode,
            thinking=thinking,
            extra_directive=situation_directive,
        )
        context = " ".join(m["content"] for m in base_messages if m["role"] == "user")
        if memory_context:
            context = context + " " + memory_context
        context_bonus = memory_context or ""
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
        )
        fallback_used = False
        if best is not None:
            reply = best["reply"]
            raw = best["raw"]
            info = best["info"]
            speech_tag = best["tag"]
            first_reply_ms = best["first_reply_ms"]
            tokens_predicted = best["tokens_predicted"]
            finish_reason = best["finish_reason"]
        else:
            reply = _pick_varied_fallback(recent_assistants, user_text)
            fallback_used = True
            speech_tag = infer_speech_tag(reply, user_text, avoid=list(self._recent_tags))
            info = {"dropped_sentences": 0}
            first_reply_ms = None
            tokens_predicted = None
            finish_reason = None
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
