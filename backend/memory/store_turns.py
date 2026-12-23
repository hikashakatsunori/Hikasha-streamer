"""Conversation turn / episode write mixin (extraction, RAM-only episodes, session counters)."""

from __future__ import annotations

import logging
import re
import time
from typing import List, Optional

from .constants import *  # noqa: F401,F403
from .extract import extract_fact_candidates
from .schema import DEFAULT_VIEWER_ID, sanitize_viewer_id
from .text import *  # noqa: F401,F403

log = logging.getLogger("hikasha.memory")


def _is_question_only(text: str) -> bool:
    """True when every sentence in ``text`` is a question (no declarative content)."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text or "") if p.strip()]
    if not parts:
        return False
    for part in parts:
        if part.endswith("?"):
            continue
        if re.match(
            r"^(?:do|does|did|am|is|are|was|were|can|could|would|will|should|shall|"
            r"have|has|had|what|who|whom|whose|where|when|which|why|how)\b",
            part,
            re.IGNORECASE,
        ):
            continue
        return False
    return True


_EPISODE_FILLER_WORDS = set(
    """a an the i im i'm me my you your u ur we us our is are was were be been being am do does did have has had
    can could would should will just so and or but if then that this it its to of in on at for with about from as
    not no yes yeah yep yup ok okay oh ah um uh hmm hm hey hi hello yo yoooo wow lol lmao haha thanks thank please
    really very kinda sorta like know think feel said say tell told well right sure cool nice same true fair
    enough maybe actually literally honestly anyway something anything nothing everything someone anyone everyone
    what who when where why how which remember recall remind forget forgot""".split()
)
_TRIVIAL_EPISODE_RE = re.compile(
    r"^(?:hey|hi|hello|yo+|sup|wow+|ok+|okay|yeah|yes|no|nah|hmm+|hm+|what|huh|lol|lmao|thanks?|thank you|"
    r"goodnight|good night|bye|love you|love u|are you (?:there|busy)|you there|what'?s up|whats up|how are you|"
    r"someone remember what|remember what|i don'?t know|i dont know|nothing|nothing\.? just thinking|"
    r"i'?m serious|im serious|really|true|right|sure|cool|nice|same|fair enough|good|fine|alright)[\s.!?,]*$",
    re.IGNORECASE,
)


_EPISODE_CONTENT_FILLER = _EPISODE_FILLER_WORDS | {
    "much", "here", "there", "really", "actually", "basically", "literally", "pretty", "guess",
    "kinda", "sorta", "doing", "gonna", "wanna", "got", "get", "getting", "go", "going",
}
_PERSONAL_MARKER_RE = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|im|my|me|mine|we|we're|our)\b", re.IGNORECASE)
_EPISODE_META_RE = re.compile(
    r"^(?:(?:what do you mean|what are you talking about|tell me more|you said|you're saying|you are saying|"
    r"that's what i said|you're just saying|i see what you mean|no,?\s*you said|but i didn'?t say|i didn'?t say|"
    r"why are you asking|i think you didn't get|now,?\s*share your thoughts|"
    r"share your thoughts|you go first|it seems like you|you're just saying the same|"
    r"i want to talk(?: though)?$|i don'?t know|i dont know|empty brain|"
    r"nothing much|same thing|you want me to|all right,?\s*finished|alright,?\s*finished)\b)",
    re.IGNORECASE,
)
# Caring instructions / requests aimed at Hika during roleplay ("be careful
# while cooking", "let me know when you're done") are not episodes about
# Hikasha's life and must not fill episodic memory.
_EPISODE_INSTRUCTION_RE = re.compile(
    r"\b(?:i\s+(?:don'?t|do not|didn'?t)\s+want\s+you\s+to|i\s+want\s+you\s+to|be\s+careful|"
    r"careful\s+not\s+to|make\s+sure\s+(?:to|you|not\s+to)|let\s+me\s+know|notify\s+me|"
    r"tell\s+me\s+when|watch\s+out|don'?t\s+(?:spill|forget|worry)|please\s+don'?t|"
    r"i\s+didn'?t\s+(?:say|ask|mean)|we were (?:in the middle of|just))\b",
    re.IGNORECASE,
)
_EPISODE_FEEL_RE = re.compile(
    r"\b(?:i feel|i felt|i'm feeling|i am feeling|i'm sad|i'm happy|i'm tired|i'm exhausted|"
    r"i'm stressed|i'm excited|i'm nervous|i'm worried|i'm upset|i'm angry|i'm scared|"
    r"i'm bored|i'm lonely|rough day|bad day|hard day|great day|good day|good news|bad news|"
    r"proud of|miss(?:ed)?\b)\b",
    re.IGNORECASE,
)
_EPISODE_EVENT_RE = re.compile(
    r"\b(?:tomorrow|tonight|next week|next month|this weekend|weekend|interview|exam|test|"
    r"presentation|appointment|trip|birthday|wedding|party|deadline|movie night|doctor|"
    r"visited|visiting|caught up with|got engaged|got a new job|got the job|quit)\b",
    re.IGNORECASE,
)
_EPISODE_ACTION_RE = re.compile(
    r"\b(?:went|got|made|finished|started|bought|tried|saw|watched|ate|cooked|baked|walked|"
    r"ran|played|read|met|called|visited|talked|worked|studied|learned|learnt|fixed|built|"
    r"cleaned|graduated|moved|traveled|travelled|slept|dreamed|dreamt|dumped|gave|asked|"
    r"cancelled|canceled|forgot|left|told|lives|works|making|cooking|baking|reading|playing|"
    r"watching|eating|studying|practicing|practising|training|planning|sent|broke|broken|"
    r"crashed|freezing|burned|dropped|lost|found|won|passed|failed|quit|joined|booked|"
    r"adopted|rescued|hung out|stayed up|woke up)\b",
    re.IGNORECASE,
)


def _episode_content_tokens(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9']+", (text or "").lower())
    return [w for w in words if len(w) >= 2 and w not in _EPISODE_FILLER_WORDS]


def _is_trivial_episode_text(text: str) -> bool:
    """True for greetings/acks/filler/empty questions not worth storing as a RAM episode."""
    s = _WS_RE.sub(" ", (text or "")).strip()
    if len(s) < 2:
        return True
    low = s.lower().strip(" .,!?;:")
    if _TRIVIAL_EPISODE_RE.fullmatch(low):
        return True
    if is_recall_question(s) and _is_question_only(s):
        return True
    if len(_episode_content_tokens(s)) < 2:
        return True
    return False


def _is_memoryworthy_episode(user_text: str, has_facts: bool = False) -> bool:
    """Selective episodic memory: store personal facts/stories/events, not small talk.

    Most conversation turns belong in the live history window only. Episodes
    are for things worth recalling later (personal info, plans, events,
    feelings with context, or stories the user told). Skipping meta-chatter and
    filler keeps the memory store sparse and retrieval accurate.
    """
    s = _WS_RE.sub(" ", (user_text or "")).strip()
    if len(s) < 6:
        return False
    low = s.lower().strip()
    if re.match(r"^\s*(?:please\s+)?remember\s+(?:that\s+)?you\b", low):
        return False
    if _TRIVIAL_EPISODE_RE.fullmatch(low.strip(" .,!?;:")):
        return False
    if _is_question_only(s):
        return False
    if _EPISODE_META_RE.match(low):
        return False
    if _EPISODE_META_RE.match(low.split(".")[0].strip(" .,!?")):
        return False
    if has_facts:
        return True
    if _EPISODE_INSTRUCTION_RE.search(low):
        return False
    tokens = [w for w in re.findall(r"[a-z0-9']+", low) if len(w) >= 2 and w not in _EPISODE_CONTENT_FILLER]
    if len(tokens) < 3:
        return False
    if not _PERSONAL_MARKER_RE.search(low):
        return False
    if _EPISODE_FEEL_RE.search(low):
        return True
    if _EPISODE_EVENT_RE.search(low):
        return True
    if re.search(r"\bi'd\b", low) and len(tokens) >= 4:
        return True
    if _EPISODE_ACTION_RE.search(low):
        return True
    return False


class MemoryTurnsMixin:
    def record_turn(
        self,
        *,
        session_id: str,
        turn_id: str,
        user_text: str,
        assistant_text: str = "",
        source: str = "voice",
        viewer_id: Optional[str] = None,
        ts: Optional[float] = None,
    ) -> dict:
        """Persist one completed exchange + extracted facts. Returns meta."""
        user_text = _WS_RE.sub(" ", (user_text or "")).strip()
        assistant_text = _WS_RE.sub(" ", (assistant_text or "")).strip()
        viewer = sanitize_viewer_id(viewer_id if viewer_id is not None else self.default_viewer_id)
        meta: dict = {
            "facts_added": 0,
            "episode_recorded": False,
            "viewer_id": viewer,
            "fact_ids": [],
            "episode_id": None,
        }
        if not self.enabled or not user_text:
            return meta
        now = float(ts) if ts is not None else time.time()
        fact_jobs: List[dict] = []
        episode_jobs: List[dict] = []
        ep_id_for_meta: Optional[int] = None
        fact_ids: List[int] = []
        with self._lock:
            if not self._loaded:
                self.initialize()
            if self._conn is None:
                return meta
            try:
                # 1. Facts from the user's own words only (+ explicit Hika self
                #    reminders "remember that you ...", which carry scope='self').
                cands = extract_fact_candidates(user_text, now=now)
                upsert_infos: List[tuple[dict, dict]] = []
                for c in cands:
                    info = self._upsert_fact_locked(c, session_id, turn_id, now, viewer_id=viewer)
                    upsert_infos.append((c, info))
                    if info.get("id") is not None:
                        fact_ids.append(int(info["id"]))
                meta["facts_added"] = len(cands)
                meta["fact_ids"] = fact_ids
                ask_only = is_recall_question(user_text) and _is_question_only(user_text)
                # Automatic persistent conversation topic summary (derived
                # keywords only; raw transcripts stay in RAM). Keeps long-term
                # context across restarts / old-episode eviction and is embedded
                # with hs-embed-1 like any other structured memory.
                topic_info = None
                topic_terms = [str(c.value) for c in cands if c.value and getattr(c, "scope", "viewer") != "self"]
                if not ask_only and topic_terms:
                    try:
                        topic_info = self._update_session_topic_locked(
                            viewer_id=viewer,
                            session_id=session_id,
                            terms=topic_terms,
                            now=now,
                        )
                    except Exception as exc:  # noqa: BLE001
                        log.warning("conversation topic summary update failed: %s", type(exc).__name__)
                        topic_info = None
                    if topic_info is not None:
                        meta["conversation_topic"] = topic_info.get("text")
                        meta["topic_id"] = topic_info.get("id")
                self._reload_facts_locked()
                fact_by_id = {int(f["id"]): f for f in self._facts}
                for _c, info in upsert_infos:
                    fact = fact_by_id.get(int(info["id"])) if info.get("id") is not None else None
                    if fact is None:
                        continue
                    if info.get("changed") or not self._fact_embedding_valid_locked(fact):
                        job = self._fact_job(fact)
                        if job is not None:
                            fact_jobs.append(job)
                if topic_info is not None:
                    topic_fact = fact_by_id.get(int(topic_info["id"]))
                    if topic_fact is not None and (
                        topic_info.get("changed") or not self._fact_embedding_valid_locked(topic_fact)
                    ):
                        job = self._fact_job(topic_fact)
                        if job is not None:
                            fact_jobs.append(job)

                # 2. Episode -- kept ONLY in this process's RAM (never SQLite,
                #    never a file, never logs).  Update if turn_id repeated.
                keywords = " ".join(dict.fromkeys(tokenize(user_text)))
                existing = None
                if turn_id and not ask_only:
                    for ep in self._episodes:
                        if (
                            ep.get("session_id") == session_id
                            and ep.get("turn_id") == turn_id
                            and ep.get("viewer_id", DEFAULT_VIEWER_ID) == viewer
                        ):
                            existing = ep
                            break
                if existing is not None:
                    old_hash = existing.get("embedding_source_hash")
                    existing.update(
                        {
                            "user_text": user_text,
                            "assistant_text": assistant_text,
                            "keywords": keywords,
                            "source": source,
                            "ts": now,
                            "viewer_id": viewer,
                            "scope": "viewer",
                        }
                    )
                    ep_id_for_meta = int(existing["id"])
                    if old_hash is None or not self._episode_embedding_valid(existing):
                        job = self._episode_job(existing)
                        if job is not None:
                            episode_jobs.append(job)
                elif (
                    len(user_text) >= 2
                    and not ask_only
                    and not _is_trivial_episode_text(user_text)
                    and _is_memoryworthy_episode(user_text, bool(cands))
                    and not any(
                        ep.get("viewer_id", DEFAULT_VIEWER_ID) == viewer
                        and normalize_text(ep.get("user_text") or "") == normalize_text(user_text)
                        for ep in self._episodes[-12:]
                    )
                ):
                    self._next_episode_id += 1
                    ep_importance = 0.65
                    if any(c.category in ("explicit", "self") for c in cands):
                        ep_importance = 0.85
                    elif _EPISODE_FEEL_RE.search(user_text.lower()):
                        ep_importance = 0.75
                    ep = {
                        "id": self._next_episode_id,
                        "session_id": session_id,
                        "turn_id": turn_id,
                        "ts": now,
                        "user_text": user_text,
                        "assistant_text": assistant_text,
                        "keywords": keywords,
                        "source": source,
                        "viewer_id": viewer,
                        "scope": "viewer",
                        "importance": ep_importance,
                    }
                    self._episodes.append(ep)
                    ep_id_for_meta = int(ep["id"])
                    meta["episode_recorded"] = True
                    if len(self._episodes) > self.max_episodes_stored:
                        self._episodes = self._episodes[-self.max_episodes_stored :]
                    job = self._episode_job(ep)
                    if job is not None:
                        episode_jobs.append(job)
                meta["episode_id"] = ep_id_for_meta

                # 3. Session bookkeeping (counters only -- no transcript text).
                row = self._conn.execute(
                    "SELECT turn_count FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                if row is None:
                    self._conn.execute(
                        "INSERT INTO sessions(session_id, started_at, updated_at, turn_count, viewer_id) VALUES (?,?,?,1,?)",
                        (session_id, now, now, viewer),
                    )
                else:
                    self._conn.execute(
                        "UPDATE sessions SET updated_at=?, turn_count=turn_count+1, viewer_id=? WHERE session_id=?",
                        (now, viewer, session_id),
                    )
                self._conn.commit()
            except Exception as exc:  # pragma: no cover
                log.exception("memory write failed: %s", exc)
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                fact_jobs = []
                episode_jobs = []
        queued = self._submit_jobs(fact_jobs + episode_jobs)
        if queued:
            meta["embedding_queued"] = queued
        return meta

    def record_episode(
        self,
        *,
        viewer_id: Optional[str] = None,
        session_id: str,
        turn_id: str,
        user_text: str,
        assistant_text: str = "",
        ts: Optional[float] = None,
        source: str = "episode",
        importance: float = 0.55,
        confidence: float = 0.8,
    ) -> dict:
        """Store an in-RAM-only episodic memory (never persisted to SQLite).

        Used for structured episode summaries/imports/tests; raw conversation
        episodes remain RAM-only by privacy design. Its embedding is RAM-only.
        """
        viewer = sanitize_viewer_id(viewer_id if viewer_id is not None else self.default_viewer_id)
        user_text = _WS_RE.sub(" ", (user_text or "")).strip()
        assistant_text = _WS_RE.sub(" ", (assistant_text or "")).strip()
        meta: dict = {"ok": False, "viewer_id": viewer, "episode_id": None, "embedding_queued": 0}
        if not self.enabled or len(user_text) < 2:
            return meta
        now = float(ts) if ts is not None else time.time()
        job = None
        with self._lock:
            if not self._loaded:
                self.initialize()
            existing = None
            if turn_id:
                for ep in self._episodes:
                    if (
                        ep.get("session_id") == session_id
                        and ep.get("turn_id") == turn_id
                        and ep.get("viewer_id", DEFAULT_VIEWER_ID) == viewer
                    ):
                        existing = ep
                        break
            if existing is not None:
                existing.update(
                    {
                        "user_text": user_text,
                        "assistant_text": assistant_text,
                        "keywords": " ".join(dict.fromkeys(tokenize(user_text))),
                        "source": source,
                        "ts": now,
                        "importance": float(importance),
                        "confidence": float(confidence),
                    }
                )
                meta["episode_id"] = int(existing["id"])
                if not self._episode_embedding_valid(existing):
                    job = self._episode_job(existing)
            else:
                self._next_episode_id += 1
                ep = {
                    "id": self._next_episode_id,
                    "session_id": session_id,
                    "turn_id": turn_id,
                    "ts": now,
                    "user_text": user_text,
                    "assistant_text": assistant_text,
                    "keywords": " ".join(dict.fromkeys(tokenize(user_text))),
                    "source": source,
                    "viewer_id": viewer,
                    "scope": "viewer",
                    "importance": float(importance),
                    "confidence": float(confidence),
                }
                self._episodes.append(ep)
                if len(self._episodes) > self.max_episodes_stored:
                    self._episodes = self._episodes[-self.max_episodes_stored :]
                meta["episode_id"] = int(ep["id"])
                job = self._episode_job(ep)
            meta["ok"] = True
        queued = self._submit_jobs([job] if job is not None else [])
        meta["embedding_queued"] = queued
        return meta
