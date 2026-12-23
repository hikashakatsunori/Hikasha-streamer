"""Automatic conversation topic summaries persisted as viewer-scoped memories.

Raw transcripts and episodes stay RAM-only. To keep long-term conversational
context across restarts and episode eviction, ``record_turn`` maintains one
compact topic summary record per session (category ``topic``, key
``topic:session:<id>``) made only of salient content keywords plus a short
derived sentence. The summary is stored in SQLite and embedded with hs-embed-1
like any other structured memory (never a raw transcript).

Old topic summaries are pruned automatically (oldest beyond
``max_topic_memories``) together with their embedding rows so long-running use
stays bounded.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import List, Optional, Sequence

from .constants import *  # noqa: F401,F403
from .schema import sanitize_viewer_id
from .text import *  # noqa: F401,F403

log = logging.getLogger("hikasha.memory")

_MAX_TOPIC_KEYWORDS = 24
_TOPIC_MIN_KEYWORD_LEN = 3
_TOPIC_SKIP_WORDS = {
    "like", "likes", "liked", "love", "loves", "loved", "enjoy", "enjoys", "enjoyed",
    "hate", "hates", "hated", "prefer", "prefers", "think", "thinks", "thought",
    "feel", "feels", "felt", "guess", "suppose", "know", "knows", "knew", "want",
    "wants", "wanted", "need", "needs", "needed", "going", "gonna", "wanna", "gotta",
    "get", "gets", "got", "getting", "make", "makes", "made", "making", "thing",
    "things", "something", "anything", "nothing", "everything", "someone", "anyone",
    "really", "pretty", "actually", "maybe", "probably", "usually", "often", "sometimes",
    "always", "never", "still", "even", "good", "great", "nice", "cool", "awesome",
    "fine", "okay", "sure", "well", "yeah", "yes", "right", "also", "just", "much",
    "mean", "means", "meant", "number", "numbers", "mixed", "stuff",
    "many", "more", "most", "less", "least", "very", "quite", "too", "lot", "lots",
    "bit", "little", "big", "small", "new", "old", "today", "tomorrow", "yesterday",
    "tonight", "week", "weekend", "time", "times", "day", "days", "life", "people",
    "stuff", "say", "says", "said", "tell", "tells", "told", "talk", "talks", "talked",
    "talking", "ask", "asks", "asked", "play", "plays", "played", "playing", "watch",
    "watches", "watched", "watching", "eat", "eats", "ate", "eating", "drink", "drinks",
    "drank", "drinking", "go", "goes", "went", "come", "comes", "came", "take", "takes",
    "took", "give", "gives", "gave", "use", "uses", "used", "work", "works", "worked",
    "working", "live", "lives", "lived", "living", "start", "starts", "started",
    "finish", "finishes", "finished", "try", "tries", "tried", "trying", "help",
    "helps", "helped", "look", "looks", "looked", "looking", "find", "finds", "found",
    "tell", "called", "call", "name", "names", "really", "honestly", "basically",
    "seriously", "absolutely", "definitely", "certainly", "finally", "recently",
    "lately", "actually", "totally", "mostly", "generally", "probably", "probably",
    "kind", "sort", "kinda", "sorta", "favorite", "favourite", "open", "action",
    "first", "second", "third", "last", "next", "another", "other", "different",
    "same", "own", "both", "each", "every", "either", "neither", "none", "some",
    "any", "all", "without", "within", "around", "about", "into", "onto", "over",
    "under", "after", "before", "during", "while", "though", "although", "because",
    "since", "until", "unless", "whether", "however", "therefore", "maybe", "perhaps",
}

# Common words that are legitimate topics when they carry meaning, but "open" /
# "action" etc. are kept out of the generic skip list above?  Actually keep
# domain adjectives such as "open"/"action" so "open world action genre" stays
# searchable.
for _keep in ("open", "action", "favorite", "favourite", "first", "second", "third"):
    _TOPIC_SKIP_WORDS.discard(_keep)


def _topic_tokens(text: str) -> List[str]:
    out: List[str] = []
    for tok in tokenize(text):
        if len(tok) < _TOPIC_MIN_KEYWORD_LEN:
            continue
        if tok in _TOPIC_SKIP_WORDS:
            continue
        if tok.isdigit():
            continue
        out.append(tok)
    return out


def _parse_keywords_csv(value: str) -> List[str]:
    out: List[str] = []
    for raw in str(value or "").split(","):
        kw = raw.strip()
        if kw and kw not in out:
            out.append(kw)
    return out


class MemoryTopicMixin:
    """Automatic per-session persistent topic summaries (derived, not transcripts)."""

    def _update_session_topic_locked(
        self,
        *,
        viewer_id: str,
        session_id: str,
        terms: Sequence[str],
        now: float,
        max_keywords: int = _MAX_TOPIC_KEYWORDS,
    ) -> Optional[dict]:
        """Create/update the compact topic record for a session (under self._lock).

        ``terms`` are derived structured memory values (never raw user sentences
        or arbitrary transcript words), so raw transcripts canaries cannot leak
        into SQLite through the topic summary.
        """
        if self._conn is None or not session_id:
            return None
        viewer = sanitize_viewer_id(viewer_id)
        key = f"topic:session:{session_id}"
        existing = self._conn.execute(
            "SELECT id, text, value, viewer_id, scope FROM facts "
            "WHERE active=1 AND viewer_id=? AND scope='viewer' AND key=? ORDER BY id DESC LIMIT 1",
            (viewer, key),
        ).fetchone()
        counter: Counter = Counter()
        if existing is not None:
            for kw in _parse_keywords_csv(existing["value"]):
                counter[kw] = max(counter.get(kw, 0), 1)
        new_tokens = _topic_tokens(" ".join(str(x) for x in terms if x))
        if not new_tokens:
            return None
        for tok in new_tokens:
            counter[tok] += 1
        if not counter:
            return None
        top = [kw for kw, _count in counter.most_common(max(4, int(max_keywords)))]
        keywords_csv = ", ".join(top)
        summary = f"Earlier conversation topics included: {keywords_csv}."
        evidence = "Derived automatically from conversation topics (raw transcript is not stored)."
        changed = False
        created = False
        if existing is not None:
            fact_id = int(existing["id"])
            if str(existing["text"] or "") != summary or str(existing["value"] or "") != keywords_csv:
                self._conn.execute(
                    "UPDATE facts SET text=?, value=?, confidence=0.75, importance=0.55, "
                    "updated_at=?, last_confirmed_at=?, source_session=?, evidence=? WHERE id=?",
                    (summary, keywords_csv, now, now, session_id, evidence, fact_id),
                )
                changed = True
        else:
            cur = self._conn.execute(
                "INSERT INTO facts(key, category, text, value, confidence, source_session, source_turn, "
                "created_at, updated_at, active, viewer_id, scope, importance, event_at, evidence, "
                "supersedes_id, last_confirmed_at) VALUES (?,?,?,?,?,?,?,?,?,1,?,?,?,?,?,?,?)",
                (
                    key,
                    "topic",
                    summary,
                    keywords_csv,
                    0.75,
                    session_id,
                    "",
                    now,
                    now,
                    viewer,
                    "viewer",
                    0.55,
                    None,
                    evidence,
                    None,
                    now,
                ),
            )
            fact_id = int(cur.lastrowid)
            changed = True
            created = True
        pruned = self._prune_topic_memories_locked(viewer)
        return {
            "id": fact_id,
            "key": key,
            "text": summary,
            "value": keywords_csv,
            "changed": changed,
            "created": created,
            "pruned": pruned,
        }

    def _prune_topic_memories_locked(self, viewer_id: str) -> int:
        """Keep at most max_topic_memories active topic summaries per viewer."""
        limit = int(getattr(self, "max_topic_memories", 200) or 200)
        limit = max(1, limit)
        rows = self._conn.execute(
            "SELECT id FROM facts WHERE active=1 AND category='topic' AND scope='viewer' "
            "AND viewer_id=? ORDER BY updated_at DESC, id DESC LIMIT -1 OFFSET ?",
            (viewer_id, limit),
        ).fetchall()
        if not rows:
            return 0
        ids = [int(r[0]) for r in rows]
        marks = ",".join("?" for _ in ids)
        try:
            self._conn.execute(
                f"DELETE FROM memory_embeddings WHERE memory_kind='fact' AND memory_id IN ({marks})",
                tuple(ids),
            )
            self._conn.execute(f"DELETE FROM facts WHERE id IN ({marks})", tuple(ids))
        except Exception:
            return 0
        for fid in ids:
            self._fact_embeddings.pop(int(fid), None)
        log.info("[Memory] pruned %d old conversation topic summaries for viewer=%s", len(ids), viewer_id)
        return len(ids)
