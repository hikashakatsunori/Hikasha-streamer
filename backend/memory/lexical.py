"""Lexical helpers: viewer normalization, event freshness, stemming and synonyms."""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from .text import tokenize

_DEFAULT_VIEWER = "local"
_HIKASHA_VIEWER = "hikasha"
_PUBLIC_VIEWER = "public"


def _norm_viewer(viewer_id: Optional[str]) -> str:
    raw = (viewer_id or "").strip() if isinstance(viewer_id, str) else ""
    raw = re.sub(r"[^A-Za-z0-9_.:@\-]+", "_", raw)[:64]
    return raw or _DEFAULT_VIEWER


def _event_is_fresh(fact: dict, now: float) -> bool:
    if fact.get("category") != "event":
        return True
    event_at = fact.get("event_at")
    if event_at is not None:
        try:
            return float(event_at) >= now - 86400.0
        except Exception:
            return False
    ts = float(fact.get("updated_at") or fact.get("created_at") or 0.0)
    return now - ts <= 45 * 86400.0


def _lex_stem(tok: str) -> str:
    t = tok
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-1]
    elif len(t) > 4 and t.endswith("ied"):
        t = t[:-3] + "y"
    elif len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    elif len(t) > 4 and t.endswith("es"):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    if len(t) > 3 and len(t) >= 2 and t[-1] == t[-2] and t[-1] not in "aeiou":
        t = t[:-1]
    return t


def _lex_tokens(text: str) -> List[str]:
    return [_lex_stem(t) for t in tokenize(text)]


_RETRIEVAL_SYNONYMS = {
    "construct": ("build", "make", "create"),
    "build": ("construct", "make"),
    "relocat": ("move", "liv"),
    "mov": ("relocat", "liv"),
    "city": ("liv", "locat"),
    "cook": ("prepar",),
    "dish": ("food", "meal"),
    "mak": ("build", "creat", "cook"),
    "instrument": ("piano", "guitar"),
    "novel": ("book", "read"),
    "book": ("novel", "read"),
    "job": ("work", "career", "employ"),
    "work": ("job", "career"),
    "company": ("work", "employ"),
    "pet": ("dog", "cat", "kitten"),
    "prefer": ("like", "lov"),
    "favorit": ("like", "lov"),
    "talk": ("convers", "topic", "discuss", "chat"),
    "convers": ("talk", "topic", "chat", "discuss"),
    "topic": ("convers", "discuss", "talk"),
    "discuss": ("talk", "convers", "topic", "chat"),
}


def _expand_lex_query(terms: Sequence[str]) -> List[Tuple[str, float]]:
    out: dict[str, float] = {}
    for t in terms:
        out[t] = max(out.get(t, 0.0), 1.0)
        for syn in _RETRIEVAL_SYNONYMS.get(t, ()):
            out[syn] = max(out.get(syn, 0.0), 0.65)
    return list(out.items())
