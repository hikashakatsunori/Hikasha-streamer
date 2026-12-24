"""Conservative rule-based fact extraction from user utterances (orchestrator)."""

from __future__ import annotations

import re
import time
from typing import List, Optional, Tuple

from .constants import *  # noqa: F401,F403
from .text import *  # noqa: F401,F403
from .fact_candidate import (
    FactCandidate,
    _CATEGORY_IMPORTANCE,
    _answer_examples_footer,
    _is_low_value_fact,
    _qa_example_from_fact,
)
from .extract_rules import extract_profile_rules
from .extract_events import extract_events

def extract_fact_candidates(text: str, *, now: Optional[float] = None) -> List[FactCandidate]:
    """Conservative rule-based fact extraction from a user utterance."""
    t = _WS_RE.sub(" ", (text or "")).strip()
    if not t:
        return []
    now = time.time() if now is None else float(now)
    out: List[FactCandidate] = []
    seen: set[Tuple[str, str]] = set()

    def add(
        key: str,
        category: str,
        text_value: str,
        value: str,
        *,
        singleton: bool = True,
        polarity: str = "",
        confidence: float = 0.85,
        importance: Optional[float] = None,
        evidence: Optional[str] = None,
        event_at: Optional[float] = None,
        scope: str = "viewer",
    ) -> None:
        value = _clean_value(value)
        if len(value) < 2:
            return
        if _is_low_value_fact(category, value, text_value):
            return
        dedupe = (key, _norm_value(value))
        if dedupe in seen:
            return
        seen.add(dedupe)
        text_value = text_value.strip()
        if not text_value.endswith((".", "!", "?")):
            text_value += "."
        out.append(
            FactCandidate(
                key=key,
                category=category,
                text=text_value,
                value=value,
                singleton=singleton,
                polarity=polarity,
                confidence=confidence,
                importance=float(_CATEGORY_IMPORTANCE.get(category, 0.5) if importance is None else importance),
                # Do not persist raw user sentences as evidence: keep only a
                # compact derived provenance tag so raw transcripts stay RAM-only.
                evidence=(evidence if evidence is not None else f"rule-based {category} extraction from conversation"),
                event_at=event_at,
                scope=scope,
            )
        )

    def add_explicit_reminder(raw_value: str, *, confidence: float = 0.95) -> None:
        value = _clean_value(raw_value, 140)
        if not value or value.lower().startswith(("what", "when", "how", "who", "where", "why", "if ")):
            return
        lowv = value.lower()
        # Dangling "remember that" / "remember this" at the end of a sentence
        # ("i hate mushrooms, remember that") must not store a junk reminder
        # whose value is just "that" (it used to leak into memory summaries).
        if lowv.strip(" .!?,;:") in {"that", "this", "it", "that one", "this one", "something", "anything", "nothing"}:
            return
        if re.match(r"^you\b", lowv):
            rest = re.sub(r"^you\s+", "", value, flags=re.IGNORECASE).strip()
            rest = _clean_value(rest, 140)
            if len(rest) < 2:
                return
            add(
                f"self:{_hash_key(rest)}",
                "self",
                f"Sara {rest}",
                rest,
                singleton=False,
                confidence=min(0.9, confidence),
                importance=0.82,
                scope="self",
            )
        elif re.match(r"^your\b", lowv):
            rest = re.sub(r"^your\s+", "", value, flags=re.IGNORECASE).strip()
            rest = _clean_value(rest, 140)
            if len(rest) < 2:
                return
            add(
                f"self:{_hash_key(value)}",
                "self",
                f"Sara's {rest}",
                rest,
                singleton=False,
                confidence=min(0.9, confidence),
                importance=0.8,
                scope="self",
            )
        else:
            add(
                f"explicit:{_hash_key(value)}",
                "explicit",
                f"They asked you to remember: {value}",
                value,
                singleton=False,
                confidence=confidence,
                importance=0.85,
            )

    # Only mine declarative statements. Questions such as "Do I like cats?"
    # must never be turned into stored facts ("They like cats."). Explicit
    # "remember ..." reminders in other sentences are still processed; a
    # declarative sentence following a recall question is also allowed.
    declarative_parts: List[str] = []
    for part in re.split(r"(?<=[.!?])\s+", t):
        s = part.strip()
        if not s or s.endswith("?"):
            continue
        if re.match(
            r"^(?:do|does|did|am|is|are|was|were|can|could|would|will|should|shall|"
            r"have|has|had|what|who|whom|whose|where|when|which|why|how)\b",
            s,
            re.IGNORECASE,
        ):
            continue
        if _RECALL_QUESTION_RE.search(s):
            continue
        declarative_parts.append(s)
    if not declarative_parts:
        return out
    t = " ".join(declarative_parts)

    extract_profile_rules(t, add, add_explicit_reminder)
    extract_events(t, add, now)

    return out

__all__ = ["FactCandidate", "extract_fact_candidates", "_qa_example_from_fact", "_answer_examples_footer"]
