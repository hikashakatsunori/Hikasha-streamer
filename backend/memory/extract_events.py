"""Rule-based event extraction (new job, upcoming events, dated personal events)."""

from __future__ import annotations

import re

from .constants import *  # noqa: F401,F403
from .text import *  # noqa: F401,F403
from .fact_candidate import _resolve_event_time


def extract_events(t: str, add, now: float) -> None:
    # ---- events -------------------------------------------------------------
    job_pat = re.compile(
        r"\bi (?:just )?(got|landed|accepted|started) (?:a |the |my )?(?:new )?job(?:\s+((?:at|with|as)\s+[^.,!?;]{1,60}))?",
        re.IGNORECASE,
    )
    for m in job_pat.finditer(t):
        verb, extra = m.group(1).lower(), m.group(2)
        extra_clean = f" {_clean_value(extra)}" if extra else ""
        text_value = f"They {verb} a new job{extra_clean}"
        value = f"{verb} a new job{extra_clean}"
        add(f"event:{_hash_key(value)}", "event", text_value, value, singleton=False, confidence=0.9)
    upcoming_pat = re.compile(
        r"\bi (?:have|got|'ve got|am having|'m having)\s+(?:an?\s+)?"
        r"(?:(?:big|important|work|final|first|second|difficult|hard|small|quick|short|long|upcoming|major)\s+){0,2}"
        r"(interview|exam|test|date|trip|meeting|presentation|appointment|flight|surgery|wedding|party|deadline)"
        r"(?:[^.,!?;]{0,30}?\s+(tomorrow|today|tonight|this week|next week|this weekend|next month|on [^.,!?;]{1,30}|in [^.,!?;]{1,30}))?",
        re.IGNORECASE,
    )
    for m in upcoming_pat.finditer(t):
        event = m.group(1).lower()
        when = _clean_value(m.group(2), 30) if m.group(2) else ""
        article = _EVENT_ARTICLES.get(event, "a")
        text_value = f"They have {article} {event}" + (f" {when}" if when else "")
        add(
            f"event:{_hash_key(text_value)}",
            "event",
            text_value,
            text_value,
            singleton=False,
            confidence=0.88,
            event_at=_resolve_event_time(when, now),
        )
    my_event_pat = re.compile(
        r"\bmy\s+(interview|exam|test|date|trip|meeting|presentation|appointment|flight|surgery|wedding|party|deadline)"
        r"\s+(?:is|was)\s+"
        r"(tomorrow|today|tonight|this week|next week|this weekend|next month|on [^.,!?;]{1,30}|in [^.,!?;]{1,30})",
        re.IGNORECASE,
    )
    for m in my_event_pat.finditer(t):
        event = m.group(1).lower()
        when = _clean_value(m.group(2), 30)
        article = _EVENT_ARTICLES.get(event, "a")
        text_value = f"They have {article} {event} {when}"
        add(
            f"event:{_hash_key(text_value)}",
            "event",
            text_value,
            text_value,
            singleton=False,
            confidence=0.88,
            event_at=_resolve_event_time(when, now),
        )
