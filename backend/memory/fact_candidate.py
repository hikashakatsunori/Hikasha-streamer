"""FactCandidate dataclass and shared extraction / prompt-rendering helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional, Sequence, Tuple

from .constants import *  # noqa: F401,F403


@dataclass
class FactCandidate:
    key: str
    category: str
    text: str
    value: str
    singleton: bool = True
    polarity: str = ""
    confidence: float = 0.85
    importance: float = 0.5
    evidence: str = ""
    event_at: Optional[float] = None
    scope: str = "viewer"


_CATEGORY_IMPORTANCE = {
    "profile": 0.9,
    "self": 0.85,
    "person": 0.8,
    "pet": 0.8,
    "favorite": 0.75,
    "explicit": 0.85,
    "event": 0.65,
    "preference": 0.6,
    "goal": 0.75,
    "topic": 0.7,
}


def _bad_pref_value(value: str) -> bool:
    low = value.lower().strip()
    if low in _BAD_PREF_VALUES:
        return True
    return any(low.startswith(prefix) for prefix in _BAD_PREF_STARTS)


def _singularize_thing(thing: str) -> str:
    t = (thing or "").strip().lower()
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def _resolve_event_time(when: str, now: float) -> Optional[float]:
    """Resolve common relative event phrases to an approximate future timestamp."""
    w = (when or "").strip().lower()
    if not w:
        return None
    if w in ("today", "tonight"):
        return now
    if w == "tomorrow":
        return now + 86400.0
    if w == "this week":
        return now + 3 * 86400.0
    if w == "next week":
        return now + 7 * 86400.0
    if w == "this weekend":
        base = datetime.fromtimestamp(now)
        days_ahead = (5 - base.weekday()) % 7  # Saturday
        return (base + timedelta(days=days_ahead or 7)).replace(hour=12, minute=0, second=0, microsecond=0).timestamp()
    if w == "next month":
        return now + 30 * 86400.0
    m = re.match(r"^in\s+(\d+)\s+(day|days|week|weeks|month|months)$", w)
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        mult = 1 if unit.startswith("day") else 7 if unit.startswith("week") else 30
        return now + n * mult * 86400.0
    if w.startswith("on "):
        date_part = w[3:].strip()
        for fmt in ("%Y-%m-%d", "%B %d", "%b %d", "%B %d %Y", "%b %d %Y", "%m/%d", "%m/%d/%Y"):
            try:
                dt = datetime.strptime(date_part, fmt)
                if "%Y" not in fmt:
                    dt = dt.replace(year=datetime.fromtimestamp(now).year)
                    if dt.timestamp() < now - 86400:
                        dt = dt.replace(year=dt.year + 1)
                return dt.timestamp()
            except ValueError:
                continue
    return None


def _qa_example_from_fact(text: str) -> Optional[Tuple[str, str]]:
    """Turn a stored third-person fact into a short (question, answer) example.

    A 1B instruct model can otherwise slip into first person ("My favorite food is
    ramen") when recalling facts; showing the exact second-person answer for
    the real stored facts (never invented placeholders, which the small model
    would parrot in unrelated replies) keeps recall answers addressed to the
    friend.
    """
    s = (text or "").strip().rstrip(".")
    m = re.match(r"Their favou?rite ([a-z][a-z ]{1,30}?) is (.+)$", s, re.IGNORECASE)
    if m:
        thing = m.group(1).strip().lower()
        value = m.group(2).strip()
        return f"what is my favorite {thing}?", f"Your favorite {thing} is {value}."
    m = re.match(r"Their ([a-z]+) is (.+)$", s, re.IGNORECASE)
    if m:
        rel = m.group(1).lower()
        value = re.sub(r"^named\s+", "", m.group(2).strip(), flags=re.IGNORECASE)
        if rel == "name":
            return "what is my name?", f"Your name is {value}."
        if rel in _PEOPLE_NAMES:
            return f"who is my {rel}?", f"Your {rel} is {value}."
        if rel in ("dog", "cat", "pet"):
            return f"what is my {rel}'s name?", f"Your {rel} is named {value}."
    return None


# Low-value extracted "memories" that are really just passing conversation
# (e.g. "I want to talk" -> goal "talk"). Keeping these out of memory prevents
# prompt noise and wrong recall.
_TRIVIAL_GOAL_VALUES = {
    "talk", "chat", "speak", "say", "speak up", "talk to you", "talk with you",
    "chat with you", "be happy", "feel better", "sleep", "eat", "drink", "go",
    "come", "stay", "hang out", "play", "do something", "anything", "nothing",
    "this", "that", "it", "go to sleep", "go home", "relax", "rest", "stop",
}
_TRANSIENT_ACTIVITY_PREFIXES = (
    "making ", "cooking ", "baking ", "reading ", "playing ", "watching ",
    "eating ", "drinking ",
)


def _is_low_value_fact(category: str, value: str, text: str = "") -> bool:
    cat = (category or "").strip().lower()
    v = re.sub(r"\s+", " ", (value or "").strip().lower()).strip(" .!?,")
    if cat == "goal":
        if not v or v in _TRIVIAL_GOAL_VALUES:
            return True
        if len(v.split()) <= 1 and v not in {
            "piano", "guitar", "japanese", "spanish", "drawing", "painting",
        }:
            return True
    if cat == "activity":
        if any(v.startswith(prefix) for prefix in _TRANSIENT_ACTIVITY_PREFIXES):
            return True
        if v in {"talking", "chatting", "thinking", "chilling", "relaxing", "enjoying life", "living"}:
            return True
    if cat == "preference" and _bad_pref_value(v):
        return True
    return False


def _fact_text_for_prompt(text: str, viewer_name: str = "Hikasha") -> str:
    """Render a stored viewer fact as Hikasha's own first-person quote.

    The memory block is attributed as "things Hikasha told you about himself",
    with each fact quoted in first person. This keeps clear that the facts are
    Hikasha's words/identity and not Sara's own memories (the old unquoted
    third-person/second-person notes caused identity mix-ups where Sara said
    "I am learning to play the piano too" using the user's facts).
    """
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return ""
    subs = [
        (r"^They asked you to remember:\s*", "I asked you to remember: "),
        (r"^They're\b", "I'm"),
        (r"^They are\b", "I am"),
        (r"^They've\b", "I've"),
        (r"^They'll\b", "I'll"),
        (r"^They'd\b", "I'd"),
        (r"^Their\b", "My"),
        (r"^They\b", "I"),
    ]
    for pat, repl in subs:
        new = re.sub(pat, repl, s, count=1, flags=re.IGNORECASE)
        if new != s:
            s = new
            break
    s = re.sub(r"\btheir\b", "my", s, flags=re.IGNORECASE)
    s = re.sub(r"\bthem\b", "me", s, flags=re.IGNORECASE)
    return s


def _self_text_for_prompt(text: str) -> str:
    """Render a self-scope memory with Sara as the explicit subject."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return ""
    s = re.sub(r"^Hikasha's\b", "Sara's", s, flags=re.IGNORECASE)
    s = re.sub(r"^Hikasha\b", "Sara", s, flags=re.IGNORECASE)
    s = re.sub(r"^Hika's\b", "Sara's", s, flags=re.IGNORECASE)
    s = re.sub(r"^Hika\b", "Sara", s, flags=re.IGNORECASE)
    s = re.sub(r"^You\b", "Sara", s, flags=re.IGNORECASE)
    return s


def _answer_examples_footer(
    fact_texts: Sequence[str],
    has_episodes: bool = False,
    viewer_name: str = "Hikasha",
) -> str:
    """Short, non-robotic instruction appended to memory notes.

    No scripted Q/A examples: they made the small model parrot test-style
    answers instead of talking naturally. Direct memory questions are handled
    deterministically by direct recall.
    """
    name = (viewer_name or "Hikasha").strip() or "Hikasha"
    tail = (
        f" Use these notes only when they naturally fit, like a friend would remember something. "
        f"The quoted facts are things {name} said about himself; they are not about you (Sara). "
        f"When you mention them, say 'you/your' for him and never 'I/me/my'. "
        f"Never recite the list, never mention having notes, and never invent more."
    )
    if has_episodes:
        tail += (
            f" Lines starting with 'Earlier' are things {name} told you before; mention them with 'you', "
            f"never as something that happened to you."
        )
    return tail
