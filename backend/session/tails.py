"""Varied deterministic follow-up questions for streamed replies that end without one.

The 1.5B brain sometimes stops after one or two statements without asking a
question.  The session appends a short safe follow-up tail in that case.  A
fixed short list would itself become repetitive in a long call, so selection:

* prefers topic-relevant pools derived from the friend's message;
* skips anything similar to a recent assistant line;
* balances usage per session so tails rotate across the whole pool before reuse.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence

# Generic follow-ups (no "what about you" / "how about you" — those are the
# low-effort bounce-backs the consistency pass deliberately rejects).
_QUESTION_TAILS = (
    "What else is on your mind?",
    "How are you feeling about it now?",
    "What happened next?",
    "What do you think?",
    "Does that make sense?",
    "What's been the best part of your day so far?",
    "Is there anything you want to talk through?",
    "What are you looking forward to?",
    "How's the rest of your day looking?",
    "Want to tell me more about it?",
    "What do you feel like doing now?",
    "How have things been lately?",
    "What's your favorite part of it so far?",
    "What made you feel that way?",
    "What would help you feel a bit better?",
    "How did that go?",
    "What are you thinking about doing next?",
    "Anything else you want to get off your chest?",
    "What are you up to for the rest of today?",
    "How did you react when that happened?",
    "What's something good that happened today?",
    "Do you want to talk it through or want a distraction?",
    "What's the plan for tomorrow?",
    "How are you holding up?",
    "What was the highlight of your day?",
    "Is there more to the story?",
    "What do you usually do when you feel that way?",
    "How's that been going for you?",
    "What are you most excited about right now?",
    "What's one thing you'd change about today?",
    "What do you want to do about it?",
    "What's been keeping you busy lately?",
    "How are things going with that?",
    "What's the next step for you?",
    "How does that make you feel?",
    "Anything you're looking forward to this week?",
    "What's something small that made you smile today?",
    "Do you want to tell me what happened?",
    "What's on your mind right now?",
    "How can I help you with that?",
)

_TAIL_GROUPS: Sequence[tuple[re.Pattern[str], tuple[str, ...]]] = (
    (
        re.compile(
            r"\b(?:boss|coworker|work|job|interview|project|deadline|presentation|meeting|office|promotion|career)\b",
            re.IGNORECASE,
        ),
        (
            "How are things going at work now?",
            "What's the plan with work today?",
            "What happened with that project?",
            "How are you feeling about work now?",
            "What's the next step at work?",
            "How are things with your boss lately?",
        ),
    ),
    (
        re.compile(
            r"\b(?:food|dinner|lunch|breakfast|cook|cooking|pasta|pizza|snack|snacks|eat|eating|hungry|recipe|craving|coffee|latte|sweet|dessert|restaurant)\b",
            re.IGNORECASE,
        ),
        (
            "What are you thinking of making?",
            "What's your go-to comfort meal?",
            "How did that turn out?",
            "What's the best thing you've eaten lately?",
            "Are you more into cooking or takeout?",
            "What are you craving right now?",
        ),
    ),
    (
        re.compile(r"\b(?:dog|dogs|cat|cats|pet|pets|puppy|kitten|beagle|animal|animals)\b", re.IGNORECASE),
        (
            "What kind of pet are you leaning toward?",
            "What would you name a dog?",
            "Have you had pets before?",
            "What's your favorite thing about dogs?",
            "Are you more of a dog person or a cat person?",
            "How's the pet search going?",
        ),
    ),
    (
        re.compile(r"\b(?:sleep|slept|tired|bed|nap|insomnia|rest|exhausted|night|morning)\b", re.IGNORECASE),
        (
            "Are you feeling any more rested now?",
            "What usually helps you wind down?",
            "Are you a morning person or a night owl?",
            "What time do you usually call it a night?",
            "How are you feeling energy-wise now?",
        ),
    ),
    (
        re.compile(
            r"\b(?:sad|down|lonely|stressed|anxious|worried|upset|angry|cry|crying|overwhelmed|rough|tough|awful|terrible|nervous|scared)\b",
            re.IGNORECASE,
        ),
        (
            "Do you want to talk it through or want a distraction?",
            "What's weighing on you the most right now?",
            "What would help you feel a little better?",
            "Do you want to tell me what happened?",
            "How are you feeling right now?",
            "What's been the hardest part?",
        ),
    ),
    (
        re.compile(
            r"\b(?:movie|movies|music|song|songs|show|series|book|novel|game|gaming|guitar|watch|watching|listen|listening|hobby|hobbies|podcast)\b",
            re.IGNORECASE,
        ),
        (
            "What are you into right now?",
            "What should I check out next?",
            "How did you get into it?",
            "What's the last thing you really enjoyed?",
            "What are you watching or reading these days?",
        ),
    ),
    (
        re.compile(
            r"\b(?:friend|friends|family|mom|mum|dad|sister|brother|roommate|partner|birthday|wedding|weekend|holiday|trip|travel|visit|visiting)\b",
            re.IGNORECASE,
        ),
        (
            "How did that go with them?",
            "What's the plan for the visit?",
            "Are you looking forward to it?",
            "What are you doing for the weekend?",
            "How are things with them now?",
            "What are you hoping will happen?",
        ),
    ),
)


def pick_question_tail(
    user_text: str,
    recent_assistants: Iterable[str],
    uses: Dict[str, int],
) -> str:
    """Pick a fresh follow-up question and record its per-session usage."""
    recent = [str(r or "").lower() for r in recent_assistants if r]

    def is_recent(line: str) -> bool:
        low = line.lower()
        return any(low in r for r in recent)

    pools: List[tuple[str, ...]] = [
        group for pattern, group in _TAIL_GROUPS if pattern.search(user_text or "")
    ]
    pools.append(_QUESTION_TAILS)

    best: tuple[int, int, str] | None = None
    seen: set[str] = set()
    order = 0
    for pool in pools:
        for line in pool:
            if line in seen:
                continue
            seen.add(line)
            order += 1
            if is_recent(line):
                continue
            count = int(uses.get(line, 0))
            # Lowest session usage first; stable order breaks ties within a cycle.
            if best is None or (count, order) < (best[0], best[1]):
                best = (count, order, line)
    if best is None:
        # Every candidate appeared recently (very long call / repeated fallback):
        # take the least-used generic line even if it is in the recent window.
        for line in _QUESTION_TAILS:
            count = int(uses.get(line, 0))
            if best is None or count < best[0]:
                best = (count, 0, line)
    line = best[2]
    uses[line] = int(uses.get(line, 0)) + 1
    return line


__all__ = ["pick_question_tail", "_QUESTION_TAILS", "_TAIL_GROUPS"]
