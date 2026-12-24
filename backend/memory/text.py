"""Text normalization, tokenization, pronoun conversion and recall helpers."""
from __future__ import annotations

import hashlib
import re
from typing import List, Sequence, Tuple

from .constants import *  # noqa: F401,F403

def is_recall_question(text: str) -> bool:
    """True when the user is asking about something stored in memory."""
    t = text or ""
    return bool(_RECALL_INTENT_RE.search(t) or _RECALL_QUESTION_RE.search(t) or _RECALL_QUERY_RE.search(t))


def _to_second_person(text: str) -> str:
    """Convert a friend's first-person note/episode into 'you/your' for recall.

    Deterministic (no model involved) so direct memory answers never role-swap.
    """
    s = (text or "").strip()
    if not s:
        return ""
    subs = [
        (r"\bI'm\b", "you're"),
        (r"\bI am\b", "you are"),
        (r"\bI've\b", "you've"),
        (r"\bI have\b", "you have"),
        (r"\bI'll\b", "you'll"),
        (r"\bI'd\b", "you'd"),
        (r"\bI was\b", "you were"),
        (r"\bmine's\b", "your day's"),
        (r"\bmyself\b", "yourself"),
        (r"\bmine\b", "yours"),
        (r"\bmy\b", "your"),
        (r"\bme\b", "you"),
        (r"\bI\b", "you"),
    ]
    for pat, repl in subs:
        s = re.sub(pat, repl, s, flags=re.IGNORECASE)
    s = _WS_RE.sub(" ", s).strip()
    if s:
        s = s[0].upper() + s[1:]
    return s


def _focus_recall_query(question: str) -> str:
    """Focus on the interrogative clause of a recall question.

    "No, I said pasta, not cookies. Do you remember what kind of dog I want?"
    should retrieve dog/beagle episodes, not the pasta episode mentioned in
    the correction prefix.  Voice transcripts may lack punctuation, so fall
    back to the last interrogative cue word.
    """
    q = (question or "").strip()
    if not q:
        return q
    if "?" in q:
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", q) if p.strip()]
        for p in reversed(parts):
            if p.endswith("?") or re.search(
                r"\b(?:what|who|where|when|which|do you|did you|can you|do i|did i)\b", p, re.IGNORECASE
            ):
                return p
        return parts[-1] if parts else q
    cues = list(
        re.finditer(r"\b(?:do you remember|remember|recall|what|who|where|when|which)\b", q, re.IGNORECASE)
    )
    if cues:
        return q[cues[-1].start() :]
    return q

_QUERY_SYNONYMS = {
    "dog": ("puppy", "pup", "beagle", "poodle", "retriever", "labrador", "bulldog", "terrier", "husky",
            "corgi", "shepherd", "spaniel", "chihuahua", "dalmatian", "collie", "pug", "rottweiler",
            "pet", "pets"),
    "cat": ("kitten", "kitty", "tabby", "persian", "siamese", "pet", "pets"),
    "pet": ("pets", "dog", "dogs", "cat", "cats", "puppy", "kitten", "beagle", "animal", "animals"),
    "pets": ("pet", "dog", "dogs", "cat", "cats", "puppy", "kitten", "beagle", "animal", "animals"),
    "dinner": ("meal", "food", "pasta", "pizza", "supper", "cook", "cooking", "making", "made", "eat", "eating"),
    "lunch": ("meal", "food", "eat", "eating", "cook", "cooking", "making", "made"),
    "breakfast": ("meal", "food", "eat", "eating", "cook", "cooking", "making", "made", "pancakes"),
}


def _expand_query_tokens(tokens: Sequence[str]) -> List[str]:
    out = list(tokens)
    for t in tokens:
        for syn in _QUERY_SYNONYMS.get(t, ()):  # dog/cat breed bridge
            if syn not in out:
                out.append(syn)
    return out


def _clean_episode_excerpt(text: str, query_tokens: Sequence[str] = (), max_sentences: int = 2) -> str:
    """Shorten a recalled user utterance for quoting back.

    Drops filler openers ("Pretty good.", "Mine's been pretty good.") and
    questions, then keeps the statements that best overlap the recall query.
    Example: "Awesome. I think I'll grab some dinner now. I'm making tacos."
    asked as "what was I making for dinner?" → "I'm making tacos." (not a
    two-sentence run-on "you think you'll grab some dinner now. you're making
    tacos.").
    """
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s.strip()]
    q_set = set(_expand_query_tokens(list(query_tokens or ())))
    candidates: List[Tuple[int, int, str]] = []
    fallback: List[str] = []
    for idx, s in enumerate(sents):
        if s.endswith("?"):
            continue
        words = _WORD_RE.findall(s)
        if len(words) <= 2:
            continue
        if not fallback or len(words) >= 4:
            fallback.append(s)
        toks = set(tokenize(s))
        overlap = len(toks & q_set) if q_set else 0
        # Short standalone reaction sentences ("Awesome.", "Nice.") are not
        # useful unless they carry query overlap.
        candidates.append((overlap, idx, s))
    chosen: List[str] = []
    if q_set and candidates:
        ranked = sorted(candidates, key=lambda x: (x[0], x[1]), reverse=True)
        best_overlap = ranked[0][0]
        if best_overlap > 0:
            # Prefer the latest sentence when overlap ties: the actual answer
            # usually comes after context ("...dinner now. I'm making tacos.").
            chosen = [ranked[0][2]]
        else:
            chosen = [fallback[0]] if fallback else []
    elif fallback:
        chosen = fallback[: max(1, max_sentences)]
    out = " ".join(chosen).strip()
    if len(out) > 170:
        out = out[:167].rstrip() + "..."
    return out


def _fact_text_for_recall(text: str) -> str:
    """Render a stored third-person fact addressed to the friend (you/your)."""
    s = (text or "").strip()
    if not s:
        return ""
    m = re.match(r"^They asked you to remember:\s*(.+)$", s, re.IGNORECASE)
    if m:
        val = _to_second_person(m.group(1)).rstrip(".")
        return f"You asked me to remember: {val[0].lower() + val[1:] if val else val}."
    m = re.match(r"^They're\s+(.+)$", s, re.IGNORECASE)
    if m:
        return "You're " + m.group(1)
    m = re.match(r"^They've\s+(.+)$", s, re.IGNORECASE)
    if m:
        return "You've " + m.group(1)
    m = re.match(r"^They'll\s+(.+)$", s, re.IGNORECASE)
    if m:
        return "You'll " + m.group(1)
    m = re.match(r"^Their\s+(.+)$", s, re.IGNORECASE)
    if m:
        return "Your " + m.group(1)
    m = re.match(r"^They\s+((?:created|made|built|developed|programmed|coded)\b.*\b)Sara(\.?)$", s, re.IGNORECASE)
    if m:
        return "You " + m.group(1) + "me" + m.group(2)
    m = re.match(r"^They\s+(.+)$", s, re.IGNORECASE)
    if m:
        return "You " + m.group(1)
    if re.match(r"^Sara\s+is\s+their\s+closest friend", s, re.IGNORECASE):
        return "I'm your closest friend and only ever talk to you."
    # Any remaining third-person "they/their/them" refers to the user.
    s = re.sub(r"\btheir\b", "your", s, flags=re.IGNORECASE)
    s = re.sub(r"\btheirs\b", "yours", s, flags=re.IGNORECASE)
    s = re.sub(r"\bthem\b", "you", s, flags=re.IGNORECASE)
    s = re.sub(r"\bthey\b", "you", s, flags=re.IGNORECASE)
    return s


def _lower_first(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return s
    # Never lowercase the pronoun "I" mid-sentence ("... and I'm your friend").
    if re.match(r"^I(?:'m|'ve|'ll|'d)?(?:\b|')", s):
        return s
    return s[0].lower() + s[1:]


def _strip_end_punct(s: str) -> str:
    return re.sub(r"[.!?]+\s*$", "", (s or "").strip())


def tokenize(text: str) -> List[str]:
    """Lowercase content tokens (stopwords removed, len >= 3)."""
    out: List[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        tok = raw.strip("'")
        if tok.endswith("'s") and len(tok) > 2:
            tok = tok[:-2]
        if len(tok) < 3 or tok in _STOPWORDS:
            continue
        out.append(tok)
    return out


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())

def _clean_value(value: str, max_len: int = 80) -> str:
    s = _WS_RE.sub(" ", (value or "")).strip(" \t\r\n.,!?;:\"'")
    # Stop captured values before a following clause ("... and I love X",
    # "... because my boss ..."), while preserving simple lists like "cats and dogs".
    s = _CLAUSE_CUT_RE.split(s, maxsplit=1)[0]
    s = re.sub(r"\s+(?:too|as well|now|right now|tbh|though|lol)\s*$", "", s, flags=re.IGNORECASE)
    s = s.strip(" \t\r\n.,!?;:\"'")
    if len(s) > max_len:
        s = s[:max_len].rstrip()
    return s


def _norm_value(value: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", (value or "").lower()).strip()


def _hash_key(value: str) -> str:
    return hashlib.sha1(_norm_value(value).encode("utf-8")).hexdigest()[:10]


def _looks_like_name(value: str, raw_segment: str = "") -> bool:
    v = _clean_value(value, 40)
    if not v:
        return False
    words = v.split()
    if len(words) > 3:
        return False
    first = words[0].lower().strip(".,'\"")
    if first in _NOT_A_NAME or _ROLE_RE.match(v):
        return False
    if first.endswith("ing") and len(first) > 4:
        return False
    if len(words) == 1:
        return len(first) >= 2 and re.fullmatch(r"[a-z'\-]+", first) is not None
    # Multi-word values are accepted when typed with capitalization (ASR text
    # is usually lowercase, so single names still work there).
    raw = raw_segment.strip()
    return bool(raw) and raw[0].isupper()

__all__ = [name for name in list(globals()) if not name.startswith("__")]
