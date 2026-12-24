"""Emotion tags for avatar cues (LLM-driven).

The LLM itself chooses one leading ``[tag]`` for each reply from the exposed
tag list, based on the emotion/expression it wants its own avatar to show.
``extract_lead_tag`` strips that tag from the spoken text; ``normalize_speech_tag``
maps synonyms/legacy names to canonical tags; ``tag_emotion_payload`` turns the
canonical tag into the avatar emotion label + intensity used by the Live2D
frontend. No keyword-based emotion inference happens here anymore.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

# Canonical tags exposed to the LLM (in the persona + focus directive).
SPEECH_TAGS = (
    "teasing",
    "annoyed",
    "playful",
    "happy",
    "excited",
    "curious",
    "sympathetic",
    "sad",
    "neutral",
)

TAG_DESCRIPTIONS = {
    "teasing": "sarcastic, mocking, roasting, smug, bullying him with a dry edge",
    "annoyed": "irritated, rude, pissed off, sharp and impatient",
    "playful": "light, joking, chaotic banter, amused",
    "happy": "pleased, smugly satisfied, good mood",
    "excited": "hype, loud surprise, celebration",
    "curious": "interested, asking, prying, intrigued",
    "sympathetic": "serious, concerned, on his side when something is actually wrong",
    "sad": "down, heavy, quiet",
    "neutral": "flat, plain, matter-of-fact",
}

# tag -> avatar/emotion label used by Live2D presets + call panel emotion badge
TAG_TO_EMOTION = {
    "teasing": "playful",
    "annoyed": "playful",
    "playful": "playful",
    "happy": "happy",
    "excited": "excited",
    "curious": "curious",
    "sympathetic": "sympathetic",
    "sad": "sad",
    "neutral": "neutral",
}

TAG_EMOTION_INTENSITY = {
    "teasing": 0.72,
    "annoyed": 0.78,
    "playful": 0.76,
    "happy": 0.80,
    "excited": 0.92,
    "curious": 0.66,
    "sympathetic": 0.68,
    "sad": 0.56,
    "neutral": 0.25,
}

# Common synonyms/legacy tags an old model or test may emit -> canonical tag.
_TAG_SYNONYMS = {
    "flirty": "playful",
    "smug": "teasing",
    "sassy": "teasing",
    "sarcastic": "teasing",
    "sarcastic_tone": "teasing",
    "sarcastic_teasing": "teasing",
    "teasingly": "teasing",
    "teasing_tone": "teasing",
    "roast": "teasing",
    "roasting": "teasing",
    "mischievous": "playful",
    "amused": "playful",
    "playfully": "playful",
    "playfully_teasing": "teasing",
    "playful_teasing": "teasing",
    "funny": "playful",
    "joking": "playful",
    "irritated": "annoyed",
    "angry": "annoyed",
    "frustrated": "annoyed",
    "ranting": "annoyed",
    "mad": "annoyed",
    "pissed": "annoyed",
    "cheerful": "happy",
    "proud": "happy",
    "glad": "happy",
    "warm": "happy",
    "loving": "happy",
    "caring": "sympathetic",
    "soft": "sympathetic",
    "gentle": "sympathetic",
    "quiet": "sympathetic",
    "serious": "sympathetic",
    "comforting": "sympathetic",
    "empathetic": "sympathetic",
    "concerned": "sympathetic",
    "supportive": "sympathetic",
    "inquisitive": "curious",
    "interested": "curious",
    "intrigued": "curious",
    "asked": "curious",
    "down": "sad",
    "melancholy": "sad",
    "melancholic": "sad",
    "disappointed": "sad",
    "calm": "neutral",
    "normal": "neutral",
    "plain": "neutral",
    "default": "neutral",
}

_TAG_PREFIX_RE = re.compile(
    r"^\s*[\[\{<]\s*(?:tag\s*[:=]\s*)?([A-Za-z][A-Za-z0-9 _\-]{1,40}?)\s*[\]\}>]\s*[:,\-]?\s*",
    re.IGNORECASE,
)


def normalize_speech_tag(raw: Optional[str]) -> str:
    """Map a raw tag string/synonym to a canonical tag ('' when unknown)."""
    if not raw:
        return ""
    s = re.sub(r"\s+", " ", str(raw).strip().strip("[]{}<>").lower())
    s = s.replace(" ", "_")
    if s in SPEECH_TAGS:
        return s
    s2 = s.replace("-", "_")
    if s2 in SPEECH_TAGS:
        return s2
    if s in _TAG_SYNONYMS:
        return _TAG_SYNONYMS[s]
    if s2 in _TAG_SYNONYMS:
        return _TAG_SYNONYMS[s2]
    return ""


def extract_lead_tag(raw: str) -> Tuple[str, str]:
    """Strip and return a leading ``[tag]`` from raw model output."""
    text = raw or ""
    m = _TAG_PREFIX_RE.match(text)
    if not m:
        return "", text
    word = m.group(1)
    rest = text[m.end():]
    return word, rest


def resolve_speech_tag(
    raw_tag: Optional[str],
    reply: str = "",
    user_text: str = "",
    *,
    avoid: Optional[object] = None,
) -> str:
    """Use ONLY the LLM-provided tag (normalized). No keyword heuristics."""
    return normalize_speech_tag(raw_tag)


def tag_emotion_payload(tag: Optional[str], reply: str = "", user_text: str = "") -> dict:
    """Frontend avatar emotion payload derived ONLY from the LLM's emotion tag."""
    canon = normalize_speech_tag(tag) or "neutral"
    label = TAG_TO_EMOTION.get(canon, "neutral")
    intensity = TAG_EMOTION_INTENSITY.get(canon, 0.25)
    return {"emotion": label, "emotion_intensity": round(float(intensity), 2), "speech_tag": canon}


__all__ = [name for name in list(globals()) if not name.startswith("__")]
