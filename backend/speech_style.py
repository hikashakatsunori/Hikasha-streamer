"""Emotion labels for avatar cues (legacy tag extraction kept only for compatibility).

Hika no longer prompts the model to emit ``[tag]`` prefixes.  If an old model or
prompt still produces a leading bracket marker, ``extract_lead_tag`` strips it;
otherwise the emotion/speech label is inferred from the reply and user message
and mapped to an avatar emotion + intensity for the Live2D reactions.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional, Tuple

from .emotion import infer_emotion, infer_user_emotion

SPEECH_TAGS = (
    "playful",
    "teasing",
    "happy",
    "excited",
    "warm",
    "soft",
    "sympathetic",
    "curious",
    "annoyed",
    "sad",
    "neutral",
)

TAG_DESCRIPTIONS = {
    "playful": "silly, banter, jokes",
    "teasing": "roasting him, sarcastic, smug",
    "happy": "cheerful, pleased, affectionate",
    "excited": "big hype, surprise, celebration",
    "warm": "cozy, caring, fond",
    "soft": "gentle, serious, quiet",
    "sympathetic": "comforting him on a bad day",
    "curious": "interested, asking, intrigued",
    "annoyed": "feigned irritation, ranting with him",
    "sad": "heavy, down, melancholy",
    "neutral": "calm, matter-of-fact",
}

# tag -> avatar/emotion label shown in the call panel + used by Live2D presets
TAG_TO_EMOTION = {
    "playful": "playful",
    "teasing": "playful",
    "happy": "happy",
    "excited": "excited",
    "warm": "happy",
    "soft": "sympathetic",
    "sympathetic": "sympathetic",
    "curious": "curious",
    "annoyed": "playful",
    "sad": "sad",
    "neutral": "neutral",
}

TAG_EMOTION_INTENSITY = {
    "playful": 0.78,
    "teasing": 0.76,
    "happy": 0.80,
    "excited": 0.92,
    "warm": 0.70,
    "soft": 0.55,
    "sympathetic": 0.72,
    "curious": 0.66,
    "annoyed": 0.70,
    "sad": 0.56,
    "neutral": 0.25,
}

# Common synonyms an old model may emit -> canonical label.
_TAG_SYNONYMS = {
    "flirty": "playful",
    "smug": "teasing",
    "sassy": "teasing",
    "sarcastic": "teasing",
    "mischievous": "playful",
    "amused": "playful",
    "playfully": "playful",
    "playfully_teasing": "teasing",
    "playful_teasing": "teasing",
    "teasingly": "teasing",
    "teasing_tone": "teasing",
    "softly_amused": "playful",
    "softly": "soft",
    "sarcastic_tone": "teasing",
    "sarcastic_teasing": "teasing",
    "funny": "playful",
    "joking": "playful",
    "cheerful": "happy",
    "proud": "happy",
    "glad": "happy",
    "grateful": "warm",
    "loving": "warm",
    "caring": "warm",
    "kind": "warm",
    "affectionate": "warm",
    "gentle": "soft",
    "quiet": "soft",
    "serious": "soft",
    "comforting": "sympathetic",
    "empathetic": "sympathetic",
    "caring_sad": "sympathetic",
    "concerned": "sympathetic",
    "supportive": "sympathetic",
    "inquisitive": "curious",
    "interested": "curious",
    "intrigued": "curious",
    "asked": "curious",
    "irritated": "annoyed",
    "angry": "annoyed",
    "frustrated": "annoyed",
    "ranting": "annoyed",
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
    # Avoid eating normal bracketed text like "[1]" / "[edit]"?  Any leading
    # bracketed word is treated as a tag (models occasionally invent synonyms);
    # unknown ones simply resolve via inference later.
    rest = text[m.end() :]
    return word, rest


def infer_speech_tag(reply: str, user_text: str = "", *, avoid: Optional[Iterable[str]] = None) -> str:
    """Pick a fitting, varied tag when the model omitted/used an unknown tag."""
    reply = reply or ""
    low = reply.lower()
    user_emotion = infer_user_emotion(user_text or "")[0]
    if user_emotion in ("sad", "stressed", "tired"):
        candidates = ["sympathetic", "soft"]
    elif user_emotion in ("excited", "happy"):
        candidates = ["excited", "happy", "warm"]
    elif re.search(r"\b(?:what happened|how come|really\?|wait,? what|tell me|who do i need|what'?s going on|what else|why do|how did)\b", low) or (
        "?" in reply and len(reply.split()) <= 8
    ):
        candidates = ["curious", "teasing", "playful"]
    elif re.search(r"\b(?:haha+|lol|lmao|dumbass|idiot|shut up|make me|prison food|sus|genius|nahhh|dork|weirdo|troll)\b", low) or re.search(r"\b(?:no way|stop it|don'?t start|excuse me)\b", low):
        candidates = ["teasing", "playful", "annoyed"]
    elif re.search(r"\b(?:congrats|congratulations|let'?s go|holy|hell yes|yesss|so proud|amazing|huge)\b", low) or "!" in reply and re.search(r"\b(?:holy|fuck|shit|yesss|wait what)\b", low):
        candidates = ["excited", "happy", "playful"]
    elif re.search(r"\b(?:sorry|sounds? (?:rough|hard|awful|exhausting)|that sucks|breathe|talk to me|i'?m listening|got you|here for you)\b", low):
        candidates = ["sympathetic", "soft", "warm"]
    elif re.search(r"\b(?:aww?|that'?s sweet|cute|love that|proud of you|good for you|cozy|fond|we all|quirks)\b", low):
        candidates = ["warm", "happy", "soft"]
    elif re.search(r"\b(?:love|miss|goodnight|thank|appreciate|glad|proud of you|idiot)\b", low):
        candidates = ["warm", "happy", "teasing"]
    else:
        emo = infer_emotion(reply, user_text)[0]
        candidates = {
            "excited": ["excited", "happy", "playful"],
            "happy": ["happy", "warm", "playful"],
            "playful": ["playful", "teasing", "happy"],
            "sympathetic": ["sympathetic", "soft", "warm"],
            "curious": ["curious", "playful", "teasing"],
            "sad": ["sad", "soft", "warm"],
            "neutral": ["playful", "curious", "teasing", "happy", "neutral"],
        }.get(emo, ["playful", "curious", "happy", "neutral"])
    recent = [c for c in (avoid or []) if c]
    for cand in candidates:
        if not recent or cand != recent[-1]:
            return cand
    return candidates[0]


_DOWN_USER_RE = re.compile(
    r"\b(?:rough day|bad day|terrible day|hard day|feeling? (?:down|empty|sad|lonely|terrible|awful)|"
    r"depressed|anxious|overwhelmed|exhausted|stressed|i'?m sad|i am sad)\b",
    re.IGNORECASE,
)
_POSITIVE_REPLY_RE = re.compile(
    r"\b(?:yay|great|awesome|amazing|wonderful|love it|happy|congrats|congratulations|excited|best|"
    r"so good|sounds fun|sounds nice|look at you|proud|cute|nice|that'?s huge|holy)\b",
    re.IGNORECASE,
)
_EMPATHY_REPLY_RE = re.compile(
    r"\b(?:sorry|that sounds|sounds (?:rough|exhausting|hard|awful|tough)|that'?s (?:rough|awful|terrible|hard|tough|exhausting)|"
    r"here for you|talk to me|what happened|what did (?:they|he|she|it) do|how are you feeling|you okay|that sucks|come here|"
    r"who do i need|oh no|tragedy|poor you|rough one|that'?s a lot|need to vent|want to vent|so annoying|that'?s annoying|"
    r"how many times|what a (?:jerk|nightmare))\b",
    re.IGNORECASE,
)


_SARCASTIC_REPLY_RE = re.compile(
    r"\b(?:just great,? another|oh great,? another|just what i (?:needed|wanted)|wonderful,? another|"
    r"another chance to talk about|great,? another (?:chance|day|time)|just what the world needed)\b",
    re.IGNORECASE,
)


def resolve_speech_tag(
    raw_tag: Optional[str],
    reply: str,
    user_text: str = "",
    *,
    avoid: Optional[Iterable[str]] = None,
) -> str:
    """Resolve model-provided tag (or infer one) to a canonical tag, keeping it
    consistent with the emotional content of the message."""
    canon = normalize_speech_tag(raw_tag)
    if not canon:
        return infer_speech_tag(reply, user_text, avoid=avoid)
    low = (reply or "").lower()
    try:
        user_down = _DOWN_USER_RE.search(user_text or "") is not None or infer_user_emotion(user_text or "")[0] in ("sad", "stressed", "tired")
    except Exception:
        user_down = False
    if user_down and canon not in ("sympathetic", "soft", "sad", "warm") and _EMPATHY_REPLY_RE.search(low):
        recent = [c for c in (avoid or []) if c]
        return "soft" if (recent and recent[-1] == "soft") else "sympathetic"
    if not user_down and canon in ("sad", "sympathetic") and _POSITIVE_REPLY_RE.search(low) and not _EMPATHY_REPLY_RE.search(low):
        return infer_speech_tag(reply, user_text, avoid=avoid)
    if not user_down and canon == "sad" and not re.search(r"\b(?:sad|sorry|cry|hurts?|miss|lonely|empty|tired|down|awful|terrible)\b", low):
        return infer_speech_tag(reply, user_text, avoid=avoid)
    if not user_down and canon == "sympathetic" and not _EMPATHY_REPLY_RE.search(low):
        return infer_speech_tag(reply, user_text, avoid=avoid)
    if not user_down and canon in ("happy", "excited", "playful", "warm") and _SARCASTIC_REPLY_RE.search(low):
        recent = [c for c in (avoid or []) if c]
        return "teasing" if (recent and recent[-1] == "annoyed") else "annoyed"
    return canon


def tag_emotion_payload(tag: Optional[str], reply: str = "", user_text: str = "") -> dict:
    """Frontend emotion payload from a speech tag (falls back to reply cues)."""
    canon = normalize_speech_tag(tag)
    if not canon:
        canon = infer_speech_tag(reply, user_text)
    label = TAG_TO_EMOTION.get(canon, "neutral")
    intensity = TAG_EMOTION_INTENSITY.get(canon, 0.4)
    # If the heuristic sees a clearly stronger cue consistent with the text,
    # let it influence intensity slightly without overriding an explicit tag.
    try:
        _lbl, inferred = infer_emotion(reply or "", user_text or "")
        if inferred and _lbl == label:
            intensity = max(intensity, inferred)
    except Exception:
        pass
    return {"emotion": label, "emotion_intensity": round(float(intensity), 2), "speech_tag": canon}


__all__ = [name for name in list(globals()) if not name.startswith("__")]
