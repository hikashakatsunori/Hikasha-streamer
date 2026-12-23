"""Lightweight deterministic emotion cues for avatar reactions.

Hika does not emit structured emotion labels, so this module derives a small
set of stable cues from the cleaned spoken reply and the user's words.  The
labels drive the frontend Live2D expression layer (brows/eyes/cheek/mouth form,
head tilt, motion choice) and the conversation UI's mood indicator.  No extra
neural model is involved.
"""

from __future__ import annotations

import re
from typing import Dict, Tuple

_WORD_RE = re.compile(r"[a-z']+")

# Reply cues ordered from strongest/most specific to neutral.
_REPLY_CUES = {
    "excited": [
        "congrats", "congratulations", "yay", "woohoo", "no way", "amazing", "awesome",
        "fantastic", "so proud", "proud of you", "we have to celebrate", "let's celebrate",
        "that's huge", "what great news", "so happy for you", "you did it",
    ],
    "happy": [
        "aww", "love", "happy", "glad", "great", "good news", "nice", "wonderful", "sweet",
        "cute", "sounds good", "sounds fun", "sounds nice", "of course", "thank you",
        "you're welcome", "good night", "get some rest", "sleep tight", "proud",
    ],
    "playful": [
        "haha", "lol", "hehe", "tease", "silly", "dork", "you're impossible", "dramatic",
        "trouble", "mischief", "look who", "well well", "oh really", "smooth", "nice try",
    ],
    "sympathetic": [
        "sorry", "aw", "aww", "aw man", "that's rough", "that is rough", "that sounds rough",
        "sounds rough", "that's tough", "that is tough", "sounds tough", "that's awful",
        "that is awful", "that's terrible", "that is terrible", "that sucks", "exhausting",
        "overwhelmed", "rough day", "hard day", "long day", "that's hard", "that is hard",
        "that's a lot", "that is a lot", "too much", "on your side", "not fair", "ridiculous",
        "nightmare", "you deserve", "take a break", "breathe", "one step at a time",
        "sounds heavy", "sounds really heavy", "heavy to carry", "that's heavy", "that is heavy",
        "how are you holding up", "want to talk about it", "wanna talk about it",
        "want to talk", "if you want to talk",
    ],
    "curious": [
        "what happened", "tell me", "how come", "really", "wait", "hmm", "what do you mean",
        "then what", "what else", "how did", "why do", "who was", "where did", "how was",
    ],
    "sad": [
        "i'm sorry", "miss you", "that's sad", "heartbreaking", "i feel bad", "that hurts",
    ],
}

_USER_CUES = {
    "excited": [
        "got the job", "i got the job", "got in", "passed", "i did it", "we did it", "promotion",
        "bonus", "won", "winner", "amazing", "awesome", "yay", "congrats", "congratulations",
        "so excited", "can't wait", "best day", "great news", "good news",
    ],
    "happy": [
        "happy", "glad", "good day", "great day", "fun", "lovely", "wonderful", "excited",
        "i love", "loved it", "went well", "feeling good", "feeling great",
    ],
    "tired": [
        "exhausted", "exhausting", "tired", "sleepy", "slept badly", "can't sleep", "long day",
        "drained", "drain", "worn out", "no energy", "burned out", "burnt out", "want to sleep",
        "just want to sleep",
    ],
    "stressed": [
        "stressed", "stress", "overwhelmed", "overthinking", "too much", "deadlines", "deadline",
        "three deadlines", "piling up", "pile", "pressured", "anxiety", "anxious", "panic",
        "worried", "a mess", "bad at saying no", "can't say no", "work was a mess", "dumped",
        "might quit", "want to quit", "quit my job", "thinking about quitting", "not think about it",
    ],
    "sad": [
        "sad", "down", "depressed", "lonely", "crying", "cried", "hurt", "heartbroken", "miss",
        "miserable", "hopeless", "feeling low", "feel low", "feeling kinda down", "feel down",
        "rough day", "bad day", "hard day", "terrible day", "awful day", "rough day at work",
        "not good enough", "not enough", "worthless", "a failure", "like a failure",
    ],
    "angry": [
        "angry", "furious", "pissed", "hate", "ridiculous", "unfair", "not fair", "mad",
        "annoyed", "frustrated", "frustrating", "sick of", "acted like it was normal",
    ],
}


def _exclaim_count(text: str) -> int:
    return text.count("!")


def infer_emotion(reply: str, user_text: str = "") -> Tuple[str, float]:
    """Return (label, intensity 0..1) for the assistant's spoken reply.

    Labels: ``excited``, ``happy``, ``playful``, ``sympathetic``, ``curious``,
    ``sad``, ``neutral``.  Priority favours empathy for heavy user messages and
    celebration for clearly good news.
    """
    text = (reply or "").lower().strip()
    if not text:
        return "neutral", 0.0
    words = _WORD_RE.findall(text)
    scores: Dict[str, float] = {}
    for label, phrases in _REPLY_CUES.items():
        score = 0.0
        for phrase in phrases:
            if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", text):
                score += 1.0
        if label == "sympathetic" and score:
            # "I'm sorry" / "aw" are strong caring cues; "sorry" alone is softer.
            score += 0.35
        if label == "curious":
            if "?" in text:
                score += 0.9
            if len(words) <= 6 and "?" in text:
                score += 0.3
        if label == "excited" and score and "!" in text:
            # Only amplify an already-excited reply; "!" alone ("Sure thing!")
            # must not turn neutral exclamations into excitement.
            score += 0.4
        if label == "playful" and score and _exclaim_count(text) >= 1:
            score += 0.15
        if score:
            scores[label] = score
    # "I'm sorry" can be sympathy or apology; treat it as caring in this friend persona.
    if not scores:
        # A bare question is curiosity; otherwise warm neutral.
        if "?" in text:
            return "curious", 0.45
        return "neutral", 0.25

    # Tie-break priority: excited > sympathetic > happy > playful > sad > curious.
    priority = {"excited": 5, "sympathetic": 4, "happy": 3, "playful": 2, "sad": 1, "curious": 0}
    label, top = max(scores.items(), key=lambda kv: (kv[1], priority.get(kv[0], 0)))
    intensity = min(1.0, 0.45 + 0.22 * top)
    # If the reply explicitly reacts to a low mood, keep the caring expression strong.
    user_e = infer_user_emotion(user_text)[0] if user_text else "neutral"
    if user_e in ("stressed", "sad", "tired", "angry") and label in ("happy", "playful", "neutral", "curious"):
        label, intensity = "sympathetic", max(0.62, intensity)
    if user_e == "excited" and label == "happy":
        label, intensity = "excited", max(0.78, intensity)
    return label, round(float(intensity), 2)


def infer_user_emotion(text: str) -> Tuple[str, float]:
    """Return (label, intensity) for the user's words.

    Labels: ``excited``, ``happy``, ``tired``, ``stressed``, ``sad``, ``angry``,
    ``neutral``.
    """
    low = (text or "").lower().strip()
    if not low:
        return "neutral", 0.0
    scores: Dict[str, float] = {}
    for label, phrases in _USER_CUES.items():
        score = 0.0
        for phrase in phrases:
            if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", low):
                score += 1.0
        if label == "excited" and "!" in low and score:
            score += 0.3
        if score:
            scores[label] = score
    if not scores:
        return "neutral", 0.2
    priority = {"excited": 6, "sad": 5, "stressed": 4, "tired": 3, "angry": 2, "happy": 1}
    label, top = max(scores.items(), key=lambda kv: (kv[1], priority.get(kv[0], 0)))
    # Heavy clusters lean toward stress unless explicit sadness dominates.
    if scores.get("sad", 0) >= 2:
        label = "sad"
    intensity = min(1.0, 0.45 + 0.22 * top)
    return label, round(float(intensity), 2)


def emotion_payload(reply: str, user_text: str = "") -> dict:
    label, intensity = infer_emotion(reply, user_text)
    return {"emotion": label, "emotion_intensity": intensity}


def user_emotion_payload(text: str) -> dict:
    # For the UI/avatar we distinguish tired/stressed/etc. from the assistant's
    # narrower spoken-expression labels.
    label, intensity = infer_user_emotion(text)
    return {"user_emotion": label, "user_emotion_intensity": intensity}
