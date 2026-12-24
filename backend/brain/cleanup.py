"""Plain-ASCII reply cleanup and incremental sentence cleaning for Sara.

The live models (Qwen3.5 chat-completions family) produce coherent replies.
This module therefore keeps cleanup light: strip thinking/tag artifacts, markdown
and roleplay stage directions, keep plain ASCII, and drop only clearly unusable
sentences (meta/prompt leaks, assistant boilerplate, third-person body narration).
It no longer rejects ordinary words using a dictionary or example-matching.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional, Set, Tuple

from ..speech_style import extract_lead_tag, normalize_speech_tag

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_UNICODE_MAP = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
        "\u2013": ", ", "\u2014": ", ", "\u2212": "-", "\u2026": "...",
        "\u00a0": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\ufe0f": "",
    }
)
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")
_BRACKET_RE = re.compile(r"\[[^\[\]\n]{1,160}\]")
_STAGE_PAREN_RE = re.compile(r"(?<!\w)\((?:smiles?|laughs?|giggles?|chuckles?|sighs?|nods?|shrugs?|grins?|softly|beat)\)", re.IGNORECASE)
_STAGE_STAR_RE = re.compile(r"\*[^*\n]{1,60}\*")
_MARKDOWN_RE = re.compile(r"[*_`~]+")
_SPEAKER_LABEL_RE = re.compile(r"^\s*(?:sara|hika|hikasa|hikasha|assistant|ai|bot)\s*:\s*", re.IGNORECASE)

_META_LEAK_RE = re.compile(
    r"(?:\b(?:memory|retrieval) note about\b|\bprivate note\b|\bprompts? or instructions?\b|"
    r"\b(?:i'?m|i am) an? (?:ai|language model|assistant|chatbot)\b|"
    r"\bhow (?:can|may) i (?:help|assist)\b|\bis there anything else\b|\bi'?m here to help\b|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+words?\b|\blet'?s see if (?:that|this) works\b)",
    re.IGNORECASE,
)
_NARRATION_RE = re.compile(
    r"^(?:\*(?:[^*]+\*)\s*)*"
    r"(?:\b(?:sara|hika|hikasha|she|he|they|i)\b\s+)?"
    r"(?:giggles?|smiles?|laughs?|leans?|nods?|sighs?|grins?|shrugs?|whispers?|chuckles?|beams?|pouts?|tilts?|waves?)\b"
    r"[^.!?]*(?:[.!?]|$)",
    re.IGNORECASE,
)


def _clean_display_text(text: str, *, max_len: int = 1200) -> str:
    t = (text or "")[: max_len * 2]
    t = t.translate(_UNICODE_MAP)
    t = t.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    t = _CONTROL_RE.sub("", t)
    t = re.sub(r"(?is)<think[^>]*>.*?</think[^>]*>", " ", t)
    t = re.sub(r"(?i)</?think[^>]{0,12}>?", " ", t)
    t = _BRACKET_RE.sub(" ", t)
    t = _STAGE_PAREN_RE.sub(" ", t)
    t = _STAGE_STAR_RE.sub(" ", t)
    t = _MARKDOWN_RE.sub("", t)
    # A sentence that still starts with a bare narration verb ("smiles and
    # leans in.") is a leftover stage direction; drop such narration clauses.
    t = re.sub(
        r"(?:^|[.!?]\s+)(?:(?:sara|hika|hikasha|she|he|they)\s+)?"
        r"(?:giggles?|smiles?|laughs?|leans?|nods?|sighs?|grins?|shrugs?|whispers?|chuckles?|beams?|pouts?|tilts?|waves?)"
        r"\b[^.!?]*[.!?](?=\s|$)",
        " ",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\s+([.,!?;:])", r"\1", t)
    t = re.sub(r"([!?])\1{3,}", r"\1\1\1", t)
    # ASCII-only display/speech text (strip emoji/pictographs/kaomoji symbols).
    t = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in t)
    # An odd number of double quotes is always a truncation/streaming artifact
    # (e.g. 'compared to "existing.'); dropping them reads cleanly aloud.
    if t.count('"') % 2 == 1:
        t = t.replace('"', "")
    t = re.sub(r"\s+", " ", t).strip()
    return t[:max_len].strip()


def _clean_sentence_part(part: str, info: dict) -> Optional[str]:
    part = _clean_display_text(part)
    if not part:
        return None
    # Remove leading list/quote artifacts.
    part = part.strip().strip('"').strip()
    part = re.sub(r"^(?:[-+]|\d+[.)])\s+", "", part).strip()
    if not part or not re.search(r"[A-Za-z]", part):
        info["dropped_sentences"] += 1
        return None
    if _META_LEAK_RE.search(part) or _NARRATION_RE.search(part):
        info["dropped_sentences"] += 1
        return None
    if (part.count("*") % 2) == 1:
        part = part.replace("*", "")
    part = re.sub(r"\s+", " ", part).strip().rstrip(" ,;:")
    if not part:
        info["dropped_sentences"] += 1
        return None
    return part


def _finalize_reply(valid: List[str], max_chars: int = 600) -> str:
    reply = " ".join(valid).strip()
    reply = re.sub(r"\s+", " ", reply)
    if len(reply) > max_chars:
        cut = reply[:max_chars]
        last_punct = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        if last_punct > 40:
            reply = cut[: last_punct + 1]
        else:
            sp = cut.rfind(" ")
            reply = cut[:sp] if sp > 40 else cut
        reply = reply.strip()
    return reply


def clean_reply_text(reply_part: str, context_text: str = "") -> Tuple[str, dict]:
    """Clean Sara's reply text and return (clean_reply, info)."""
    info = {"artifact_cut": False, "dropped_sentences": 0, "kept_sentences": 0, "tag": ""}
    raw = reply_part or ""
    raw_tag, raw = extract_lead_tag(raw)
    info["tag"] = normalize_speech_tag(raw_tag)
    raw = _SPEAKER_LABEL_RE.sub("", raw)
    text = _clean_display_text(raw)
    parts = [p.strip() for p in _SENTENCE_RE.findall(text) if p.strip()]
    valid: List[str] = []
    for part in parts:
        cleaned = _clean_sentence_part(part, info)
        if cleaned is None:
            continue
        valid.append(cleaned)
        if len(valid) >= 5:
            break
    reply = _finalize_reply(valid)
    if not reply or not re.search(r"[A-Za-z]", reply):
        info["kept_sentences"] = 0
        return "", info
    info["kept_sentences"] = len(valid)
    return reply, info


class ReplyStreamCleaner:
    """Incremental sentence cleaner for streaming LLM tokens into TTS/UI."""

    def __init__(
        self,
        context_text: str = "",
        max_sentences: int = 5,
        reject_sentence: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.context_text = context_text
        self.max_sentences = max(1, int(max_sentences))
        self.reject_sentence = reject_sentence
        self.info = {"artifact_cut": False, "dropped_sentences": 0, "kept_sentences": 0}
        self.valid: List[str] = []
        self.buf = ""
        self._done = False

    def _cap_reached(self) -> bool:
        return len(self.valid) >= self.max_sentences

    def feed(self, delta: str) -> List[str]:
        if self._done or not delta or self._cap_reached():
            return []
        chunk = delta.replace("\r", " ").replace("\n", " ").replace("\t", " ")
        chunk = _CONTROL_RE.sub("", chunk)
        self.buf += chunk
        if not getattr(self, "_tag_checked", False) and self.buf.lstrip().startswith(("[", "{", "<")):
            _raw_tag, rest = extract_lead_tag(self.buf)
            if rest != self.buf:
                self.buf = rest
                self._tag_checked = True
        elif self.buf.strip():
            self._tag_checked = True
        out: List[str] = []
        self._drain(final=False, out=out)
        return out

    def flush(self) -> List[str]:
        out: List[str] = []
        if not self._done:
            self._drain(final=True, out=out)
            self.info["kept_sentences"] = len(self.valid)
            self.buf = ""
        return out

    def _drain(self, final: bool, out: List[str]) -> None:
        while not self._cap_reached():
            m = re.search(r"[.!?]", self.buf)
            if not m:
                break
            end = m.end()
            while end < len(self.buf) and self.buf[end] in ".!?":
                end += 1
            part = self.buf[:end].strip()
            self.buf = self.buf[end:].lstrip(" \t\r\n")
            self._emit(part, out)
        if final:
            rest = self.buf.strip()
            self.buf = ""
            if rest and not self._cap_reached():
                self._emit(rest, out)

    def _emit(self, part: str, out: List[str]) -> None:
        if not part or self._cap_reached():
            return
        cleaned = _clean_sentence_part(part, self.info)
        if not cleaned:
            return
        if self.reject_sentence is not None:
            try:
                if self.reject_sentence(cleaned):
                    self.info["dropped_sentences"] += 1
                    return
            except Exception:
                pass
        self.valid.append(cleaned)
        out.append(cleaned)


def parse_raw_response(raw: str, context_text: str = "") -> Tuple[str, str, dict]:
    """Clean a raw completion into (reply, thought="", info)."""
    reply, info = clean_reply_text(raw, context_text=context_text)
    return reply, "", info


__all__ = [name for name in list(globals()) if not name.startswith("__")]
