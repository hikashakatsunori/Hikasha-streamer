"""Public facade for the Sara brain package (see ``backend.brain``)."""
from __future__ import annotations

from .brain import (
    HikaBrain,
    LLMCancelled,
    LLMError,
    LLMResult,
    LlamaServerManager,
    ReplyStreamCleaner,
    clean_reply_text,
    parse_raw_response,
)
from .brain.fallbacks import (
    _FALLBACKS_BY_MOOD,
    _is_down_user,
    _pick_varied_fallback,
    _reply_is_conversational,
    _reply_is_repetitive,
    _retry_hint,
)

__all__ = [
    "LLMCancelled",
    "LLMError",
    "LLMResult",
    "LlamaServerManager",
    "HikaBrain",
    "ReplyStreamCleaner",
    "clean_reply_text",
    "parse_raw_response",
]
