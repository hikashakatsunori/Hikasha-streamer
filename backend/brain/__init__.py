"""Sara brain subpackage (prompt construction, filtering, cleanup, client)."""
from __future__ import annotations

from .brain import HikaBrain, LLMCancelled, LLMError, LLMResult
from .cleanup import ReplyStreamCleaner, clean_reply_text, parse_raw_response
from .fallbacks import (
    _FALLBACKS_BY_MOOD,
    _VARIED_FALLBACKS,
    _is_down_user,
    _normalize_for_repeat,
    _pick_varied_fallback,
    _reply_is_conversational,
    _reply_is_repetitive,
    _retry_hint,
)
from .prompting import _sanitize_plan, plan_messages
from .server import LlamaServerManager

__all__ = [name for name in list(globals()) if not name.startswith("__")] + [
    "_FALLBACKS_BY_MOOD",
    "_VARIED_FALLBACKS",
    "_is_down_user",
    "_normalize_for_repeat",
    "_pick_varied_fallback",
    "_reply_is_conversational",
    "_reply_is_repetitive",
    "_retry_hint",
    "_sanitize_plan",
    "plan_messages",
]
