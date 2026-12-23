"""Per-connection call session package."""
from __future__ import annotations

from .core import CallSession
from .models import (
    INPUT_SAMPLE_RATE,
    OUTPUT_SAMPLE_RATE,
    ActiveTurn,
    _gpu_streaming_headroom_ok,
)
from .pipeline import ReplyPipelineMixin

__all__ = [
    "CallSession",
    "ActiveTurn",
    "ReplyPipelineMixin",
    "INPUT_SAMPLE_RATE",
    "OUTPUT_SAMPLE_RATE",
]
