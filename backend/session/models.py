"""Session data types, constants and low-VRAM streaming gate."""
from __future__ import annotations

import asyncio
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000

from .tails import _QUESTION_TAILS  # noqa: E402

# A farewell needs no follow-up question; appending "What about you?" after
# "catch you tomorrow" sounds like a machine refusing to hang up.
_FAREWELL_USER_RE = re.compile(
    r"\b(?:bye|goodbye|good\s*night|talk to you later|see you(?: later| soon| tomorrow)?|"
    r"catch you later|have to go|got to go|gotta go|i'?m off|heading out)\b",
    re.IGNORECASE,
)
_FAREWELL_REPLY_RE = re.compile(
    r"\b(?:bye|goodbye|good\s*night|talk (?:to you )?(?:later|soon|tomorrow)|"
    r"see you(?: later| soon| tomorrow)?|catch you (?:later|soon|tomorrow)|take care|"
    r"have a (?:good|great|nice) (?:day|night|evening|one)|get some rest)\b",
    re.IGNORECASE,
)


def _gpu_streaming_headroom_ok(min_free_mb: float = 320.0) -> bool:
    """True when there is enough free device memory to overlap LLM + TTS.

    Sentence-streamed TTS synthesizes the first sentences while Hika is
    still generating.  That overlap needs GPU headroom; when another app (e.g.
    a game engine) has the 6 GB card nearly full, concurrent GPU work makes
    Windows page model weights to shared memory and stalls both models.  In
    that case fall back to waiting for the full reply before TTS.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return True
        free, _total = torch.cuda.mem_get_info()
        return (float(free) / (1024.0 * 1024.0)) >= float(min_free_mb)
    except Exception:
        return True


@dataclass
class ActiveTurn:
    turn_id: str
    source: str  # "voice" | "text"
    created_at: float = field(default_factory=time.perf_counter)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    task: Optional[asyncio.Task] = None
    cancelled: bool = False
    tts_started: bool = False
    assistant_started: bool = False
    user_text: str = ""
    streamed_reply: str = ""
    reply: str = ""
    audio: Optional[np.ndarray] = None
    asr_ms: Optional[float] = None
    llm_ms: Optional[float] = None
    tts_total_ms: Optional[float] = None
    pipeline_started_at: float = field(default_factory=time.perf_counter)
    first_sentence_ms: Optional[float] = None
    streaming_tts: bool = False
    speech_tag: str = "neutral"
    memory_meta: dict = field(default_factory=dict)
    emotion: dict = field(default_factory=dict)

__all__ = [
    "INPUT_SAMPLE_RATE",
    "OUTPUT_SAMPLE_RATE",
    "_QUESTION_TAILS",
    "_FAREWELL_USER_RE",
    "_FAREWELL_REPLY_RE",
    "_gpu_streaming_headroom_ok",
    "ActiveTurn",
]
