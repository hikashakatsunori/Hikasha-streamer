"""Pydantic request models for the REST API."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    history: List[dict] = Field(default_factory=list)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    voice: Optional[str] = None
    language: Optional[str] = None
    tag: Optional[str] = Field(default=None, max_length=24)


class ModelActionRequest(BaseModel):
    model: str = Field(default="all", max_length=40)
