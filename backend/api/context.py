"""Shared runtime state for API routers (settings, services, active sessions)."""
from __future__ import annotations

from typing import Set

from ..config import get_settings
from ..services import AppServices
from ..session import CallSession

settings = get_settings()
services = AppServices(settings)
_ACTIVE_SESSIONS: Set[CallSession] = set()
