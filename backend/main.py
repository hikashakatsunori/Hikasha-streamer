"""FastAPI entry point facade (application code lives in ``backend.api``).

The backend used to keep the whole app in this module; it is now split into
``backend.api.app`` (assembly/lifespan), ``routes_rest``, ``routes_ws``,
``runtime``, ``schemas``, ``logging_setup`` and ``context``.
"""
from __future__ import annotations

from .api.app import app, create_app
from .api.context import services, settings
from .api.logging_setup import configure_logging
from .api.runtime import request_server_shutdown as _request_server_shutdown


def request_server_shutdown() -> None:
    """Ask the in-process uvicorn server to exit gracefully."""
    _request_server_shutdown(app)


__all__ = [
    "app",
    "create_app",
    "configure_logging",
    "request_server_shutdown",
    "services",
    "settings",
]
