"""Process shutdown helpers shared by REST routes and the app entry point."""
from __future__ import annotations

import logging
import os
import signal

log = logging.getLogger("hikasha.main")


def request_server_shutdown(app) -> None:
    """Ask the in-process uvicorn server to exit gracefully (Ctrl+C equivalent)."""
    srv = getattr(app.state, "uvicorn_server", None)
    if srv is not None:
        srv.should_exit = True
        return
    # Fallback when run under an external uvicorn CLI: send our own process an
    # interrupt signal so uvicorn/lifespan (llama-server stop, memory close) run.
    try:
        os.kill(os.getpid(), signal.SIGINT)
    except Exception:
        os._exit(0)
