"""FastAPI application assembly and lifespan management."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .context import _ACTIVE_SESSIONS, services
from .logging_setup import configure_logging
from .routes_rest import router as rest_router
from .routes_ws import router as ws_router

log = logging.getLogger("hikasha.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    log.info("Hikasha backend process starting (pid=%s)", os.getpid())
    await services.startup()
    try:
        yield
    finally:
        # Close any live websocket sessions cleanly.
        for session in list(_ACTIVE_SESSIONS):
            try:
                await session.close()
            except Exception:
                pass
        await services.shutdown()
        log.info("Hikasha backend stopped")


def create_app() -> FastAPI:
    application = FastAPI(
        title="Hikasha AI VTuber Backend",
        version="1.0.0",
        description=(
            "Local realtime voice backend: FireRedVAD + Audio8-ASR-0.1B + "
            "Qwen3.5-4B base (Hika) + VoXtream3 voice-cloned TTS."
        ),
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(rest_router)
    application.include_router(ws_router)
    return application


app = create_app()
