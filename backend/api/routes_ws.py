"""Realtime WebSocket call endpoint."""
from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..session import CallSession
from .context import _ACTIVE_SESSIONS, services, settings

log = logging.getLogger("hikasha.main")
router = APIRouter()


@router.websocket(settings.ws_path)
async def websocket_chat(ws: WebSocket):
    await ws.accept()
    if not services.ready:
        try:
            await ws.send_text('{"type":"error","code":"not_ready","message":"models are still loading"}')
            await ws.close(code=1013)
        except Exception:
            pass
        return
    session_id = uuid.uuid4().hex[:10]
    viewer_id = ws.query_params.get("viewer_id") if hasattr(ws, "query_params") else None
    session = CallSession(ws, services, session_id, viewer_id=viewer_id)
    _ACTIVE_SESSIONS.add(session)
    log.info("session %s connected", session_id)
    try:
        await session.run()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.exception("session %s crashed: %s", session_id, exc)
    finally:
        _ACTIVE_SESSIONS.discard(session)
        log.info("session %s closed", session_id)
