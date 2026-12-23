"""``python -m backend`` entry point."""

from __future__ import annotations

import uvicorn

from .config import get_settings


def main() -> None:
    settings = get_settings()
    config = uvicorn.Config(
        "backend.main:app",
        host=settings.server_host,
        port=settings.server_port,
        log_level=settings.log_level.lower(),
        ws_max_size=16 * 1024 * 1024,
        timeout_keep_alive=30,
        access_log=False,
    )
    server = uvicorn.Server(config)
    # Expose the server instance so POST /api/shutdown can trigger a graceful
    # exit (which runs lifespan shutdown -> stops llama-server, closes memory).
    import backend.main as backend_main

    backend_main.app.state.uvicorn_server = server
    server.run()


if __name__ == "__main__":
    main()
