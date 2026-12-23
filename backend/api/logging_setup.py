"""Logging configuration for the backend process."""
from __future__ import annotations

import logging

from .context import settings


def configure_logging() -> None:
    settings.ensure_dirs()
    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    if not any(getattr(h, "_hikasha_console", False) for h in root.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        sh._hikasha_console = True  # type: ignore[attr-defined]
        root.addHandler(sh)
    if not any(getattr(h, "_hikasha_file", False) for h in root.handlers):
        try:
            fh = logging.FileHandler(settings.backend_log_path, mode="w", encoding="utf-8")
            fh.setFormatter(fmt)
            fh._hikasha_file = True  # type: ignore[attr-defined]
            root.addHandler(fh)
        except Exception:
            pass
    # Noisy third-party loggers.
    for name in ("httpx", "httpcore", "urllib3", "transformers", "huggingface_hub", "fsspec", "filelock"):
        logging.getLogger(name).setLevel(logging.WARNING)
