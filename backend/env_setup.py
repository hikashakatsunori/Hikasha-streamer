"""Environment bootstrap that must run before torch / moshi / voxtream imports."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .config import Settings

log = logging.getLogger("hikasha.env")


def setup_environment(settings: "Settings") -> None:
    settings.ensure_dirs()

    os.environ["HF_HOME"] = str(settings.hf_home)
    os.environ.setdefault("TORCH_HOME", str(settings.torch_home))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    # Moshi uses torch.compile for RoPE, which requires Triton.  Triton is not
    # available on Windows, so keep PyTorch in eager mode.  VoXtream's own CUDA
    # graphs still work (they use torch.cuda.CUDAGraph, not torch.compile).
    os.environ["NO_TORCH_COMPILE"] = "1"

    if settings.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # espeak-ng shared library bundled in the espeakng-loader wheel.  VoXtream
    # invokes the library through ctypes for low-latency phonemization.
    try:
        import espeakng_loader

        os.environ.setdefault("ESPEAK_LIBRARY", espeakng_loader.get_library_path())
        os.environ.setdefault("ESPEAK_DATA_PATH", espeakng_loader.get_data_path())
    except Exception as exc:  # pragma: no cover - only when dependency missing
        log.warning("espeakng-loader is not available: %s", exc)
