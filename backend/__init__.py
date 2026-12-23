"""Hikasha AI VTuber backend package.

Importing this package applies environment settings early enough that
downstream libraries (torch, transformers, moshi, llama.cpp) pick them up.
"""

from .config import get_settings

settings = get_settings()

from .env_setup import setup_environment  # noqa: E402

setup_environment(settings)
