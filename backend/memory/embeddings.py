"""hs-embed-1 embedding subsystem facade.

The implementation is split into:
  * ``embedder.py``         - tokenizer + ONNX Runtime model, pooling/normalization
  * ``embedding_service.py`` - bounded priority worker, batching, timeouts, shutdown
"""

from __future__ import annotations

from .embedder import HsEmbed1Embedder, normalize_embedding_text
from .embedding_service import EmbeddingService

__all__ = ["EmbeddingService", "HsEmbed1Embedder", "normalize_embedding_text"]
