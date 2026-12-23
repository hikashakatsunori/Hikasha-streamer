"""Explicitly re-embed stored memories with hs-embed-1 on CPU.

This is an administrative/recovery command; normal startup only indexes
missing/stale embeddings in the background and never regenerates all vectors.

Usage:
    python scripts/reindex_memory_embeddings.py [--force] [--viewer-id local]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import Settings  # noqa: E402
from backend.memory import ConversationMemory  # noqa: E402
from backend.memory.embeddings import EmbeddingService  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Reindex Hikasha memory embeddings (hs-embed-1 CPU)")
    ap.add_argument("--force", action="store_true", help="re-embed even if a current valid embedding exists")
    ap.add_argument("--viewer-id", default=None, help="limit to one viewer (plus self/public facts)")
    ap.add_argument("--home", type=Path, default=None, help="HIKASHA_HOME")
    args = ap.parse_args()
    if args.home:
        os.environ["HIKASHA_HOME"] = str(args.home)
    settings = Settings()
    settings.ensure_dirs()
    svc = EmbeddingService(
        settings.embedding_model_dir,
        enabled=True,
        required=True,
        max_tokens=settings.embedding_max_tokens,
        intra_threads=settings.embedding_intra_threads,
        inter_threads=settings.embedding_inter_threads,
        batch_size=settings.embedding_batch_size,
        max_concurrent=settings.embedding_max_concurrent,
        queue_size=settings.embedding_queue_size,
        timeout_ms=settings.embedding_timeout_ms,
        index_timeout_ms=settings.embedding_index_timeout_ms,
        shutdown_timeout_ms=settings.embedding_shutdown_timeout_ms,
        warmup=True,
    )
    try:
        svc.load()
        mem = ConversationMemory(
            Path(settings.memory_db_path),
            enabled=True,
            embedding_service=svc,
            hybrid_enabled=settings.embedding_hybrid_enabled,
            auto_index=False,
        )
        mem.initialize()
        stats = mem.reindex_embeddings(force=args.force, viewer_id=args.viewer_id)
        mem.close()
        print(json.dumps(stats, indent=2))
        return 0 if stats.get("ok") and not stats.get("failed") else 1
    finally:
        svc.close()


if __name__ == "__main__":
    raise SystemExit(main())
