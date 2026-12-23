"""Download and verify the pinned hs-embed-1 CPU ONNX artifacts.

Usage:
    python scripts/download_embedding_model.py [--home C:\\Users\\hikasha\\HikashaAI]
    python scripts/download_embedding_model.py --verify-only
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.memory.embedding_model import (  # noqa: E402
    EmbeddingModelError,
    HS_EMBED_ARTIFACTS,
    HS_EMBED_MODEL_ID,
    HS_EMBED_REVISION,
    check_artifacts,
    download_artifacts,
    format_progress,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download/verify hs-embed-1 CPU ONNX artifacts (pinned revision)")
    ap.add_argument("--home", type=Path, default=None, help="HIKASHA_HOME (default ~/HikashaAI)")
    ap.add_argument("--model-dir", type=Path, default=None, help="override embedding model directory")
    ap.add_argument("--verify-only", action="store_true", help="verify existing files, never download")
    args = ap.parse_args()

    home = Path(args.home) if args.home else Path(os.environ.get("HIKASHA_HOME", str(Path.home() / "HikashaAI")))
    model_dir = Path(args.model_dir) if args.model_dir else home / "models" / "embeddings" / "hs-embed-1"
    print(f"Model:   {HS_EMBED_MODEL_ID}")
    print(f"Revision:{HS_EMBED_REVISION}")
    print(f"Target:  {model_dir}")
    try:
        if args.verify_only:
            check = check_artifacts(model_dir, verify_hashes=True, check_content=True)
        else:
            dl = download_artifacts(model_dir, progress=format_progress)
            for rel, status in dl["results"].items():
                print(f"  {rel}: {status}")
            check = dl["check"]
    except EmbeddingModelError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not check["ok"]:
        print("Verification FAILED:", file=sys.stderr)
        for p in check["problems"]:
            print(" -", p, file=sys.stderr)
        return 1
    print("Verification OK (all pinned files present, sizes and SHA-256 match):")
    for rel, meta in HS_EMBED_ARTIFACTS.items():
        print(f"  {rel}  {int(meta['size'])} bytes  sha256={str(meta['sha256'])[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
