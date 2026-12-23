"""Download the exact four model components used by the Hikasha backend.

Run inside the backend virtual environment:
    python scripts/download_models.py

Large files are stored under ``%HIKASHA_HOME%\\models`` (default
``~/HikashaAI/models``) so the project drive does not need tens of gigabytes.

Models:
  * unsloth/Qwen3.5-4B-GGUF
        -> Qwen3.5-4B-Q4_K_M.gguf (~2.7 GB; stored in HIKASHA_HOME\models\qwen-3.5-4b-base)
  * FireRedTeam/FireRedVAD             -> Stream-VAD + VAD + AED (CPU, ~7 MB)
  * Edge0/Audio8-ASR-0.1B              -> Transformers checkpoint (~0.63 GB)
  * herimor/voxtream3                  -> model.safetensors (946 MB, the big model only)
  * hindsight-ai/hs-embed-1 (pinned)   -> onnx/model.onnx + tokenizer/config (CPU INT8 ONNX)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", type=Path, default=None, help="HIKASHA_HOME (default ~/HikashaAI)")
    ap.add_argument("--skip-extras", action="store_true", help="skip Mimi tokenizer / RedimNet2 warm downloads")
    args = ap.parse_args()

    home = Path(args.home) if args.home else Path(os.environ.get("HIKASHA_HOME", str(Path.home() / "HikashaAI")))
    home = home.expanduser()
    models = home / "models"
    hf_home = home / "hf"
    torch_home = home / "torch_cache"
    for d in (home, models, hf_home, torch_home, home / "logs", home / "data" / "voices", home / "tmp"):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(hf_home)
    os.environ.setdefault("TORCH_HOME", str(torch_home))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    from huggingface_hub import hf_hub_download, snapshot_download

    from backend.config import LLM_MODEL_DIRNAME, LLM_MODEL_FILENAME, LLM_REPO_ID, find_cached_gguf

    # 1. Hika brain: unsloth/Qwen3.5-4B-GGUF (Q4_K_M, ~2.7 GB).
    print(f"\n[1/5] {LLM_MODEL_FILENAME}")
    local = models / LLM_MODEL_DIRNAME / LLM_MODEL_FILENAME
    cached = find_cached_gguf()
    if cached is not None:
        print("  already in default Hugging Face cache ->", cached)
    elif local.is_file():
        print("  already downloaded ->", local)
    else:
        p = snapshot_download(
            LLM_REPO_ID,
            local_dir=str(models / LLM_MODEL_DIRNAME),
            allow_patterns=[LLM_MODEL_FILENAME],
        )
        print("  ->", Path(p) / LLM_MODEL_FILENAME)

    # 2. FireRedVAD (streaming model for calls + batch model for voice validation + AED optional).
    print("\n[2/5] FireRedVAD")
    p = snapshot_download(
        "FireRedTeam/FireRedVAD",
        local_dir=str(models / "fireredvad"),
        allow_patterns=["Stream-VAD/*", "VAD/*", "AED/*", "config.yaml"],
    )
    print("  ->", p)

    # 3. Audio8-ASR-0.1B (skip the demo video / eval results).
    print("\n[3/5] Audio8-ASR-0.1B")
    p = snapshot_download(
        "Edge0/Audio8-ASR-0.1B",
        local_dir=str(models / "audio8"),
        ignore_patterns=["assets/*", ".eval_results/*"],
    )
    print("  ->", p)

    # 4. VoXtream3: only the big GPU model (model.safetensors, 946 MB), config and phoneme vocab.
    print("\n[4/5] VoXtream3 (model.safetensors, 946 MB)")
    p = snapshot_download(
        "herimor/voxtream3",
        local_dir=str(models / "voxtream3"),
        allow_patterns=["model.safetensors", "config.json", "phoneme_vocab.json"],
    )
    model_file = Path(p) / "model.safetensors"
    print("  ->", model_file, f"({model_file.stat().st_size / 1_000_000:.1f} MB)")

    if not args.skip_extras:
        print("\nExtras: Mimi tokenizer (kyutai/moshiko-pytorch-bf16) + RedimNet2 speaker encoder")
        try:
            os.environ["HF_HUB_OFFLINE"] = "0"
            mimi = hf_hub_download("kyutai/moshiko-pytorch-bf16", "tokenizer-e351c8d8-checkpoint125.safetensors")
            print("  Mimi tokenizer ->", mimi)
        except Exception as exc:
            print("  WARNING: could not pre-download Mimi tokenizer:", exc)
        try:
            import torch

            orig = torch.hub.load

            def _load(repo_or_dir, *a, **kw):
                if isinstance(repo_or_dir, str) and "redimnet2" in repo_or_dir:
                    kw.setdefault("skip_validation", True)
                return orig(repo_or_dir, *a, **kw)

            torch.hub.load = _load  # type: ignore[assignment]
            torch.hub.load(
                "PalabraAI/redimnet2:main",
                "redimnet2",
                model_name="b3",
                train_type="lm",
                dataset="vb2+vox2+cnc2_v0",
                trust_repo=True,
                verbose=False,
            )
            print("  RedimNet2 b3 weights cached in", torch_home / "hub" / "checkpoints")
        except Exception as exc:
            print("  WARNING: could not pre-download RedimNet2:", exc)

    # 5. hs-embed-1 CPU memory embeddings (pinned revision; ONNX + tokenizer configs only).
    print("\n[5/5] hs-embed-1 (CPU INT8 ONNX, pinned revision)")
    from backend.memory.embedding_model import HS_EMBED_ARTIFACTS, HS_EMBED_MODEL_ID, HS_EMBED_REVISION, download_artifacts
    emb_dir = models / "embeddings" / "hs-embed-1"
    dl = download_artifacts(emb_dir, repo_id=HS_EMBED_MODEL_ID, revision=HS_EMBED_REVISION)
    for rel in HS_EMBED_ARTIFACTS:
        print(f"  {rel}: {dl['results'][rel]}")
    print("  ->", emb_dir)

    print("\nAll model files are ready under", models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

