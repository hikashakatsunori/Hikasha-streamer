"""Pinned hs-embed-1 (hindsight-ai/hs-embed-1) CPU ONNX artifact management.

Only the official CPU ONNX export + tokenizer/config files are used.  The
FP16 `model.safetensors` and documentation assets are deliberately excluded.
All downloads are pinned to a verified Hugging Face revision and validated by
size and SHA-256 before the model is loaded.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional

log = logging.getLogger("hikasha.memory.embedding")

HS_EMBED_MODEL_ID = "hindsight-ai/hs-embed-1"
HS_EMBED_REVISION = "241c31fa81801ed1fedc5370a008b89d8ccba025"
HS_EMBED_DIM = 384
HS_EMBED_MAX_TOKENS = 8192

# Official files required for CPU ONNX inference.  Hashes are the Hugging Face
# LFS / git blob SHA-256 values at the pinned revision, verified after download.
HS_EMBED_ARTIFACTS: Dict[str, Dict[str, object]] = {
    "onnx/model.onnx": {
        "size": 152245964,
        "sha256": "ad880bb19889113774d139ca02c20d4eeda936ebefb3e0d647492b20968ce432",
    },
    "tokenizer.json": {
        "size": 34363286,
        "sha256": "f34b44a6dc8a0eef651bfa10e8325057530152606a69d9c3b6ae02efb1558f0a",
    },
    "tokenizer_config.json": {
        "size": 613,
        "sha256": "57fe0be2dd693c002ded76d476e3e4f280f8756f7a9c130bc9d7c6005044dda8",
    },
    "config.json": {
        "size": 1636,
        "sha256": "2085fb758dee656c5081c0273b64b450c2b07c71178a5e9478eac322ce43b4c0",
    },
    "1_Pooling/config.json": {
        "size": 297,
        "sha256": "bcba049ffc874982ba08f4f6f92d6fce2f0314c5d99e5db552df0e3bce1340ec",
    },
    "sentence_bert_config.json": {
        "size": 55,
        "sha256": "23aa234ef6021d513cdf56947c07aaa6977000d85dcd1fd423f650b3382a39ca",
    },
    "config_sentence_transformers.json": {
        "size": 284,
        "sha256": "d5a76f9e9a8fed4c066ed9c2e71ba66494e629ea732f0bce4137f75d55ef4422",
    },
    "modules.json": {
        "size": 230,
        "sha256": "0580fad756940809b1bc064ce1e7c1275c8b0dd80869562fe0abeb6f7059cb97",
    },
}


class EmbeddingModelError(RuntimeError):
    """Raised when the pinned hs-embed-1 artifacts are missing/invalid."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_url(repo_id: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"


def _check_json_semantics(model_dir: Path) -> list[str]:
    problems: list[str] = []
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if int(cfg.get("hidden_size", 0)) != HS_EMBED_DIM:
            problems.append(f"config.json hidden_size={cfg.get('hidden_size')} (expected {HS_EMBED_DIM})")
        if int(cfg.get("max_position_embeddings", 0)) < HS_EMBED_MAX_TOKENS:
            problems.append(
                f"config.json max_position_embeddings={cfg.get('max_position_embeddings')} (expected >= {HS_EMBED_MAX_TOKENS})"
            )
    except Exception as exc:
        problems.append(f"config.json unreadable: {exc}")
    try:
        pool = json.loads((model_dir / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
        if not pool.get("pooling_mode_mean_tokens"):
            problems.append("1_Pooling/config.json does not enable mean token pooling")
        if int(pool.get("word_embedding_dimension", 0)) != HS_EMBED_DIM:
            problems.append(f"pooling word_embedding_dimension={pool.get('word_embedding_dimension')} (expected {HS_EMBED_DIM})")
    except Exception as exc:
        problems.append(f"1_Pooling/config.json unreadable: {exc}")
    try:
        st = json.loads((model_dir / "config_sentence_transformers.json").read_text(encoding="utf-8"))
        if st.get("similarity_fn_name") not in (None, "cosine"):
            problems.append(f"similarity_fn_name={st.get('similarity_fn_name')} (expected cosine)")
        prompts = st.get("prompts") or {}
        if any(v not in ("", None) for v in prompts.values()):
            problems.append(f"unexpected query/document prompts configured: {prompts}")
    except Exception as exc:
        problems.append(f"config_sentence_transformers.json unreadable: {exc}")
    try:
        tcfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        if int(tcfg.get("max_length", 0)) < HS_EMBED_MAX_TOKENS:
            problems.append(f"tokenizer_config max_length={tcfg.get('max_length')} (expected >= {HS_EMBED_MAX_TOKENS})")
    except Exception as exc:
        problems.append(f"tokenizer_config.json unreadable: {exc}")
    return problems


def check_artifacts(model_dir: Path, *, verify_hashes: bool = True, check_content: bool = True) -> dict:
    """Validate the pinned artifact set without downloading anything."""
    model_dir = Path(model_dir)
    problems: list[str] = []
    files: dict[str, dict] = {}
    for rel, meta in HS_EMBED_ARTIFACTS.items():
        path = model_dir / rel
        expected_size = int(meta["size"])
        info = {"path": str(path), "exists": path.is_file(), "size": 0, "expected_size": expected_size, "sha256": None, "expected_sha256": meta["sha256"]}
        if not path.is_file():
            problems.append(f"missing file: {rel}")
            files[rel] = info
            continue
        actual_size = path.stat().st_size
        info["size"] = actual_size
        if actual_size != expected_size:
            problems.append(f"size mismatch for {rel}: {actual_size} != {expected_size}")
        if verify_hashes:
            digest = sha256_file(path)
            info["sha256"] = digest
            if digest != meta["sha256"]:
                problems.append(f"sha256 mismatch for {rel}: {digest[:12]}... != {str(meta['sha256'])[:12]}...")
        files[rel] = info
    if check_content and not problems:
        problems.extend(_check_json_semantics(model_dir))
    return {
        "ok": not problems,
        "model_dir": str(model_dir),
        "model_id": HS_EMBED_MODEL_ID,
        "revision": HS_EMBED_REVISION,
        "problems": problems,
        "files": files,
    }


def _download_one(
    url: str,
    dst: Path,
    *,
    expected_size: int,
    expected_sha256: Optional[str],
    progress: Optional[Callable[[str, int, int], None]] = None,
    timeout: float = 120.0,
    retries: int = 3,
) -> tuple[bool, str]:
    """Download one file with HTTP Range resume, retrying transient failures."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    if dst.exists():
        if dst.stat().st_size == expected_size and (expected_sha256 is None or sha256_file(dst) == expected_sha256):
            return False, "already-present"
        dst.unlink()
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            if existing > expected_size:
                part.unlink(missing_ok=True)
                existing = 0
            headers = {"User-Agent": "Hikasha-hs-embed-download/1.0"}
            if existing:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if existing and status != 206:
                    existing = 0
                    part.unlink(missing_ok=True)
                mode = "ab" if existing and status == 206 else "wb"
                done = existing
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(str(dst), done, expected_size)
            size = part.stat().st_size
            if size != expected_size:
                raise EmbeddingModelError(f"download incomplete for {dst.name}: {size} != {expected_size}")
            if expected_sha256 is not None:
                digest = sha256_file(part)
                if digest != expected_sha256:
                    part.unlink(missing_ok=True)
                    raise EmbeddingModelError(
                        f"integrity check failed for {dst.name}: sha256 {digest} != {expected_sha256}"
                    )
            if dst.exists():
                dst.unlink()
            part.replace(dst)
            return True, "downloaded"
        except Exception as exc:  # noqa: BLE001 - retried and reported
            last_error = exc
            log.warning("[MemoryEmbedding] download attempt %d/%d failed for %s: %s", attempt, retries, dst.name, exc)
            if attempt < retries:
                time.sleep(min(2.0 * attempt, 5.0))
    raise EmbeddingModelError(f"could not download {dst.name}: {last_error}")


def download_artifacts(
    model_dir: Path,
    *,
    repo_id: str = HS_EMBED_MODEL_ID,
    revision: str = HS_EMBED_REVISION,
    progress: Optional[Callable[[str, int, int], None]] = None,
    allow_unpinned_revision: bool = False,
) -> dict:
    """Download/verify the pinned CPU ONNX artifact set into ``model_dir``."""
    if revision != HS_EMBED_REVISION and not allow_unpinned_revision:
        raise EmbeddingModelError(f"refusing unpinned hs-embed-1 revision {revision!r}; expected {HS_EMBED_REVISION}")
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    for rel, meta in HS_EMBED_ARTIFACTS.items():
        url = resolve_url(repo_id, revision, rel)
        changed, status = _download_one(
            url,
            model_dir / rel,
            expected_size=int(meta["size"]),
            expected_sha256=str(meta["sha256"]),
            progress=progress,
        )
        results[rel] = status
        log.info("[MemoryEmbedding] artifact %s: %s", rel, status)
    manifest = {
        "model_id": repo_id,
        "revision": revision,
        "license": "MIT",
        "format": "int8 ONNX (CPU) + tokenizer/config",
        "files": {
            rel: {"size": int(meta["size"]), "sha256": meta["sha256"]}
            for rel, meta in HS_EMBED_ARTIFACTS.items()
        },
        "downloaded_at": time.time(),
    }
    (model_dir / ".hs_embed_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    check = check_artifacts(model_dir, verify_hashes=True, check_content=True)
    if not check["ok"]:
        raise EmbeddingModelError("hs-embed-1 artifacts failed verification: " + "; ".join(check["problems"]))
    return {"manifest": manifest, "results": results, "check": check}


def ensure_artifacts(
    model_dir: Path,
    *,
    allow_download: bool = False,
    verify_hashes: bool = True,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> dict:
    """Check model files; optionally download missing assets if allowed.

    Offline startup calls this with ``allow_download=False``: it never reaches
    the network and fails with an explicit diagnostic if files are missing.
    """
    check = check_artifacts(model_dir, verify_hashes=verify_hashes, check_content=True)
    if check["ok"]:
        return check
    if not allow_download:
        raise EmbeddingModelError(
            f"hs-embed-1 ({HS_EMBED_MODEL_ID}@{HS_EMBED_REVISION}) is not ready in {model_dir}: "
            + "; ".join(check["problems"])
            + ". Run `python scripts/download_embedding_model.py` (or `scripts/download_models.py`) to download the pinned CPU ONNX artifacts."
        )
    download_artifacts(model_dir, progress=progress)
    check = check_artifacts(model_dir, verify_hashes=True, check_content=True)
    if not check["ok"]:
        raise EmbeddingModelError("hs-embed-1 artifacts failed verification: " + "; ".join(check["problems"]))
    return check


def format_progress(path: str, done: int, total: int) -> None:
    name = os.path.basename(path)
    pct = 100.0 * done / max(1, total)
    print(f"  {name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)", flush=True)
