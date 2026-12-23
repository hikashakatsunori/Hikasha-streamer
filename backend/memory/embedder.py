"""CPU-only hs-embed-1 ONNX embedder (single masked mean pooling + L2 normalization).

Implementation notes (verified against the official model files):
  * Official artifact: onnx/model.onnx (INT8 ONNX export, input_ids +
    attention_mask -> last_hidden_state [batch, seq, 384]).
  * Tokenizer: official tokenizer.json (Rust ``tokenizers``), <bos>/<eos>
    added by the model's post-processor, right padding handled here.
  * The ONNX graph returns token-level hidden states, so masked mean pooling is
    applied exactly once over non-padding tokens (1_Pooling/config.json:
    pooling_mode_mean_tokens=true). There is no double pooling.
  * Vectors are float32, L2-normalized for cosine similarity.
  * No query/document instruction prefixes are added.
  * Explicitly CPUExecutionProvider only; no CUDA/GPU provider is accepted.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .embedding_model import (
    EmbeddingModelError,
    HS_EMBED_DIM,
    HS_EMBED_MAX_TOKENS,
    HS_EMBED_MODEL_ID,
    HS_EMBED_REVISION,
    ensure_artifacts,
)

log = logging.getLogger("hikasha.memory.embedding")

_WS_RE = re.compile(r"\s+")


def normalize_embedding_text(text: str) -> str:
    """Consistent text normalization for queries and memories alike.

    The original memory text is always preserved separately; this only shapes
    the string fed to the tokenizer.  Empty/whitespace input is rejected
    explicitly rather than embedded as a meaningless vector.
    """
    if not isinstance(text, str):
        raise ValueError("embedding input must be a string")
    s = unicodedata.normalize("NFKC", text.replace("\x00", " "))
    s = _WS_RE.sub(" ", s).strip()
    if not s:
        raise ValueError("cannot embed empty or whitespace-only text")
    return s


class HsEmbed1Embedder:
    """Loaded hs-embed-1 ONNX model (CPU only).  Loaded once and reused."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        max_tokens: int = HS_EMBED_MAX_TOKENS,
        intra_threads: int = 2,
        inter_threads: int = 1,
        verify_hashes: bool = True,
        warmup: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.max_tokens = max(1, int(max_tokens))
        self.intra_threads = max(1, int(intra_threads))
        self.inter_threads = max(1, int(inter_threads))
        self.verify_hashes = bool(verify_hashes)
        self.load_seconds: Optional[float] = None
        self.warmup_seconds: Optional[float] = None
        self.execution_provider = ""
        self.available_providers: list[str] = []
        self.ort_version = ""
        self._session = None
        self._tokenizer = None
        self._tokenizer_lock = threading.Lock()
        self._output_name = "last_hidden_state"
        self._output_is_token_level = True
        self._input_names: list[str] = []
        self._pad_token_id = 0
        self.embedding_dimension = HS_EMBED_DIM

        t0 = time.perf_counter()
        check = ensure_artifacts(self.model_dir, allow_download=False, verify_hashes=self.verify_hashes)
        # ensure_artifacts already validated content; keep diagnostics for status.
        self.artifact_check = check

        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.ort_version = str(getattr(ort, "__version__", ""))
        self.available_providers = list(ort.get_available_providers())
        if "CPUExecutionProvider" not in self.available_providers:
            raise EmbeddingModelError(
                "ONNX Runtime CPUExecutionProvider is unavailable; active providers="
                + repr(self.available_providers)
            )

        # Tokenizer: tokenizer.json truncates at 512 by default, so explicitly
        # configure the model's 8192-token limit.  Padding is done per batch.
        self._tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=self.max_tokens)
        self._tokenizer.no_padding()
        pad_id = self._tokenizer.token_to_id("<pad>")
        self._pad_token_id = int(pad_id) if pad_id is not None else 0

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.intra_threads
        so.inter_op_num_threads = self.inter_threads
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        model_path = str(self.model_dir / "onnx" / "model.onnx")
        session = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
        active = list(session.get_providers())
        if active != ["CPUExecutionProvider"]:
            raise EmbeddingModelError(
                f"hs-embed-1 must run on CPUExecutionProvider only, but active providers are {active!r}"
            )
        self._session = session
        self.execution_provider = active[0]
        inputs = list(session.get_inputs())
        self._input_names = [i.name for i in inputs]
        for required in ("input_ids", "attention_mask"):
            if required not in self._input_names:
                raise EmbeddingModelError(
                    f"unexpected ONNX graph inputs {self._input_names!r}; missing {required!r}"
                )
        outputs = list(session.get_outputs())
        if not outputs:
            raise EmbeddingModelError("ONNX graph exposes no outputs")
        out = outputs[0]
        OUT = out.shape[-1] if out.shape else None
        if OUT != HS_EMBED_DIM:
            raise EmbeddingModelError(f"unexpected ONNX output shape {out.shape!r}; expected last dim {HS_EMBED_DIM}")
        self._output_name = out.name
        self._output_is_token_level = len(out.shape) == 3
        if len(out.shape) not in (2, 3):
            raise EmbeddingModelError(f"unexpected ONNX output rank {len(out.shape)} ({out.shape!r})")

        self.load_seconds = time.perf_counter() - t0
        if warmup:
            tw = time.perf_counter()
            # One short CPU inference to initialize kernels/allocators.
            self.embed_texts(["Hikasha memory embedding warmup."], with_stats=True)
            self.warmup_seconds = time.perf_counter() - tw

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def _tokenize_batch(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
        cleaned: list[str] = []
        for t in texts:
            cleaned.append(normalize_embedding_text(t))
        with self._tokenizer_lock:
            encodings = [self._tokenizer.encode(t) for t in cleaned]
        if not encodings:
            raise ValueError("empty text batch")
        token_counts = [len(e.ids) for e in encodings]
        max_len = max(token_counts)
        if max_len > self.max_tokens:
            # enable_truncation should already cap this; defensive clamp.
            max_len = self.max_tokens
        ids = np.full((len(encodings), max_len), self._pad_token_id, dtype=np.int64)
        mask = np.zeros((len(encodings), max_len), dtype=np.int64)
        for i, enc in enumerate(encodings):
            n = min(len(enc.ids), max_len)
            if n:
                ids[i, :n] = enc.ids[:n]
                mask[i, :n] = 1
        return ids, mask, token_counts, cleaned

    def embed_texts(self, texts: Sequence[str], *, with_stats: bool = False):
        """Embed a batch of texts and return L2-normalized float32 vectors."""
        if not self.loaded:
            raise EmbeddingModelError("hs-embed-1 model is not loaded")
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts:
            vecs = np.zeros((0, self.embedding_dimension), dtype=np.float32)
            return (vecs, []) if with_stats else vecs
        ids, mask, token_counts, _ = self._tokenize_batch(texts)
        feeds: dict[str, np.ndarray] = {}
        for name in self._input_names:
            if name == "input_ids":
                feeds[name] = ids
            elif name == "attention_mask":
                feeds[name] = mask
            elif name in ("token_type_ids", "segment_ids"):
                feeds[name] = np.zeros_like(ids)
            else:
                raise EmbeddingModelError(f"unsupported ONNX graph input {name!r}")
        out = self._session.run([self._output_name], feeds)[0]
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[0] != len(texts) or arr.shape[2] != self.embedding_dimension:
                raise EmbeddingModelError(f"unexpected token-level output shape {arr.shape!r}")
            # Masked mean pooling: pad tokens never contribute.
            m = mask.astype(np.float32)[:, :, None]
            denom = np.maximum(m.sum(axis=1), 1.0)
            arr = (arr * m).sum(axis=1) / denom
        elif arr.ndim == 2:
            if arr.shape != (len(texts), self.embedding_dimension):
                raise EmbeddingModelError(f"unexpected pooled output shape {arr.shape!r}")
        else:
            raise EmbeddingModelError(f"unexpected output rank {arr.ndim}")
        if not np.all(np.isfinite(arr)):
            raise EmbeddingModelError("embedding output contains NaN or infinite values")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms < 1e-8):
            raise EmbeddingModelError("embedding output contains a zero-norm vector")
        arr = (arr / norms).astype(np.float32, copy=False)
        if not np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-4):
            raise EmbeddingModelError("embedding normalization check failed")
        return (arr, token_counts) if with_stats else arr

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0].copy()

    def close(self) -> None:
        self._session = None
        self._tokenizer = None

    def status_dict(self) -> dict:
        return {
            "loaded": self.loaded,
            "backend": "ONNX Runtime",
            "execution_provider": self.execution_provider,
            "available_providers": self.available_providers,
            "ort_version": self.ort_version,
            "model_id": HS_EMBED_MODEL_ID,
            "revision": HS_EMBED_REVISION,
            "model_dir": str(self.model_dir),
            "dimension": self.embedding_dimension,
            "max_tokens": self.max_tokens,
            "pooling": "mean" if self._output_is_token_level else "provided-by-graph",
            "output_is_token_level": self._output_is_token_level,
            "normalize": True,
            "dtype": "float32",
            "precision": "int8 ONNX (CPU)",
            "license": "MIT",
            "intra_op_threads": self.intra_threads,
            "inter_op_threads": self.inter_threads,
            "load_seconds": self.load_seconds,
            "warmup_seconds": self.warmup_seconds,
            "artifact_verified": bool(self.artifact_check.get("ok")),
        }
