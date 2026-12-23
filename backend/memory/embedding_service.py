"""Bounded CPU embedding worker service (priority retrieval queries + batched indexing)."""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from .embedder import HsEmbed1Embedder
from .embedding_model import HS_EMBED_DIM, HS_EMBED_MODEL_ID, HS_EMBED_REVISION

log = logging.getLogger("hikasha.memory.embedding")


@dataclass
class _EmbedTask:
    kind: str  # "query" | "index"
    texts: list[str]
    meta: dict
    timeout_ms: int
    done: threading.Event
    vectors: Optional[np.ndarray] = None
    token_counts: list[int] = None
    error: str = ""
    elapsed_ms: float = 0.0
    cancelled: bool = False

    def __post_init__(self) -> None:
        if self.token_counts is None:
            self.token_counts = []


class EmbeddingService:
    """Bounded CPU embedding worker with priority for retrieval queries.

    * Loads hs-embed-1 once on CPU and prewarms it.
    * All inference runs in a bounded worker pool (``max_concurrent`` workers),
      in batches up to ``batch_size``; queue is bounded by ``queue_size``.
    * Retrieval queries have priority over background memory indexing.
    * Query waits are bounded by ``timeout_ms``; on timeout/unavailability the
      caller falls back to lexical retrieval.
    """

    def __init__(
        self,
        model_dir: Path | str,
        *,
        enabled: bool = True,
        required: bool = False,
        max_tokens: int = 512,
        intra_threads: int = 2,
        inter_threads: int = 1,
        batch_size: int = 8,
        max_concurrent: int = 1,
        queue_size: int = 64,
        timeout_ms: int = 5000,
        index_timeout_ms: int = 30000,
        shutdown_timeout_ms: int = 5000,
        verify_hashes: bool = True,
        warmup: bool = True,
        idle_unload_seconds: int = 180,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.enabled = bool(enabled)
        self.required = bool(required)
        self.max_tokens = max(1, int(max_tokens))
        self.intra_threads = max(1, int(intra_threads))
        self.inter_threads = max(1, int(inter_threads))
        self.batch_size = max(1, int(batch_size))
        self.max_concurrent = max(1, min(4, int(max_concurrent)))
        self.queue_size = max(1, int(queue_size))
        self.timeout_ms = max(1, int(timeout_ms))
        self.index_timeout_ms = max(1, int(index_timeout_ms))
        self.shutdown_timeout_ms = max(1, int(shutdown_timeout_ms))
        self.verify_hashes = bool(verify_hashes)
        self.warmup = bool(warmup)
        self.idle_unload_seconds = max(0, int(idle_unload_seconds))

        self.embedder: Optional[HsEmbed1Embedder] = None
        self._loaded = False
        self.load_error: Optional[str] = None
        self._stopping = False
        self._cond = threading.Condition()
        self._model_lock = threading.RLock()
        self._query_q: deque[_EmbedTask] = deque()
        self._index_q: deque[_EmbedTask] = deque()
        self._outstanding = 0
        self._workers: list[threading.Thread] = []
        self._idle_thread: Optional[threading.Thread] = None
        self._idle_stop = threading.Event()
        self._idle_unloaded = False
        self._last_activity_at = time.time()
        self._last_provider: Optional[str] = None
        self._last_available_providers: list[str] = []
        self._last_load_seconds: Optional[float] = None
        self._last_warmup_seconds: Optional[float] = None
        self._artifacts_verified = False
        self._stats_lock = threading.Lock()
        self._stats = {
            "queries": 0,
            "index_jobs": 0,
            "successes": 0,
            "failures": 0,
            "timeouts": 0,
            "queue_full": 0,
            "idle_unloads": 0,
            "idle_reloads": 0,
            "last_idle_unload_at": None,
            "last_reload_at": None,
            "query_ms_total": 0.0,
            "query_ms_last": 0.0,
            "last_latency_ms": 0.0,
            "last_tokens": 0,
            "last_error": "",
        }
        # Direct batch API (reindex/benchmark) bounded by max_concurrent.
        self._direct_sem = threading.BoundedSemaphore(self.max_concurrent)
        self._direct_lock = threading.Lock()
        self._direct_last_ms = 0.0

    # ------------------------------------------------------------- lifecycle
    def load(self) -> bool:
        if self._loaded:
            return True
        if not self.enabled:
            self.load_error = None
            log.info("[MemoryEmbedding] disabled by configuration (EMBEDDING_ENABLED=0); lexical memory retrieval remains active")
            return False
        try:
            embedder = self._build_embedder(verify_hashes=self.verify_hashes, warmup=self.warmup)
        except Exception as exc:  # noqa: BLE001
            self.load_error = str(exc)
            self._loaded = False
            self.embedder = None
            log.error("[MemoryEmbedding] hs-embed-1 failed to load: %s", exc)
            if self.required:
                raise
            log.warning("[MemoryEmbedding] continuing without embeddings; memory retrieval will use lexical fallback")
            return False
        self.embedder = embedder
        self._loaded = True
        self.load_error = None
        self._stopping = False
        self._idle_unloaded = False
        self._last_activity_at = time.time()
        self._cache_embedder_metadata(embedder)
        log.info("[MemoryEmbedding] hs-embed-1 loaded successfully")
        log.info("[MemoryEmbedding] Backend: ONNX Runtime")
        log.info("[MemoryEmbedding] Execution provider: %s", embedder.execution_provider)
        log.info("[MemoryEmbedding] Output dimension: %d", embedder.embedding_dimension)
        log.info(
            "[MemoryEmbedding] model=%s revision=%s dtype=float32 max_tokens=%d pooling=%s threads=%d/%d workers=%d batch=%d queue=%d idle_unload=%ss",
            HS_EMBED_MODEL_ID,
            HS_EMBED_REVISION,
            self.max_tokens,
            embedder.status_dict().get("pooling"),
            self.intra_threads,
            self.inter_threads,
            self.max_concurrent,
            self.batch_size,
            self.queue_size,
            self.idle_unload_seconds or "off",
        )
        for i in range(self.max_concurrent):
            t = threading.Thread(target=self._worker_loop, name=f"hs-embed-worker-{i}", daemon=True)
            t.start()
            self._workers.append(t)
        if self.idle_unload_seconds > 0:
            self._idle_stop.clear()
            self._idle_thread = threading.Thread(target=self._idle_loop, name="hs-embed-idle", daemon=True)
            self._idle_thread.start()
        return True

    def _build_embedder(self, *, verify_hashes: bool, warmup: bool) -> HsEmbed1Embedder:
        return HsEmbed1Embedder(
            self.model_dir,
            max_tokens=self.max_tokens,
            intra_threads=self.intra_threads,
            inter_threads=self.inter_threads,
            verify_hashes=verify_hashes,
            warmup=warmup,
        )

    def _cache_embedder_metadata(self, embedder: HsEmbed1Embedder) -> None:
        try:
            st = embedder.status_dict()
        except Exception:
            st = {}
        self._last_provider = getattr(embedder, "execution_provider", None)
        self._last_available_providers = list(getattr(embedder, "available_providers", []) or [])
        self._last_load_seconds = st.get("load_seconds", getattr(embedder, "load_seconds", None))
        self._last_warmup_seconds = st.get("warmup_seconds", getattr(embedder, "warmup_seconds", None))
        self._artifacts_verified = bool(getattr(embedder, "artifact_check", {}).get("ok"))

    def _ensure_embedder_resident(self, reason: str = "work") -> Optional[HsEmbed1Embedder]:
        """Return the resident embedder, lazily reloading from disk after idle unload."""
        with self._model_lock:
            emb = self.embedder
            if emb is not None:
                return emb
            if self._stopping or not self._loaded:
                return None
            log.info("[MemoryEmbedding] reloading hs-embed-1 into RAM on demand (reason=%s) ...", reason)
            emb = self._build_embedder(verify_hashes=False, warmup=False)
            self.embedder = emb
            self._idle_unloaded = False
            self._last_activity_at = time.time()
            self._cache_embedder_metadata(emb)
            with self._stats_lock:
                self._stats["idle_reloads"] += 1
                self._stats["last_reload_at"] = round(time.time(), 3)
            log.info(
                "[MemoryEmbedding] hs-embed-1 reloaded into RAM on demand (provider=%s, load=%.2fs)",
                emb.execution_provider,
                float(self._last_load_seconds or 0.0),
            )
            return emb

    def _idle_loop(self) -> None:
        interval = min(5.0, max(0.25, float(self.idle_unload_seconds) / 4.0))
        while not self._idle_stop.wait(timeout=interval):
            if self._stopping:
                return
            try:
                self._maybe_idle_unload()
            except Exception as exc:  # noqa: BLE001
                log.debug("[MemoryEmbedding] idle monitor error: %s", type(exc).__name__)

    def _maybe_idle_unload(self) -> bool:
        """Unload the ONNX model from RAM after idle time; files stay on disk."""
        if self.idle_unload_seconds <= 0 or not self._loaded or self._stopping:
            return False
        idle_for = 0.0
        with self._model_lock:
            if self.embedder is None or self._stopping or not self._loaded:
                return False
            with self._cond:
                if self._outstanding > 0:
                    return False
            idle_for = time.time() - float(self._last_activity_at or 0.0)
            if idle_for < self.idle_unload_seconds:
                return False
            emb = self.embedder
            self.embedder = None
            self._idle_unloaded = True
        try:
            emb.close()
        except Exception:
            pass
        gc.collect()
        with self._stats_lock:
            self._stats["idle_unloads"] += 1
            self._stats["last_idle_unload_at"] = round(time.time(), 3)
        log.info(
            "[MemoryEmbedding] idle-unloaded hs-embed-1 from RAM after %.0fs idle (model stays on disk; reloads automatically on demand)",
            idle_for,
        )
        return True

    def close(self, timeout_s: Optional[float] = None) -> None:
        if not self._workers and not self._loaded and self._idle_thread is None:
            return
        timeout_s = self.shutdown_timeout_ms / 1000.0 if timeout_s is None else timeout_s
        self._idle_stop.set()
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        idle_t = self._idle_thread
        self._idle_thread = None
        if idle_t is not None:
            idle_t.join(timeout=min(1.5, max(0.05, timeout_s)))
        deadline = time.time() + timeout_s
        for t in self._workers:
            remaining = max(0.0, deadline - time.time())
            t.join(timeout=remaining)
        alive = [t.name for t in self._workers if t.is_alive()]
        if alive:
            log.warning("[MemoryEmbedding] worker shutdown timed out; alive=%s", alive)
        with self._cond:
            pending = list(self._query_q) + list(self._index_q)
            self._query_q.clear()
            self._index_q.clear()
        for task in pending:
            task.error = "embedding service stopped"
            task.done.set()
        self._workers = []
        with self._model_lock:
            emb = self.embedder
            self.embedder = None
        if emb is not None:
            try:
                emb.close()
            except Exception:
                pass
        self._loaded = False
        self._idle_unloaded = False
        log.info("[MemoryEmbedding] worker stopped")

    @property
    def loaded(self) -> bool:
        return bool(self._loaded and not self._stopping)

    @property
    def available(self) -> bool:
        return bool(self._loaded and not self._stopping)

    @property
    def model_resident(self) -> bool:
        return bool(self.embedder is not None and getattr(self.embedder, "loaded", False))

    @property
    def dimension(self) -> int:
        return int(self.embedder.embedding_dimension) if self.embedder else HS_EMBED_DIM

    @property
    def model_id(self) -> str:
        return HS_EMBED_MODEL_ID

    @property
    def revision(self) -> str:
        return HS_EMBED_REVISION

    # ------------------------------------------------------------- queueing
    def _pending_count_locked(self) -> int:
        return self._outstanding

    def _enqueue(self, task: _EmbedTask, *, priority: bool) -> bool:
        with self._cond:
            if self._stopping or not self.available:
                task.error = "embedding service unavailable"
                return False
            if self._outstanding >= self.queue_size:
                with self._stats_lock:
                    self._stats["queue_full"] += 1
                    self._stats["last_error"] = "embedding queue full"
                return False
            self._outstanding += 1
            if priority:
                self._query_q.append(task)
            else:
                self._index_q.append(task)
            self._cond.notify()
            return True

    def submit_index(
        self,
        text: str,
        *,
        meta: Optional[dict] = None,
        callback: Optional[Callable[[_EmbedTask], None]] = None,
    ) -> bool:
        """Queue one background memory-indexing job (non-blocking)."""
        if not self.available:
            return False
        task = _EmbedTask(
            kind="index",
            texts=[text],
            meta={**(meta or {}), "callback": callback},
            timeout_ms=self.index_timeout_ms,
            done=threading.Event(),
        )
        return self._enqueue(task, priority=False)

    def embed_query(self, text: str, *, timeout_ms: Optional[int] = None) -> Optional[np.ndarray]:
        """Synchronously embed a retrieval query on CPU with bounded wait."""
        if not self.available:
            return None
        timeout_ms = self.timeout_ms if timeout_ms is None else max(1, int(timeout_ms))
        task = _EmbedTask(
            kind="query",
            texts=[text],
            meta={},
            timeout_ms=timeout_ms,
            done=threading.Event(),
        )
        if not self._enqueue(task, priority=True):
            with self._stats_lock:
                self._stats["queries"] += 1
                self._stats["failures"] += 1
            return None
        with self._stats_lock:
            self._stats["queries"] += 1
        if not task.done.wait(timeout_ms / 1000.0):
            task.cancelled = True
            with self._stats_lock:
                self._stats["timeouts"] += 1
                self._stats["failures"] += 1
                self._stats["last_error"] = "query embedding timed out"
            log.warning("[MemoryEmbedding] query embedding timed out after %d ms; falling back to lexical retrieval", timeout_ms)
            return None
        if task.error or task.vectors is None or len(task.vectors) < 1:
            with self._stats_lock:
                self._stats["failures"] += 1
                self._stats["last_error"] = task.error or "empty query embedding"
            return None
        return np.asarray(task.vectors[0], dtype=np.float32)

    def embed_batch(self, texts: Sequence[str], *, timeout_ms: Optional[int] = None) -> Optional[np.ndarray]:
        """Batch embed documents directly in the calling thread (admin/reindex/benchmarks).

        Uses the same embedder and respects ``max_concurrent`` via a bounded
        semaphore.  Returns None on unavailability/failure/timeout.
        """
        if not self.available:
            return None
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        timeout_ms = self.index_timeout_ms if timeout_ms is None else max(1, int(timeout_ms))
        acquired = self._direct_sem.acquire(timeout=timeout_ms / 1000.0)
        if not acquired:
            return None
        t0 = time.perf_counter()
        try:
            embedder = self._ensure_embedder_resident("batch")
            if embedder is None:
                return None
            vectors, counts = embedder.embed_texts(texts, with_stats=True)
            self._last_activity_at = time.time()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._stats_lock:
                self._stats["last_latency_ms"] = round(elapsed_ms, 1)
                self._stats["successes"] += len(texts)
            log.info(
                "[MemoryEmbedding] batch embedded model=%s rev=%s dim=%d provider=%s count=%d tokens=%d ms=%.1f status=ok",
                HS_EMBED_MODEL_ID,
                HS_EMBED_REVISION,
                self.dimension,
                embedder.execution_provider,
                len(texts),
                int(sum(counts)),
                elapsed_ms,
            )
            if elapsed_ms > timeout_ms:
                log.warning("[MemoryEmbedding] batch embedding exceeded timeout budget (%d ms > %d ms)", round(elapsed_ms), timeout_ms)
            return vectors
        except Exception as exc:  # noqa: BLE001
            with self._stats_lock:
                self._stats["failures"] += 1
                self._stats["last_error"] = str(exc)
            log.warning("[MemoryEmbedding] batch embedding failed: %s", exc)
            return None
        finally:
            self._direct_sem.release()

    # --------------------------------------------------------------- worker
    def _next_batch(self) -> Optional[list[_EmbedTask]]:
        with self._cond:
            while True:
                if self._stopping and not self._query_q and not self._index_q:
                    return None
                if not self._query_q and not self._index_q:
                    self._cond.wait(timeout=0.5)
                    continue
                batch: list[_EmbedTask] = []
                # Retrieval queries take priority; otherwise batch indexing work.
                if self._query_q:
                    while self._query_q and len(batch) < self.batch_size:
                        task = self._query_q.popleft()
                        if not task.cancelled:
                            batch.append(task)
                        else:
                            self._outstanding -= 1
                else:
                    while self._index_q and len(batch) < self.batch_size:
                        task = self._index_q.popleft()
                        batch.append(task)
                if batch:
                    return batch

    def _finish_batch(self, tasks: list[_EmbedTask]) -> None:
        with self._cond:
            self._outstanding = max(0, self._outstanding - len(tasks))
            self._cond.notify_all()

    def _worker_loop(self) -> None:
        while True:
            batch = self._next_batch()
            if batch is None:
                return
            emb: Optional[HsEmbed1Embedder] = None
            texts = [t.texts[0] for t in batch]
            t0 = time.perf_counter()
            try:
                kind_reason = "query" if any(t.kind == "query" for t in batch) else "index"
                emb = self._ensure_embedder_resident(kind_reason)
                if emb is None:
                    raise RuntimeError("embedding model unavailable")
                vectors, counts = emb.embed_texts(texts, with_stats=True)
                self._last_activity_at = time.time()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                for i, task in enumerate(batch):
                    task.vectors = vectors[i : i + 1]
                    task.token_counts = [int(counts[i])]
                    task.elapsed_ms = elapsed_ms
                    task.error = ""
                with self._stats_lock:
                    self._stats["successes"] += len(batch)
                    self._stats["last_latency_ms"] = round(elapsed_ms, 1)
            except Exception as exc:  # noqa: BLE001
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                err = f"{type(exc).__name__}: {exc}"
                for task in batch:
                    task.error = err
                    task.elapsed_ms = elapsed_ms
                with self._stats_lock:
                    self._stats["failures"] += len(batch)
                    self._stats["last_error"] = err
                log.warning("[MemoryEmbedding] embedding batch failed (count=%d, error=%s)", len(batch), err)
            provider = emb.execution_provider if emb is not None else ""

            for task in batch:
                elapsed = task.elapsed_ms or ((time.perf_counter() - t0) * 1000.0)
                tokens = task.token_counts[0] if task.token_counts else 0
                if task.kind == "query":
                    with self._stats_lock:
                        self._stats["query_ms_last"] = round(elapsed, 1)
                        self._stats["query_ms_total"] += elapsed
                        self._stats["last_tokens"] = tokens
                    if task.error:
                        log.warning(
                            "[MemoryEmbedding] query embedding model=%s rev=%s dim=%d provider=%s tokens=%d ms=%.1f status=failed error=%s",
                            HS_EMBED_MODEL_ID,
                            HS_EMBED_REVISION,
                            self.dimension,
                            provider,
                            tokens,
                            elapsed,
                            task.error,
                        )
                    elif not task.cancelled:
                        log.info(
                            "[MemoryEmbedding] query embedded model=%s rev=%s dim=%d provider=%s tokens=%d ms=%.1f status=ok",
                            HS_EMBED_MODEL_ID,
                            HS_EMBED_REVISION,
                            self.dimension,
                            provider,
                            tokens,
                            elapsed,
                        )
                else:
                    with self._stats_lock:
                        self._stats["index_jobs"] += 1
                        self._stats["last_tokens"] = tokens
                    meta = task.meta or {}
                    kind = meta.get("memory_kind", "memory")
                    mid = meta.get("memory_id", "")
                    if task.error:
                        log.warning(
                            "[MemoryEmbedding] index embedding kind=%s memory_id=%s model=%s rev=%s dim=%d provider=%s tokens=%d ms=%.1f status=failed error=%s",
                            kind,
                            mid,
                            HS_EMBED_MODEL_ID,
                            HS_EMBED_REVISION,
                            self.dimension,
                            provider,
                            tokens,
                            elapsed,
                            task.error,
                        )
                    else:
                        log.info(
                            "[MemoryEmbedding] index embedding kind=%s memory_id=%s model=%s rev=%s dim=%d provider=%s tokens=%d ms=%.1f status=ok",
                            kind,
                            mid,
                            HS_EMBED_MODEL_ID,
                            HS_EMBED_REVISION,
                            self.dimension,
                            provider,
                            tokens,
                            elapsed,
                        )
                    callback = meta.get("callback")
                    if callback is not None:
                        try:
                            callback(task)
                        except Exception as exc:  # noqa: BLE001
                            log.warning("[MemoryEmbedding] embedding callback failed (kind=%s id=%s): %s", kind, mid, type(exc).__name__)
                task.done.set()
            self._finish_batch(batch)

    # ------------------------------------------------------------- utilities
    def wait_idle(self, timeout: Optional[float] = None) -> bool:
        timeout = 10.0 if timeout is None else max(0.0, float(timeout))
        deadline = time.time() + timeout
        with self._cond:
            while self._outstanding > 0:
                remaining = deadline - time.time()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(0.1, remaining))
            return True

    def status_dict(self) -> dict:
        emb = self.embedder
        provider = emb.execution_provider if emb is not None else self._last_provider
        pooling = "mean" if (emb is not None and getattr(emb, "_output_is_token_level", False)) else ("mean" if (self._last_provider and emb is None) else None)
        base = {
            "enabled": self.enabled,
            "loaded": self.loaded,
            "model_resident": self.model_resident,
            "idle_unloaded": bool(self._idle_unloaded),
            "idle_unload_seconds": self.idle_unload_seconds,
            "load_error": self.load_error,
            "required": self.required,
            "model_dir": str(self.model_dir),
            "model_id": HS_EMBED_MODEL_ID,
            "revision": HS_EMBED_REVISION,
            "dimension": self.dimension,
            "max_tokens": self.max_tokens,
            "batch_size": self.batch_size,
            "max_concurrent": self.max_concurrent,
            "queue_size": self.queue_size,
            "timeout_ms": self.timeout_ms,
            "index_timeout_ms": self.index_timeout_ms,
            "intra_op_threads": self.intra_threads,
            "inter_op_threads": self.inter_threads,
            "backend": "ONNX Runtime",
            "execution_provider": provider,
            "available_providers": list(self._last_available_providers),
            "pooling": pooling,
            "normalize": True,
            "dtype": "float32",
            "precision": "int8 ONNX (CPU)",
            "license": "MIT",
            "ort_version": getattr(emb, "ort_version", "") if emb is not None else "",
            "load_seconds": getattr(emb, "load_seconds", self._last_load_seconds) if emb is not None else self._last_load_seconds,
            "warmup_seconds": getattr(emb, "warmup_seconds", self._last_warmup_seconds) if emb is not None else self._last_warmup_seconds,
            "artifact_verified": bool(emb.artifact_check.get("ok")) if emb is not None else bool(self._artifacts_verified),
        }
        with self._stats_lock:
            stats = dict(self._stats)
        with self._cond:
            pending = self._outstanding
        queries = max(1, int(stats.get("queries", 0)))
        base["stats"] = {
            **stats,
            "pending": pending,
            "avg_query_ms": round(float(stats.get("query_ms_total", 0.0)) / queries, 1),
            "workers": len(self._workers),
        }
        return base
