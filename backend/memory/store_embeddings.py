"""Embedding cache, job submission and async callback persistence mixin for ConversationMemory."""

from __future__ import annotations

import logging
import time
from typing import Any, List, Optional, Sequence

import numpy as np

from .embedding_model import HS_EMBED_DIM, HS_EMBED_MODEL_ID, HS_EMBED_REVISION
from .schema import (
    DEFAULT_VIEWER_ID,
    canonical_text_hash,
    decode_vector,
    encode_vector,
    episode_embedding_text,
    facts_embedding_text,
)

log = logging.getLogger("hikasha.memory")


class MemoryEmbeddingsMixin:
    def _load_embeddings_locked(self) -> None:
        self._fact_embeddings = {}
        if self._conn is None:
            return
        try:
            other = self._conn.execute(
                "SELECT COUNT(*) FROM memory_embeddings WHERE memory_kind='fact' AND NOT "
                "(embedding_model_id=? AND model_revision=? AND embedding_dimension=?)",
                (HS_EMBED_MODEL_ID, HS_EMBED_REVISION, HS_EMBED_DIM),
            ).fetchone()[0]
            self._embedding_stats["ignored_stored_vectors"] = int(other or 0)
        except Exception:
            pass
        rows = self._conn.execute(
            "SELECT memory_kind, memory_id, viewer_id, scope, embedding_model_id, model_revision, "
            "embedding_dimension, embedding_vector, embedding_dtype, normalized, source_text_hash, "
            "created_at, updated_at FROM memory_embeddings "
            "WHERE memory_kind='fact' AND embedding_model_id=? AND model_revision=? AND embedding_dimension=?",
            (HS_EMBED_MODEL_ID, HS_EMBED_REVISION, HS_EMBED_DIM),
        ).fetchall()
        for r in rows:
            d = dict(r)
            vec = decode_vector(d.get("embedding_vector"), HS_EMBED_DIM)
            if vec is None or d.get("embedding_dtype") != "float32" or int(d.get("normalized", 0)) != 1:
                with self._lock:
                    self._embedding_stats["invalid_vectors"] += 1
                log.warning(
                    "[MemoryEmbedding] ignoring invalid stored vector memory_id=%s dim=%s bytes=%s",
                    d.get("memory_id"),
                    d.get("embedding_dimension"),
                    len(bytes(d.get("embedding_vector") or b"")),
                )
                continue
            self._fact_embeddings[int(d["memory_id"])] = {
                "vector": vec,
                "source_text_hash": str(d.get("source_text_hash") or ""),
                "embedding_model_id": d.get("embedding_model_id"),
                "model_revision": d.get("model_revision"),
                "embedding_dimension": int(d.get("embedding_dimension") or 0),
                "updated_at": float(d.get("updated_at") or 0.0),
                "created_at": float(d.get("created_at") or 0.0),
                "viewer_id": d.get("viewer_id"),
                "scope": d.get("scope"),
            }

    def _reload_embeddings_locked(self) -> None:
        self._load_embeddings_locked()

    # ------------------------------------------------------------- embedding helpers
    def _service_available(self) -> bool:
        svc = self.embedding_service
        return bool(svc is not None and getattr(svc, "available", False))

    def _model_fields(self) -> tuple[str, str, int]:
        svc = self.embedding_service
        if svc is not None and getattr(svc, "embedder", None) is not None:
            return str(getattr(svc, "model_id", HS_EMBED_MODEL_ID)), str(getattr(svc, "revision", HS_EMBED_REVISION)), int(getattr(svc, "dimension", HS_EMBED_DIM))
        return HS_EMBED_MODEL_ID, HS_EMBED_REVISION, HS_EMBED_DIM

    def _fact_embedding_valid_locked(self, fact: dict) -> bool:
        row = self._fact_embeddings.get(int(fact["id"]))
        if row is None or row.get("vector") is None:
            return False
        try:
            h = canonical_text_hash(facts_embedding_text(fact))
        except Exception:
            return False
        return bool(row.get("source_text_hash") == h)

    def _fact_embedding_vector_locked(self, fact: dict) -> Optional[np.ndarray]:
        row = self._fact_embeddings.get(int(fact["id"]))
        if row is None or row.get("vector") is None:
            return None
        try:
            h = canonical_text_hash(facts_embedding_text(fact))
        except Exception:
            return None
        if row.get("source_text_hash") != h:
            return None
        vec = row["vector"]
        if getattr(vec, "shape", None) != (HS_EMBED_DIM,):
            return None
        return vec

    def _episode_embedding_valid(self, ep: dict) -> bool:
        vec = decode_vector(ep.get("embedding"), HS_EMBED_DIM)
        if vec is None:
            return False
        if ep.get("embedding_model_id") != HS_EMBED_MODEL_ID or ep.get("embedding_revision") != HS_EMBED_REVISION:
            return False
        if int(ep.get("embedding_dimension") or 0) != HS_EMBED_DIM:
            return False
        try:
            h = canonical_text_hash(episode_embedding_text(ep))
        except Exception:
            return False
        return ep.get("embedding_source_hash") == h

    def _episode_embedding_vector(self, ep: dict) -> Optional[np.ndarray]:
        if not self._episode_embedding_valid(ep):
            return None
        return decode_vector(ep.get("embedding"), HS_EMBED_DIM)

    def _fact_job(self, fact: dict) -> Optional[dict]:
        try:
            text = facts_embedding_text(fact)
            h = canonical_text_hash(text)
        except Exception:
            return None
        return {
            "kind": "fact",
            "memory_id": int(fact["id"]),
            "viewer_id": fact.get("viewer_id", DEFAULT_VIEWER_ID),
            "scope": fact.get("scope", "viewer"),
            "text": text,
            "source_text_hash": h,
        }

    def _episode_job(self, ep: dict) -> Optional[dict]:
        try:
            text = episode_embedding_text(ep)
            if not text:
                return None
            h = canonical_text_hash(text)
        except Exception:
            return None
        return {
            "kind": "episode",
            "memory_id": int(ep["id"]),
            "viewer_id": ep.get("viewer_id", DEFAULT_VIEWER_ID),
            "scope": ep.get("scope", "viewer"),
            "text": text,
            "source_text_hash": h,
        }

    def _submit_jobs(self, jobs: Sequence[dict]) -> int:
        svc = self.embedding_service
        if not jobs or not self._service_available():
            if jobs:
                with self._lock:
                    self._embedding_stats["skipped"] += len(jobs)
            return 0
        queued = 0
        for job in jobs:
            def _callback(task, job=job):
                self._handle_embedding_task(task, job)

            ok = svc.submit_index(
                job["text"],
                meta={"memory_kind": job["kind"], "memory_id": job["memory_id"]},
                callback=_callback,
            )
            with self._lock:
                if ok:
                    self._embedding_stats["submitted"] += 1
                    queued += 1
                else:
                    self._embedding_stats["queue_full"] += 1
        return queued

    def _handle_embedding_task(self, task: Any, job: dict) -> None:
        if getattr(task, "error", None) or getattr(task, "vectors", None) is None or len(task.vectors) < 1:
            with self._lock:
                self._embedding_stats["failed"] += 1
            return
        vec = np.asarray(task.vectors[0], dtype=np.float32).reshape(-1)
        if vec.shape != (HS_EMBED_DIM,) or not np.all(np.isfinite(vec)):
            with self._lock:
                self._embedding_stats["invalid_vectors"] += 1
            return
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            with self._lock:
                self._embedding_stats["invalid_vectors"] += 1
            return
        vec = (vec / norm).astype(np.float32)
        now = time.time()
        with self._lock:
            if self._conn is None:
                self._embedding_stats["failed"] += 1
                return
            try:
                if job["kind"] == "fact":
                    row = self._conn.execute(
                        "SELECT id, key, category, text, value, viewer_id, scope, active FROM facts WHERE id=?",
                        (int(job["memory_id"]),),
                    ).fetchone()
                    if row is None:
                        self._embedding_stats["stale"] += 1
                        return
                    fact = dict(row)
                    if not fact.get("active") or fact.get("viewer_id") != job.get("viewer_id") or fact.get("scope") != job.get("scope"):
                        self._embedding_stats["stale"] += 1
                        return
                    try:
                        h = canonical_text_hash(facts_embedding_text(fact))
                    except Exception:
                        self._embedding_stats["stale"] += 1
                        return
                    if h != job["source_text_hash"]:
                        self._embedding_stats["stale"] += 1
                        return
                    blob = encode_vector(vec)
                    self._conn.execute(
                        "INSERT INTO memory_embeddings(memory_kind, memory_id, viewer_id, scope, embedding_model_id, "
                        "model_revision, embedding_dimension, embedding_vector, embedding_dtype, normalized, "
                        "source_text_hash, created_at, updated_at) VALUES ('fact',?,?,?,?,?,?,?, 'float32',1,?,?,?) "
                        "ON CONFLICT(memory_kind, memory_id, embedding_model_id, model_revision) DO UPDATE SET "
                        "viewer_id=excluded.viewer_id, scope=excluded.scope, embedding_dimension=excluded.embedding_dimension, "
                        "embedding_vector=excluded.embedding_vector, embedding_dtype=excluded.embedding_dtype, "
                        "normalized=excluded.normalized, source_text_hash=excluded.source_text_hash, updated_at=excluded.updated_at",
                        (
                            int(job["memory_id"]),
                            job.get("viewer_id", DEFAULT_VIEWER_ID),
                            job.get("scope", "viewer"),
                            HS_EMBED_MODEL_ID,
                            HS_EMBED_REVISION,
                            HS_EMBED_DIM,
                            blob,
                            job["source_text_hash"],
                            now,
                            now,
                        ),
                    )
                    self._conn.commit()
                    self._fact_embeddings[int(job["memory_id"])] = {
                        "vector": vec,
                        "source_text_hash": job["source_text_hash"],
                        "embedding_model_id": HS_EMBED_MODEL_ID,
                        "model_revision": HS_EMBED_REVISION,
                        "embedding_dimension": HS_EMBED_DIM,
                        "updated_at": now,
                        "created_at": now,
                        "viewer_id": job.get("viewer_id", DEFAULT_VIEWER_ID),
                        "scope": job.get("scope", "viewer"),
                    }
                elif job["kind"] == "episode":
                    ep = next((e for e in self._episodes if int(e.get("id", -1)) == int(job["memory_id"])), None)
                    if ep is None:
                        self._embedding_stats["stale"] += 1
                        return
                    if ep.get("viewer_id", DEFAULT_VIEWER_ID) != job.get("viewer_id"):
                        self._embedding_stats["stale"] += 1
                        return
                    try:
                        h = canonical_text_hash(episode_embedding_text(ep))
                    except Exception:
                        self._embedding_stats["stale"] += 1
                        return
                    if h != job["source_text_hash"]:
                        self._embedding_stats["stale"] += 1
                        return
                    ep["embedding"] = encode_vector(vec)
                    ep["embedding_model_id"] = HS_EMBED_MODEL_ID
                    ep["embedding_revision"] = HS_EMBED_REVISION
                    ep["embedding_dimension"] = HS_EMBED_DIM
                    ep["embedding_source_hash"] = job["source_text_hash"]
                    ep["embedding_updated_at"] = now
                else:
                    self._embedding_stats["failed"] += 1
                    return
                self._embedding_stats["completed"] += 1
            except Exception as exc:  # noqa: BLE001
                self._embedding_stats["failed"] += 1
                log.warning("[MemoryEmbedding] failed to store embedding kind=%s id=%s: %s", job.get("kind"), job.get("memory_id"), type(exc).__name__)
                try:
                    self._conn.rollback()
                except Exception:
                    pass

    def _schedule_missing_fact_embeddings(self) -> int:
        if not self._service_available():
            return 0
        jobs: List[dict] = []
        with self._lock:
            if not self._loaded:
                return 0
            for fact in self._facts:
                if self._fact_embedding_valid_locked(fact):
                    continue
                job = self._fact_job(fact)
                if job is not None:
                    jobs.append(job)
        if not jobs:
            return 0
        queued = self._submit_jobs(jobs)
        log.info("[MemoryEmbedding] scheduled %d missing/stale fact embedding(s) (%d queued)", len(jobs), queued)
        return queued

    def flush_embeddings(self, timeout: float = 10.0) -> bool:
        svc = self.embedding_service
        if svc is None or not hasattr(svc, "wait_idle"):
            return True
        return bool(svc.wait_idle(timeout))
