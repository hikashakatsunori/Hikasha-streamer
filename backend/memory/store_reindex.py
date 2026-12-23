"""Explicit reindexing and embedding-status reporting mixin for ConversationMemory."""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import numpy as np

from .embedding_model import HS_EMBED_DIM, HS_EMBED_MODEL_ID, HS_EMBED_REVISION
from .schema import (
    DEFAULT_VIEWER_ID,
    canonical_text_hash,
    encode_vector,
    episode_embedding_text,
    facts_embedding_text,
    sanitize_viewer_id,
)

log = logging.getLogger("hikasha.memory")


class MemoryReindexMixin:
    def reindex_embeddings(
        self,
        *,
        force: bool = False,
        viewer_id: Optional[str] = None,
        include_episodes: bool = True,
        batch_size: int = 16,
    ) -> dict:
        """Safely embed missing/stale memories (explicit admin/recovery operation)."""
        svc = self.embedding_service
        if svc is None or not getattr(svc, "available", False):
            return {"ok": False, "error": "embedding service unavailable", "facts_indexed": 0, "episodes_indexed": 0}
        v_filter = sanitize_viewer_id(viewer_id) if viewer_id is not None else None
        fact_jobs: List[dict] = []
        ep_jobs: List[dict] = []
        skipped_f = skipped_e = 0
        with self._lock:
            if not self._loaded:
                self.initialize()
            for fact in self._facts:
                if v_filter is not None and not (
                    (fact.get("scope") == "viewer" and fact.get("viewer_id") == v_filter)
                    or fact.get("scope") in ("self", "public")
                ):
                    continue
                if not force and self._fact_embedding_valid_locked(fact):
                    skipped_f += 1
                    continue
                job = self._fact_job(fact)
                if job is not None:
                    fact_jobs.append(job)
            if include_episodes:
                for ep in self._episodes:
                    if v_filter is not None and ep.get("viewer_id", DEFAULT_VIEWER_ID) != v_filter:
                        continue
                    if not force and self._episode_embedding_valid(ep):
                        skipped_e += 1
                        continue
                    job = self._episode_job(ep)
                    if job is not None:
                        ep_jobs.append(job)
        stats = {
            "ok": True,
            "facts_indexed": 0,
            "facts_skipped": skipped_f,
            "episodes_indexed": 0,
            "episodes_skipped": skipped_e,
            "failed": 0,
            "total_candidates": len(fact_jobs) + len(ep_jobs),
        }
        bs = max(1, int(batch_size))
        timeout_ms = int(getattr(svc, "index_timeout_ms", 30000))

        def _store_fact_vectors(jobs: List[dict], vectors: np.ndarray) -> None:
            now = time.time()
            with self._lock:
                if self._conn is None:
                    stats["failed"] += len(jobs)
                    return
                for job, vec in zip(jobs, vectors):
                    try:
                        row = self._conn.execute(
                            "SELECT id, text, viewer_id, scope, active FROM facts WHERE id=?",
                            (int(job["memory_id"]),),
                        ).fetchone()
                        if row is None:
                            stats["failed"] += 1
                            continue
                        fact = dict(row)
                        if not fact.get("active") or canonical_text_hash(facts_embedding_text(fact)) != job["source_text_hash"]:
                            stats["failed"] += 1
                            continue
                        v = np.asarray(vec, dtype=np.float32).reshape(-1)
                        if v.shape != (HS_EMBED_DIM,) or not np.all(np.isfinite(v)):
                            stats["failed"] += 1
                            continue
                        v = (v / np.linalg.norm(v)).astype(np.float32)
                        blob = encode_vector(v)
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
                        self._fact_embeddings[int(job["memory_id"])] = {
                            "vector": v,
                            "source_text_hash": job["source_text_hash"],
                            "embedding_model_id": HS_EMBED_MODEL_ID,
                            "model_revision": HS_EMBED_REVISION,
                            "embedding_dimension": HS_EMBED_DIM,
                            "updated_at": now,
                            "created_at": now,
                            "viewer_id": job.get("viewer_id"),
                            "scope": job.get("scope"),
                        }
                        stats["facts_indexed"] += 1
                    except Exception as exc:  # noqa: BLE001
                        stats["failed"] += 1
                        log.warning("[MemoryEmbedding] reindex fact id=%s failed: %s", job.get("memory_id"), type(exc).__name__)
                self._conn.commit()

        def _store_episode_vectors(jobs: List[dict], vectors: np.ndarray) -> None:
            now = time.time()
            with self._lock:
                for job, vec in zip(jobs, vectors):
                    ep = next((e for e in self._episodes if int(e.get("id", -1)) == int(job["memory_id"])), None)
                    if ep is None or not np.all(np.isfinite(vec)):
                        stats["failed"] += 1
                        continue
                    if canonical_text_hash(episode_embedding_text(ep)) != job["source_text_hash"]:
                        stats["failed"] += 1
                        continue
                    v = np.asarray(vec, dtype=np.float32).reshape(-1)
                    if v.shape != (HS_EMBED_DIM,):
                        stats["failed"] += 1
                        continue
                    v = (v / np.linalg.norm(v)).astype(np.float32)
                    ep["embedding"] = encode_vector(v)
                    ep["embedding_model_id"] = HS_EMBED_MODEL_ID
                    ep["embedding_revision"] = HS_EMBED_REVISION
                    ep["embedding_dimension"] = HS_EMBED_DIM
                    ep["embedding_source_hash"] = job["source_text_hash"]
                    ep["embedding_updated_at"] = now
                    stats["episodes_indexed"] += 1

        for start in range(0, len(fact_jobs), bs):
            chunk = fact_jobs[start : start + bs]
            vecs = svc.embed_batch([j["text"] for j in chunk], timeout_ms=timeout_ms)
            if vecs is None or len(vecs) != len(chunk):
                stats["failed"] += len(chunk)
            else:
                _store_fact_vectors(chunk, vecs)
        for start in range(0, len(ep_jobs), bs):
            chunk = ep_jobs[start : start + bs]
            vecs = svc.embed_batch([j["text"] for j in chunk], timeout_ms=timeout_ms)
            if vecs is None or len(vecs) != len(chunk):
                stats["failed"] += len(chunk)
            else:
                _store_episode_vectors(chunk, vecs)
        return stats

    def embedding_status(self) -> dict:
        svc_status = None
        if self.embedding_service is not None and hasattr(self.embedding_service, "status_dict"):
            try:
                svc_status = self.embedding_service.status_dict()
            except Exception as exc:  # noqa: BLE001
                svc_status = {"enabled": True, "loaded": False, "load_error": str(exc)}
        elif self.embedding_service is not None:
            svc_status = {
                "enabled": getattr(self.embedding_service, "enabled", True),
                "loaded": getattr(self.embedding_service, "available", False),
                "model_id": getattr(self.embedding_service, "model_id", HS_EMBED_MODEL_ID),
                "revision": getattr(self.embedding_service, "revision", HS_EMBED_REVISION),
                "dimension": getattr(self.embedding_service, "dimension", HS_EMBED_DIM),
                "execution_provider": getattr(getattr(self.embedding_service, "embedder", None), "execution_provider", None),
            }
        with self._lock:
            facts_active = len(self._facts)
            embedded = missing = stale = 0
            for fact in self._facts:
                row = self._fact_embeddings.get(int(fact["id"]))
                if row is None:
                    missing += 1
                    continue
                if self._fact_embedding_valid_locked(fact):
                    embedded += 1
                else:
                    stale += 1
            eps_embedded = sum(1 for ep in self._episodes if self._episode_embedding_valid(ep))
            eps_total = len(self._episodes)
            estats = dict(self._embedding_stats)
        return {
            "service": svc_status,
            "model_id": HS_EMBED_MODEL_ID,
            "revision": HS_EMBED_REVISION,
            "dimension": HS_EMBED_DIM,
            "facts_active": facts_active,
            "facts_embedded_current": embedded,
            "facts_missing_embedding": missing,
            "facts_stale_embedding": stale,
            "episodes_total": eps_total,
            "episodes_embedded_current": eps_embedded,
            "memory_embedding_stats": estats,
            "hybrid_enabled": bool(self.hybrid_enabled),
            "schema_version": self.schema_version,
            "migration_backup": self.last_migration_backup,
        }
