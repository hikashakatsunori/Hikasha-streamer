"""SQLite fact store + RAM-only episode memory (ConversationMemory facade/composition).

Schema v2 adds:
  * stable viewer/scope ownership on facts, sessions and embeddings;
  * versioned fact corrections (superseded rows preserved instead of overwritten);
  * provenance/confidence/importance/evidence/event timestamps;
  * a `memory_embeddings` table associated with persisted memory records;
  * idempotent migration with a pre-migration SQLite backup.

Implementation is split into focused mixins/modules:
  * ``schema.py``            - schema v2 DDL, migration/backup, vector encoding, helpers
  * ``recall.py`` / ``hybrid_recall.py`` / ``lexical.py`` - retrieval
  * ``store_embeddings.py``  - embedding cache/jobs/callbacks
  * ``store_reindex.py``     - explicit reindex + embedding status
  * ``store_facts.py``       - structured memory writes/upserts
  * ``store_turns.py``       - turn/episode writes
  * ``store_admin.py``       - stats, summary, history, clear, debug

Raw conversation episodes remain RAM-only (never written to SQLite/logs/files).
Episode embeddings are held in RAM only; persisted structured facts have their
embeddings persisted in `memory_embeddings`.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from .recall import RecallMixin
from .schema import (
    DEFAULT_VIEWER_ID,
    HIKASHA_VIEWER_ID,
    PUBLIC_VIEWER_ID,
    SCHEMA_VERSION,
    backup_database_before_migration,
    canonical_text_hash,
    episode_embedding_text,
    facts_embedding_text,
    run_schema_migration,
    sanitize_viewer_id,
    table_columns,
)
from .store_admin import MemoryAdminMixin
from .store_embeddings import MemoryEmbeddingsMixin
from .store_facts import MemoryFactsMixin
from .store_reindex import MemoryReindexMixin
from .store_topics import MemoryTopicMixin
from .store_turns import MemoryTurnsMixin

log = logging.getLogger("hikasha.memory")


class ConversationMemory(
    MemoryFactsMixin,
    MemoryTurnsMixin,
    MemoryTopicMixin,
    MemoryEmbeddingsMixin,
    MemoryReindexMixin,
    MemoryAdminMixin,
    RecallMixin,
):
    def __init__(
        self,
        db_path: Path,
        *,
        enabled: bool = True,
        max_facts_in_prompt: int = 12,
        max_episodes_in_prompt: int = 3,
        max_episodes_stored: int = 2000,
        max_topic_memories: int = 200,
        embedding_service: Any = None,
        viewer_id: str = DEFAULT_VIEWER_ID,
        hybrid_enabled: bool = True,
        semantic_weight: float = 0.65,
        lexical_weight: float = 0.35,
        recency_half_life_days: float = 21.0,
        min_similarity: float = 0.40,
        min_hybrid_score: float = 0.30,
        relative_score_cutoff: float = 0.89,
        auto_index: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.enabled = bool(enabled)
        self.max_facts_in_prompt = int(max_facts_in_prompt)
        self.max_episodes_in_prompt = int(max_episodes_in_prompt)
        self.max_episodes_stored = int(max_episodes_stored)
        self.max_topic_memories = max(1, int(max_topic_memories))
        self.embedding_service = embedding_service
        self.default_viewer_id = sanitize_viewer_id(viewer_id)
        self.hybrid_enabled = bool(hybrid_enabled)
        self.semantic_weight = float(semantic_weight)
        self.lexical_weight = float(lexical_weight)
        self.recency_half_life_days = max(0.1, float(recency_half_life_days))
        self.min_similarity = float(min_similarity)
        self.min_hybrid_score = float(min_hybrid_score)
        self.relative_score_cutoff = float(relative_score_cutoff)
        self.auto_index = bool(auto_index)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._facts: List[dict] = []
        # Recent exchanges live ONLY in RAM: transcript/episode text is never
        # written to disk, logs, or SQLite.
        self._episodes: List[dict] = []
        self._next_episode_id: int = 0
        self._fact_embeddings: Dict[int, dict] = {}
        self._loaded = False
        self.schema_version = 0
        self.last_migration_backup: Optional[str] = None
        self._embedding_stats = {
            "submitted": 0,
            "completed": 0,
            "failed": 0,
            "stale": 0,
            "skipped": 0,
            "queue_full": 0,
            "invalid_vectors": 0,
            "ignored_stored_vectors": 0,
        }
        self.last_context_meta: dict = {}
        self.last_retrieval_debug: dict = {}

    # ---------------------------------------------------------------- lifecycle
    def set_embedding_service(self, service: Any) -> None:
        self.embedding_service = service

    def _backup_before_migration_locked(self) -> Optional[str]:
        if self._conn is None or not self.db_path.exists():
            return None
        backup = backup_database_before_migration(self._conn, self.db_path, schema_version=SCHEMA_VERSION)
        self.last_migration_backup = backup
        return backup

    def _table_columns_locked(self, table: str) -> set[str]:
        if self._conn is None:
            return set()
        return table_columns(self._conn, table)

    def _migrate_locked(self, existed_before: bool) -> None:
        assert self._conn is not None
        run_schema_migration(
            self._conn,
            existed_before=existed_before,
            backup_fn=self._backup_before_migration_locked,
            schema_version=SCHEMA_VERSION,
        )
        self.schema_version = SCHEMA_VERSION

    def initialize(self) -> None:
        """Open/create the SQLite DB and load caches (called once at startup)."""
        if not self.enabled:
            self._loaded = True
            log.info("conversation memory disabled (MEMORY_ENABLED=0)")
            return
        schedule_missing = False
        with self._lock:
            if self._loaded:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            existed_before = self.db_path.exists() and self.db_path.stat().st_size > 0
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
            self._conn.row_factory = sqlite3.Row
            # Overwrite deleted/freed pages so old values cannot linger in the
            # database file.
            self._conn.execute("PRAGMA secure_delete=ON")
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._migrate_locked(existed_before)
            self._reload_facts_locked()
            self._load_embeddings_locked()
            self._episodes = []
            self._next_episode_id = 0
            self._loaded = True
            log.info(
                "conversation memory ready: %s (schema=v%d, facts=%d active persisted, episodes=%d in RAM only, embeddings=%d current)",
                self.db_path,
                self.schema_version,
                len(self._facts),
                len(self._episodes),
                len(self._fact_embeddings),
            )
            schedule_missing = bool(self.auto_index and self.embedding_service is not None and self._service_available())
        if schedule_missing:
            self._schedule_missing_fact_embeddings()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    # ------------------------------------------------------------------ caches
    def _reload_facts_locked(self) -> None:
        if self._conn is None:
            self._facts = []
            return
        rows = self._conn.execute(
            "SELECT id, key, category, text, value, confidence, source_session, source_turn, "
            "created_at, updated_at, active, viewer_id, scope, importance, event_at, evidence, "
            "supersedes_id, superseded_by, superseded_at, last_confirmed_at "
            "FROM facts WHERE active = 1 ORDER BY id"
        ).fetchall()
        self._facts = [dict(r) for r in rows]

__all__ = [
    "ConversationMemory",
    "SCHEMA_VERSION",
    "DEFAULT_VIEWER_ID",
    "HIKASHA_VIEWER_ID",
    "PUBLIC_VIEWER_ID",
    "sanitize_viewer_id",
    "canonical_text_hash",
    "facts_embedding_text",
    "episode_embedding_text",
]
