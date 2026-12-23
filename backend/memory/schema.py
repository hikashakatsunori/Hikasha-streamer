"""SQLite schema v2, viewer/scope constants and embedding vector serialization helpers."""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .embedding_model import HS_EMBED_DIM

log = logging.getLogger("hikasha.memory")

SCHEMA_VERSION = 2
DEFAULT_VIEWER_ID = "local"
HIKASHA_VIEWER_ID = "hikasha"
PUBLIC_VIEWER_ID = "public"
VALID_SCOPES = ("viewer", "self", "public")


def sanitize_viewer_id(viewer_id: Optional[str]) -> str:
    raw = (viewer_id or "").strip() if isinstance(viewer_id, str) else ""
    raw = re.sub(r"[^A-Za-z0-9_.:@\-]+", "_", raw)[:64]
    return raw or DEFAULT_VIEWER_ID


def canonical_text_hash(text: str) -> str:
    from .embeddings import normalize_embedding_text

    normalized = normalize_embedding_text(text or "")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def facts_embedding_text(fact: dict) -> str:
    """Canonical structured memory text embedded for a fact-like record."""
    return " ".join(str(fact.get("text") or "").split()).strip()


def episode_embedding_text(ep: dict) -> str:
    user = " ".join(str(ep.get("user_text") or "").split()).strip()
    assistant = " ".join(str(ep.get("assistant_text") or "").split()).strip()
    if assistant:
        return f"{user} {assistant}".strip()
    return user


def decode_vector(blob: Any, dimension: int = HS_EMBED_DIM) -> Optional[np.ndarray]:
    if blob is None:
        return None
    try:
        raw = bytes(blob)
    except Exception:
        return None
    if len(raw) != int(dimension) * 4:
        return None
    vec = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    if vec.shape != (dimension,) or not np.all(np.isfinite(vec)):
        return None
    norm = float(np.linalg.norm(vec))
    if abs(norm - 1.0) > 1e-3:
        return None
    return vec


def encode_vector(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype="<f4").reshape(-1)
    return arr.tobytes()


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def backup_database_before_migration(
    conn: sqlite3.Connection,
    db_path: Path,
    *,
    schema_version: int = SCHEMA_VERSION,
) -> Optional[str]:
    if not db_path.exists():
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = db_path.with_name(db_path.name + f".pre_v{schema_version}.{stamp}.bak")
    dst = sqlite3.connect(str(backup))
    try:
        conn.backup(dst)
    finally:
        dst.close()
    log.info("[Memory] backed up existing database to %s before schema migration v%d", backup, schema_version)
    return str(backup)


def run_schema_migration(
    conn: sqlite3.Connection,
    *,
    existed_before: bool,
    backup_fn,
    schema_version: int = SCHEMA_VERSION,
) -> bool:
    """Create/upgrade schema in place; returns True when an existing DB was migrated."""
    current_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    facts_cols = table_columns(conn, "facts")
    sessions_cols = table_columns(conn, "sessions")
    needs_migration = bool(
        existed_before
        and (current_version < schema_version or (facts_cols and "viewer_id" not in facts_cols))
    )
    if needs_migration:
        backup_fn()

    # Legacy privacy migration: older versions persisted a raw transcript
    # `episodes` table. Drop it and vacuum so no transcript text remains.
    had_episode_table = (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='episodes'").fetchone()
        is not None
    )
    if had_episode_table:
        conn.execute("DROP TABLE IF EXISTS episodes")
        try:
            conn.execute("DELETE FROM sqlite_sequence WHERE name = 'episodes'")
        except Exception:
            pass
        conn.commit()
        conn.execute("VACUUM")
        conn.commit()
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception:
            pass
        log.info("privacy migration: removed legacy on-disk episode transcript table and vacuumed DB")

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            key TEXT NOT NULL,
            category TEXT NOT NULL,
            text TEXT NOT NULL,
            value TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0.85,
            source_session TEXT,
            source_turn TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            viewer_id TEXT NOT NULL DEFAULT 'local',
            scope TEXT NOT NULL DEFAULT 'viewer',
            importance REAL NOT NULL DEFAULT 0.5,
            event_at REAL,
            evidence TEXT,
            supersedes_id INTEGER,
            superseded_by INTEGER,
            superseded_at REAL,
            last_confirmed_at REAL
        );
        CREATE INDEX IF NOT EXISTS idx_facts_active ON facts(active, key);

        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            started_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            turn_count INTEGER NOT NULL DEFAULT 0,
            viewer_id TEXT NOT NULL DEFAULT 'local'
        );

        CREATE TABLE IF NOT EXISTS memory_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory_kind TEXT NOT NULL,
            memory_id INTEGER NOT NULL,
            viewer_id TEXT NOT NULL DEFAULT 'local',
            scope TEXT NOT NULL DEFAULT 'viewer',
            embedding_model_id TEXT NOT NULL,
            model_revision TEXT NOT NULL,
            embedding_dimension INTEGER NOT NULL,
            embedding_vector BLOB NOT NULL,
            embedding_dtype TEXT NOT NULL DEFAULT 'float32',
            normalized INTEGER NOT NULL DEFAULT 1,
            source_text_hash TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            UNIQUE(memory_kind, memory_id, embedding_model_id, model_revision)
        );
        CREATE INDEX IF NOT EXISTS idx_memory_embeddings_memory ON memory_embeddings(memory_kind, memory_id);
        CREATE INDEX IF NOT EXISTS idx_memory_embeddings_model ON memory_embeddings(embedding_model_id, model_revision, embedding_dimension);
        """
    )
    conn.commit()

    # Idempotent column additions for databases created before schema v2.
    facts_additions = {
        "viewer_id": "TEXT NOT NULL DEFAULT 'local'",
        "scope": "TEXT NOT NULL DEFAULT 'viewer'",
        "importance": "REAL NOT NULL DEFAULT 0.5",
        "event_at": "REAL",
        "evidence": "TEXT",
        "supersedes_id": "INTEGER",
        "superseded_by": "INTEGER",
        "superseded_at": "REAL",
        "last_confirmed_at": "REAL",
    }
    facts_cols = table_columns(conn, "facts")
    for col, ddl in facts_additions.items():
        if col not in facts_cols:
            conn.execute(f"ALTER TABLE facts ADD COLUMN {col} {ddl}")
    sessions_cols = table_columns(conn, "sessions")
    if "viewer_id" not in sessions_cols:
        conn.execute("ALTER TABLE sessions ADD COLUMN viewer_id TEXT NOT NULL DEFAULT 'local'")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_scope ON facts(viewer_id, scope, active, key)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_active_updated ON facts(active, updated_at)")
    conn.execute("UPDATE facts SET last_confirmed_at = COALESCE(updated_at, created_at) WHERE last_confirmed_at IS NULL")
    conn.execute(f"PRAGMA user_version = {schema_version}")
    conn.commit()
    if needs_migration:
        log.info("[Memory] schema migrated to v%d (existing facts/sessions preserved)", schema_version)
    return needs_migration
