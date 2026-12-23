"""Read/admin mixin: stats, summary, history, clear, status and retrieval debug."""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from .constants import *  # noqa: F401,F403
from .schema import DEFAULT_VIEWER_ID, sanitize_viewer_id

log = logging.getLogger("hikasha.memory")


class MemoryAdminMixin:
    # ------------------------------------------------------------------ read / admin
    def stats(self, viewer_id: Optional[str] = None) -> dict:
        if not self.enabled:
            return {
                "enabled": False,
                "db_path": str(self.db_path),
                "facts": 0,
                "episodes": 0,
                "sessions": 0,
                "max_facts_in_prompt": self.max_facts_in_prompt,
                "max_episodes_in_prompt": self.max_episodes_in_prompt,
                "facts_persisted": True,
                "transcripts_persisted": False,
                "episodes_storage": "ram_memory_only",
                "tts_output_persisted": False,
            }
        with self._lock:
            if not self._loaded:
                self.initialize()
            if viewer_id is None:
                facts = len(self._facts)
                episodes = len(self._episodes)
                sessions = 0
                if self._conn is not None:
                    try:
                        sessions = int(self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
                    except Exception:
                        sessions = 0
            else:
                v = sanitize_viewer_id(viewer_id)
                facts = len(self._allowed_facts_locked(v))
                episodes = len(self._allowed_episodes_locked(v))
                sessions = 0
                if self._conn is not None:
                    try:
                        sessions = int(self._conn.execute("SELECT COUNT(*) FROM sessions WHERE viewer_id=?", (v,)).fetchone()[0])
                    except Exception:
                        sessions = 0
            return {
                "enabled": True,
                "db_path": str(self.db_path),
                "schema_version": self.schema_version,
                "facts": facts,
                "episodes": episodes,
                "sessions": sessions,
                "max_facts_in_prompt": self.max_facts_in_prompt,
                "max_episodes_in_prompt": self.max_episodes_in_prompt,
                "facts_persisted": True,
                "transcripts_persisted": False,
                "episodes_storage": "ram_memory_only",
                "tts_output_persisted": False,
            }

    def summary(self, recent_episodes: int = 20, viewer_id: Optional[str] = None) -> dict:
        """Human/UI-readable snapshot of stored memory (viewer-scoped when requested)."""
        v = sanitize_viewer_id(viewer_id) if viewer_id is not None else None
        data = self.stats(v)
        with self._lock:
            if not self._loaded:
                self.initialize()
            facts_all = list(self._facts) if v is None else self._allowed_facts_locked(v)
            facts = []
            for f in sorted(
                facts_all,
                key=lambda x: (_CATEGORY_PRIORITY.get(x["category"], 9), -float(x["updated_at"])),
            ):
                row = self._fact_embeddings.get(int(f["id"]))
                valid = self._fact_embedding_valid_locked(f)
                facts.append(
                    {
                        "id": int(f["id"]),
                        "key": f["key"],
                        "category": f["category"],
                        "text": f["text"],
                        "value": f["value"],
                        "confidence": float(f.get("confidence") or 0.0),
                        "importance": float(f.get("importance") or 0.0),
                        "updated_at": float(f["updated_at"]),
                        "created_at": float(f["created_at"]),
                        "viewer_id": f.get("viewer_id"),
                        "scope": f.get("scope"),
                        "source_session": f.get("source_session"),
                        "source_turn": f.get("source_turn"),
                        "event_at": f.get("event_at"),
                        "supersedes_id": f.get("supersedes_id"),
                        "has_embedding": row is not None,
                        "embedding_valid": bool(valid),
                        "embedding_model_id": row.get("embedding_model_id") if row else None,
                        "model_revision": row.get("model_revision") if row else None,
                        "embedding_updated_at": row.get("updated_at") if row else None,
                    }
                )
            eps_all = list(reversed(self._episodes)) if v is None else list(reversed(self._allowed_episodes_locked(v)))
            eps = [
                {
                    "id": int(e["id"]),
                    "session_id": e["session_id"],
                    "turn_id": e.get("turn_id"),
                    "viewer_id": e.get("viewer_id"),
                    "scope": e.get("scope", "viewer"),
                    "ts": float(e["ts"]),
                    "user_text": e["user_text"],
                    "assistant_text": e["assistant_text"],
                    "has_embedding": bool(self._episode_embedding_valid(e)),
                    "embedding_model_id": e.get("embedding_model_id"),
                    "model_revision": e.get("embedding_revision"),
                }
                for e in eps_all[: max(0, recent_episodes)]
            ]
        data["facts_detail"] = facts
        data["recent_episodes"] = eps
        data["embedding"] = self.embedding_status()
        return data

    def get_fact_history(self, *, viewer_id: Optional[str] = None, key: Optional[str] = None, include_inactive: bool = True) -> List[dict]:
        """Return fact rows/versions, including superseded corrections."""
        with self._lock:
            if not self._loaded:
                self.initialize()
            if self._conn is None:
                return []
            clauses = []
            params: list[Any] = []
            if viewer_id is not None:
                clauses.append("((viewer_id=? AND scope='viewer') OR scope IN ('self','public'))")
                params.append(sanitize_viewer_id(viewer_id))
            if key:
                clauses.append("key=?")
                params.append(key)
            if not include_inactive:
                clauses.append("active=1")
            where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = self._conn.execute(
                "SELECT id, key, category, text, value, confidence, source_session, source_turn, created_at, "
                "updated_at, active, viewer_id, scope, importance, event_at, evidence, supersedes_id, "
                "superseded_by, superseded_at, last_confirmed_at FROM facts" + where + " ORDER BY id",
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]

    def clear(self, viewer_id: Optional[str] = None) -> dict:
        """Forget memory.  With viewer_id only that viewer's memories are cleared."""
        if not self.enabled:
            return self.stats()
        with self._lock:
            if not self._loaded:
                self.initialize()
            if self._conn is not None:
                if viewer_id is None:
                    self._conn.execute("DELETE FROM facts")
                    self._conn.execute("DELETE FROM sessions")
                    self._conn.execute("DELETE FROM memory_embeddings")
                    try:
                        self._conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('facts','memory_embeddings')")
                    except Exception:
                        pass
                else:
                    v = sanitize_viewer_id(viewer_id)
                    self._conn.execute("DELETE FROM facts WHERE scope='viewer' AND viewer_id=?", (v,))
                    self._conn.execute("DELETE FROM sessions WHERE viewer_id=?", (v,))
                    self._conn.execute(
                        "DELETE FROM memory_embeddings WHERE memory_kind='fact' AND memory_id NOT IN (SELECT id FROM facts)"
                    )
                self._conn.commit()
            if viewer_id is None:
                self._facts = []
                self._episodes = []
                self._next_episode_id = 0
                self._fact_embeddings = {}
            else:
                v = sanitize_viewer_id(viewer_id)
                self._reload_facts_locked()
                self._reload_embeddings_locked()
                self._episodes = [
                    e for e in self._episodes
                    if not (e.get("scope", "viewer") == "viewer" and e.get("viewer_id", DEFAULT_VIEWER_ID) == v)
                ]
                # Fact ids may have changed only for deleted scope; drop stale cache entries.
                active_ids = {int(f["id"]) for f in self._facts}
                self._fact_embeddings = {k: val for k, val in self._fact_embeddings.items() if k in active_ids}
            log.info("conversation memory cleared%s", f" for viewer={sanitize_viewer_id(viewer_id)}" if viewer_id else "")
        return self.stats()

    def status_dict(self) -> dict:
        d = self.stats()
        d["persistent"] = True
        d["facts_persisted"] = True
        d["transcripts_persisted"] = False
        d["episodes_storage"] = "ram_memory_only"
        d["tts_output_persisted"] = False
        d["extractor"] = "rule-based profile/preference/self facts + selective episodic memory + BM25/hs-embed-1 hybrid retrieval"
        d["limits"] = {
            "context_chars": _MEMORY_CONTEXT_MAX_CHARS,
            "episodes_stored": self.max_episodes_stored,
        }
        d["embedding"] = self.embedding_status()
        return d

    def get_retrieval_debug(self, viewer_id: Optional[str] = None) -> dict:
        with self._lock:
            dbg = dict(self.last_retrieval_debug or {})
        if not dbg:
            return {"available": False}
        if viewer_id is not None and dbg.get("viewer_id") != sanitize_viewer_id(viewer_id):
            return {"available": False}
        return {"available": True, **dbg}
