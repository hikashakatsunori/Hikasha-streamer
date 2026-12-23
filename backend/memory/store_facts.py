"""Structured memory write mixin (versioned upserts, dedupe, scoped writes)."""

from __future__ import annotations

import logging
import time
from typing import Optional

from .constants import *  # noqa: F401,F403
from .extract import FactCandidate
from .fact_candidate import _is_low_value_fact
from .schema import DEFAULT_VIEWER_ID, HIKASHA_VIEWER_ID, PUBLIC_VIEWER_ID, VALID_SCOPES, sanitize_viewer_id
from .text import *  # noqa: F401,F403

log = logging.getLogger("hikasha.memory")


class MemoryFactsMixin:
    # ------------------------------------------------------------------ facts write
    def _active_fact_by_key_locked(self, viewer_id: str, scope: str, key: str) -> Optional[dict]:
        if self._conn is None:
            return None
        row = self._conn.execute(
            "SELECT id, key, category, text, value, confidence, source_session, source_turn, created_at, "
            "updated_at, active, viewer_id, scope, importance, event_at, evidence, supersedes_id, "
            "superseded_by, superseded_at, last_confirmed_at FROM facts "
            "WHERE active=1 AND viewer_id=? AND scope=? AND key=? ORDER BY id DESC LIMIT 1",
            (viewer_id, scope, key),
        ).fetchone()
        return dict(row) if row is not None else None

    def _deactivate_opposite_pref_locked(self, cand: FactCandidate, new_id: int, now: float, viewer_id: str, scope: str) -> None:
        if self._conn is None or cand.polarity not in ("pos", "neg"):
            return
        other = ("pref:neg:" if cand.polarity == "pos" else "pref:pos:") + _norm_value(cand.value)
        rows = self._conn.execute(
            "SELECT id FROM facts WHERE active=1 AND viewer_id=? AND scope=? AND key=? AND id!=?",
            (viewer_id, scope, other, int(new_id)),
        ).fetchall()
        for r in rows:
            self._conn.execute(
                "UPDATE facts SET active=0, superseded_by=?, superseded_at=? WHERE id=?",
                (int(new_id), now, int(r[0])),
            )
            # Embedding rows of superseded versions are intentionally retained
            # for fact history (versioned rows stay auditable/re-embeddable;
            # retrieval only ever selects active facts).

    def _insert_fact_locked(
        self,
        cand: FactCandidate,
        *,
        viewer_id: str,
        scope: str,
        session_id: str,
        turn_id: str,
        now: float,
        supersedes_id: Optional[int] = None,
    ) -> int:
        assert self._conn is not None
        cur = self._conn.execute(
            "INSERT INTO facts(key, category, text, value, confidence, source_session, source_turn, "
            "created_at, updated_at, active, viewer_id, scope, importance, event_at, evidence, "
            "supersedes_id, last_confirmed_at) VALUES (?,?,?,?,?,?,?,?,?,1,?,?,?,?,?,?,?)",
            (
                cand.key,
                cand.category,
                cand.text,
                cand.value,
                float(cand.confidence),
                session_id,
                turn_id,
                now,
                now,
                viewer_id,
                scope,
                float(getattr(cand, "importance", 0.5) or 0.5),
                getattr(cand, "event_at", None),
                (getattr(cand, "evidence", "") or "")[:300] or None,
                supersedes_id,
                now,
            ),
        )
        return int(cur.lastrowid)

    def _upsert_fact_locked(
        self,
        cand: FactCandidate,
        session_id: str,
        turn_id: str,
        now: float,
        *,
        viewer_id: str = DEFAULT_VIEWER_ID,
        scope_override: Optional[str] = None,
    ) -> dict:
        """Versioned upsert: changed facts supersede the old row, preserving history."""
        if self._conn is None:
            return {"id": None, "changed": False, "created": False, "versioned": False}
        scope = scope_override or getattr(cand, "scope", "viewer") or "viewer"
        if scope not in VALID_SCOPES:
            scope = "viewer"
        if scope == "self":
            viewer_id = HIKASHA_VIEWER_ID
        elif scope == "public":
            viewer_id = PUBLIC_VIEWER_ID
        else:
            viewer_id = sanitize_viewer_id(viewer_id)

        existing = self._active_fact_by_key_locked(viewer_id, scope, cand.key)
        if existing is not None and existing["value"] == cand.value and existing["text"] == cand.text:
            # Re-confirmation of the same fact: keep one active row/version.
            self._conn.execute(
                "UPDATE facts SET confidence=?, source_session=?, source_turn=?, updated_at=?, "
                "last_confirmed_at=?, evidence=COALESCE(?, evidence), event_at=COALESCE(?, event_at), "
                "importance=MAX(importance, ?) WHERE id=?",
                (
                    float(cand.confidence),
                    session_id,
                    turn_id,
                    now,
                    now,
                    (getattr(cand, "evidence", "") or "")[:300] or None,
                    getattr(cand, "event_at", None),
                    float(getattr(cand, "importance", 0.5) or 0.5),
                    int(existing["id"]),
                ),
            )
            new_id = int(existing["id"])
            self._deactivate_opposite_pref_locked(cand, new_id, now, viewer_id, scope)
            return {"id": new_id, "changed": False, "created": False, "versioned": False, "deduped": True}

        if existing is not None:
            new_id = self._insert_fact_locked(
                cand,
                viewer_id=viewer_id,
                scope=scope,
                session_id=session_id,
                turn_id=turn_id,
                now=now,
                supersedes_id=int(existing["id"]),
            )
            self._conn.execute(
                "UPDATE facts SET active=0, superseded_by=?, superseded_at=? WHERE id=?",
                (new_id, now, int(existing["id"])),
            )
            # Keep the old version's embedding row for fact history (it is
            # never used for retrieval; only active facts are searched).
            self._deactivate_opposite_pref_locked(cand, new_id, now, viewer_id, scope)
            return {"id": new_id, "changed": True, "created": True, "versioned": True, "superseded_id": int(existing["id"])}

        new_id = self._insert_fact_locked(
            cand,
            viewer_id=viewer_id,
            scope=scope,
            session_id=session_id,
            turn_id=turn_id,
            now=now,
        )
        # Explicit correction of an earlier explicit reminder ("actually my
        # passport expires in April, not March"): supersede the old reminder so
        # direct recall stops repeating the corrected value. Old rows/embeddings
        # stay for history (versioned facts), only active=0 changes.
        if scope == "viewer" and cand.category == "explicit":
            ev = str(getattr(cand, "evidence", "") or "")
            if ev.startswith("correction_of:"):
                old_val = ev.split(":", 1)[1].strip().lower()
                if old_val:
                    like = "%" + old_val.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
                    self._conn.execute(
                        "UPDATE facts SET active=0, superseded_by=?, superseded_at=? "
                        "WHERE active=1 AND viewer_id=? AND scope='viewer' AND category='explicit' "
                        "AND id!=? AND lower(text) LIKE ? ESCAPE '\\'",
                        (int(new_id), now, viewer_id, int(new_id), like),
                    )
        self._deactivate_opposite_pref_locked(cand, new_id, now, viewer_id, scope)
        return {"id": new_id, "changed": True, "created": True, "versioned": False}

    # ------------------------------------------------------------------ public write
    def record_structured_memory(
        self,
        *,
        viewer_id: Optional[str] = None,
        scope: str = "viewer",
        category: str = "fact",
        key: Optional[str] = None,
        text: str = "",
        value: Optional[str] = None,
        confidence: float = 0.9,
        importance: float = 0.7,
        evidence: str = "",
        event_at: Optional[float] = None,
        session_id: str = "manual",
        turn_id: str = "",
        ts: Optional[float] = None,
        polarity: str = "",
        singleton: bool = False,
    ) -> dict:
        """Insert/update a structured memory record (fact, self event, goal, topic...)."""
        text = _WS_RE.sub(" ", (text or "")).strip()
        if not text:
            return {"ok": False, "error": "empty memory text", "id": None}
        val = (value if value is not None else text).strip()
        scope = scope if scope in VALID_SCOPES else "viewer"
        v = sanitize_viewer_id(viewer_id) if scope == "viewer" else (HIKASHA_VIEWER_ID if scope == "self" else PUBLIC_VIEWER_ID)
        if not key:
            key = f"{category}:{_hash_key(text)}"
        cand = FactCandidate(
            key=key,
            category=category,
            text=text if text.endswith((".", "!", "?")) else text + ".",
            value=val,
            singleton=bool(singleton),
            polarity=str(polarity or ""),
            confidence=float(confidence),
            importance=float(importance),
            evidence=evidence[:300],
            event_at=event_at,
            scope=scope,
        )
        now = float(ts) if ts is not None else time.time()
        jobs: List[dict] = []
        with self._lock:
            if not self._loaded:
                self.initialize()
            if self._conn is None:
                return {"ok": False, "error": "memory disabled", "id": None}
            try:
                info = self._upsert_fact_locked(cand, session_id, turn_id, now, viewer_id=v, scope_override=scope)
                self._conn.commit()
                self._reload_facts_locked()
                fact = next((f for f in self._facts if int(f["id"]) == int(info["id"])), None)
                if fact is not None and (info.get("changed") or not self._fact_embedding_valid_locked(fact)):
                    job = self._fact_job(fact)
                    if job is not None:
                        jobs.append(job)
            except Exception as exc:  # noqa: BLE001
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                return {"ok": False, "error": str(exc), "id": None}
        queued = self._submit_jobs(jobs)
        return {"ok": True, **info, "viewer_id": v, "scope": scope, "embedding_queued": queued}

    def cleanup_core_self_facts(self, valid_keys: set[str]) -> int:
        """Deactivate obsolete core self facts (e.g. removed persona traits)."""
        if not self.enabled or not valid_keys:
            return 0
        removed = 0
        with self._lock:
            if not self._loaded:
                self.initialize()
            if self._conn is None:
                return 0
            try:
                rows = self._conn.execute(
                    "SELECT id, key FROM facts WHERE active=1 AND scope='self' AND key LIKE 'self:core:%'"
                ).fetchall()
                bad_ids = [int(r["id"]) for r in rows if str(r["key"]) not in valid_keys]
                if bad_ids:
                    for fid in bad_ids:
                        self._conn.execute("UPDATE facts SET active=0 WHERE id=?", (fid,))
                        self._conn.execute(
                            "DELETE FROM memory_embeddings WHERE memory_kind='fact' AND memory_id=?",
                            (fid,),
                        )
                    self._conn.commit()
                    self._reload_facts_locked()
                    self._reload_embeddings_locked()
                    removed = len(bad_ids)
                    log.info("[Memory] deactivated %d obsolete core self fact(s)", removed)
            except Exception as exc:  # noqa: BLE001
                log.warning("core self memory cleanup failed: %s", type(exc).__name__)
                try:
                    self._conn.rollback()
                except Exception:
                    pass
        return removed

    def cleanup_low_value_facts(self) -> int:
        """Deactivate previously extracted chatter facts (e.g. goal 'talk')."""
        if not self.enabled:
            return 0
        removed = 0
        with self._lock:
            if not self._loaded:
                self.initialize()
            if self._conn is None:
                return 0
            try:
                rows = self._conn.execute(
                    "SELECT id, category, value, text FROM facts WHERE active=1"
                ).fetchall()
                bad_ids = [
                    int(r["id"])
                    for r in rows
                    if _is_low_value_fact(
                        str(r["category"] or ""), str(r["value"] or ""), str(r["text"] or "")
                    )
                ]
                if bad_ids:
                    for fid in bad_ids:
                        self._conn.execute("UPDATE facts SET active=0 WHERE id=?", (fid,))
                        self._conn.execute(
                            "DELETE FROM memory_embeddings WHERE memory_kind='fact' AND memory_id=?",
                            (fid,),
                        )
                    self._conn.commit()
                    self._reload_facts_locked()
                    self._reload_embeddings_locked()
                    removed = len(bad_ids)
                    log.info("[Memory] deactivated %d low-value extracted fact(s)", removed)
            except Exception as exc:  # noqa: BLE001
                log.warning("low-value fact cleanup failed: %s", type(exc).__name__)
                try:
                    self._conn.rollback()
                except Exception:
                    pass
        return removed

    def record_self_memory(
        self,
        text: str,
        *,
        value: Optional[str] = None,
        confidence: float = 0.9,
        importance: float = 0.85,
        evidence: str = "",
        event_at: Optional[float] = None,
        session_id: str = "self",
        turn_id: str = "",
        key: Optional[str] = None,
        ts: Optional[float] = None,
    ) -> dict:
        """Record an explicitly approved Hikasha autobiographical experience/fact."""
        return self.record_structured_memory(
            viewer_id=HIKASHA_VIEWER_ID,
            scope="self",
            category="self",
            key=key,
            text=text,
            value=value,
            confidence=confidence,
            importance=importance,
            evidence=evidence,
            event_at=event_at,
            session_id=session_id,
            turn_id=turn_id,
            ts=ts,
        )
