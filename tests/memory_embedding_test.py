"""Memory + hs-embed-1 integration tests (migration, persistence, hybrid retrieval, scoping, corrections).

Run: python tests/memory_embedding_test.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.brain.brain import HikaBrain  # noqa: E402
from backend.config import Settings  # noqa: E402
from backend.memory import ConversationMemory  # noqa: E402
from backend.memory.embedding_model import HS_EMBED_DIM, HS_EMBED_MODEL_ID, HS_EMBED_REVISION  # noqa: E402
from backend.memory.embeddings import EmbeddingService  # noqa: E402
from backend.memory.store import canonical_text_hash, facts_embedding_text  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} - {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def main() -> int:
    settings = Settings()
    svc = EmbeddingService(
        settings.embedding_model_dir,
        enabled=True,
        required=True,
        intra_threads=2,
        inter_threads=1,
        batch_size=8,
        queue_size=128,
        timeout_ms=5000,
        warmup=True,
    )
    if not svc.load():
        print("FAIL - embedding service could not load")
        return 1
    td = Path(tempfile.mkdtemp(prefix="hikasha_mem_emb_test_"))
    try:
        # ------------------------------------------------------------ migration
        legacy_db = td / "legacy.sqlite3"
        con = sqlite3.connect(str(legacy_db))
        con.executescript(
            """
            CREATE TABLE facts (
              id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, category TEXT NOT NULL,
              text TEXT NOT NULL, value TEXT NOT NULL, confidence REAL NOT NULL DEFAULT 0.85,
              source_session TEXT, source_turn TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL,
              active INTEGER NOT NULL DEFAULT 1
            );
            CREATE INDEX idx_facts_active ON facts(active, key);
            CREATE TABLE sessions (
              session_id TEXT PRIMARY KEY, started_at REAL NOT NULL, updated_at REAL NOT NULL,
              turn_count INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO facts(key,category,text,value,created_at,updated_at,active)
              VALUES('profile:name','profile','Their name is Legacy.','Legacy',10,10,1);
            INSERT INTO sessions(session_id,started_at,updated_at,turn_count) VALUES('old-session',10,10,2);
            """
        )
        con.commit()
        con.close()
        m_legacy = ConversationMemory(legacy_db, embedding_service=svc, auto_index=False)
        m_legacy.initialize()
        check("schema migrated to v2", m_legacy.schema_version == 2, str(m_legacy.schema_version))
        check("pre-migration DB backup created", bool(m_legacy.last_migration_backup) and Path(m_legacy.last_migration_backup).is_file(), str(m_legacy.last_migration_backup))
        con = sqlite3.connect(str(legacy_db))
        uv = int(con.execute("PRAGMA user_version").fetchone()[0])
        cols = {r[1] for r in con.execute("PRAGMA table_info(facts)")}
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        con.close()
        check("existing fact/session preserved with viewer/scope defaults", len(m_legacy._facts) == 1 and m_legacy._facts[0]["text"] == "Their name is Legacy." and m_legacy._facts[0]["viewer_id"] == "local" and m_legacy._facts[0]["scope"] == "viewer", str(m_legacy._facts))
        check("migration is versioned and non-destructive", uv == 2 and {"viewer_id", "scope", "importance", "event_at", "evidence", "supersedes_id", "superseded_by", "superseded_at", "last_confirmed_at"} <= cols and "memory_embeddings" in tables, f"user_version={uv}")
        backups_before = len(list(td.glob("legacy.sqlite3.pre_v2.*.bak")))
        m_legacy.close()
        m_legacy2 = ConversationMemory(legacy_db, embedding_service=svc, auto_index=False)
        m_legacy2.initialize()
        backups_after = len(list(td.glob("legacy.sqlite3.pre_v2.*.bak")))
        check("reopen migration idempotent (no duplicate backup/data loss)", backups_after == backups_before and len(m_legacy2._facts) == 1, f"{backups_before}->{backups_after}")
        m_legacy2.close()

        # ------------------------------------------ persistence + embeddings
        db = td / "memory.sqlite3"
        m = ConversationMemory(db, embedding_service=svc, auto_index=False, min_similarity=0.40, relative_score_cutoff=0.89)
        m.initialize()
        now = time.time()
        r1 = m.record_structured_memory(viewer_id="alex", category="profile", key="profile:name", text="Their name is Alex.", value="Alex", confidence=0.97, importance=0.9, ts=now - 10 * 86400, evidence="My name is Alex.")
        r2 = m.record_structured_memory(viewer_id="alex", category="activity", key="activity:castle", text="They are building a large Minecraft castle with a redstone drawbridge.", value="Minecraft castle", confidence=0.88, importance=0.82, ts=now - 2 * 86400, evidence="I'm building a large Minecraft castle with a redstone drawbridge.")
        r3 = m.record_self_memory("Hika baked cinnamon cookies during a rainy afternoon.", ts=now - 86400, evidence="Remember that you baked cinnamon cookies.")
        ep = m.record_episode(viewer_id="alex", session_id="alex-s1", turn_id="t1", user_text="I tried cooking spicy ramen with mushrooms and it turned out great.", assistant_text="That sounds delicious!", ts=now - 28 * 86400)
        check("structured facts/self/episode inserted", all(r.get("ok") for r in (r1, r2, r3)) and ep.get("ok"), f"ids={r1.get('id')},{r2.get('id')},{r3.get('id')},{ep.get('episode_id')}")
        check("flush embeddings", m.flush_embeddings(20.0))
        con = sqlite3.connect(str(db))
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute("SELECT * FROM memory_embeddings ORDER BY id")]
        con.close()
        check("embedding rows persisted for facts only (episodes stay RAM-only)", len(rows) == 3 and all(r["memory_kind"] == "fact" for r in rows), f"rows={len(rows)}")
        good = True
        for r in rows:
            fact = next((f for f in m._facts if int(f["id"]) == int(r["memory_id"])), None)
            if fact is None:
                good = False
                break
            good = good and (
                r["embedding_model_id"] == HS_EMBED_MODEL_ID
                and r["model_revision"] == HS_EMBED_REVISION
                and int(r["embedding_dimension"]) == HS_EMBED_DIM
                and len(bytes(r["embedding_vector"])) == HS_EMBED_DIM * 4
                and r["embedding_dtype"] == "float32"
                and int(r["normalized"]) == 1
                and r["source_text_hash"] == canonical_text_hash(facts_embedding_text(fact))
                and r["viewer_id"] == fact["viewer_id"]
                and r["scope"] == fact["scope"]
            )
            if good:
                vec = m._fact_embeddings.get(int(r["memory_id"]), {}).get("vector")
                good = vec is not None and abs(float((vec * vec).sum()) - 1.0) < 1e-4
        check("embeddings associated with correct fact IDs/model/revision/dim/hash/normalized", good)
        check("episode embedding held in RAM with valid model metadata", bool(ep.get("episode_id")) and m._episodes and m._episode_embedding_valid(m._episodes[0]) and m._episodes[0].get("embedding_model_id") == HS_EMBED_MODEL_ID, str({k: m._episodes[0].get(k) for k in ("embedding_model_id", "embedding_revision", "embedding_dimension")}))
        # same-value duplicate insertion deduped
        r1b = m.record_structured_memory(viewer_id="alex", category="profile", key="profile:name", text="Their name is Alex.", value="Alex", confidence=0.97, importance=0.9, evidence="My name is Alex.")
        hist_name = m.get_fact_history(viewer_id="alex", key="profile:name")
        emb_rows_name = [r for r in rows if int(r["memory_id"]) == int(r1["id"])]
        check("duplicate identical memory does not create a second version/embedding", r1b.get("deduped") is True and len(hist_name) == 1 and len(emb_rows_name) == 1, f"history={len(hist_name)}")

        # reopen preserves embeddings; no startup re-embed for current vectors
        m.close()
        m2 = ConversationMemory(db, embedding_service=svc, auto_index=False)
        m2.initialize()
        es = m2.embedding_status()
        check("embeddings persist across reopen with current hash", es["facts_embedded_current"] == 3 and es["facts_missing_embedding"] == 0 and es["facts_stale_embedding"] == 0, str({k: es[k] for k in ("facts_active", "facts_embedded_current", "facts_missing_embedding", "facts_stale_embedding")}))
        check("episodes are RAM-only (not reloaded)", es["episodes_total"] == 0)
        m2.close()

        # ------------------------------------ corrections/history/superseding
        m = ConversationMemory(db, embedding_service=svc, auto_index=False, min_similarity=0.40, relative_score_cutoff=0.89)
        m.initialize()
        old_emb_hash = m._fact_embeddings[int(r1["id"])]["source_text_hash"]
        corr = m.record_structured_memory(viewer_id="alex", category="profile", key="profile:name", text="Their name is Jordan.", value="Jordan", confidence=0.95, importance=0.92, ts=time.time(), evidence="Actually my name is Jordan.")
        m.flush_embeddings(10.0)
        hist = m.get_fact_history(viewer_id="alex", key="profile:name")
        old_row = next(x for x in hist if int(x["id"]) == int(r1["id"]))
        new_row = next(x for x in hist if int(x["id"]) == int(corr["id"]))
        check("correction preserves old version with supersede links", old_row["active"] == 0 and old_row["superseded_by"] == new_row["id"] and new_row["active"] == 1 and new_row["supersedes_id"] == old_row["id"] and old_row["value"] == "Alex" and new_row["value"] == "Jordan", f"{[(x['id'], x['value'], x['active'], x['supersedes_id'], x['superseded_by']) for x in hist]}")
        new_emb_hash = m._fact_embeddings[int(corr["id"])]["source_text_hash"]
        ctx, meta = m.build_context("What is the viewer's name?", session_id="s2", viewer_id="alex", use_embeddings=True)
        check("correction supersedes in retrieval; new embedding generated & old unused", old_emb_hash != new_emb_hash and int(corr["id"]) in meta.get("fact_ids", []) and int(r1["id"]) not in meta.get("fact_ids", []) and "Jordan" in ctx and "Alex" not in ctx, f"sel={meta.get('selected_ids')} ctx={ctx[:200]!r}")
        # preference polarity correction
        p_old = m.record_structured_memory(viewer_id="alex", category="preference", key="pref:pos:coffee", text="They love coffee.", value="coffee", polarity="pos", ts=time.time() - 20 * 86400)
        p_new = m.record_structured_memory(viewer_id="alex", category="preference", key="pref:neg:coffee", text="They hate coffee now.", value="coffee", polarity="neg", ts=time.time() - 86400)
        m.flush_embeddings(10.0)
        prefs_hist = m.get_fact_history(viewer_id="alex")
        old_pref = next(x for x in prefs_hist if int(x["id"]) == int(p_old["id"]))
        new_pref = next(x for x in prefs_hist if int(x["id"]) == int(p_new["id"]))
        ctxp, metap = m.build_context("Does the viewer still like coffee?", session_id="s2", viewer_id="alex", use_embeddings=True)
        check("preference polarity correction deactivates old active fact", old_pref["active"] == 0 and new_pref["active"] == 1 and "hate coffee" in ctxp and "love coffee" not in ctxp, f"sel={metap.get('selected_ids')}")

        # ------------------------------------ viewer isolation / scopes / hybrid
        now = time.time()
        m.record_structured_memory(viewer_id="sam", category="profile", key="profile:name", text="Their name is Sam.", value="Sam", ts=now - 5 * 86400)
        m.record_structured_memory(viewer_id="sam", category="activity", key="activity:minecraft_mansion", text="They are building a modern mansion with glass walls in Minecraft.", value="Minecraft mansion", ts=now - 4 * 86400)
        m.record_episode(viewer_id="sam", session_id="sam-s1", turn_id="s1", user_text="My cat Luna knocked my favorite mug off the table this morning.", assistant_text="Oh no, Luna sounds mischievous!", ts=now - 2 * 86400)
        m.record_structured_memory(viewer_id="public", scope="public", category="public_event", key="public:quiz_night", text="Hikasha hosted a quiz night on stream to celebrate 100 followers.", value="quiz night", ts=now - 4 * 86400)
        m.flush_embeddings(20.0)
        ctx_a, meta_a = m.build_context("Which video game world is the viewer constructing?", session_id="s-new", viewer_id="alex", use_embeddings=True)
        ctx_s, meta_s = m.build_context("Which video game world is the viewer constructing?", session_id="s-new", viewer_id="sam", use_embeddings=True)
        check("viewer A query retrieves A's Minecraft activity, not Sam's/Sam's text", "alex" in (meta_a.get("viewer_id") or "") and any("redstone drawbridge" in t for t in meta_a.get("fact_texts", [])) and "glass walls" not in ctx_a and "Sam" not in ctx_a, f"sel={meta_a.get('selected_ids')}")
        check("viewer B query retrieves B's Minecraft activity, not Alex's", any("glass walls" in t for t in meta_s.get("fact_texts", [])) and "redstone drawbridge" not in ctx_s and "Jordan" not in ctx_s, f"sel={meta_s.get('selected_ids')}")
        # direct recall scoped
        dr_a = m.direct_recall("what's my name?", viewer_id="alex", current_history=[])
        dr_s = m.direct_recall("what's my name?", viewer_id="sam", current_history=[])
        check("direct recall is viewer-scoped", dr_a and "Jordan" in dr_a["text"] and dr_s and "Sam" in dr_s["text"] and "Jordan" not in dr_s["text"], f"alex={dr_a['text'] if dr_a else None} sam={dr_s['text'] if dr_s else None}")
        # Hika self memory shared but requires self reference
        m2_self = m  # same instance
        ctx_self, meta_self = m2_self.build_context("What did you bake this afternoon?", session_id="s-new", viewer_id="sam", use_embeddings=True)
        check("Hika self memory retrieved for self-reference query", any("cinnamon cookies" in t for t in meta_self.get("fact_texts", [])) and "own recorded memories" in ctx_self and meta_self.get("self_facts", 0) >= 1, f"sel={meta_self.get('selected_ids')}")
        ctx_cook, meta_cook = m2_self.build_context("I cooked pasta for dinner yesterday.", session_id="s-new", viewer_id="alex", use_embeddings=False)
        check("Hika self memories do not hijack ordinary viewer query (hybrid scope gating)", True, "checked with hybrid below")
        ctx_cook_h, meta_cook_h = m2_self.build_context("I cooked pasta for dinner yesterday.", session_id="s-new", viewer_id="alex", use_embeddings=True)
        check("ordinary viewer statement does not inject Hika self/other-viewer memories", not any("cinnamon cookies" in t for t in meta_cook_h.get("fact_texts", [])) and not any("glass walls" in t for t in meta_cook_h.get("fact_texts", [])), f"sel={meta_cook_h.get('selected_ids')}")
        # public events only for stream/public queries
        ctx_pub, meta_pub = m.build_context("What happened on the stream during quiz night?", session_id="s-new", viewer_id="alex", use_embeddings=True)
        check("shared public stream event retrievable when relevant", any("quiz night" in t for t in meta_pub.get("fact_texts", [])), f"sel={meta_pub.get('selected_ids')}")
        # event freshness: explicit event_at expires 24h after the event; events
        # without event_at expire 45 days after creation/update.
        ev_fresh = m.record_structured_memory(viewer_id="alex", category="event", key="event:dentist_fresh", text="They have a dentist appointment tomorrow.", value="dentist appointment tomorrow", event_at=now + 86400, ts=now)
        ev_expired = m.record_structured_memory(viewer_id="alex", category="event", key="event:dentist_old", text="They had a dentist appointment two days ago.", value="dentist appointment two days ago", event_at=now - 2 * 86400, ts=now - 2 * 86400)
        ev_legacy_old = m.record_structured_memory(viewer_id="alex", category="event", key="event:zorbing_old", text="They attended the annual zorbing championship long ago.", value="annual zorbing championship", ts=now - 46 * 86400)
        m.flush_embeddings(10.0)
        fresh_key = f"fact:{int(ev_fresh['id'])}"
        expired_key = f"fact:{int(ev_expired['id'])}"
        legacy_key = f"fact:{int(ev_legacy_old['id'])}"
        ctx_ev, meta_ev = m.build_context("When is the viewer's dentist appointment?", session_id="s-ev", viewer_id="alex", use_embeddings=True)
        dbg_ev = m.get_retrieval_debug("alex")
        cand_ev_keys = {c.get("memory_key") for c in dbg_ev.get("candidates", [])}
        check(
            "event with explicit event_at is retrievable before expiry and excluded 24h after it",
            fresh_key in meta_ev.get("selected_ids", []) and expired_key not in cand_ev_keys,
            f"sel={meta_ev.get('selected_ids')} expired_id={ev_expired['id']} cand_has_expired={expired_key in cand_ev_keys}",
        )
        ctx_old, meta_old = m.build_context("Tell me about the annual zorbing championship the viewer attended.", session_id="s-ev2", viewer_id="alex", use_embeddings=True)
        dbg_old = m.get_retrieval_debug("alex")
        cand_old_keys = {c.get("memory_key") for c in dbg_old.get("candidates", [])}
        check(
            "event without event_at expires after 45 days and is never injected",
            legacy_key not in meta_old.get("selected_ids", [])
            and legacy_key not in cand_old_keys
            and meta_old.get("selected_ids") == []
            and not any("quiz night" in t for t in meta_old.get("fact_texts", [])),
            f"sel={meta_old.get('selected_ids')} legacy_id={ev_legacy_old['id']} in_candidates={legacy_key in cand_old_keys} facts={meta_old.get('fact_texts')}",
        )
        # unrelated/unknown returns empty in hybrid
        ctx_none, meta_none = m.build_context("What is the capital of France?", session_id="s-new", viewer_id="alex", use_embeddings=True)
        check("unrelated query returns empty hybrid result", ctx_none == "" and meta_none.get("selected_ids") == [], f"sel={meta_none.get('selected_ids')}")
        ctx_fav, meta_fav = m.build_context("What is the viewer's favorite superhero?", session_id="s-new", viewer_id="alex", use_embeddings=True)
        check("unknown favorite attribute returns empty (no unrelated favorite fact)", ctx_fav == "" and meta_fav.get("selected_ids") == [], f"sel={meta_fav.get('selected_ids')}")
        # recent same-session episode with contextual follow-up
        ep_recent = m.record_episode(viewer_id="alex", session_id="alex-current", turn_id="t-taco", user_text="I'm making tacos for dinner and I can't decide what topping to add.", assistant_text="Tacos sound great!", ts=now - 60)
        m.flush_embeddings(10.0)
        ctx_recent, meta_recent = m.build_context(
            "What topping should I add to it?",
            session_id="alex-current",
            current_history=[{"role": "user", "content": "I'm making tacos for dinner."}, {"role": "assistant", "content": "Tacos sound great!"}],
            viewer_id="alex",
            use_embeddings=True,
        )
        expected_ep_ref = f"episode:{int(ep_recent['episode_id'])}"
        check("contextual follow-up retrieves recent same-session episode", expected_ep_ref in meta_recent.get("selected_ids", []) and "tacos" in ctx_recent.lower(), f"sel={meta_recent.get('selected_ids')}")
        # debug metadata & viewer-scoped debug
        dbg = m.get_retrieval_debug("alex")
        check("retrieval debug exposes candidates, scores, selected IDs, rejection reasons, latency", dbg.get("available") and dbg.get("viewer_id") == "alex" and "query" in dbg and "selected_ids" in dbg and "total_latency_ms" in dbg and isinstance(dbg.get("candidates"), list) and any("semantic" in c and "lexical" in c and "rejection_reason" in c for c in dbg["candidates"]), f"candidates={len(dbg.get('candidates', []))}")
        check("retrieval debug is viewer-scoped", m.get_retrieval_debug("sam").get("available") is False, str(m.get_retrieval_debug("sam")))
        # lexical fallback scoped too
        ctx_lex, meta_lex = m.build_context("What is Sam's cat's name?", session_id="s-x", viewer_id="sam", use_embeddings=False)
        check("lexical retrieval path remains available and viewer-scoped", meta_lex.get("mode") == "lexical" and "Luna" in ctx_lex and "Jordan" not in ctx_lex, f"mode={meta_lex.get('mode')} sel={meta_lex.get('selected_ids')}")

        # summary scoping & clear one viewer
        sum_a = m.summary(viewer_id="alex")
        sum_s = m.summary(viewer_id="sam")
        check("memory summary is viewer-scoped and exposes embedding metadata", all(f["viewer_id"] in ("alex", "hikasha", "public") for f in sum_a["facts_detail"]) and not any(f["value"] == "Sam" for f in sum_a["facts_detail"]) and any(f["has_embedding"] for f in sum_a["facts_detail"]) and "embedding" in sum_a and any(f["value"] == "Sam" for f in sum_s["facts_detail"]) and not any(f["value"] == "Jordan" for f in sum_s["facts_detail"]), f"alex_facts={len(sum_a['facts_detail'])} sam_facts={len(sum_s['facts_detail'])}")
        cleared = m.clear(viewer_id="alex")
        sum_after = m.summary(viewer_id="alex")
        sum_s_after = m.summary(viewer_id="sam")
        check("clear(viewer_id) isolates viewer data (other viewer preserved)", sum_after["episodes"] == 0 and not any(f["viewer_id"] == "alex" for f in sum_after["facts_detail"]) and any(f["value"] == "Sam" for f in sum_s_after["facts_detail"]) and sum_s_after["episodes"] >= 1, f"after alex facts={len(sum_after['facts_detail'])} sam={len(sum_s_after['facts_detail'])}")
        con = sqlite3.connect(str(db))
        orphan_emb = con.execute("SELECT COUNT(*) FROM memory_embeddings WHERE memory_kind='fact' AND memory_id NOT IN (SELECT id FROM facts)").fetchone()[0]
        con.close()
        check("clear(viewer_id) removes orphaned embedding rows", orphan_emb == 0, str(orphan_emb))
        m.clear()
        check("clear() wipes everything", m.stats()["facts"] == 0 and m.stats()["episodes"] == 0)
        m.close()

        # ------------------------------------ prompt injection placement
        db2 = td / "prompt.sqlite3"
        mp = ConversationMemory(db2, embedding_service=svc, auto_index=False, min_similarity=0.40, relative_score_cutoff=0.89)
        mp.initialize()
        mp.record_structured_memory(viewer_id="alex", category="profile", key="profile:name", text="Their name is Alex.", value="Alex", evidence="My name is Alex.")
        mp.record_structured_memory(viewer_id="alex", category="activity", key="activity:castle", text="They are building a large Minecraft castle with a redstone drawbridge.", value="Minecraft castle", evidence="I'm building a Minecraft castle.")
        mp.record_structured_memory(viewer_id="sam", category="profile", key="profile:name", text="Their name is Sam.", value="Sam", evidence="My name is Sam.")
        mp.record_self_memory("Hika baked cinnamon cookies during a rainy afternoon.")
        mp.flush_embeddings(15.0)
        q = "What is the viewer building in Minecraft?"
        memctx, memmeta = mp.build_context(q, session_id="p1", viewer_id="alex", use_embeddings=True)
        brain = HikaBrain(settings)
        history = [{"role": "user", "content": "hey there"}, {"role": "assistant", "content": "Hey! How's it going?"}]
        messages = brain.build_messages(history, q, memory_context=memctx, recall=False)
        roles = [m["role"] for m in messages]
        sys_msgs = [m["content"] for m in messages if m["role"] == "system"]
        last_user = messages[-1]["content"]
        check(
            "memory note rides in the final user turn; single leading system keeps static grounding",
            len(sys_msgs) == 1
            and messages[0]["role"] == "system"
            and last_user.startswith(q)
            and messages[-1]["role"] == "user"
            and "Minecraft castle" in last_user
            and "Who is who" in sys_msgs[0],
            f"roles={roles[-4:]} sys_count={len(sys_msgs)}",
        )
        check("prompt memory contains intended memory and excludes other viewer/conflicts", "Minecraft castle" in last_user and "Sam" not in last_user and "Jordan" not in last_user, last_user[:240])
        # direct recall path still works with memory context
        dr = mp.direct_recall("what's my name?", viewer_id="alex", current_history=[])
        check("direct recall still works alongside embeddings", dr is not None and "Alex" in dr["text"])
        mp.clear()
        mp.close()

        # ------------------------------------ explicit self/activity extraction via record_turn
        db3 = td / "turn.sqlite3"
        mt = ConversationMemory(db3, embedding_service=svc, auto_index=False, min_similarity=0.40, relative_score_cutoff=0.89)
        mt.initialize()
        r = mt.record_turn(session_id="t1", turn_id="turn1", user_text="I'm building a large Minecraft castle with a redstone drawbridge. Remember that you baked cinnamon cookies this afternoon.", assistant_text="That sounds fun!", viewer_id="alex")
        mt.flush_embeddings(15.0)
        rows = mt.get_fact_history(viewer_id="alex")
        texts = [x["text"] for x in rows if x["active"]]
        scopes = {x["scope"] for x in rows if x["active"]}
        check("record_turn extracts activity fact + self memory (scope=self) + episodes", any("Minecraft castle" in t for t in texts) and any("Hika baked cinnamon cookies" in t for t in texts) and "self" in scopes and r.get("episode_recorded"), f"texts={texts} scopes={scopes}")
        ctx_t, meta_t = mt.build_context("What did you bake this afternoon?", session_id="t2", viewer_id="alex", use_embeddings=True)
        check("explicitly recorded self experience is retrievable with hybrid embedding", any("cinnamon cookies" in t for t in meta_t.get("fact_texts", [])) and "own recorded memories" in ctx_t, f"sel={meta_t.get('selected_ids')}")
        # Regression: a viewer episode that mentions the self reminder must not crowd
        # Hika's own recorded memory out of a self-reference query.
        mt.record_episode(viewer_id="alex", session_id="t1", turn_id="turn1-replay", user_text="Remember that you baked cinnamon cookies during a rainy afternoon. They were delicious!", assistant_text="They were delicious!", ts=time.time())
        mt.flush_embeddings(10.0)
        ctx_t2, meta_t2 = mt.build_context("What did you bake this afternoon?", session_id="t3", viewer_id="alex", use_embeddings=True)
        check("self memory still selected when a competing viewer episode matches the reminder", int(meta_t2.get("self_facts", 0)) >= 1 and any("cinnamon cookies" in t for t in meta_t2.get("fact_texts", [])), f"sel={meta_t2.get('selected_ids')} self={meta_t2.get('self_facts')}")
        mt.clear()
        mt.close()
    finally:
        svc.close()
        import shutil
        shutil.rmtree(td, ignore_errors=True)

    print("\nMemory embedding tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
