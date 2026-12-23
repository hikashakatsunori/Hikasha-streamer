"""Conversation memory quality tests: natural extraction, topic summaries, long-conversation retention.

Run: python tests/conversation_memory_test.py
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.memory import ConversationMemory  # noqa: E402
from backend.memory.embeddings import EmbeddingService  # noqa: E402
from backend.memory.extract import extract_fact_candidates  # noqa: E402
from backend.memory.text import is_recall_question  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} - {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def main() -> int:
    # ---------------------------------------------------- extraction quality
    c1 = extract_fact_candidates(
        "I think I enjoy the open world mixed with the action genre, but usually I also enjoy the FPS. FPS themselves."
    )
    texts1 = [c.text for c in c1]
    check("natural 'I think I enjoy... but usually I also enjoy...' extracts both prefs", len(c1) >= 2 and any("open world" in t for t in texts1) and any("FPS" in t for t in texts1), str(texts1))

    c2 = extract_fact_candidates("Do I like cats? I think I do. I mean I I like cats more than dogs.")
    texts2 = [c.text for c in c2]
    check("question 'Do I like cats?' does not create a preference; declarative does", texts2 == ["They like cats more than dogs."], str(texts2))

    c3 = extract_fact_candidates("I'm really into retro platformers and I'm a big fan of sci-fi books.")
    texts3 = [c.text for c in c3]
    check("coordinated 'into X and a fan of Y' extracts both interests", len(c3) == 2 and any("retro platformers" in t for t in texts3) and any("sci-fi books" in t for t in texts3), str(texts3))

    c4 = extract_fact_candidates("What's my name? My name is Alex and I work as a game developer.")
    keys4 = {c.key for c in c4}
    check("declarative sentence after a recall question is still extracted", {"profile:name", "profile:job"} <= keys4, str([(c.key, c.text) for c in c4]))

    c5 = extract_fact_candidates("Remember that you baked cinnamon cookies during a rainy afternoon.")
    check("self reminder still extracts scope=self", len(c5) == 1 and c5[0].scope == "self" and "cinnamon cookies" in c5[0].text, str([(c.key, c.scope, c.text) for c in c5]))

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
    assert svc.load(), svc.load_error
    td = Path(tempfile.mkdtemp(prefix="hikasha_conv_mem_test_"))
    try:
        db = td / "conv.sqlite3"
        m = ConversationMemory(db, embedding_service=svc, auto_index=False, min_similarity=0.40, relative_score_cutoff=0.89, max_topic_memories=3, max_episodes_stored=10)
        m.initialize()

        # Real-session-like turns: topic summary created and updated per turn.
        r1 = m.record_turn(session_id="sess-conv", turn_id="t1", user_text="I think I enjoy the open world mixed with the action genre, but usually I also enjoy the FPS.", assistant_text="Nice, open world games are fun!", viewer_id="alex")
        r2 = m.record_turn(session_id="sess-conv", turn_id="t2", user_text="Do I like cats? I think I do. I mean I like cats more than dogs.", assistant_text="Cats are great!", viewer_id="alex")
        r3 = m.record_turn(session_id="sess-conv", turn_id="t3", user_text="I'm learning to paint watercolor landscapes on weekends.", assistant_text="That sounds relaxing!", viewer_id="alex")
        r4 = m.record_turn(session_id="sess-conv", turn_id="t4", user_text="I'm really into retro platformers and I'm a big fan of sci-fi books.", assistant_text="Fun!", viewer_id="alex")
        check("record_turn reports automatic conversation topic summary", bool(r1.get("conversation_topic")) and bool(r4.get("conversation_topic")), f"topic={r4.get('conversation_topic')!r}")
        m.flush_embeddings(20.0)
        rows = m.get_fact_history(viewer_id="alex")
        topics = [f for f in rows if f["category"] == "topic" and f["active"] == 1]
        prefs = [f for f in rows if f["category"] == "preference" and f["active"] == 1]
        check("one active topic summary exists for the session", len(topics) == 1 and topics[0]["key"] == "topic:session:sess-conv", str([(t["id"], t["key"], t["text"][:80]) for t in topics]))
        topic_text = topics[0]["text"].lower() if topics else ""
        check("topic summary captures conversation keywords across turns", all(w in topic_text for w in ("cats", "fps", "paint", "watercolor", "landscape")), topic_text)
        check("preference facts extracted from natural phrasing (FPS + cats > dogs, not question)", len(prefs) >= 3 and any("fps" in f["value"].lower() for f in prefs) and any("cats more than dogs" in f["value"].lower() for f in prefs) and not any(f["value"].strip().lower() == "cats" for f in prefs), str([f["value"] for f in prefs]))
        es = m.embedding_status()
        topic_id = int(topics[0]["id"])
        check("topic summary embedded with hs-embed-1", topic_id in m._fact_embeddings and es["facts_embedded_current"] == es["facts_active"] and es["facts_missing_embedding"] == 0, f"emb={es['facts_embedded_current']}/{es['facts_active']}")
        # Raw transcript must not be persisted anywhere in SQLite (facts keep
        # only a derived provenance tag; topics store keywords only).
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            fact_rows = con.execute("SELECT text, value, evidence FROM facts").fetchall()
        finally:
            con.close()
        joined_fact_fields = " | ".join(str(x) for row in fact_rows for x in row)
        check(
            "raw transcript text not persisted in SQLite (derived facts/topics only)",
            "I think I enjoy" not in joined_fact_fields
            and "Do I like cats" not in joined_fact_fields
            and "I'm learning to paint" not in joined_fact_fields,
            "checked raw sentences absent from facts text/value/evidence",
        )

        # Direct recall for conversation topic + hybrid retrieval.
        dr = m.direct_recall("What did we talk about?", viewer_id="alex", current_history=[])
        check("direct recall 'what did we talk about' answers from persisted topic summary", bool(dr) and "cats" in dr["text"].lower() and "fps" in dr["text"].lower() and "paint" in dr["text"].lower(), str(dr))
        ctx, meta = m.build_context("What did we talk about in our conversation?", session_id="new", viewer_id="alex", use_embeddings=True)
        dbg = m.get_retrieval_debug("alex")
        check("hybrid retrieval surfaces conversation topic summary", f"fact:{topic_id}" in meta.get("selected_ids", []) and "Earlier conversation topics" in ctx, f"sel={meta.get('selected_ids')} q_ms={meta.get('query_embedding_ms')}")
        # Unrelated query must not inject the keyword-list topic summary.
        ctx_u, meta_u = m.build_context("What is the capital of France?", session_id="new2", viewer_id="alex", use_embeddings=True)
        dbg_u = m.get_retrieval_debug("alex")
        topic_cands = [c for c in dbg_u.get("candidates", []) if c.get("memory_key") == f"fact:{topic_id}"]
        check("unrelated query does not inject topic summary", f"fact:{topic_id}" not in meta_u.get("selected_ids", []) and all(c.get("rejection_reason") for c in topic_cands), f"sel={meta_u.get('selected_ids')} topic_cand={[(c.get('rejection_reason'), c.get('semantic')) for c in topic_cands]}")

        # Explicit preference/interest queries must surface concrete preferences,
        # even when a short question follows unrelated recent history.
        ctx_g, meta_g = m.build_context(
            "What games do I enjoy?",
            session_id="new-g",
            current_history=[{"role": "user", "content": "What do you know about my pets?"}, {"role": "assistant", "content": "Your cat is named Nori."}],
            viewer_id="alex",
            use_embeddings=True,
        )
        dbg_g = m.get_retrieval_debug("alex")
        sel_texts = [c.get("text_preview", "") for c in dbg_g.get("candidates", []) if c.get("selected")]
        check(
            "preference query retrieves preference facts (FPS/open world/platformers) not only topic/job",
            any("FPS" in t for t in sel_texts) and any("open world" in t for t in sel_texts) and any("retro platformers" in t for t in sel_texts),
            f"sel={dbg_g.get('selected_ids')} selected_previews={[t[:60] for t in sel_texts]}",
        )
        # Pure question turns must not create a new topic summary/episode noise.
        rq = m.record_turn(session_id="sess-q", turn_id="q1", user_text="What games do I enjoy?", assistant_text="You like...", viewer_id="alex")
        q_topics = [f for f in m.get_fact_history(viewer_id="alex") if f["key"] == "topic:session:sess-q"]
        check("question-only turn does not create a topic summary", not rq.get("conversation_topic") and not q_topics and is_recall_question("What games do I enjoy?"), f"topic={rq.get('conversation_topic')!r} q_topics={len(q_topics)} recall_q={is_recall_question('What games do I enjoy?')}")
        m.record_turn(session_id="sess-conv", turn_id="t4b", user_text="My favorite food is spicy ramen with mushrooms.", assistant_text="Yum!", viewer_id="alex")
        dr_games = m.direct_recall("What games do I enjoy?", viewer_id="alex", current_history=[])
        check(
            "deterministic recall answers 'what games do I enjoy' with relevant preferences (not favorite food)",
            bool(dr_games)
            and "fps" in dr_games["text"].lower()
            and "open world" in dr_games["text"].lower()
            and "retro platformers" in dr_games["text"].lower()
            and "sci-fi books" not in dr_games["text"].lower()
            and "ramen" not in dr_games["text"].lower(),
            str(dr_games and dr_games["text"]),
        )
        m.record_turn(session_id="sess-conv", turn_id="t5", user_text="I want to build a cozy cabin in Minecraft with a waterfall beside it.", assistant_text="Nice!", viewer_id="alex")
        m.flush_embeddings(15.0)
        dr_goal = m.direct_recall("What do I want to build in Minecraft?", viewer_id="alex", current_history=[])
        check(
            "deterministic recall answers goal questions from persisted goal memory",
            bool(dr_goal) and "cozy cabin" in dr_goal["text"].lower() and "minecraft" in dr_goal["text"].lower(),
            str(dr_goal and dr_goal["text"]),
        )
        # Topic persistence across reopen + RAM episode loss.
        m.close()
        m2 = ConversationMemory(db, embedding_service=svc, auto_index=False, min_similarity=0.40, relative_score_cutoff=0.89, max_topic_memories=3, max_episodes_stored=10)
        m2.initialize()
        rows2 = m2.get_fact_history(viewer_id="alex")
        topics2 = [f for f in rows2 if f["category"] == "topic" and f["active"] == 1]
        dr2 = m2.direct_recall("what did we talk about?", viewer_id="alex", current_history=[])
        ctx2, meta2 = m2.build_context("What did we talk about?", session_id="new3", viewer_id="alex", use_embeddings=True)
        es2 = m2.embedding_status()
        check("topic summary + embedding survive restart; episodes RAM-only cleared", len(topics2) == 1 and es2["episodes_total"] == 0 and es2["facts_embedded_current"] == es2["facts_active"] and bool(dr2) and "cats" in dr2["text"].lower() and f"fact:{topics2[0]['id']}" in meta2.get("selected_ids", []), f"topics={len(topics2)} dr={str(dr2 and dr2['text'])[:90]!r} sel={meta2.get('selected_ids')}")

        # Viewer isolation for topic summaries.
        m2.record_turn(session_id="sess-sam", turn_id="s1", user_text="I love scuba diving in tropical coral reefs.", assistant_text="Cool!", viewer_id="sam")
        m2.flush_embeddings(15.0)
        dr_sam = m2.direct_recall("what did we talk about?", viewer_id="sam", current_history=[])
        dr_alex = m2.direct_recall("what did we talk about?", viewer_id="alex", current_history=[])
        check("conversation topic summaries are viewer-isolated", bool(dr_sam) and "scuba" in dr_sam["text"].lower() and "cats" not in dr_sam["text"].lower() and bool(dr_alex) and "cats" in dr_alex["text"].lower() and "scuba" not in dr_alex["text"].lower(), f"sam={str(dr_sam and dr_sam['text'])[:70]!r} alex={str(dr_alex and dr_alex['text'])[:70]!r}")

        # Long conversation: keyword summary stays bounded, old topics pruned automatically.
        for i in range(4):
            m2.record_turn(session_id=f"sess-extra-{i}", turn_id=f"x{i}", user_text=f"I really enjoy topic{i}word unique hobby{i}thing with friends and family.", assistant_text="Sounds nice!", viewer_id="alex")
        m2.flush_embeddings(20.0)
        active_topics = [f for f in m2.get_fact_history(viewer_id="alex") if f["category"] == "topic" and f["active"] == 1]
        active_keys = {f["key"] for f in active_topics}
        check(
            "topic summaries pruned automatically to configured limit per viewer (oldest dropped)",
            len(active_topics) <= 3
            and "topic:session:sess-conv" not in active_keys
            and "topic:session:sess-extra-3" in active_keys,
            f"active={[(f['key'], f['text'][:50]) for f in active_topics]}",
        )
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            orphan_emb = con.execute(
                "SELECT COUNT(*) FROM memory_embeddings WHERE memory_kind='fact' AND memory_id NOT IN (SELECT id FROM facts)"
            ).fetchone()[0]
        finally:
            con.close()
        check("pruned topic summaries also remove their embedding rows", orphan_emb == 0, f"orphan_embeddings={orphan_emb}")
        kw_count = len([x for x in active_topics[0]["value"].split(",") if x.strip()]) if active_topics else 0
        check("topic keyword list stays bounded", kw_count <= 24, f"kw_count={kw_count}")
        # Episodes are capped in RAM; topic summaries preserve old content.
        long_m = ConversationMemory(td / "long.sqlite3", embedding_service=svc, auto_index=False, max_topic_memories=50, max_episodes_stored=5)
        long_m.initialize()
        for i in range(12):
            long_m.record_turn(session_id="long-sess", turn_id=f"lt{i}", user_text=f"I enjoy building miniature gardens with tiny moss and stones number {i}.", assistant_text="Cute!", viewer_id="alex")
        long_m.flush_embeddings(20.0)
        check("long conversation RAM episode list capped", len(long_m._episodes) == 5, f"episodes={len(long_m._episodes)}")
        long_topics = [f for f in long_m.get_fact_history(viewer_id="alex") if f["category"] == "topic" and f["active"] == 1]
        check("long conversation keeps one compact persistent topic summary with keywords", len(long_topics) == 1 and "miniature" in long_topics[0]["text"] and "gardens" in long_topics[0]["text"], str(long_topics[0]["text"]) if long_topics else "")
        # simulate episode eviction loss by reopening: topic summary still answers
        long_m.close()
        long_m2 = ConversationMemory(td / "long.sqlite3", embedding_service=svc, auto_index=False)
        long_m2.initialize()
        dr_long = long_m2.direct_recall("what did we talk about?", viewer_id="alex", current_history=[])
        check("old conversation summary remains recallable after restart/episode eviction", bool(dr_long) and "miniature" in dr_long["text"].lower() and "gardens" in dr_long["text"].lower(), str(dr_long))
        long_m2.clear()
        long_m2.close()
        m2.clear()
        m2.close()
    finally:
        svc.close()
        shutil.rmtree(td, ignore_errors=True)

    print("\nConversation memory tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
