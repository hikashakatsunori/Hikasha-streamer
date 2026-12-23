"""Live end-to-end test for hs-embed-1 semantic memory integration.

Two phases (a backend restart is required between them):

    python tests/embedding_e2e_test.py --phase prepare
    # restart backend (scripts/stop_backend.ps1 + scripts/start_backend.ps1)
    python tests/embedding_e2e_test.py --phase verify

The test uses isolated viewer ids ``embedtest_alex`` and ``embedtest_sam`` so
normal runtime memory is not mixed into the checks. ``verify`` clears both
test viewers and then clears the runtime memory DB (the baseline runtime DB
was empty when the test started; the script refuses to run ``prepare`` if
active memories already exist).
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, FIXTURES_DIR, HIKASHA_HOME, TestClient  # noqa: E402

REST_DEFAULT = "http://127.0.0.1:8765"
ALEX = "embedtest_alex"
SAM = "embedtest_sam"
MODEL_ID = "hindsight-ai/hs-embed-1"
REVISION = "241c31fa81801ed1fedc5370a008b89d8ccba025"
STATE_PATH = Path(os.environ.get("HIKASHA_HOME", str(HIKASHA_HOME))) / "tmp" / "embedding_e2e_state.json"

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(("PASS" if ok else "FAIL"), "-", name, "|", detail, flush=True)


def rest(base: str) -> str:
    return base.rstrip("/")


def get_json(base: str, path: str, timeout: float = 30.0) -> dict:
    r = requests.get(rest(base) + path, timeout=timeout)
    r.raise_for_status()
    return r.json()


def post_json(base: str, path: str, body: dict | None = None, timeout: float = 60.0) -> dict:
    r = requests.post(rest(base) + path, json=body if body is not None else None, timeout=timeout)
    r.raise_for_status()
    return r.json()


def ws_url(base: str, viewer: str) -> str:
    sep = "&" if "?" in base else "?"
    return f"{base}{sep}viewer_id={viewer}"


async def typed_turn(client: TestClient, text: str, timeout: float = 120.0) -> tuple[str, dict]:
    since = len(client.events)
    await client.send_json({"type": "text", "text": text})
    final = await client.wait_for(lambda e: e.get("type") == "assistant_final", timeout=timeout, since=since)
    metrics = await client.wait_for(
        lambda e: e.get("type") == "metrics" and e.get("turn_id") == final["turn_id"],
        timeout=timeout,
        since=since,
    )
    return str(final.get("text") or ""), metrics


def memory_summary(base: str, viewer: str) -> dict:
    return get_json(base, f"/api/memory?viewer_id={viewer}&recent_episodes=10")


def wait_embeddings(base: str, min_active: int = 1, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        s = memory_summary(base, ALEX)
        emb = s.get("embedding", {})
        last = emb
        if (
            int(emb.get("facts_active", 0)) >= min_active
            and int(emb.get("facts_embedded_current", 0)) == int(emb.get("facts_active", -1))
            and int(emb.get("facts_missing_embedding", -1)) == 0
            and int(emb.get("facts_stale_embedding", -1)) == 0
        ):
            return s
        time.sleep(0.3)
    return memory_summary(base, ALEX)


def debug_selected_previews(dbg: dict) -> list[str]:
    return [
        str(c.get("text_preview") or "")
        for c in dbg.get("candidates", [])
        if c.get("selected")
    ]


def db_path(home: Path, state: dict | None = None) -> Path:
    if state and state.get("db_path"):
        return Path(state["db_path"])
    return home / "data" / "memory" / "memory.sqlite3"


def raw_db_embedding_rows(db: Path) -> list[dict]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM memory_embeddings ORDER BY id")]
    finally:
        con.close()


def raw_db_tables(db: Path) -> list[str]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    finally:
        con.close()


def common_startup_checks(base: str, home: Path, phase: str) -> tuple[dict, dict]:
    health = get_json(base, "/health")
    info = get_json(base, "/api/info")
    emb = health.get("components", {}).get("embeddings", {})
    mem = health.get("components", {}).get("memory", {})
    mi = info.get("models", {}).get("embeddings", {})
    record(
        f"[{phase}] embeddings loaded on CPU ONNX Runtime (CPUExecutionProvider only)",
        emb.get("loaded") is True
        and emb.get("execution_provider") == "CPUExecutionProvider"
        and emb.get("backend") == "ONNX Runtime"
        and emb.get("artifact_verified") is True
        and not any("CUDA" in str(p) for p in emb.get("available_providers", [])),
        f"loaded={emb.get('loaded')} provider={emb.get('execution_provider')} providers={emb.get('available_providers')} load={emb.get('load_seconds')}s",
    )
    record(
        f"[{phase}] embedding model identity pinned + 384-dim mean pooled/normalized float32",
        emb.get("model_id") == MODEL_ID
        and emb.get("revision") == REVISION
        and emb.get("dimension") == 384
        and emb.get("pooling") == "mean"
        and emb.get("normalize") is True
        and emb.get("dtype") == "float32",
        f"{emb.get('model_id')}@{str(emb.get('revision'))[:12]} dim={emb.get('dimension')} pooling={emb.get('pooling')} max_tokens={emb.get('max_tokens')}",
    )
    record(
        f"[{phase}] /api/info reports embeddings as CPU INT8 ONNX, no CUDA",
        mi.get("device") == "cpu"
        and mi.get("loaded") is True
        and mi.get("precision") == "int8 ONNX (CPU)"
        and mi.get("execution_provider") == "CPUExecutionProvider",
        json.dumps({k: mi.get(k) for k in ("device", "precision", "execution_provider", "loaded", "loaded_at_startup")}),
    )
    record(
        f"[{phase}] memory schema v2 active (privacy flags preserved)",
        mem.get("schema_version") == 2
        and mem.get("transcripts_persisted") is False
        and mem.get("episodes_storage") == "ram_memory_only"
        and mem.get("tts_output_persisted") is False,
        json.dumps({k: mem.get(k) for k in ("schema_version", "episodes_storage", "transcripts_persisted")}),
    )
    return health, info


async def prepare(base: str, ws: str, home: Path) -> int:
    health, info = common_startup_checks(base, home, "prepare")
    dbf = db_path(home)
    backups = sorted(glob.glob(str(dbf) + ".pre_v2.*.bak"))
    mem_schema = int(
        (health.get("components", {}).get("memory", {}) or {}).get("schema_version") or 0
    )
    record(
        "pre-migration backup exists alongside schema v2 DB (or DB was already v2)",
        len(backups) >= 1 or mem_schema >= 2,
        f"backups={backups[:2]} schema_version={mem_schema}",
    )
    tables = raw_db_tables(dbf) if dbf.exists() else []
    record(
        "SQLite schema contains facts/sessions/memory_embeddings and no transcripts/episodes table",
        {"facts", "sessions", "memory_embeddings"} <= set(tables) and "episodes" not in tables,
        str(sorted(tables)),
    )

    # Clean state guard: this test suite expects a fresh runtime DB.
    probe = memory_summary(base, "local")
    if probe.get("facts", 0) or probe.get("episodes", 0):
        record(
            "runtime DB is clean before E2E prepare (refusing to overwrite existing memories)",
            False,
            f"facts={probe.get('facts')} episodes={probe.get('episodes')}",
        )
        return 1
    record("runtime DB is clean before E2E prepare", True, "facts=0 episodes=0")

    # ---------------------------------------------------------- Alex writes
    async with TestClient(ws_url(ws, ALEX)) as a:
        a.verbose = False
        r1, m1 = await typed_turn(
            a,
            "Hi! My name is Alex. I work as a game developer and my favorite food is ramen. "
            "I'm building a large Minecraft castle with a redstone drawbridge.",
        )
        record("Alex turn 1 completed with hybrid retrieval active", bool(r1) and m1.get("memory_retrieval_mode") == "hybrid", f"mode={m1.get('memory_retrieval_mode')} reply={r1[:70]!r}")
        r2, m2 = await typed_turn(a, "Remember that you baked cinnamon cookies during a rainy afternoon.")
        record("Alex turn 2 (Hika self memory) completed", bool(r2), f"reply={r2[:70]!r}")
        r3, m3 = await typed_turn(a, "I'm making tacos for dinner and I can't decide what topping to add.")
        record("Alex turn 3 (episode/recent context source) completed", bool(r3), f"reply={r3[:70]!r}")
        r4, m4 = await typed_turn(a, "What topping should I add to it?")
        dbg_recent = get_json(base, f"/api/memory/retrieval-debug?viewer_id={ALEX}")
        previews_recent = debug_selected_previews(dbg_recent)
        # Selective memory keeps same-session episodes in RAM only and does not
        # re-inject them into ordinary chat (the live history already carries
        # the taco turn); recall questions can still retrieve them.
        record(
            "short follow-up relies on live session history (same-session episode not re-injected)",
            m4.get("memory_retrieval_mode") == "hybrid"
            and not any("taco" in p.lower() or "topping" in p.lower() for p in previews_recent)
            and bool(r4),
            f"facts={m4.get('memory_facts')} eps={m4.get('memory_episodes')} selected={dbg_recent.get('selected_ids')} previews={[p[:60] for p in previews_recent]} reply={r4[:60]!r}",
        )
        record(
            "retrieval debug API exposes scores, selection, rejection reasons and latency",
            dbg_recent.get("mode") == "hybrid"
            and dbg_recent.get("viewer_id") == ALEX
            and isinstance(dbg_recent.get("candidates"), list)
            and len(dbg_recent.get("candidates", [])) >= 1
            and all(
                {"semantic", "lexical", "score", "rejection_reason", "selected", "scope", "viewer_id"} <= set(c)
                for c in dbg_recent.get("candidates", [])
            )
            and float(dbg_recent.get("query_embedding_ms", 0)) > 0,
            f"query={dbg_recent.get('query')!r} norm={dbg_recent.get('normalized_query')!r} q_ms={dbg_recent.get('query_embedding_ms')} total_ms={dbg_recent.get('total_latency_ms')} candidates={len(dbg_recent.get('candidates', []))}",
        )
        record("follow-up reply produced audio (hybrid memory + TTS pipeline)", bool(r4) and float(m4.get("tts_audio_ms", 0)) > 0, f"tts_audio_ms={m4.get('tts_audio_ms')} reply={r4[:70]!r}")
        # Episode-only canary turn: a first-person story with no fact-extraction
        # pattern (selective memory stores it as a RAM episode only), proving
        # raw transcripts stay in RAM and never reach SQLite.
        rcan, mcan = await typed_turn(
            a,
            "I saw a purple zqxqcanary91 fox quietly counting seven seashells beside the shore yesterday.",
        )
        record("episode-only canary turn completed", bool(rcan) and mcan.get("memory_retrieval_mode") == "hybrid", f"reply={rcan[:70]!r}")

    summary_a = wait_embeddings(base, min_active=5, timeout=30.0)
    emb_a = summary_a.get("embedding", {})
    facts_a = list(summary_a.get("facts_detail", []))
    all_a = " | ".join(f.get("text", "") for f in facts_a)
    record(
        "facts/self memory extracted from live turns and embedded asynchronously",
        int(emb_a.get("facts_active", 0)) >= 5
        and int(emb_a.get("facts_embedded_current", 0)) == int(emb_a.get("facts_active", -1))
        and int(emb_a.get("facts_missing_embedding", -1)) == 0
        and int(emb_a.get("facts_stale_embedding", -1)) == 0,
        f"active={emb_a.get('facts_active')} current={emb_a.get('facts_embedded_current')} missing={emb_a.get('facts_missing_embedding')} stale={emb_a.get('facts_stale_embedding')}",
    )
    record(
        "extracted facts present (name/job/favorite/Minecraft activity/self cookies)",
        "Their name is Alex." in all_a
        and "game developer" in all_a
        and "ramen" in all_a
        and "redstone drawbridge" in all_a
        and "Hika baked cinnamon cookies" in all_a
        and any(f.get("scope") == "self" and "cookies" in f.get("text", "") for f in facts_a),
        f"facts={len(facts_a)}: {all_a[:260]}",
    )
    self_facts_count = sum(1 for f in facts_a if f.get("scope") == "self")
    record("Hika self memory stored with scope=self (separate from viewer facts)", self_facts_count >= 1, f"self_facts={self_facts_count}")

    rows = raw_db_embedding_rows(dbf)
    good_rows = [
        r
        for r in rows
        if r.get("embedding_model_id") == MODEL_ID
        and r.get("model_revision") == REVISION
        and int(r.get("embedding_dimension", 0)) == 384
        and len(bytes(r.get("embedding_vector") or b"")) == 384 * 4
        and int(r.get("normalized", 0)) == 1
        and r.get("embedding_dtype") == "float32"
    ]
    record(
        "memory_embeddings table stores 384-dim float32 normalized vectors with pinned model metadata",
        len(rows) == int(emb_a.get("facts_active", -1)) and len(good_rows) == len(rows),
        f"rows={len(rows)} good={len(good_rows)} sample={ {k: rows[0].get(k) for k in ('memory_kind','viewer_id','scope','embedding_model_id','embedding_dimension','normalized')} if rows else None}",
    )
    canary_in_ram = any(
        "zqxqcanary91" in str(e.get("user_text") or "")
        for e in summary_a.get("recent_episodes", [])
    )
    record(
        "episode-only canary is visible in RAM episodes (API) but never persisted to SQLite",
        canary_in_ram
        and all(r.get("memory_kind") == "fact" for r in rows)
        and "episodes" not in tables
        and all(
            not (Path(str(dbf) + suffix).exists() and b"zqxqcanary91" in Path(str(dbf) + suffix).read_bytes())
            for suffix in ("", "-wal", "-shm")
        ),
        f"canary_in_ram={canary_in_ram} rows={len(rows)} kinds={sorted({r.get('memory_kind') for r in rows})} ep_in_ram={emb_a.get('episodes_total')} tables={sorted(tables)}",
    )

    # ---------------------------------------------------------- Sam writes
    async with TestClient(ws_url(ws, SAM)) as s:
        s.verbose = False
        rs1, ms1 = await typed_turn(s, "Hi, my name is Sam. I'm building a modern mansion with glass walls in Minecraft.")
        record("Sam turn 1 completed", bool(rs1) and ms1.get("memory_retrieval_mode") == "hybrid", f"reply={rs1[:70]!r}")
    summary_s = wait_embeddings(base, min_active=6, timeout=30.0)
    emb_s = summary_s.get("embedding", {})
    record(
        "Sam facts indexed too (embedding queue flushed for all viewers)",
        int(emb_s.get("facts_embedded_current", 0)) == int(emb_s.get("facts_active", -1)) and int(emb_s.get("facts_active", 0)) >= 6,
        f"active={emb_s.get('facts_active')} current={emb_s.get('facts_embedded_current')}",
    )

    # -------------------------------------------- semantic paraphrase + isolation
    async with TestClient(ws_url(ws, ALEX)) as a2:
        a2.verbose = False
        qa, ma = await typed_turn(a2, "Which video game world am I constructing?")
        dbg_a = get_json(base, f"/api/memory/retrieval-debug?viewer_id={ALEX}")
        prev_a = debug_selected_previews(dbg_a)
        record(
            "semantic paraphrase retrieves Alex's Minecraft castle in a fresh session",
            dbg_a.get("viewer_id") == ALEX
            and dbg_a.get("mode") == "hybrid"
            and ma.get("memory_retrieval_mode") == "hybrid"
            and (int(ma.get("memory_facts", 0)) + int(ma.get("memory_episodes", 0))) >= 1
            and any("redstone drawbridge" in p or "Minecraft castle" in p for p in prev_a)
            and not any("glass walls" in p or "mansion" in p for p in prev_a),
            f"facts={ma.get('memory_facts')} eps={ma.get('memory_episodes')} sel={dbg_a.get('selected_ids')} previews={[p[:150] for p in prev_a]} reply={qa[:80]!r}",
        )

    async with TestClient(ws_url(ws, SAM)) as s2:
        s2.verbose = False
        qs, ms = await typed_turn(s2, "Which video game world am I constructing?")
        dbg_s = get_json(base, f"/api/memory/retrieval-debug?viewer_id={SAM}")
        prev_s = debug_selected_previews(dbg_s)
        record(
            "Sam's paraphrase retrieves Sam's mansion, not Alex's castle (viewer isolation)",
            dbg_s.get("viewer_id") == SAM
            and dbg_s.get("mode") == "hybrid"
            and any("glass walls" in p or "mansion" in p for p in prev_s)
            and not any("redstone drawbridge" in p or "Minecraft castle" in p for p in prev_s),
            f"sel={dbg_s.get('selected_ids')} previews={[p[:70] for p in prev_s]} reply={qs[:80]!r}",
        )

    # -------------------------------------------- unknown / favorite mismatch / self
    async with TestClient(ws_url(ws, ALEX)) as a3:
        a3.verbose = False
        ru, mu = await typed_turn(a3, "What is the capital of France?")
        dbg_u = get_json(base, f"/api/memory/retrieval-debug?viewer_id={ALEX}")
        record(
            "unrelated/unknown question injects no memory (empty result preferred)",
            dbg_u.get("selected_ids") == []
            and int(mu.get("memory_facts", 0)) == 0
            and int(mu.get("memory_episodes", 0)) == 0
            and bool(ru),
            f"selected={dbg_u.get('selected_ids')} facts={mu.get('memory_facts')} eps={mu.get('memory_episodes')} reply={ru[:80]!r}",
        )
        rf, mf = await typed_turn(a3, "What is my favorite superhero?")
        dbg_f = get_json(base, f"/api/memory/retrieval-debug?viewer_id={ALEX}")
        record(
            "unknown favorite attribute returns empty rather than substituting another favorite",
            dbg_f.get("selected_ids") == []
            and int(mf.get("memory_facts", 0)) == 0
            and int(mf.get("memory_episodes", 0)) == 0,
            f"selected={dbg_f.get('selected_ids')} rejected={[(c.get('text_preview','')[:30], c.get('rejection_reason')) for c in dbg_f.get('candidates', [])]} reply={rf[:80]!r}",
        )

    async with TestClient(ws_url(ws, ALEX)) as a4:
        a4.verbose = False
        rself, mself = await typed_turn(a4, "What did you bake this afternoon?")
        dbg_self = get_json(base, f"/api/memory/retrieval-debug?viewer_id={ALEX}")
        prev_self = debug_selected_previews(dbg_self)
        self_cands = [c for c in dbg_self.get("candidates", []) if c.get("scope") == "self" and c.get("selected")]
        record(
            "Hika self memory retrieved for self-reference query (scope=self)",
            int(mself.get("memory_self_facts", 0)) >= 1
            and any("cinnamon cookies" in p for p in prev_self)
            and len(self_cands) >= 1
            and bool(rself),
            f"memory_self_facts={mself.get('memory_self_facts')} sel={dbg_self.get('selected_ids')} previews={[p[:70] for p in prev_self]} reply={rself[:90]!r}",
        )

    # State marker for verify phase
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(
        json.dumps(
            {
                "phase": "prepared",
                "db_path": str(dbf),
                "alex_facts_active": emb_s.get("facts_active"),
                "alex_facts_embedded": emb_s.get("facts_embedded_current"),
                "sam_summary_facts": len(summary_s.get("facts_detail", [])),
                "embedding_load_seconds": health.get("components", {}).get("embeddings", {}).get("load_seconds"),
                "llama_start_seconds": health.get("components", {}).get("llm_server", {}).get("start_seconds"),
                "prepared_at": time.time(),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return finish("prepare")


async def verify(base: str, ws: str, home: Path) -> int:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {}
    health, info = common_startup_checks(base, home, "verify")
    emb_h = health.get("components", {}).get("embeddings", {})
    record(
        "backend restarted since prepare (fresh process, embeddings loaded once)",
        float(health.get("uptime_seconds", 1e9)) < 900.0
        and state.get("llama_start_seconds") != health.get("components", {}).get("llm_server", {}).get("start_seconds"),
        f"uptime={health.get('uptime_seconds')}s llama_start={health.get('components', {}).get('llm_server', {}).get('start_seconds')} (was {state.get('llama_start_seconds')})",
    )
    dbf = db_path(home, state)

    # ------------------------------------------------------- persistence checks
    sa = memory_summary(base, ALEX)
    ss = memory_summary(base, SAM)
    ea = sa.get("embedding", {})
    fa = list(sa.get("facts_detail", []))
    fs = list(ss.get("facts_detail", []))
    ta = " | ".join(f.get("text", "") for f in fa)
    ts = " | ".join(f.get("text", "") for f in fs)
    record(
        "facts + embeddings survive backend restart; no re-embedding needed",
        ea.get("facts_embedded_current") == ea.get("facts_active")
        and int(ea.get("facts_active", 0)) >= int(state.get("alex_facts_active", 5) or 5)
        and int(ea.get("facts_missing_embedding", -1)) == 0
        and int(ea.get("facts_stale_embedding", -1)) == 0,
        f"active={ea.get('facts_active')} current={ea.get('facts_embedded_current')} missing={ea.get('facts_missing_embedding')} stale={ea.get('facts_stale_embedding')} (state={state.get('alex_facts_active')})",
    )
    record(
        "RAM-only episodes did not persist across restart",
        sa.get("episodes") == 0 and int(ea.get("episodes_total", -1)) == 0,
        f"episodes={sa.get('episodes')} embedding.episodes_total={ea.get('episodes_total')}",
    )
    record(
        "restart-restored memories keep viewer isolation in summary",
        any("redstone drawbridge" in f.get("text", "") for f in fa)
        and not any("glass walls" in f.get("text", "") or "mansion" in f.get("text", "") for f in fa)
        and any("glass walls" in f.get("text", "") or "mansion" in f.get("text", "") for f in fs)
        and not any("redstone drawbridge" in f.get("text", "") for f in fs),
        f"alex_facts={len(fa)} sam_facts={len(fs)}",
    )

    # ------------------------------------------------------- semantic recall
    async with TestClient(ws_url(ws, ALEX)) as a:
        a.verbose = False
        ra, ma = await typed_turn(a, "Which video game world am I constructing?")
        dbg_a = get_json(base, f"/api/memory/retrieval-debug?viewer_id={ALEX}")
        prev_a = debug_selected_previews(dbg_a)
        record(
            "semantic paraphrase recall works after restart from persisted embeddings",
            ma.get("memory_retrieval_mode") == "hybrid"
            and int(ma.get("memory_facts", 0)) >= 1
            and any("redstone drawbridge" in p or "Minecraft castle" in p for p in prev_a)
            and not any("glass walls" in p or "mansion" in p for p in prev_a),
            f"sel={dbg_a.get('selected_ids')} previews={[p[:70] for p in prev_a]} q_ms={dbg_a.get('query_embedding_ms')} reply={ra[:80]!r}",
        )

    # ------------------------------------------------------- correction/versioning
    async with TestClient(ws_url(ws, ALEX)) as ac:
        ac.verbose = False
        rc, mc = await typed_turn(ac, "Actually my name is Jordan.")
        record("correction turn completed", bool(rc) and mc.get("memory_retrieval_mode") == "hybrid", f"reply={rc[:80]!r}")
    wait_embeddings(base, min_active=5, timeout=30.0)
    hist = get_json(base, f"/api/memory/history?viewer_id={ALEX}&key=profile:name").get("items", [])
    old_row = next((x for x in hist if "Alex" in str(x.get("text", "")) or x.get("value") == "Alex"), None)
    new_row = next((x for x in hist if "Jordan" in str(x.get("text", "")) or x.get("value") == "Jordan"), None)
    record(
        "profile correction preserves superseded version with version links",
        bool(old_row)
        and bool(new_row)
        and int(old_row.get("active", 1)) == 0
        and int(old_row.get("superseded_by") or 0) == int(new_row.get("id") or -1)
        and int(new_row.get("active", 0)) == 1
        and int(new_row.get("supersedes_id") or 0) == int(old_row.get("id") or -2)
        and old_row.get("value") == "Alex"
        and new_row.get("value") == "Jordan",
        f"history={[(x.get('id'), x.get('value'), x.get('active'), x.get('supersedes_id'), x.get('superseded_by')) for x in hist]}",
    )
    rows_now = raw_db_embedding_rows(dbf)
    new_emb = next((r for r in rows_now if new_row and int(r.get("memory_id", -1)) == int(new_row.get("id", -2))), None)
    old_emb = next((r for r in rows_now if old_row and int(r.get("memory_id", -1)) == int(old_row.get("id", -2))), None)
    record(
        "new correction version embedded with pinned model/rev/dim; old vector retained for history",
        new_emb is not None
        and new_emb.get("embedding_model_id") == MODEL_ID
        and new_emb.get("model_revision") == REVISION
        and int(new_emb.get("embedding_dimension", 0)) == 384
        and len(bytes(new_emb.get("embedding_vector") or b"")) == 384 * 4
        and old_emb is not None
        and new_emb.get("source_text_hash") != old_emb.get("source_text_hash"),
        f"new_row={bool(new_emb)} old_row={bool(old_emb)} hash_changed={bool(new_emb and old_emb and new_emb.get('source_text_hash') != old_emb.get('source_text_hash'))}",
    )
    sa2 = memory_summary(base, ALEX)
    active_name = [f for f in sa2.get("facts_detail", []) if f.get("key") == "profile:name"]
    record(
        "summary exposes only active corrected name (old version inactive)",
        len(active_name) == 1 and active_name[0].get("value") == "Jordan",
        f"active_name={[(f.get('value'), f.get('active')) for f in active_name]}",
    )
    async with TestClient(ws_url(ws, ALEX)) as an:
        an.verbose = False
        rn, mn = await typed_turn(an, "what's my name?")
        dbg_n = get_json(base, f"/api/memory/retrieval-debug?viewer_id={ALEX}")
        prev_n = debug_selected_previews(dbg_n)
        record(
            "corrected fact used by recall; superseded value not injected",
            "jordan" in rn.lower()
            and "alex" not in rn.lower()
            and any("Jordan" in p for p in prev_n)
            and not any("Their name is Alex" in p for p in prev_n),
            f"reply={rn[:100]!r} sel={dbg_n.get('selected_ids')} previews={[p[:70] for p in prev_n]} mode={mn.get('memory_retrieval_mode')}",
        )

    # ------------------------------------------------------- reindex REST API
    ridx0 = post_json(base, f"/api/memory/reindex?viewer_id={ALEX}&force=false")
    record(
        "REST reindex (force=false) skips already-current embeddings without data loss",
        ridx0.get("ok") is True
        and int(ridx0.get("facts_indexed", -1)) == 0
        and int(ridx0.get("facts_skipped", 0)) >= 1
        and int(ridx0.get("failed", -1)) == 0
        and int(ridx0.get("episodes_indexed", -1)) == 0,
        json.dumps(ridx0),
    )
    ridx1 = post_json(base, f"/api/memory/reindex?viewer_id={ALEX}&force=true", timeout=120.0)
    sa3 = memory_summary(base, ALEX)
    ea3 = sa3.get("embedding", {})
    record(
        "REST reindex (force=true) re-embeds active viewer facts with 0 failures",
        ridx1.get("ok") is True
        and int(ridx1.get("facts_indexed", 0)) >= 1
        and int(ridx1.get("failed", -1)) == 0
        and ea3.get("facts_embedded_current") == ea3.get("facts_active")
        and int(ea3.get("facts_missing_embedding", -1)) == 0
        and int(ea3.get("facts_stale_embedding", -1)) == 0,
        f"reindex={json.dumps(ridx1)} status=active:{ea3.get('facts_active')} current:{ea3.get('facts_embedded_current')}",
    )
    async with TestClient(ws_url(ws, ALEX)) as ar:
        ar.verbose = False
        rr, mr = await typed_turn(ar, "Which video game world am I constructing?")
        dbg_r = get_json(base, f"/api/memory/retrieval-debug?viewer_id={ALEX}")
        prev_r = debug_selected_previews(dbg_r)
        record(
            "semantic recall still correct after force reindex",
            mr.get("memory_retrieval_mode") == "hybrid"
            and any("redstone drawbridge" in p or "Minecraft castle" in p for p in prev_r),
            f"sel={dbg_r.get('selected_ids')} previews={[p[:60] for p in prev_r]}",
        )

    # ------------------------------------------------------- isolation post-restart
    async with TestClient(ws_url(ws, SAM)) as s2:
        s2.verbose = False
        qs, ms = await typed_turn(s2, "Which video game world am I constructing?")
        dbg_s = get_json(base, f"/api/memory/retrieval-debug?viewer_id={SAM}")
        prev_s = debug_selected_previews(dbg_s)
        record(
            "viewer isolation holds after restart + correction (Sam sees only Sam's memory)",
            dbg_s.get("viewer_id") == SAM
            and ms.get("memory_retrieval_mode") == "hybrid"
            and any("glass walls" in p or "mansion" in p for p in prev_s)
            and not any("redstone drawbridge" in p or "Jordan" in p for p in prev_s),
            f"sel={dbg_s.get('selected_ids')} previews={[p[:70] for p in prev_s]} reply={qs[:80]!r}",
        )
    dbg_fake = get_json(base, f"/api/memory/retrieval-debug?viewer_id=local")
    record(
        "retrieval debug endpoint is viewer-scoped (local viewer has no debug from test viewers)",
        dbg_fake.get("available") is False,
        json.dumps(dbg_fake)[:200],
    )

    # ------------------------------------------------------- realtime voice + hybrid memory
    async with TestClient(ws_url(ws, ALEX)) as av:
        av.verbose = False
        since = len(av.events)
        wav = FIXTURES_DIR / "user_turn_1.wav"
        await av.stream_wav(wav, post_silence=1.2)
        tr, metrics = await av.wait_final_voice_turn(since, timeout=150)
        audio = av.audio.get(metrics.get("turn_id"))
        audio_bytes = sum(len(c) for c in audio.chunks) if audio else 0
        record(
            "realtime voice ASR + hybrid memory retrieval + LLM + TTS works with embeddings",
            bool(tr.get("text"))
            and metrics.get("source") == "voice"
            and float(metrics.get("tts_audio_ms", 0)) > 0
            and audio_bytes > 0
            and metrics.get("memory_retrieval_mode") == "hybrid"
            and int(metrics.get("tts_errors", 1)) == 0,
            f"asr_ms={metrics.get('asr_ms')} llm_ms={metrics.get('llm_ms')} tts_audio_ms={metrics.get('tts_audio_ms')} audio_bytes={audio_bytes} memory_mode={metrics.get('memory_retrieval_mode')} mem_facts={metrics.get('memory_facts')} mem_eps={metrics.get('memory_episodes')} q_ms={metrics.get('memory_query_embedding_ms')}",
        )

    # ------------------------------------------------------- service stats
    health_end = get_json(base, "/health")
    stats = health_end.get("components", {}).get("embeddings", {}).get("stats", {})
    record(
        "embedding worker healthy: 0 failures/timeouts/queue-full, queue drained",
        int(stats.get("failures", -1)) == 0
        and int(stats.get("timeouts", -1)) == 0
        and int(stats.get("queue_full", -1)) == 0
        and int(stats.get("pending", -1)) == 0
        and int(stats.get("queries", 0)) > 0
        and int(stats.get("index_jobs", 0)) > 0,
        json.dumps({k: stats.get(k) for k in ("queries", "index_jobs", "failures", "timeouts", "queue_full", "pending", "avg_query_ms", "last_latency_ms", "workers")}),
    )
    record("embedding model not reloaded during verify phase", health_end.get("components", {}).get("embeddings", {}).get("load_seconds") == emb_h.get("load_seconds"), f"load={emb_h.get('load_seconds')}s")

    # ------------------------------------------------------- cleanup
    post_json(base, f"/api/memory/clear?viewer_id={ALEX}")
    post_json(base, f"/api/memory/clear?viewer_id={SAM}")
    after_a = memory_summary(base, ALEX)
    after_s = memory_summary(base, SAM)
    record(
        "viewer-scoped clear removes test viewers' facts and embeddings",
        not any(f.get("viewer_id") == ALEX for f in after_a.get("facts_detail", []))
        and not any(f.get("viewer_id") == SAM for f in after_s.get("facts_detail", [])),
        f"alex_facts={len(after_a.get('facts_detail', []))} sam_facts={len(after_s.get('facts_detail', []))}",
    )
    cleared = post_json(base, "/api/memory/clear")
    sm = memory_summary(base, "local")
    rows_after = raw_db_embedding_rows(dbf)
    record(
        "full clear removes test memories/self facts and orphaned embedding rows",
        int(sm.get("facts", -1)) == 0 and int(sm.get("episodes", -1)) == 0 and len(rows_after) == 0,
        f"facts={sm.get('facts')} episodes={sm.get('episodes')} embedding_rows={len(rows_after)}",
    )
    return finish("verify")


def finish(phase: str) -> int:
    failed = [r for r in results if not r[1]]
    print(f"\nEmbedding E2E ({phase}): {len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("Failures:")
        for name, _, detail in failed:
            print(" -", name, "|", detail)
        return 1
    return 0


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prepare", "verify"], required=True)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--rest", default=REST_DEFAULT)
    args = ap.parse_args()
    home = Path(os.environ.get("HIKASHA_HOME", str(HIKASHA_HOME)))
    if args.phase == "prepare":
        return await prepare(args.rest, args.url, home)
    return await verify(args.rest, args.url, home)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
