"""Real-conversation-mode persistent memory E2E (default WS viewer, desktop flow).

Unlike ``embedding_e2e_test.py`` (which uses explicit isolated viewer ids), this
test connects exactly like the Electron companion: plain ``ws://.../ws/chat``
with no ``viewer_id``, then sends a desktop-style ``start`` config. It verifies
that facts/self memories are extracted, embedded and persisted in the default
``local`` viewer scope, survive a backend restart, and are recalled both
deterministically and semantically in fresh sessions.

Two phases (restart the backend between them):

    python tests/memory_real_mode_e2e_test.py --phase write --confirm-clear
    # restart backend (scripts/stop_backend.ps1 + scripts/start_backend.ps1)
    python tests/memory_real_mode_e2e_test.py --phase verify --confirm-clear

``--confirm-clear`` is required because the test clears runtime memory at the
start/end (the runtime DB is expected to be test-owned/clean).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, FIXTURES_DIR, HIKASHA_HOME, TestClient  # noqa: E402

REST_DEFAULT = "http://127.0.0.1:8765"
MODEL_ID = "hindsight-ai/hs-embed-1"
REVISION = "241c31fa81801ed1fedc5370a008b89d8ccba025"
STATE_PATH = Path(os.environ.get("HIKASHA_HOME", str(HIKASHA_HOME))) / "tmp" / "memory_real_mode_state.json"

# The default viewer is Hikasha: name/core identity facts are seeded with
# source_session=core-identity at startup (hidden from the viewer-facing
# facts_detail list by design), so they are verified separately via
# deterministic "what's my name?" recall below.
EXPECTED_FACTS = [
    "They work as a game developer.",
    "Their favorite food is ramen.",
    "They are building a large Minecraft castle with a redstone drawbridge.",
    "They are learning to play the piano.",
    "Sara baked cinnamon cookies during a rainy afternoon.",
]

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(("PASS" if ok else "FAIL"), "-", name, "|", detail, flush=True)


def get_json(base: str, path: str, timeout: float = 30.0) -> dict:
    r = requests.get(base.rstrip("/") + path, timeout=timeout)
    r.raise_for_status()
    return r.json()


def post_json(base: str, path: str, body: dict | None = None, timeout: float = 60.0) -> dict:
    r = requests.post(base.rstrip("/") + path, json=body if body is not None else None, timeout=timeout)
    r.raise_for_status()
    return r.json()


def summary_local(base: str) -> dict:
    return get_json(base, "/api/memory?recent_episodes=10")


def wait_embeddings(base: str, min_active: int, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        s = summary_local(base)
        e = s.get("embedding", {})
        last = e
        if (
            int(e.get("facts_active", 0)) >= min_active
            and int(e.get("facts_embedded_current", 0)) == int(e.get("facts_active", -1))
            and int(e.get("facts_missing_embedding", -1)) == 0
            and int(e.get("facts_stale_embedding", -1)) == 0
        ):
            return s
        time.sleep(0.3)
    return summary_local(base)


async def open_desktop_session(ws: str) -> TestClient:
    client = TestClient(ws)
    await client.__aenter__()
    client.verbose = False
    since = len(client.events)
    # Same initial config the Electron companion sends after `ready`.
    await client.send_json(
        {
            "type": "start",
            "config": {"barge_in": True, "voice": "hikasha", "language": "en", "thinking": False},
        }
    )
    await client.wait_for(lambda e: e.get("type") == "started", timeout=15, since=since)
    return client


async def close_session(client: TestClient) -> None:
    await client.__aexit__(None, None, None)


async def typed_turn(client: TestClient, text: str, timeout: float = 120.0) -> tuple[dict, dict]:
    since = len(client.events)
    await client.send_json({"type": "text", "text": text})
    final = await client.wait_for(lambda e: e.get("type") == "assistant_final", timeout=timeout, since=since)
    metrics = await client.wait_for(
        lambda e: e.get("type") == "metrics" and e.get("turn_id") == final["turn_id"],
        timeout=timeout,
        since=since,
    )
    return final, metrics


def selected_previews(dbg: dict) -> list[str]:
    return [str(c.get("text_preview") or "") for c in dbg.get("candidates", []) if c.get("selected")]


def db_rows(base: str) -> tuple[list[dict], list[str]]:
    dbf = Path(str(HIKASHA_HOME / "data" / "memory" / "memory.sqlite3"))
    con = sqlite3.connect(f"file:{dbf}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute("SELECT * FROM memory_embeddings ORDER BY id")]
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    finally:
        con.close()
    return rows, tables


async def voice_turn(ws: str) -> tuple[dict, dict, dict, dict]:
    before = get_json(REST_DEFAULT, "/health")
    client = await open_desktop_session(ws)
    try:
        since = len(client.events)
        await client.stream_wav(FIXTURES_DIR / "user_turn_1.wav", post_silence=1.2)
        tr, metrics = await client.wait_final_voice_turn(since, timeout=150)
        await asyncio.sleep(0.5)
        after = get_json(REST_DEFAULT, "/health")
        return tr, metrics, before, after
    finally:
        await close_session(client)


async def write_phase(base: str, ws: str, confirm: bool) -> int:
    if not confirm:
        print("Refusing to run: pass --confirm-clear (this clears runtime memory).")
        return 2
    health = get_json(base, "/health")
    be = health.get("components", {}).get("embeddings", {})
    record(
        "fresh backend: embeddings loaded CPU-only, schema v2",
        be.get("loaded") is True
        and be.get("execution_provider") == "CPUExecutionProvider"
        and health.get("components", {}).get("memory", {}).get("schema_version") == 2,
        f"provider={be.get('execution_provider')} mem_schema={health.get('components', {}).get('memory', {}).get('schema_version')}",
    )
    post_json(base, "/api/memory/clear")

    # ---- real desktop-style connection (no viewer_id query, start config) ----
    client = await open_desktop_session(ws)
    try:
        ready = next((e for e in client.events if e.get("type") == "ready"), {})
        record("desktop-style WS connected without viewer_id (defaults to local)", ready.get("session_id") is not None, f"session={ready.get('session_id')}")
        turns = [
            "Hi! My name is Hikasha. I work as a game developer and my favorite food is ramen.",
            "I'm building a large Minecraft castle with a redstone drawbridge.",
            "Remember that you baked cinnamon cookies during a rainy afternoon.",
            "I'm learning to play the piano and I practice every evening after dinner.",
        ]
        for i, text in enumerate(turns, 1):
            final, metrics = await typed_turn(client, text)
            record(
                f"real-mode typed turn {i}: reply + hybrid memory + TTS audio",
                bool(final.get("text"))
                and metrics.get("memory_retrieval_mode") == "hybrid"
                and float(metrics.get("tts_audio_ms", 0)) > 0
                and int(metrics.get("tts_errors", 1)) == 0,
                f"llm_ms={metrics.get('llm_ms')} tts_ms={metrics.get('tts_audio_ms')} mem={metrics.get('memory_retrieval_mode')} reply={str(final.get('text'))[:60]!r}",
            )
    finally:
        await close_session(client)

    # ---- realtime voice turn in the same default mode ----
    tr, vmetrics, vbefore, vafter = await voice_turn(ws)
    record(
        "real-mode voice turn: ASR + hybrid memory + LLM + TTS",
        bool(tr.get("text"))
        and vmetrics.get("source") == "voice"
        and vmetrics.get("memory_retrieval_mode") == "hybrid"
        and float(vmetrics.get("tts_audio_ms", 0)) > 0
        and int(vmetrics.get("tts_errors", 1)) == 0,
        f"text={tr.get('text')!r} asr_ms={vmetrics.get('asr_ms')} llm_ms={vmetrics.get('llm_ms')} tts_ms={vmetrics.get('tts_audio_ms')} mem={vmetrics.get('memory_retrieval_mode')}",
    )
    gbefore = vbefore.get("gpu") or {}
    gafter = vafter.get("gpu") or {}
    cm = (gafter.get("cache_manager") or {}).get("stats", {})
    record(
        "automatic GPU cache manager active and healthy (no failures)",
        bool((gafter.get("cache_manager") or {}).get("configured"))
        and int(cm.get("failures", -1)) == 0
        and int(cm.get("trims", 0)) >= 1,
        f"before(alloc={gbefore.get('process_allocated_mb')} res={gbefore.get('process_reserved_mb')}) after(alloc={gafter.get('process_allocated_mb')} res={gafter.get('process_reserved_mb')}) trims={cm.get('trims')} freed={cm.get('total_freed_mb')}MB last={cm.get('last_trim_reason')}",
    )

    # ---- persistence + embedding coverage in default viewer ----
    s = wait_embeddings(base, min_active=6, timeout=30.0)
    e = s.get("embedding", {})
    facts = s.get("facts_detail", [])
    texts = [f.get("text", "") for f in facts]
    joined = " | ".join(texts)
    record(
        "default-viewer summary contains all extracted facts/self memory",
        all(t in joined for t in EXPECTED_FACTS),
        f"facts={len(facts)}: {joined[:280]}",
    )
    record(
        "extracted facts/self scope ownership in default mode",
        all(
            f.get("viewer_id") == ("hikasha" if f.get("scope") == "self" else "local")
            for f in facts
        )
        and any(f.get("scope") == "self" and "cookies" in f.get("text", "") for f in facts),
        f"scopes={sorted({(f.get('viewer_id'), f.get('scope')) for f in facts})}",
    )
    record(
        "all facts + RAM episodes embedded (async flush complete)",
        int(e.get("facts_embedded_current", 0)) == int(e.get("facts_active", -1))
        and int(e.get("facts_missing_embedding", -1)) == 0
        and int(e.get("facts_stale_embedding", -1)) == 0
        and int(e.get("episodes_total", 0)) >= 1
        and int(e.get("episodes_embedded_current", -1)) == int(e.get("episodes_total", -2)),
        f"facts={e.get('facts_embedded_current')}/{e.get('facts_active')} missing={e.get('facts_missing_embedding')} stale={e.get('facts_stale_embedding')} episodes={e.get('episodes_embedded_current')}/{e.get('episodes_total')}",
    )
    rows, tables = db_rows(base)
    good = [
        r
        for r in rows
        if r.get("memory_kind") == "fact"
        and r.get("embedding_model_id") == MODEL_ID
        and r.get("model_revision") == REVISION
        and int(r.get("embedding_dimension", 0)) == 384
        and len(bytes(r.get("embedding_vector") or b"")) == 384 * 4
        and int(r.get("normalized", 0)) == 1
    ]
    record(
        "SQLite persisted fact embeddings only; no episodes table/rows",
        len(rows) == len(good) == int(e.get("facts_active", -1))
        and "episodes" not in tables
        and all(r.get("memory_kind") == "fact" for r in rows),
        f"rows={len(rows)} good={len(good)} active={e.get('facts_active')} tables={sorted(tables)}",
    )

    # ---- fresh default session semantic + direct recall before restart ----
    client = await open_desktop_session(ws)
    try:
        final, metrics = await typed_turn(client, "Which video game world am I constructing?")
        dbg = get_json(base, "/api/memory/retrieval-debug?viewer_id=local")
        prev = selected_previews(dbg)
        record(
            "fresh default session semantic paraphrase recalls Minecraft activity",
            dbg.get("viewer_id") == "local"
            and metrics.get("memory_retrieval_mode") == "hybrid"
            and any("redstone drawbridge" in p or "Minecraft castle" in p for p in prev)
            and int(metrics.get("memory_facts", 0)) + int(metrics.get("memory_episodes", 0)) >= 1,
            f"sel={dbg.get('selected_ids')} previews={[p[:70] for p in prev]} reply={str(final.get('text'))[:70]!r}",
        )
    finally:
        await close_session(client)

    client = await open_desktop_session(ws)
    try:
        final, metrics = await typed_turn(client, "what's my name?")
        record(
            "fresh default session direct recall answers name deterministically",
            "hikasha" in str(final.get("text", "")).lower() and metrics.get("memory_retrieval_mode") == "hybrid",
            f"reply={final.get('text')!r} direct_recall={metrics.get('direct_recall')} mem={metrics.get('memory_retrieval_mode')}",
        )
    finally:
        await close_session(client)

    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(
        json.dumps(
            {
                "phase": "written",
                "facts_active": int(e.get("facts_active", 0)),
                "expected_facts": EXPECTED_FACTS,
                "db_rows": len(rows),
                "written_at": time.time(),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return finish("write")


async def verify_phase(base: str, ws: str, confirm: bool) -> int:
    if not confirm:
        print("Refusing to run: pass --confirm-clear (this clears runtime memory at the end).")
        return 2
    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {}
    health = get_json(base, "/health")
    record(
        "backend restarted since write phase (fresh process)",
        float(health.get("uptime_seconds", 1e9)) < 900.0,
        f"uptime={health.get('uptime_seconds')}s",
    )
    s = wait_embeddings(base, min_active=6, timeout=30.0)
    e = s.get("embedding", {})
    facts = s.get("facts_detail", [])
    texts = [f.get("text", "") for f in facts]
    joined = " | ".join(texts)
    expected_active = int(state.get("facts_active") or len(EXPECTED_FACTS))
    record(
        "real-mode facts + embeddings survived backend restart (no re-embedding)",
        int(s.get("facts", 0)) >= expected_active
        and int(e.get("facts_active", 0)) >= expected_active
        and int(e.get("facts_embedded_current", 0)) == int(e.get("facts_active", -1))
        and int(e.get("facts_missing_embedding", -1)) == 0
        and int(e.get("facts_stale_embedding", -1)) == 0,
        f"summary_facts={s.get('facts')} active={e.get('facts_active')} current={e.get('facts_embedded_current')} missing={e.get('facts_missing_embedding')} stale={e.get('facts_stale_embedding')}",
    )
    record(
        "persisted facts include all expected real-mode memories",
        all(t in joined for t in EXPECTED_FACTS),
        joined[:280],
    )
    record(
        "RAM-only episodes cleared on restart (not persisted to disk)",
        int(s.get("episodes", -1)) == 0 and int(e.get("episodes_total", -1)) == 0,
        f"episodes={s.get('episodes')} episodes_total={e.get('episodes_total')}",
    )
    rows, tables = db_rows(base)
    record(
        "SQLite still holds only valid fact embedding rows (no episode transcripts)",
        len(rows) == int(e.get("facts_active", -1))
        and all(r.get("memory_kind") == "fact" for r in rows)
        and "episodes" not in tables,
        f"rows={len(rows)} active={e.get('facts_active')} tables={sorted(tables)}",
    )

    # ---- fresh desktop-style session after restart: semantic + direct recall ----
    client = await open_desktop_session(ws)
    try:
        final, metrics = await typed_turn(client, "Which video game world am I constructing?")
        dbg = get_json(base, "/api/memory/retrieval-debug?viewer_id=local")
        prev = selected_previews(dbg)
        record(
            "post-restart default session semantic recall uses persisted embeddings",
            dbg.get("viewer_id") == "local"
            and metrics.get("memory_retrieval_mode") == "hybrid"
            and any("redstone drawbridge" in p or "Minecraft castle" in p for p in prev)
            and int(metrics.get("tts_errors", 1)) == 0,
            f"sel={dbg.get('selected_ids')} previews={[p[:70] for p in prev]} q_ms={dbg.get('query_embedding_ms')} reply={str(final.get('text'))[:70]!r}",
        )
    finally:
        await close_session(client)

    client = await open_desktop_session(ws)
    try:
        final, metrics = await typed_turn(client, "what's my name?")
        dbg = get_json(base, "/api/memory/retrieval-debug?viewer_id=local")
        prev = selected_previews(dbg)
        record(
            "post-restart default session direct recall answers name correctly",
            "hikasha" in str(final.get("text", "")).lower()
            and str(metrics.get("memory_retrieval_mode")) == "hybrid",
            f"reply={final.get('text')!r} sel={dbg.get('selected_ids')} previews={[p[:40] for p in prev]}",
        )
        final2, metrics2 = await typed_turn(client, "What did you bake during the rainy afternoon?")
        dbg2 = get_json(base, "/api/memory/retrieval-debug?viewer_id=local")
        prev2 = selected_previews(dbg2)
        record(
            "post-restart self-memory recall works in default mode",
            int(metrics2.get("memory_self_facts", 0)) >= 1 and any("cinnamon cookies" in p for p in prev2),
            f"self_facts={metrics2.get('memory_self_facts')} sel={dbg2.get('selected_ids')} previews={[p[:70] for p in prev2]}",
        )
    finally:
        await close_session(client)

    # ---- voice turn after restart still retrieves + automatic GPU trim ----
    tr, vmetrics, vbefore, vafter = await voice_turn(ws)
    cm = ((vafter.get("gpu") or {}).get("cache_manager") or {}).get("stats", {})
    record(
        "post-restart voice turn works with hybrid memory and automatic GPU trim",
        bool(tr.get("text"))
        and vmetrics.get("memory_retrieval_mode") == "hybrid"
        and float(vmetrics.get("tts_audio_ms", 0)) > 0
        and int(vmetrics.get("tts_errors", 1)) == 0
        and int(cm.get("failures", -1)) == 0,
        f"asr_ms={vmetrics.get('asr_ms')} llm_ms={vmetrics.get('llm_ms')} tts_ms={vmetrics.get('tts_audio_ms')} mem={vmetrics.get('memory_retrieval_mode')} trims={cm.get('trims')} freed={cm.get('total_freed_mb')}MB",
    )

    # ---- cleanup ----
    post_json(base, "/api/memory/clear")
    sa = summary_local(base)
    rows_after, _ = db_rows(base)
    record(
        "cleanup: runtime memory empty after test",
        int(sa.get("facts", -1)) == 0 and int(sa.get("episodes", -1)) == 0 and len(rows_after) == 0,
        f"facts={sa.get('facts')} episodes={sa.get('episodes')} rows={len(rows_after)}",
    )
    try:
        STATE_PATH.unlink()
    except Exception:
        pass
    return finish("verify")


def finish(phase: str) -> int:
    failed = [r for r in results if not r[1]]
    print(f"\nMemory real-mode E2E ({phase}): {len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("Failures:")
        for name, _, detail in failed:
            print(" -", name, "|", detail)
        return 1
    return 0


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["write", "verify"], required=True)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--rest", default=REST_DEFAULT)
    ap.add_argument("--confirm-clear", action="store_true")
    args = ap.parse_args()
    if args.phase == "write":
        return await write_phase(args.rest, args.url, args.confirm_clear)
    return await verify_phase(args.rest, args.url, args.confirm_clear)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
