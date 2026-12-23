"""Live test: in-app "Forget everything & clear chat" erases learned memories
(and chat history) but re-seeds Hikasha/Hika core identity + core self facts.

Covers both paths used by the desktop app:
  * REST  POST /api/memory/clear?reseed=1   (Electron clearMemory IPC)
  * WS    {"type": "memory_clear"}          (default local viewer)
Ends with a plain hard clear so the test leaves the runtime DB empty.

Run with the backend up:
    python tests/memory_clear_reseed_test.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, TestClient  # noqa: E402

REST = "http://127.0.0.1:8765"
CORE_IDENTITY_COUNT = 4
CORE_SELF_COUNT = 5
RESEED_TOTAL = CORE_IDENTITY_COUNT + CORE_SELF_COUNT

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(("PASS" if ok else "FAIL"), "-", name, "|", detail, flush=True)


def get_json(path: str, timeout: float = 15.0) -> dict:
    with urllib.request.urlopen(REST + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(path: str, body: dict | None = None, timeout: float = 20.0) -> dict:
    req = urllib.request.Request(
        REST + path,
        data=json.dumps(body if body is not None else {}).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_embeddings(min_active: int, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        h = get_json("/health")
        e = h["components"]["memory"]["embedding"]
        last = e
        if (
            int(e.get("facts_active", 0)) >= min_active
            and int(e.get("facts_embedded_current", 0)) == int(e.get("facts_active", -1))
            and int(e.get("facts_missing_embedding", -1)) == 0
            and int(e.get("facts_stale_embedding", -1)) == 0
        ):
            return h
        time.sleep(0.3)
    return get_json("/health")


async def ask(client: TestClient, text: str) -> tuple[str, dict]:
    since = len(client.events)
    await client.send_json({"type": "text", "text": text})
    fin = await client.wait_for(lambda e: e.get("type") == "assistant_final", timeout=90, since=since)
    met = await client.wait_turn_metrics(fin["turn_id"], timeout=120)
    return str(fin.get("text") or ""), met


async def main() -> int:
    health = get_json("/health")
    record("backend ready", bool(health.get("ready")), f"ready={health.get('ready')}")
    if not health.get("ready"):
        return 2

    async with TestClient(DEFAULT_URL) as client:
        client.verbose = False
        r, met = await ask(client, "My favorite snack is mango sticky rice and my sister is Mia.")
        record("learned facts stored before clear", bool(r) and int(met.get("memory_facts", 0)) >= 0, f"reply={r[:70]!r}")
        time.sleep(0.8)
        m0 = get_json("/api/memory?viewer_id=local&recent_episodes=5")
        keys0 = [f.get("key") for f in m0.get("facts_detail", [])]
        record(
            "pre-clear memory holds learned user facts",
            any(str(k).startswith("favorite:") for k in keys0) and "person:sister" in keys0,
            f"keys={keys0}",
        )

        # ---- REST clear+reseed (desktop "Forget everything & clear chat") ----
        res = post_json("/api/memory/clear?reseed=1")
        mem = res.get("memory", {})
        record(
            "REST clear+reseed wipes learned memories and re-seeds 9 core facts",
            res.get("reseeded") is True
            and int(mem.get("facts", -1)) == RESEED_TOTAL
            and int(mem.get("episodes", -1)) == 0,
            f"status={res.get('status')} facts={mem.get('facts')} episodes={mem.get('episodes')}",
        )
        h = wait_embeddings(RESEED_TOTAL)
        e = h["components"]["memory"]["embedding"]
        record(
            "re-seeded facts are embedded and current",
            int(e.get("facts_active", 0)) == RESEED_TOTAL
            and int(e.get("facts_embedded_current", 0)) == RESEED_TOTAL
            and int(e.get("facts_missing_embedding", -1)) == 0,
            f"active={e.get('facts_active')} current={e.get('facts_embedded_current')}",
        )
        m1 = get_json("/api/memory?viewer_id=local&recent_episodes=5")
        keys1 = [f.get("key") for f in m1.get("facts_detail", [])]
        record(
            "learned facts are gone after clear",
            not any(str(k).startswith("favorite:") or k == "person:sister" for k in keys1),
            f"keys={keys1}",
        )

        name_r, name_m = await ask(client, "what's my name?")
        likes_r, likes_m = await ask(client, "what do you like?")
        snack_r, snack_m = await ask(client, "what's my favorite snack?")
        record(
            "core identity still answers after clear (name)",
            "hikasha" in name_r.lower() and bool(name_m.get("direct_recall")),
            f"reply={name_r!r} direct={name_m.get('direct_recall')}",
        )
        record(
            "Hika self facts still answer after clear ('what do you like?')",
            "cats" in likes_r.lower() and "sweet snacks" in likes_r.lower() and bool(likes_m.get("direct_recall")),
            f"reply={likes_r!r} direct={likes_m.get('direct_recall')}",
        )
        record(
            "learned favorite snack is forgotten after clear",
            "haven't told me" in snack_r.lower(),
            f"reply={snack_r!r}",
        )

        # ---- WS memory_clear path (default local viewer) ----------------------
        since = len(client.events)
        await client.send_json({"type": "memory_clear"})
        ev = await client.wait_for(lambda e: e.get("type") == "memory_cleared", timeout=30, since=since)
        ws_stats = ev.get("stats", {})
        record(
            "WS memory_clear keeps core identity + self facts (9 facts)",
            int(ws_stats.get("facts", -1)) == RESEED_TOTAL and int(ws_stats.get("episodes", -1)) == 0,
            f"facts={ws_stats.get('facts')} episodes={ws_stats.get('episodes')}",
        )
        name_r2, _ = await ask(client, "who made you?")
        record(
            "after WS memory_clear, identity recall still works",
            "you did" in name_r2.lower() and "hikasha" in name_r2.lower(),
            f"reply={name_r2!r}",
        )
        await client.send_json({"type": "stop"})

    # ---- cleanup: hard clear so the runtime DB ends empty ---------------------
    post_json("/api/memory/clear")
    m2 = get_json("/api/memory?viewer_id=local&recent_episodes=3")
    h2 = get_json("/health")
    record(
        "cleanup: hard clear leaves the runtime DB empty",
        int(m2.get("facts", -1)) == 0
        and int(m2.get("episodes", -1)) == 0
        and int(h2["components"]["memory"]["facts"]) == 0,
        f"facts={m2.get('facts')} episodes={m2.get('episodes')}",
    )

    failed = [r for r in results if not r[1]]
    print(f"\nMemory clear+reseed: {len(results) - len(failed)}/{len(results)} checks passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
