"""Cross-session conversation-memory E2E test (destructive: clears memory!).

Requires explicit confirmation because it clears the persistent memory DB of the
running backend:
    python tests/memory_e2e_test.py --confirm-clear

Flow:
  1. Clear memory (REST).
  2. Session A: introduce name/job/preferences/boss, then talk about the boss.
  3. Close A, open Session B (new session id) and ask recall questions.
  4. Verify replies + memory_used metrics + /api/memory contents.
  5. Clear memory again (REST) so no test facts are left behind.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Optional

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, TestClient  # noqa: E402

REST = "http://127.0.0.1:8765"


async def typed_turn(client: TestClient, text: str, timeout: float = 120.0) -> tuple[str, dict]:
    since = len(client.events)
    await client.send_json({"type": "text", "text": text})
    final = await client.wait_for(
        lambda e: e.get("type") == "assistant_final", timeout=timeout, since=since
    )
    metrics = await client.wait_for(
        lambda e: e.get("type") == "metrics" and e.get("turn_id") == final["turn_id"],
        timeout=timeout,
        since=since,
    )
    return final["text"], metrics


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--rest", default=REST)
    ap.add_argument("--confirm-clear", action="store_true")
    args = ap.parse_args()
    if not args.confirm_clear:
        print("Refusing to run: this test clears persistent conversation memory. Pass --confirm-clear.")
        return 2

    results = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        print(("PASS" if ok else "FAIL"), "-", name, "|", detail)

    # 1. clean slate
    r = requests.post(args.rest + "/api/memory/clear", timeout=10)
    r.raise_for_status()

    # 2. Session A: teach facts + episode
    async with TestClient(args.url) as a:
        a.verbose = False
        reply, m = await typed_turn(a, "Hi! My name is Alex. I work as a game developer, my favorite food is ramen, and my boss is Dana.")
        print("Session A turn1 reply:", repr(reply))
        reply2, m2 = await typed_turn(a, "My boss dumped three deadlines on me and everyone acted like it was normal.")
        print("Session A turn2 reply:", repr(reply2))

    mem = requests.get(args.rest + "/api/memory", timeout=10).json()
    fact_texts = [f["text"] for f in mem.get("facts_detail", [])]
    joined = " | ".join(fact_texts)
    record("facts extracted from session A", mem["facts"] >= 4, f"facts={mem['facts']}: {joined}")
    record("episodes stored", mem["episodes"] >= 2, f"episodes={mem['episodes']}")
    record("name fact present", "Their name is Alex." in joined, joined)
    record("job fact present", "game developer" in joined, joined)
    record("favorite fact present", "ramen" in joined, joined)
    record("boss fact present", "Dana" in joined, joined)

    # 3. Session B: new websocket/session id -> recall
    async with TestClient(args.url) as b:
        b.verbose = False
        sid_b = None
        for e in b.events:
            if e.get("type") == "ready":
                sid_b = e.get("session_id")
        print("Session B id:", sid_b)

        qa = [
            ("what's my name?", ["alex"], "name"),
            ("what do I do for work?", ["game developer", "game dev", "developer", "make games", "games", "write code", "code", "program", "software", "clients"], "job"),
            ("what's my favorite food?", ["ramen"], "favorite food"),
            ("what's my boss's name?", ["dana"], "boss name"),
            ("do you remember what my boss did?", ["deadline"], "boss episode"),
        ]
        for question, expected_any, label in qa:
            answer, metrics = await typed_turn(b, question)
            low = answer.lower()
            ok = any(exp in low for exp in expected_any)
            record(
                f"recall {label} in new session",
                ok,
                f"Q={question!r} -> {answer!r} (memory_facts={metrics.get('memory_facts')}, memory_episodes={metrics.get('memory_episodes')})",
            )

        # 4. reset keeps long-term memory; memory_clear wipes learned memories
        #    and re-seeds Hikasha/Hika core identity + core self facts (9 total:
        #    4 core identity + 5 core self, shown as 5 self facts in the viewer
        #    API because core identity facts are hidden from facts_detail).
        n = len(b.events)
        await b.send_json({"type": "reset"})
        await b.wait_for(lambda e: e.get("type") == "reset_done", timeout=10, since=n)
        n = len(b.events)
        await b.send_json({"type": "memory_clear"})
        cleared = await b.wait_for(lambda e: e.get("type") == "memory_cleared", timeout=10, since=n)
        stats = cleared.get("stats", {})
        record(
            "WS memory_clear wipes learned facts and keeps 9 core identity/self facts",
            stats.get("facts") == 9 and stats.get("episodes") == 0,
            str(cleared.get("stats")),
        )

    mem2 = requests.get(args.rest + "/api/memory", timeout=10).json()
    keys2 = [f.get("key") for f in mem2.get("facts_detail", [])]
    record(
        "learned memories gone after WS memory_clear (only core self facts shown)",
        mem2["facts"] == 5
        and mem2["episodes"] == 0
        and all(str(k).startswith("self:core:") for k in keys2),
        f"facts={mem2['facts']} episodes={mem2['episodes']} keys={keys2}",
    )

    # ensure no test data remains even on failure paths (plain hard clear)
    requests.post(args.rest + "/api/memory/clear", timeout=10)

    failed = [r for r in results if not r[1]]
    print(f"\nMemory E2E: {len(results) - len(failed)}/{len(results)} passed")
    if failed:
        print("Failures:")
        for name, _, detail in failed:
            print(" -", name, "|", detail)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
