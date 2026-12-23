"""Privacy audit: prove transcripts and TTS output are never written to disk.

Run against the live backend (after a fresh backend start so logs only contain
sanitized output):

    python tests/privacy_audit_test.py

Checks performed:
  1. Send a typed turn containing a unique canary word that does NOT match any
     fact-extraction rule (episode-only).
  2. Confirm the exchange works and is visible via /api/memory (RAM episode).
  3. Confirm the canary and reply text do NOT appear in any log file appended
     during the turn (backend.log, stderr/stdout, llama_server.log).
  4. Confirm the canary does NOT appear anywhere in the SQLite memory files
     (memory.sqlite3, -wal, -shm) and that the legacy `episodes` table is gone.
  5. Confirm no audio file (.wav/.pcm/.mp3/.ogg/.flac) is created anywhere
     under HIKASHA_HOME/data, /logs or /tmp during the turn or during a REST
     /api/tts preview call (TTS stays in memory / HTTP response only).
  6. Confirm /health + /api/memory report transcripts_persisted=false.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_e2e_test import DEFAULT_URL, HIKASHA_HOME, TestClient  # noqa: E402

REST_DEFAULT = "http://127.0.0.1:8765"
AUDIO_EXTS = {".wav", ".pcm", ".mp3", ".ogg", ".flac", ".m4a", ".opus"}
MEMORY_DB_DEFAULT = HIKASHA_HOME / "data" / "memory" / "memory.sqlite3"


def http_json(url: str, *, method: str = "GET", body: dict | None = None, timeout: float = 30.0):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.headers, resp.read()


def list_audio_files(roots: list[Path]) -> set[Path]:
    out: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                out.add(p)
    return out


def list_all_files(roots: list[Path]) -> set[Path]:
    out: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file():
                out.add(p)
    return out


async def run(args: argparse.Namespace) -> int:
    rest = args.rest.rstrip("/")
    home = Path(os.environ.get("HIKASHA_HOME", str(HIKASHA_HOME)))
    db_path = Path(args.memory_db) if args.memory_db else home / "data" / "memory" / "memory.sqlite3"
    log_dir = home / "logs"
    watch_dirs = [home / "data", home / "logs", home / "tmp"]

    canary = f"zqxqcanary{uuid.uuid4().hex[:10]}"
    user_text = f"I saw a purple {canary} fox quietly counting seven seashells beside the shore."
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        print(("PASS" if ok else "FAIL"), "-", name, "|", detail)

    # ---- baseline snapshots -------------------------------------------------
    log_files = sorted(p for p in log_dir.glob("*.log") if p.is_file()) if log_dir.exists() else []
    log_offsets = {p: p.stat().st_size for p in log_files}
    audio_before = list_audio_files(watch_dirs)
    files_before = list_all_files(watch_dirs)

    # ---- 1. live turn with canary ------------------------------------------
    async with TestClient(args.url) as client:
        client.verbose = False
        since = len(client.events)
        await client.send_json({"type": "text", "text": user_text})
        final = await client.wait_for(lambda e: e.get("type") == "assistant_final", timeout=120, since=since)
        turn_id = final["turn_id"]
        metrics = await client.wait_turn_metrics(turn_id, timeout=120)
        reply = str(final.get("text") or "")
        audio = client.audio.get(turn_id)
        audio_bytes = sum(len(c) for c in audio.chunks) if audio else 0
        chunk_count = len(audio.chunks) if audio else 0
        check("turn completed over WebSocket with in-memory TTS", bool(reply) and audio_bytes > 0, f"reply_chars={len(reply)} audio={audio_bytes}B in {chunk_count} message(s)")
        check("episode exists in RAM for the runtime session", metrics.get("source") == "text", f"metrics memory_episodes={metrics.get('memory_episodes')}")

    await asyncio.sleep(0.6)

    # ---- 2. runtime memory API (RAM episode) -------------------------------
    status, _, body = http_json(f"{rest}/api/memory?recent_episodes=10")
    mem = json.loads(body.decode("utf-8"))
    recent_users = [ep.get("user_text", "") for ep in mem.get("recent_episodes", [])]
    check("memory API shows canary episode from RAM", any(canary in t for t in recent_users), f"recent={len(recent_users)}")
    check(
        "memory/health report transcripts_persisted=false",
        mem.get("transcripts_persisted") is False and mem.get("episodes_storage") == "ram_memory_only",
        f"transcripts_persisted={mem.get('transcripts_persisted')} storage={mem.get('episodes_storage')}",
    )
    _, _, hbody = http_json(f"{rest}/health")
    health = json.loads(hbody.decode("utf-8"))
    hm = health.get("components", {}).get("memory", {})
    check(
        "health memory privacy flags",
        hm.get("transcripts_persisted") is False and hm.get("episodes_storage") == "ram_memory_only" and hm.get("tts_output_persisted") is False,
        json.dumps({k: hm.get(k) for k in ("persistent", "facts_persisted", "transcripts_persisted", "episodes_storage", "tts_output_persisted")}),
    )

    # ---- 3. SQLite scan -----------------------------------------------------
    db_blobs: dict[str, bytes] = {}
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            db_blobs[p.name] = p.read_bytes()
    needle = canary.encode("utf-8")
    leaked_db = [name for name, blob in db_blobs.items() if needle in blob or needle.upper() in blob]
    check("canary transcript NOT in SQLite files", not leaked_db, f"scanned={sorted(db_blobs)} leaked={leaked_db}")
    if db_path.exists():
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            conn.close()
        except Exception as exc:  # pragma: no cover
            tables = [f"error:{exc}"]
        check("no on-disk episodes/transcript table exists", "episodes" not in tables, f"tables={tables}")
    else:
        check("no on-disk episodes/transcript table exists", True, "memory DB has not been created yet")

    # ---- 4. log scan (only bytes appended during this turn) -----------------
    reply_snippet = reply.strip().lower()[:24]
    log_leaks: list[str] = []
    for p in log_files:
        if not p.exists():
            continue
        old = log_offsets.get(p, 0)
        data = p.read_bytes()
        new = data[old:] if len(data) >= old else data
        low = new.lower()
        if needle in low:
            log_leaks.append(f"{p.name}:canary")
        if len(reply_snippet) >= 12 and reply_snippet.encode("utf-8") in low:
            log_leaks.append(f"{p.name}:reply")
    check("canary/reply text NOT appended to any log", not log_leaks, f"logs={[p.name for p in log_files]} leaks={log_leaks}")

    # Also scan the complete current logs for the unique canary (catches
    # asynchronous flushes/rotations).
    full_leaks = []
    for p in log_dir.glob("*.log"):
        try:
            if p.is_file() and needle in p.read_bytes().lower():
                full_leaks.append(p.name)
        except Exception:
            pass
    check("canary NOT present in full current logs", not full_leaks, f"leaks={full_leaks}")

    # ---- 5. TTS REST preview must not create files ---------------------------
    status, headers, wav = http_json(
        f"{rest}/api/tts",
        method="POST",
        body={"text": "Hey, I'm Hikasha. This preview should stay in memory.", "voice": "hikasha"},
        timeout=90.0,
    )
    check("REST /api/tts returns WAV in HTTP response", status == 200 and wav[:4] == b"RIFF" and len(wav) > 1000, f"bytes={len(wav)}")

    await asyncio.sleep(0.6)
    audio_after = list_audio_files(watch_dirs)
    files_after = list_all_files(watch_dirs)
    new_audio = sorted(str(p.relative_to(home)) for p in (audio_after - audio_before))
    new_files = sorted(
        str(p.relative_to(home))
        for p in (files_after - files_before)
        if not p.name.endswith(".log") and p.suffix.lower() not in (".sqlite3", ".sqlite3-wal", ".sqlite3-shm")
    )
    check("no new audio/TTS files written to disk", not new_audio, f"new_audio={new_audio}")
    check("no other new runtime files written to disk", not new_files, f"new_files={new_files}")

    # ---- summary -------------------------------------------------------------
    failures = [r for r in results if not r[1]]
    print(f"\nPrivacy audit: {len(results) - len(failures)}/{len(results)} checks passed")
    print("NOTE: structured profile facts persist in SQLite by design; raw transcripts/episodes remain RAM-only.")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--rest", default=REST_DEFAULT)
    ap.add_argument("--memory-db", default="")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
