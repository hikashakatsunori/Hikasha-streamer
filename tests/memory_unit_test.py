"""Unit tests for the persistent conversation memory (no backend/GPU required).

    python tests/memory_unit_test.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.memory import ConversationMemory, extract_fact_candidates, tokenize  # noqa: E402


def fact_map(cands):
    return {(c.key.split(":")[0] + ":" + (c.key.split(":")[1] if ":" in c.key else "")): c for c in cands}


def main() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(("PASS" if cond else "FAIL"), "-", name, ("| " + detail) if detail else "")
        if not cond:
            failures.append(name)

    # ---------------------------------------------------------- extraction
    text = ("My name is Alex and I work as a game developer. I love spicy noodles and my boss is Dana. "
            "I live in Seattle and my favorite food is ramen.")
    cands = extract_fact_candidates(text)
    keys = {c.key: c for c in cands}
    values = [c.value for c in cands]
    check("name extracted", keys.get("profile:name") is not None and keys["profile:name"].value == "Alex", str(values))
    check("job extracted without trailing clause",
          keys.get("profile:job") is not None and keys["profile:job"].value == "a game developer",
          keys.get("profile:job").value if keys.get("profile:job") else str(values))
    check("preference extracted cleanly",
          any(c.key.startswith("pref:pos:") and c.value == "spicy noodles" for c in cands), str(values))
    check("boss relation extracted", keys.get("person:boss") is not None and keys["person:boss"].value == "Dana", str(values))
    check("location extracted", keys.get("profile:location") is not None and keys["profile:location"].value == "Seattle", str(values))
    check("favorite extracted",
          keys.get("favorite:food") is not None and keys["favorite:food"].value == "ramen", str(values))

    text2 = ("Please remember that I have an interview tomorrow. I have a dog named Max. "
             "I got a new job at Acme Corp. I study computer science. My name is Sam and I hate coffee.")
    c2 = extract_fact_candidates(text2)
    check("explicit memory extracted", any(c.category == "explicit" and "interview tomorrow" in c.value for c in c2), str([(c.key, c.value) for c in c2]))
    check("pet extracted", any(c.key == "pet:dog" and c.value == "Max" for c in c2), str([(c.key, c.value) for c in c2]))
    check("got-job event extracted", any(c.category == "event" and "new job" in c.value and "Acme" in c.value for c in c2), str([(c.key, c.value) for c in c2]))
    check("upcoming interview event extracted", any(c.category == "event" and "interview" in c.value and "tomorrow" in c.value for c in c2), str([(c.key, c.value) for c in c2]))
    check("study extracted", any(c.key == "profile:study" and c.value == "computer science" for c in c2), str([(c.key, c.value) for c in c2]))
    check("negative preference extracted", any(c.key.startswith("pref:neg:") and c.value == "coffee" for c in c2), str([(c.key, c.value) for c in c2]))
    check("name stopped before clause", any(c.key == "profile:name" and c.value == "Sam" for c in c2), str([(c.key, c.value) for c in c2]))

    # ---------------------------------------------------------- persistence
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "memory.sqlite3"
        memory = ConversationMemory(db, max_facts_in_prompt=12, max_episodes_in_prompt=3)
        memory.initialize()
        r1 = memory.record_turn(
            session_id="s1", turn_id="s1-t1",
            user_text=text,
            assistant_text="Nice, Alex! Game dev sounds fun.",
        )
        r2 = memory.record_turn(
            session_id="s1", turn_id="s1-t2",
            user_text="My boss dumped three deadlines on me and everyone acted like it was normal.",
            assistant_text="Three? That's ridiculous.",
        )
        st = memory.stats()
        check("turns stored", r1["episode_recorded"] and r2["episode_recorded"] and st["episodes"] == 2, str(st))
        check("facts stored", st["facts"] >= 5, f"facts={st['facts']} sessions={st['sessions']}")

        ctx, meta = memory.build_context("what's my name?", session_id="s2")
        check(
            "name fact injected as Hikasha's quoted first-person note",
            'Hikasha said: "My name is Alex."' in ctx and "not about you (Sara)" in ctx,
            ctx.replace("\n", " | ")[:320],
        )
        check("all core facts injected",
              "game developer" in ctx and "spicy noodles" in ctx and "Dana" in ctx and "Seattle" in ctx and "ramen" in ctx,
              ctx[:500])

        ctx2, meta2 = memory.build_context("do you remember what my boss did?", session_id="s2")
        check("boss episode retrieved across sessions", "three deadlines" in ctx2 and meta2["episodes"] >= 1, ctx2.replace("\n", " | ")[-220:])

        # Same-session episodes are not re-injected for ordinary chat (live
        # history owns the current session), avoiding topic resurrection loops;
        # explicit recall intent may still use them.
        memory.record_turn(
            session_id="s1", turn_id="s1-t3",
            user_text="My mom lives in Portland.",
            assistant_text="That's nice.",
        )
        ctx_same, meta_same = memory.build_context(
            "Okay anyway, what should we have for dinner?",
            session_id="s1",
            current_history=[],
        )
        check(
            "same-session episode excluded from ordinary-chat recall",
            "My mom lives in Portland" not in ctx_same,
            f"episodes={meta_same['episodes']}",
        )
        ctx_recall, meta_recall = memory.build_context(
            "do you remember what I told you about my mom?",
            session_id="s1",
            current_history=[],
        )
        # recall intent still retrieves (facts or episodes) cross/same session
        check(
            "recall-intent query can still retrieve same-session episode",
            "Portland" in ctx_recall or meta_recall["episodes"] >= 1,
            f"facts={meta_recall['facts']} episodes={meta_recall['episodes']}",
        )
        # cross-session retrieval still works after the exclusion
        ctx_other, meta_other = memory.build_context("what did my boss do?", session_id="s9")
        check("cross-session episode retrieval still works", "three deadlines" in ctx_other, f"episodes={meta_other['episodes']}")

        # Privacy: raw transcript text must never be written to SQLite (main DB,
        # WAL or shared-memory file). Episodes exist in RAM only.
        disk_blobs = [db.read_bytes()]
        for suffix in ("-wal", "-shm"):
            side = Path(str(db) + suffix)
            if side.exists():
                disk_blobs.append(side.read_bytes())
        leaked = any(b"dumped three deadlines" in blob for blob in disk_blobs)
        check("transcript text is NOT persisted to disk", not leaked, f"db_bytes={len(disk_blobs[0])}")

        # Current history is excluded to avoid duplicating recent turns.
        ctx3, meta3 = memory.build_context(
            "what about my boss?",
            session_id="s1",
            current_history=[{"role": "user", "content": "My boss dumped three deadlines on me and everyone acted like it was normal."}],
        )
        check("recent current-history episode excluded", "dumped three deadlines" not in ctx3, f"episodes={meta3['episodes']}")

        # Reopen DB (simulates backend restart) -> memory persists.
        memory.close()
        memory2 = ConversationMemory(db)
        memory2.initialize()
        ctx4, meta4 = memory2.build_context("what is my job?", session_id="new")
        check("memory persists after reopen", "game developer" in ctx4 and meta4["facts"] >= 5, ctx4[:180])
        check(
            "episodes are RAM-only (not reloaded from disk)",
            memory2.stats()["episodes"] == 0 and memory2.stats()["transcripts_persisted"] is False,
            str(memory2.stats()),
        )

        # Singleton update (name changed) replaces old fact.
        memory2.record_turn(session_id="s2", turn_id="s2-t1", user_text="Actually my name is Jordan.", assistant_text="Got it, Jordan.")
        ctx5, _ = memory2.build_context("what's my name?", session_id="new2")
        check(
            "name fact updated",
            'Hikasha said: "My name is Jordan."' in ctx5 and 'Hikasha said: "My name is Alex."' not in ctx5,
            ctx5[:220],
        )

        # Preference polarity conflict deactivates the opposite fact.
        memory2.record_turn(session_id="s2", turn_id="s2-t2", user_text="I love coffee.", assistant_text="Me too.")
        ctx6, _ = memory2.build_context("what do I like?", session_id="new3")
        check("positive preference stored", 'Hikasha said: "I love coffee."' in ctx6, ctx6[:300])
        memory2.record_turn(session_id="s2", turn_id="s2-t3", user_text="Ugh, I hate coffee now.", assistant_text="More for me.")
        ctx7, _ = memory2.build_context("what do I like?", session_id="new4")
        check(
            "opposite preference replaces old",
            'Hikasha said: "I love coffee' not in ctx7 and 'Hikasha said: "I hate coffee' in ctx7,
            ctx7[:300],
        )

        # Durability test can be repeated: a fresh turn_id adds exactly one
        # episode, and recording that same turn_id again updates in place.
        before = memory2.stats()["episodes"]
        memory2.record_turn(session_id="s2", turn_id="s2-t4", user_text="I went for a walk after work today.", assistant_text="Okay.")
        first_count = memory2.stats()["episodes"]
        memory2.record_turn(session_id="s2", turn_id="s2-t4", user_text="I went for a walk after work today.", assistant_text="Okay.")
        check(
            "same turn_id not duplicated",
            first_count == before + 1 and memory2.stats()["episodes"] == first_count,
            f"{before} -> {first_count} -> {memory2.stats()['episodes']}",
        )

        # Clear wipes everything.
        memory2.clear()
        st2 = memory2.stats()
        ctx8, meta8 = memory2.build_context("what's my name?", session_id="new5")
        check("clear wipes memory", st2["facts"] == 0 and st2["episodes"] == 0 and ctx8 == "", str(st2))
        memory2.close()

        # Disabled memory is a no-op.
        disabled = ConversationMemory(db, enabled=False)
        disabled.initialize()
        ctx9, meta9 = disabled.build_context("what's my name?", session_id="x")
        check("disabled memory no-op", ctx9 == "" and meta9["facts"] == 0)

    check("tokenizer basic", tokenize("What's my favourite food?") == ["favourite", "food"], str(tokenize("What's my favourite food?")))

    print("\nMemory unit tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
