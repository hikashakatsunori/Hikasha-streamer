"""Long-conversation consistency harness for the Hika brain (live llama-server or WS).

Runs a long natural scripted conversation (default:
``tests/fixtures/long_conversation_turns.txt``, 153 turns) and reports
repetition, retry/fallback, grounding and latency metrics.

Modes
-----
brain
    Calls ``HikaBrain`` directly against a running llama-server (no TTS/VAD).
    Use ``--port 8081`` to point at another llama-server, ``--stream`` (default)
    to exercise the streaming sentence cleaner used by live calls, and
    ``--config`` / ``--sweep`` to compare parameter presets.
ws
    Drives the full backend through ``ws://127.0.0.1:8765/ws/chat`` with typed
    turns (memory + streaming LLM->TTS + session history), like the desktop app.

Examples
--------
    python tests/long_conversation_test.py --mode brain --turns 60 --stream
    python tests/long_conversation_test.py --mode brain --sweep baseline,qwen,qwen_pen
    python tests/long_conversation_test.py --mode ws --turns 60
    python tests/long_conversation_test.py --mode brain --config recommended --strict
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.brain import HikaBrain, _normalize_for_repeat  # noqa: E402

DEFAULT_SCRIPT = Path(__file__).resolve().parent / "fixtures" / "long_conversation_turns.txt"
DEFAULT_WS_URL = "ws://127.0.0.1:8765/ws/chat"

# Parameter presets compared during the consistency audit.  ``recommended``
# uses the live Settings defaults (the tuned profile); ``old``/``baseline``
# keeps the pre-tuning values for comparison.
CONFIGS: Dict[str, dict] = {
    "recommended": {},
    "baseline": dict(
        llm_temperature=0.80, llm_top_p=0.90, llm_top_k=50, llm_min_p=0.04,
        llm_repeat_penalty=1.15, llm_repeat_last_n=64,
        llm_frequency_penalty=0.0, llm_presence_penalty=0.0,
        llm_dry_multiplier=0.80, llm_dry_penalty_last_n=512,
    ),
    "old": dict(
        llm_temperature=0.80, llm_top_p=0.90, llm_top_k=50, llm_min_p=0.04,
        llm_repeat_penalty=1.15, llm_repeat_last_n=64,
        llm_frequency_penalty=0.0, llm_presence_penalty=0.0,
        llm_dry_multiplier=0.80, llm_dry_penalty_last_n=512,
    ),
    "qwen": dict(
        llm_temperature=0.70, llm_top_p=0.80, llm_top_k=20, llm_min_p=0.05,
        llm_repeat_penalty=1.10, llm_repeat_last_n=256,
        llm_frequency_penalty=0.0, llm_presence_penalty=0.0,
        llm_dry_multiplier=0.80, llm_dry_penalty_last_n=1024,
    ),
    "dry_wide": dict(
        llm_temperature=0.80, llm_top_p=0.90, llm_top_k=50, llm_min_p=0.04,
        llm_repeat_penalty=1.15, llm_repeat_last_n=64,
        llm_frequency_penalty=0.0, llm_presence_penalty=0.0,
        llm_dry_multiplier=1.0, llm_dry_penalty_last_n=1536,
    ),
    "qwen_pen": dict(
        llm_temperature=0.70, llm_top_p=0.80, llm_top_k=20, llm_min_p=0.05,
        llm_repeat_penalty=1.10, llm_repeat_last_n=256,
        llm_frequency_penalty=0.20, llm_presence_penalty=0.30,
        llm_dry_multiplier=1.0, llm_dry_penalty_last_n=1536,
    ),
    "full_pen": dict(
        llm_temperature=0.75, llm_top_p=0.85, llm_top_k=40, llm_min_p=0.05,
        llm_repeat_penalty=1.15, llm_repeat_last_n=512,
        llm_frequency_penalty=0.25, llm_presence_penalty=0.35,
        llm_dry_multiplier=1.0, llm_dry_penalty_last_n=1536,
    ),
    "low_temp": dict(
        llm_temperature=0.60, llm_top_p=0.85, llm_top_k=30, llm_min_p=0.05,
        llm_repeat_penalty=1.10, llm_repeat_last_n=256,
        llm_frequency_penalty=0.20, llm_presence_penalty=0.30,
        llm_dry_multiplier=1.0, llm_dry_penalty_last_n=1536,
    ),
    "hist16": dict(
        llm_temperature=0.80, llm_top_p=0.90, llm_top_k=50, llm_min_p=0.04,
        llm_repeat_penalty=1.15, llm_repeat_last_n=64,
        llm_frequency_penalty=0.0, llm_presence_penalty=0.0,
        llm_dry_multiplier=0.80, llm_dry_penalty_last_n=512,
        llm_max_history_messages=16, llm_max_history_chars=5600,
    ),
    "hist8": dict(
        llm_max_history_messages=8, llm_max_history_chars=3000,
    ),
}

_STOP = set(
    """a an the and or but if then so because as of at by for with about against between into through during
    before after above below to from up down in out on off over under again further once here there when
    where why how all any both each few more most other some such no nor not only own same than too very
    can will just don should now is am are was were be been being have has had having do does did doing
    i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers
    herself it its itself they them their theirs themselves what which who whom this that these those
    really kinda sorta like think know want get got go going one thing things well yeah yes okay ok hey hi
    hello thanks thank please maybe actually honestly literally basically pretty quite lot bit much many
    would could shall may might must about into onto out off today tomorrow yesterday tonight right now
    still even ever never always often sometimes gonna wanna gotta""".split()
)


def load_turns(script: Path, limit: Optional[int] = None) -> List[str]:
    lines = []
    for raw in Path(script).read_text(encoding="utf-8-sig").splitlines():
        s = raw.strip()
        if s and not s.startswith("#"):
            lines.append(s)
    return lines[:limit] if limit else lines


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.findall(r"[^.!?]+[.!?]+|[^.!?]+$", text or "") if s.strip()]


def _closing_question(reply: str) -> str:
    qs = [s for s in _sentences(reply) if s.endswith("?")]
    return _normalize_for_repeat(qs[-1]) if qs else ""


def _content_tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9']*", (text or "").lower()) if len(w) >= 3 and w not in _STOP]


def summarize(config: str, records: List[dict]) -> dict:
    replies = [r["reply"] for r in records]
    norms = [_normalize_for_repeat(r) for r in replies]
    qs = [_closing_question(r) for r in replies]

    exact_dups = sum(1 for i, r in enumerate(replies) if r in replies[:i])
    near_dups = 0
    for i, r in enumerate(norms):
        for prev in norms[max(0, i - 6):i]:
            if difflib.SequenceMatcher(None, r, prev).ratio() >= 0.86:
                near_dups += 1
                break
    q_all = sum(1 for i, q in enumerate(qs) if q and q in qs[:i])
    q_win = sum(1 for i, q in enumerate(qs) if q and q in qs[max(0, i - 8):i])
    multi_q = sum(1 for r in replies if sum(1 for s in _sentences(r) if s.endswith("?")) > 1)
    no_question = sum(1 for r in replies if "?" not in r)

    phrase_counts: Counter = Counter()
    sentence_counts: Counter = Counter()
    total_sents = 0
    for r in replies:
        toks = _normalize_for_repeat(r).split()
        for n in (4, 5):
            phrase_counts.update(" ".join(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1)))
        for s in _sentences(r):
            total_sents += 1
            sentence_counts[_normalize_for_repeat(s)] += 1
    # Exclude 4-grams contained in 5-grams to avoid double-counting longer loops.
    phrase4 = {g: c for g, c in phrase_counts.items() if len(g.split()) == 4 and c >= 2}
    phrase5 = {g: c for g, c in phrase_counts.items() if len(g.split()) == 5 and c >= 2}

    zero_overlap = 0
    overlaps: List[int] = []
    for r in records:
        ut = set(_content_tokens(r["user"]))
        rt = set(_content_tokens(r["reply"]))
        ov = len(ut & rt)
        overlaps.append(ov)
        if ut and ov == 0:
            zero_overlap += 1

    generic_phrases = (
        "what about you", "how about you", "what do you think", "what s your favorite",
        "what is your favorite", "i don t know", "i m sorry for", "how are things",
        "are there any specific", "are there any particular", "how was your day",
    )
    generic = {p: sum(1 for r in replies if p in r.lower()) for p in generic_phrases}
    lat = [float(r.get("ms") or 0.0) for r in records]
    recalls = [r["turn"] for r in records if r.get("direct_recall")]

    return {
        "config": config,
        "turns": len(records),
        "elapsed_s": round(sum(lat) / 1000.0, 1),
        "avg_ms": round(statistics.mean(lat), 1) if lat else 0.0,
        "median_ms": round(statistics.median(lat), 1) if lat else 0.0,
        "fallback": sum(1 for r in records if r.get("fallback")),
        "attempts_gt1": sum(1 for r in records if int(r.get("attempts") or 0) > 1),
        "direct_recall_turns": recalls,
        "exact_dup": exact_dups,
        "near_dup6": near_dups,
        "closingQ_rep_all": q_all,
        "closingQ_rep_win8": q_win,
        "multiQ": multi_q,
        "no_question": no_question,
        "zero_overlap": zero_overlap,
        "mean_overlap": round(statistics.mean(overlaps), 2) if overlaps else 0.0,
        "sent_total": total_sents,
        "sent_unique": len(sentence_counts),
        "dup_sentence_instances": sum(c for c in sentence_counts.values() if c >= 2),
        "phrase4_repeat_instances": sum(phrase4.values()),
        "phrase5_repeat_instances": sum(phrase5.values()),
        "top_closing_questions": Counter(q for q in qs if q).most_common(8),
        "top_repeated_phrases": sorted(
            [(g, c) for g, c in phrase_counts.items() if len(g.split()) >= 4 and c >= 2],
            key=lambda kv: (-kv[1], -len(kv[0])),
        )[:12],
        "generic_counts": generic,
    }


def _apply_overrides(settings: Settings, overrides: dict) -> None:
    for key, value in overrides.items():
        if not hasattr(settings, key):
            raise KeyError(f"unknown Settings field in config: {key}")
        setattr(settings, key, value)


async def run_brain(args: argparse.Namespace, config_name: str, turns: List[str]) -> dict:
    overrides = dict(CONFIGS.get(config_name, {}))
    for item in args.set or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        try:
            parsed = int(v)
        except ValueError:
            try:
                parsed = float(v)
            except ValueError:
                parsed = {"true": True, "false": False}.get(v.lower(), v)
        overrides[k] = parsed
    settings = Settings()
    settings.llm_port = int(args.port or settings.llm_port)
    _apply_overrides(settings, overrides)
    brain = HikaBrain(settings)
    brain.prewarm()
    history: List[dict] = []
    records: List[dict] = []
    t0 = time.perf_counter()
    for i, user in enumerate(turns, 1):
        if args.seed_base is not None:
            brain.settings.llm_seed = int(args.seed_base) + i
        streamed: List[str] = []
        if args.stream:
            res = await brain.generate(history, user, on_sentence=streamed.append)
        else:
            res = await brain.generate(history, user)
        reply = res.reply
        history.append({"role": "user", "content": user})
        history.append({"role": "assistant", "content": reply})
        records.append(
            {
                "turn": i,
                "user": user,
                "reply": reply,
                "raw": res.raw,
                "attempts": res.attempts,
                "dropped": res.dropped_sentences,
                "fallback": bool(getattr(res, "fallback_used", False)),
                "ms": round(res.elapsed_ms, 1),
                "tokens": res.tokens_predicted,
                "streamed_sentences": streamed if args.stream else None,
            }
        )
        if not args.quiet and i % 10 == 0:
            print(f"[{config_name}] {i}/{len(turns)} turns  {time.perf_counter() - t0:.1f}s", flush=True)
    summary = summarize(config_name, records)
    summary["overrides"] = overrides
    return {"summary": summary, "records": records}


async def run_ws(args: argparse.Namespace, turns: List[str]) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ws_e2e_test import TestClient  # noqa: E402

    if args.clear_memory:
        import urllib.request

        base = args.url.replace("ws://", "http://").split("/ws/")[0]
        req = urllib.request.Request(base + "/api/memory/clear", data=b"{}", method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
        print("[ws] cleared conversation memory before long run", flush=True)

    records: List[dict] = []
    async with TestClient(args.url) as client:
        client.verbose = False
        t0 = time.perf_counter()
        for i, user in enumerate(turns, 1):
            since = len(client.events)
            sent_wall = time.perf_counter()
            await client.send_json({"type": "text", "text": user})
            final = await client.wait_for(
                lambda e: e.get("type") == "assistant_final",
                timeout=args.timeout,
                since=since,
            )
            metrics = await client.wait_turn_metrics(final["turn_id"], timeout=args.timeout)
            records.append(
                {
                    "turn": i,
                    "user": user,
                    "reply": final.get("text", ""),
                    "attempts": final.get("attempts"),
                    "fallback": bool(final.get("fallback_used", False)),
                    "ms": float(final.get("llm_ms") or metrics.get("llm_ms") or 0.0),
                    "tokens": None,
                    "tts_audio_ms": metrics.get("tts_audio_ms"),
                    "pipeline_first_audio_ms": metrics.get("pipeline_first_audio_ms"),
                    "direct_recall": bool(metrics.get("direct_recall")),
                    "memory_facts": metrics.get("memory_facts"),
                    "memory_episodes": metrics.get("memory_episodes"),
                    "wall_ms": round((time.perf_counter() - sent_wall) * 1000.0, 1),
                }
            )
            if not args.quiet and i % 5 == 0:
                print(f"[ws] {i}/{len(turns)} turns  {time.perf_counter() - t0:.1f}s", flush=True)
    summary = summarize("ws", records)
    return {"summary": summary, "records": records}


def print_summary(summary: dict) -> None:
    print("\n=== LONG CONVERSATION SUMMARY ===")
    keys = (
        "config", "turns", "elapsed_s", "avg_ms", "median_ms", "fallback", "attempts_gt1",
        "exact_dup", "near_dup6", "closingQ_rep_all", "closingQ_rep_win8", "multiQ",
        "no_question", "zero_overlap", "mean_overlap", "sent_total", "sent_unique",
        "dup_sentence_instances", "phrase4_repeat_instances", "phrase5_repeat_instances",
    )
    for k in keys:
        print(f"  {k:<28} {summary.get(k)}")
    if summary.get("top_closing_questions"):
        print("  top_closing_questions       ", summary["top_closing_questions"])
    if summary.get("top_repeated_phrases"):
        print("  top_repeated_phrases        ", summary["top_repeated_phrases"][:8])
    if summary.get("generic_counts"):
        nz = {k: v for k, v in summary["generic_counts"].items() if v}
        print("  generic_phrases             ", nz)


def _strict_failures(summary: dict) -> List[str]:
    bad = []
    if summary.get("fallback", 0) > max(1, int(summary["turns"] * 0.03)):
        bad.append(f"too many fallbacks: {summary['fallback']}")
    if summary.get("exact_dup", 0) > 0:
        bad.append(f"exact duplicate replies: {summary['exact_dup']}")
    if summary.get("near_dup6", 0) > max(1, int(summary["turns"] * 0.02)):
        bad.append(f"too many near-duplicate replies: {summary['near_dup6']}")
    if summary.get("closingQ_rep_win8", 0) > 0:
        bad.append(f"repeated closing questions within 8 turns: {summary['closingQ_rep_win8']}")
    if summary.get("multiQ", 0) > max(1, int(summary["turns"] * 0.05)):
        bad.append(f"too many multi-question replies: {summary['multiQ']}")
    return bad


async def main_async(args: argparse.Namespace) -> int:
    turns = load_turns(Path(args.script), args.turns)
    if not turns:
        print("No conversation turns found.", file=sys.stderr)
        return 2
    if args.mode == "ws":
        result = await run_ws(args, turns)
        results = [result]
    else:
        names = args.sweep.split(",") if args.sweep else [args.config]
        results = []
        for name in names:
            name = name.strip()
            if name not in CONFIGS and not args.set:
                print(f"Unknown config {name!r}. Available: {', '.join(sorted(CONFIGS))}", file=sys.stderr)
                return 2
            results.append(await run_brain(args, name, turns))

    all_summaries = []
    for result in results:
        summary = result["summary"]
        all_summaries.append(summary)
        print_summary(summary)
        if args.jsonl:
            out = Path(args.jsonl)
            if len(results) > 1:
                out = out.with_name(f"{out.stem}_{summary['config']}{out.suffix}")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in result["records"]),
                encoding="utf-8",
            )
    if len(results) > 1:
        print("\n=== TABLE ===")
        print("config      turns  fb  retry exact near qAll qW8 multiQ noQ  zeroOv phrRep dupSent avg_ms")
        for s in all_summaries:
            print(
                f"{s['config']:<11s} {s['turns']:>5d} {s['fallback']:>3d} {s['attempts_gt1']:>5d} "
                f"{s['exact_dup']:>5d} {s['near_dup6']:>4d} {s['closingQ_rep_all']:>4d} {s['closingQ_rep_win8']:>3d} "
                f"{s['multiQ']:>6d} {s['no_question']:>3d} {s['zero_overlap']:>6d} "
                f"{s['phrase4_repeat_instances']:>6d} {s['dup_sentence_instances']:>7d} {s['avg_ms']:>6.0f}"
            )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summaries": all_summaries}, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.strict:
        failures = []
        for s in all_summaries:
            failures.extend(f"{s['config']}: {msg}" for msg in _strict_failures(s))
        if failures:
            print("\nSTRICT CHECK FAILED:", *failures, sep="\n  - ")
            return 1
        print("\nStrict consistency checks passed.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Long-conversation Luna consistency/parameter harness")
    ap.add_argument("--mode", choices=["brain", "ws"], default="brain")
    ap.add_argument("--script", default=str(DEFAULT_SCRIPT))
    ap.add_argument("--turns", type=int, default=None, help="limit number of turns")
    ap.add_argument("--config", default="recommended", help="preset name from CONFIGS")
    ap.add_argument("--sweep", default="", help="comma-separated presets to run sequentially")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a Settings field")
    ap.add_argument("--port", type=int, default=None, help="llama-server port for brain mode (default from Settings/env)")
    ap.add_argument("--url", default=DEFAULT_WS_URL, help="WebSocket URL for --mode ws")
    ap.add_argument("--stream", dest="stream", action="store_true", default=True, help="use streaming sentence path (brain mode)")
    ap.add_argument("--no-stream", dest="stream", action="store_false", help="use non-streaming brain path")
    ap.add_argument("--seed-base", type=int, default=None, help="deterministic seed per turn (seed_base + turn)")
    ap.add_argument("--timeout", type=float, default=180.0, help="per-turn timeout for ws mode")
    ap.add_argument("--clear-memory", action="store_true", help="clear backend memory before --mode ws (destructive)")
    ap.add_argument("--jsonl", default="", help="save per-turn JSONL records")
    ap.add_argument("--json-out", default="", help="save summary JSON")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--strict", action="store_true", help="fail if repetition/fallback limits are exceeded")
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
