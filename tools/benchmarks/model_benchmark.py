"""Benchmark local chat models on the same multi-turn Sara conversation.

This tool starts a private llama-server for each GGUF model, runs the same
scripted conversation through llama-server's own chat template (raw model
output, no production cleanup), saves full transcripts/metrics and prints a
compact summary. It is intentionally separate from unit/integration tests.

Usage:
    python tools/benchmarks/model_benchmark.py \\
        --model current=C:\\path\\to\\model.gguf \\
        --model candidate=C:\\path\\to\\other.gguf \\
        --out C:\\Users\\...\\Temp\\model_bench
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import httpx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402

DEFAULT_TURNS = Path(__file__).resolve().parent / "conversation_eval_turns.txt"

# Clean baseline persona used identically for every candidate. This is the
# behaviour we want the final Sara persona/prompt to achieve.
SYSTEM_PROMPT = (
    "You are Sara, Hikasha's closest friend. Hikasha created you and you live with him in "
    "Nantan, Kyoto, Japan. You are warm, playful, a little teasing, emotionally intelligent "
    "and genuinely curious about him and his life.\n"
    "Talk like a real person texting a close friend: casual, natural and specific to what "
    "he just said. Usually reply in 1-3 short sentences with your own opinion, reaction or "
    "follow-up thought. Remember details he told you earlier in the conversation and bring "
    "them up naturally when relevant. If he is sad or stressed, be warm and supportive; if "
    "he shares good news, be genuinely happy for him. Never invent memories or facts he did "
    "not tell you.\n"
    "Never narrate actions, never use roleplay asterisks, never mention being an AI, model, "
    "assistant or bot. Hikasha is the user: call him Hikasha or 'you', never 'Sara'. You are "
    "Sara. Use plain text only, no emojis, no markdown, no [tags]."
)

_STOPWORDS = set(
    "a an the and or but if then so because as of at by for with about against between into "
    "through during before after above below to from up down in out on off over under again "
    "further once here there when where why how all any both each few more most other some "
    "such no nor not only own same than too very can will just don should now is am are was "
    "were be been being have has had having do does did doing i me my we our you your he him "
    "his she her it its they them their what which who whom this that these those really "
    "kinda sorta like think know want get got go going one thing things well yeah yes okay ok "
    "hey hi hello thanks thank please maybe actually honestly literally basically pretty "
    "quite lot bit much many would could should shall may might must".split()
)


def load_turns(path: Path, limit: int | None = None) -> List[str]:
    turns = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            turns.append(line)
    return turns[:limit] if limit else turns


def clean_raw(text: str) -> str:
    text = re.sub(r"(?is)<think[^>]*>.*?</think[^>]*>", " ", text or "")
    text = re.sub(r"(?i)</?think[^>]{0,12}>?", " ", text)
    text = re.sub(r"^\s*[^:\n]{1,24}:\s*", "", text.strip())
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"[^\x20-\x7e]", " ", text)
    return re.sub(r"\s+", " ", text).strip().strip('"')


def start_server(
    exe: Path,
    model: Path,
    *,
    port: int,
    ctx: int,
    ngl: int,
    threads: int,
    alias: str,
    log_path: Path,
) -> tuple[subprocess.Popen, str]:
    args = [
        str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "-ngl", str(ngl), "-c", str(ctx), "-np", "1", "-t", str(threads),
        "-fa", "auto", "--no-webui", "--no-warmup",
        "--reasoning-budget", "0",
        "--chat-template-kwargs", '{"enable_thinking": false}',
        "--alias", alias, "--log-file", str(log_path),
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        args, cwd=str(exe.parent), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 120
    err = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            err = f"llama-server exited early (code {proc.returncode})"
            break
        try:
            r = httpx.get(base + "/health", timeout=1.0)
            if r.status_code == 200 and r.json().get("status") in ("ok", "no slot available"):
                return proc, ""
        except Exception:
            pass
        time.sleep(0.4)
    try:
        proc.terminate()
    except Exception:
        pass
    return proc, err or "llama-server did not become ready in time"


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=4)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def tokenize(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(w) >= 3 and w not in _STOPWORDS}


def summarize(records: List[dict]) -> dict:
    replies = [r["assistant"] for r in records]
    lat = [r["elapsed_ms"] for r in records]
    words = [len(re.findall(r"[A-Za-z0-9']+", r)) for r in replies]
    sent_counts = [len([s for s in re.split(r"(?<=[.!?])\s+", r) if s.strip()]) for r in replies]
    zero_overlap = 0
    for r in records:
        ut = tokenize(r["user"])
        rt = tokenize(r["assistant"])
        if ut and not (ut & rt):
            zero_overlap += 1
    exact_dups = sum(1 for i, r in enumerate(replies) if r and r in replies[:i])
    near_dups = 0
    for i, r in enumerate(replies):
        for prev in replies[max(0, i - 6):i]:
            if r and prev and difflib.SequenceMatcher(None, r.lower(), prev.lower()).ratio() >= 0.86:
                near_dups += 1
                break
    return {
        "turns": len(records),
        "avg_ms": round(statistics.mean(lat), 1) if lat else 0.0,
        "median_ms": round(statistics.median(lat), 1) if lat else 0.0,
        "avg_words": round(statistics.mean(words), 1) if words else 0.0,
        "avg_sentences": round(statistics.mean(sent_counts), 2) if sent_counts else 0.0,
        "long_replies_gt5_sent": sum(1 for c in sent_counts if c > 5),
        "question_replies": sum(1 for r in replies if "?" in r),
        "zero_overlap": zero_overlap,
        "exact_dups": exact_dups,
        "near_dups": near_dups,
        "empty": sum(1 for r in replies if not r.strip()),
    }


async def run_model(
    slug: str,
    model_path: Path,
    turns: List[str],
    out_dir: Path,
    *,
    port: int,
    ctx: int,
    ngl: int,
    threads: int,
    temperature: float,
    max_tokens: int,
    system_prompt: str,
    exe: Path,
) -> dict | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{slug}.llama.log"
    print(f"\n=== {slug}: {model_path.name} ({model_path.stat().st_size / 1e9:.2f} GB) ===", flush=True)
    t0 = time.time()
    proc, err = start_server(
        exe, model_path, port=port, ctx=ctx, ngl=ngl, threads=threads, alias="bench", log_path=log_path
    )
    if err:
        print(f"  [start failed] {err}", flush=True)
        stop_server(proc)
        return None
    print(f"  server ready in {time.time() - t0:.1f}s", flush=True)
    records: List[dict] = []
    history: List[dict] = []
    base = f"http://127.0.0.1:{port}"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)) as client:
            for i, user in enumerate(turns, 1):
                messages = [{"role": "system", "content": system_prompt}, *history, {"role": "user", "content": user}]
                payload = {
                    "model": "bench",
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": 0.90,
                    "top_k": 40,
                    "min_p": 0.05,
                    "repeat_penalty": 1.05,
                    "repeat_last_n": 128,
                    "stream": False,
                    "cache_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                ts = time.perf_counter()
                try:
                    r = await client.post(base + "/v1/chat/completions", json=payload)
                    r.raise_for_status()
                    msg = r.json()["choices"][0]["message"].get("content") or ""
                except Exception as exc:
                    msg = ""
                    print(f"  turn {i} error: {exc}", flush=True)
                elapsed = (time.perf_counter() - ts) * 1000.0
                raw = msg
                reply = clean_raw(raw)
                history.append({"role": "user", "content": user})
                history.append({"role": "assistant", "content": reply})
                rec = {"turn": i, "user": user, "assistant": reply, "raw": raw, "elapsed_ms": round(elapsed, 1)}
                records.append(rec)
                print(f"  [{i:02d}] U: {user}", flush=True)
                print(f"       A: {reply}", flush=True)
    finally:
        stop_server(proc)
    summary = summarize(records)
    result = {"slug": slug, "model_path": str(model_path), "model_size_gb": round(model_path.stat().st_size / 1e9, 2), "summary": summary, "records": records}
    (out_dir / f"{slug}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  SUMMARY {slug}: {json.dumps(summary)}", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="slug=/path/to/model.gguf")
    ap.add_argument("--turns", type=Path, default=DEFAULT_TURNS)
    ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.72)
    ap.add_argument("--max-tokens", type=int, default=150)
    ap.add_argument("--system-file", type=Path, default=None)
    ap.add_argument("--llama-server", type=Path, default=None)
    args = ap.parse_args()
    settings = Settings()
    exe = args.llama_server or Path(settings.llama_server_exe)
    system_prompt = args.system_file.read_text(encoding="utf-8").strip() if args.system_file else SYSTEM_PROMPT
    turns = load_turns(args.turns, args.max_turns or None)
    import asyncio

    results = []
    for item in args.model:
        if "=" not in item:
            raise SystemExit(f"--model expects slug=path, got {item!r}")
        slug, path = item.split("=", 1)
        mp = Path(path)
        if not mp.is_file():
            print(f"[skip] {slug}: missing {mp}", flush=True)
            continue
        res = asyncio.run(
            run_model(
                slug.strip(), mp, turns, args.out, port=args.port, ctx=args.ctx, ngl=args.ngl,
                threads=args.threads, temperature=args.temperature, max_tokens=args.max_tokens,
                system_prompt=system_prompt, exe=exe,
            )
        )
        if res:
            results.append(res)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps([{"slug": r["slug"], "model_size_gb": r["model_size_gb"], **r["summary"]} for r in results], indent=2),
        encoding="utf-8",
    )
    print("\n=== ALL RESULTS ===")
    for r in results:
        print(r["slug"], json.dumps(r["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
