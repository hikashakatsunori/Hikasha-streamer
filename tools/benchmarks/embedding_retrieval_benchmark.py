"""Evaluate keyword-only vs hybrid (hs-embed-1 + BM25) memory retrieval.

Dataset: tests/data/memory_benchmark_dataset.json (synthetic; 120 scenarios).

Usage:
    python tools/benchmarks/embedding_retrieval_benchmark.py [--out docs/HS_EMBED_BENCHMARK_RESULTS.json] [--verbose]
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.memory import ConversationMemory  # noqa: E402
from backend.memory.embeddings import EmbeddingService  # noqa: E402

DATASET = ROOT / "tests" / "data" / "memory_benchmark_dataset.json"


def pct(x: float) -> float:
    return round(100.0 * float(x), 2)


def build_memory(dataset: dict, svc: EmbeddingService, db_path: Path):
    m = ConversationMemory(
        db_path,
        embedding_service=svc,
        auto_index=False,
        max_facts_in_prompt=12,
        max_episodes_in_prompt=3,
        min_similarity=float(Settings().embedding_min_similarity),
        min_hybrid_score=float(Settings().embedding_min_hybrid_score),
        relative_score_cutoff=float(Settings().embedding_relative_score_cutoff),
    )
    m.initialize()
    now = time.time()
    label_to_ref: dict[str, str] = {}
    ref_owner: dict[str, dict] = {}
    for entry in dataset["memories"]:
        ts = now - float(entry.get("age_days", 0.0)) * 86400.0
        if entry["kind"] == "fact":
            event_at = None
            if entry.get("event_in_days") is not None:
                event_at = now + float(entry["event_in_days"]) * 86400.0
            res = m.record_structured_memory(
                viewer_id=entry.get("viewer_id", "local"),
                scope=entry.get("scope", "viewer"),
                category=entry.get("category", "fact"),
                key=entry.get("key"),
                text=entry["text"],
                value=entry.get("value"),
                confidence=float(entry.get("confidence", 0.9)),
                importance=float(entry.get("importance", 0.7)),
                evidence=entry.get("evidence", "synthetic benchmark memory"),
                event_at=event_at,
                polarity=entry.get("polarity", ""),
                session_id="benchmark",
                turn_id=entry["label"],
                ts=ts,
            )
            if not res.get("ok"):
                raise RuntimeError(f"could not insert benchmark memory {entry['label']}: {res}")
            ref = f"fact:{int(res['id'])}"
            ref_owner[ref] = {"viewer_id": entry.get("viewer_id", "local"), "scope": entry.get("scope", "viewer")}
        elif entry["kind"] == "episode":
            res = m.record_episode(
                viewer_id=entry.get("viewer_id", "local"),
                session_id=entry["session_id"],
                turn_id=entry["turn_id"],
                user_text=entry["user_text"],
                assistant_text=entry.get("assistant_text", ""),
                ts=ts,
                importance=float(entry.get("importance", 0.55)),
                confidence=float(entry.get("confidence", 0.8)),
            )
            if not res.get("ok"):
                raise RuntimeError(f"could not insert benchmark episode {entry['label']}: {res}")
            ref = f"episode:{int(res['episode_id'])}"
            ref_owner[ref] = {"viewer_id": entry.get("viewer_id", "local"), "scope": "viewer"}
        else:
            raise ValueError(f"unknown memory kind {entry['kind']}")
        label_to_ref[entry["label"]] = ref
    m.flush_embeddings(30.0)
    t0 = time.perf_counter()
    reindex = m.reindex_embeddings(force=False, include_episodes=True, batch_size=16)
    reindex_ms = (time.perf_counter() - t0) * 1000.0
    m.flush_embeddings(10.0)
    return m, label_to_ref, ref_owner, reindex, reindex_ms


def evaluate(m: ConversationMemory, dataset: dict, label_to_ref: dict, ref_owner: dict, mode: str, verbose: bool = False) -> dict:
    scenarios = dataset["scenarios"]
    per_category: dict[str, dict] = {}
    records = []
    latencies: list[float] = []
    query_emb_ms: list[float] = []
    use_embeddings = mode == "hybrid"
    for sc in scenarios:
        t0 = time.perf_counter()
        ctx, meta = m.build_context(
            sc["query"],
            session_id=sc.get("session_id"),
            current_history=sc.get("context") or [],
            viewer_id=sc["viewer_id"],
            use_embeddings=use_embeddings,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)
        if meta.get("query_embedding_ms") is not None:
            query_emb_ms.append(float(meta["query_embedding_ms"]))
        selected = list(meta.get("ranked_selected_ids") or meta.get("selected_ids") or [])
        selected_set = set(selected)
        relevant = {label_to_ref[x] for x in sc["expected_relevant"]}
        irrelevant = {label_to_ref[x] for x in sc["expected_irrelevant"]}
        rank_first = 0
        for i, ref in enumerate(selected, 1):
            if ref in relevant:
                rank_first = i
                break
        exact_hits = [ref for ref in selected if ref in relevant]
        irrelevant_hits = [ref for ref in selected if ref in irrelevant]
        cross_leaks = []
        for ref in selected:
            own = ref_owner.get(ref)
            if own and own.get("scope") == "viewer" and own.get("viewer_id") != sc["viewer_id"]:
                cross_leaks.append(ref)
        rec = {
            "id": sc["id"],
            "category": sc["category"],
            "mode": meta.get("mode"),
            "selected": selected,
            "relevant": sorted(relevant),
            "first_relevant_rank": rank_first or None,
            "precision_at_1": (1.0 if selected and selected[0] in relevant else 0.0) if relevant else None,
            "precision_at_3": (len(set(selected[:3]) & relevant) / 3.0) if relevant else None,
            "recall_at_5": (len(set(selected[:5]) & relevant) / len(relevant)) if relevant else None,
            "recall_at_10": (len(set(selected[:10]) & relevant) / len(relevant)) if relevant else None,
            "reciprocal_rank": (1.0 / rank_first) if rank_first else (0.0 if relevant else None),
            "hit": bool(exact_hits) if relevant else None,
            "irrelevant_hit": bool(irrelevant_hits),
            "irrelevant_refs": irrelevant_hits,
            "cross_viewer_leaks": cross_leaks,
            "empty_correct": (len(selected) == 0) if sc.get("expect_empty") else None,
            "latency_ms": latency_ms,
            "meta_mode": meta.get("mode"),
            "meta_facts": meta.get("facts"),
            "meta_episodes": meta.get("episodes"),
            "meta_chars": meta.get("chars"),
        }
        records.append(rec)

    def agg(rs):
        ans = [r for r in rs if r["precision_at_1"] is not None]
        emp = [r for r in rs if r["empty_correct"] is not None]
        return {
            "scenarios": len(rs),
            "answerable_scenarios": len(ans),
            "precision_at_1": round(sum(r["precision_at_1"] for r in ans) / len(ans), 4) if ans else 0.0,
            "precision_at_3": round(sum(r["precision_at_3"] for r in ans) / len(ans), 4) if ans else 0.0,
            "recall_at_5": round(sum(r["recall_at_5"] for r in ans) / len(ans), 4) if ans else 0.0,
            "recall_at_10": round(sum(r["recall_at_10"] for r in ans) / len(ans), 4) if ans else 0.0,
            "mrr": round(sum(r["reciprocal_rank"] for r in ans) / len(ans), 4) if ans else 0.0,
            "relevant_hit_rate": round(sum(1 for r in ans if r["hit"]) / len(ans), 4) if ans else 0.0,
            "irrelevant_injection_rate_all": round(sum(1 for r in rs if r["irrelevant_hit"]) / len(rs), 4) if rs else 0.0,
            "irrelevant_injection_refs": sum(len(r["irrelevant_refs"]) for r in rs),
            "cross_viewer_leakage_rate": round(sum(1 for r in rs if r["cross_viewer_leaks"]) / len(rs), 4) if rs else 0.0,
            "cross_viewer_leak_refs": sum(len(r["cross_viewer_leaks"]) for r in rs),
            "empty_result_correctness": round(sum(1 for r in emp if r["empty_correct"]) / len(emp), 4) if emp else 0.0,
            "empty_scenarios": len(emp),
            "empty_false_memories": sum(1 for r in emp if not r["empty_correct"]),
        }

    categories = sorted({r["category"] for r in records})
    for cat in categories:
        rs = [r for r in records if r["category"] == cat]
        per_category[cat] = agg(rs)
        if verbose:
            print(f"  [{mode}] {cat}: {per_category[cat]}")

    overall = agg(records)
    lats = sorted(latencies)
    def p95(vals):
        if not vals:
            return 0.0
        return vals[min(len(vals) - 1, int(math.ceil(0.95 * len(vals))) - 1)]
    overall.update(
        {
            "mode": mode,
            "latency_mean_ms": round(sum(latencies) / len(latencies), 3),
            "latency_p50_ms": round(lats[len(lats) // 2], 3),
            "latency_p95_ms": round(p95(lats), 3),
            "query_embedding_mean_ms": round(sum(query_emb_ms) / len(query_emb_ms), 3) if query_emb_ms else None,
            "per_category": per_category,
        }
    )
    return {"summary": overall, "records": records}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--mode", choices=["both", "lexical", "hybrid"], default="both")
    args = ap.parse_args()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    settings = Settings()
    svc = EmbeddingService(
        settings.embedding_model_dir,
        enabled=True,
        required=True,
        intra_threads=settings.embedding_intra_threads,
        inter_threads=settings.embedding_inter_threads,
        batch_size=settings.embedding_batch_size,
        max_concurrent=settings.embedding_max_concurrent,
        queue_size=256,
        timeout_ms=settings.embedding_timeout_ms,
        index_timeout_ms=settings.embedding_index_timeout_ms,
        warmup=True,
    )
    if not svc.load():
        print("ERROR: could not load embedding model", file=sys.stderr)
        return 2
    td = Path(tempfile.mkdtemp(prefix="hikasha_mem_bench_"))
    try:
        m, label_to_ref, ref_owner, reindex, reindex_ms = build_memory(dataset, svc, td / "bench.sqlite3")
        es = m.embedding_status()
        if es["facts_missing_embedding"] or es["facts_stale_embedding"] or es["episodes_embedded_current"] != es["episodes_total"]:
            print("WARNING: embedding coverage incomplete:", {k: es[k] for k in ["facts_active", "facts_embedded_current", "facts_missing_embedding", "facts_stale_embedding", "episodes_total", "episodes_embedded_current"]}, file=sys.stderr)
        results = {}
        modes = ["lexical", "hybrid"] if args.mode == "both" else [args.mode]
        for mode in modes:
            res = evaluate(m, dataset, label_to_ref, ref_owner, mode, verbose=args.verbose)
            results[mode] = res
            s = res["summary"]
            print(f"\n=== {mode.upper()} ===")
            print(json.dumps({k: v for k, v in s.items() if k != "per_category"}, indent=2))
        report = {
            "dataset": {"path": str(DATASET), "memories": len(dataset["memories"]), "scenarios": len(dataset["scenarios"]), "categories": dict(Counter(s["category"] for s in dataset["scenarios"]))},
            "embedding_setup": {"reindex": reindex, "reindex_ms": round(reindex_ms, 2), "coverage": {k: es[k] for k in ["facts_active", "facts_embedded_current", "facts_missing_embedding", "facts_stale_embedding", "episodes_total", "episodes_embedded_current"]}},
            "results": {mode: res["summary"] for mode, res in results.items()},
            "scenario_results": {mode: res["records"] for mode, res in results.items()},
        }
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"\nWrote {args.out}")
        m.close()
        return 0
    finally:
        svc.close()
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
