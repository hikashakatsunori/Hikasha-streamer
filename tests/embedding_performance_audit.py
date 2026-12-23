"""Performance/resource audit for the hs-embed-1 CPU ONNX memory subsystem.

Measures:
  * model load time, process RSS delta, GPU memory delta, no torch/CUDA import
  * warm query embedding latency distribution over 120 realistic queries
  * background index throughput for 200 realistic memories (batch 8 worker)
  * query latency under concurrent background indexing
  * ConversationMemory concurrent writes + hybrid reads consistency/latency
  * live backend impact (REST /health latency, RSS, CPU, GPU memory) during load

Run (backend may be live or stopped):
    python tests/embedding_performance_audit.py
Writes: %HIKASHA_HOME%/tmp/perf_audit.json
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.memory import ConversationMemory  # noqa: E402
from backend.memory.embedding_model import HS_EMBED_MODEL_ID, HS_EMBED_REVISION  # noqa: E402
from backend.memory.embeddings import EmbeddingService  # noqa: E402

HOME = Path(os.environ.get("HIKASHA_HOME", str(Path.home() / "HikashaAI")))
OUT_PATH = HOME / "tmp" / "perf_audit.json"
DATASET_PATH = ROOT / "tests" / "data" / "memory_benchmark_dataset.json"
BACKEND = "http://127.0.0.1:8765"
GPU_INDEX = 0


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    k = (len(arr) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(arr) - 1)
    if f == c:
        return float(arr[f])
    return float(arr[f] + (arr[c] - arr[f]) * (k - f))


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(pct(values, 50), 3),
        "p95": round(pct(values, 95), 3),
        "p99": round(pct(values, 99), 3),
        "max": round(max(values), 3),
    }


def gpu_mem_used_mib() -> float | None:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                f"--id={GPU_INDEX}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if out.returncode == 0 and out.stdout.strip():
            return float(out.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return None


def rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def find_backend_pid() -> int | None:
    try:
        for c in psutil.net_connections(kind="tcp"):
            if c.status == psutil.CONN_LISTEN and c.laddr and int(c.laddr.port) == 8765 and c.pid:
                return int(c.pid)
    except Exception:
        pass
    return None


def health_latency_ms(count: int = 30) -> dict:
    vals: list[float] = []
    errors = 0
    for _ in range(count):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(BACKEND + "/health", timeout=3) as r:
                r.read()
            vals.append((time.perf_counter() - t0) * 1000.0)
        except Exception:
            errors += 1
    s = summarize(vals)
    s["errors"] = errors
    return s


class Monitor(threading.Thread):
    """Samples system CPU, process CPU/RSS at 10 Hz."""

    def __init__(self, proc: psutil.Process | None = None):
        super().__init__(daemon=True)
        self.proc = proc
        self._stop_evt = threading.Event()
        self.sys_cpu: list[float] = []
        self.proc_cpu: list[float] = []
        self.proc_rss: list[float] = []

    def run(self) -> None:
        psutil.cpu_percent(interval=None)
        if self.proc is not None:
            try:
                self.proc.cpu_percent(interval=None)
            except Exception:
                pass
        while not self._stop_evt.is_set():
            try:
                self.sys_cpu.append(float(psutil.cpu_percent(interval=None)))
                if self.proc is not None:
                    self.proc_cpu.append(float(self.proc.cpu_percent(interval=None)))
                    self.proc_rss.append(float(self.proc.memory_info().rss / (1024 * 1024)))
            except Exception:
                pass
            self._stop_evt.wait(0.1)

    def stop(self) -> None:
        self._stop_evt.set()
        self.join(timeout=2)


class HealthSampler(threading.Thread):
    def __init__(self, url: str):
        super().__init__(daemon=True)
        self.url = url
        self._stop_evt = threading.Event()
        self.latencies: list[float] = []
        self.errors = 0

    def run(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(self.url, timeout=3) as r:
                    r.read()
                self.latencies.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                self.errors += 1
            self._stop_evt.wait(0.05)

    def stop(self) -> None:
        self._stop_evt.set()
        self.join(timeout=2)


def main() -> int:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    scenarios = dataset["scenarios"]
    memories = dataset["memories"]
    queries = [str(s["query"]) for s in scenarios]

    settings = Settings()
    model_dir = Path(settings.embedding_model_dir)
    backend_pid = find_backend_pid()
    backend_proc = psutil.Process(backend_pid) if backend_pid else None
    backend_alive = False
    try:
        with urllib.request.urlopen(BACKEND + "/health", timeout=2) as r:
            backend_alive = r.status == 200
    except Exception:
        backend_alive = False

    gpu_before = gpu_mem_used_mib()
    proc = psutil.Process()
    me_before = {
        "rss_before_mb": rss_mb(),
        "gpu_mib_before": gpu_before,
        "torch_imported": "torch" in sys.modules,
    }
    live: dict = {"available": backend_alive, "backend_pid": backend_pid}
    if backend_alive:
        live["idle_health_ms"] = health_latency_ms(40)
        live["gpu_mib_before"] = gpu_mem_used_mib()
        if backend_proc is not None:
            live["backend_rss_before_mb"] = round(backend_proc.memory_info().rss / (1024 * 1024), 1)
            try:
                backend_proc.cpu_percent(interval=None)
            except Exception:
                pass
        try:
            hb = json.load(urllib.request.urlopen(BACKEND + "/health", timeout=5))
            live["embedding_stats_before"] = hb.get("components", {}).get("embeddings", {}).get("stats", {})
        except Exception:
            pass

    # ---- load embedding service (runtime-like config except larger queue for the 200-doc burst)
    t0 = time.perf_counter()
    svc = EmbeddingService(
        model_dir,
        enabled=True,
        required=True,
        max_tokens=512,
        intra_threads=2,
        inter_threads=1,
        batch_size=8,
        max_concurrent=1,
        queue_size=256,
        timeout_ms=5000,
        index_timeout_ms=30000,
        shutdown_timeout_ms=5000,
        warmup=True,
    )
    assert svc.load() is True, svc.load_error
    load_wall_s = time.perf_counter() - t0
    st = svc.status_dict()
    gpu_after_load = gpu_mem_used_mib()
    load_info = {
        "wall_seconds": round(load_wall_s, 3),
        "embedder_load_seconds": round(float(st.get("load_seconds") or 0), 3),
        "warmup_seconds": round(float(st.get("warmup_seconds") or 0), 3),
        "rss_before_mb": me_before["rss_before_mb"],
        "rss_after_load_mb": rss_mb(),
        "rss_delta_mb": round(rss_mb() - me_before["rss_before_mb"], 1),
        "gpu_mib_before": gpu_before,
        "gpu_mib_after_load": gpu_after_load,
        "gpu_delta_mib": round((gpu_after_load - gpu_before), 1) if (gpu_before is not None and gpu_after_load is not None) else None,
        "torch_imported_after_load": "torch" in sys.modules,
        "execution_provider": st.get("execution_provider"),
        "available_providers": st.get("available_providers"),
        "backend": st.get("backend"),
        "threads": {"intra": 2, "inter": 1, "workers": st.get("max_concurrent")},
        "batch_size": st.get("batch_size"),
        "model_artifacts_bytes": sum(
            (model_dir / rel).stat().st_size for rel in ("onnx/model.onnx", "tokenizer.json") if (model_dir / rel).is_file()
        ),
    }

    # ---- query latency (10 warmup + 120 measured)
    for q in queries[:10]:
        svc.embed_query(q)
    qlat: list[float] = []
    q_none = 0
    for q in queries:
        t0 = time.perf_counter()
        v = svc.embed_query(q)
        qlat.append((time.perf_counter() - t0) * 1000.0)
        if v is None or v.shape != (384,):
            q_none += 1
    query_latency = summarize(qlat)
    query_latency["none_or_bad"] = q_none

    # ---- index throughput: 200 realistic memories (worker, batch=8)
    mem_texts = [str(m.get("text") or m.get("user_text") or "") for m in memories if (m.get("text") or m.get("user_text"))]
    docs = [f"{mem_texts[i % len(mem_texts)]} (record {i})" for i in range(200)]
    done_times: list[float] = []
    done_lock = threading.Lock()
    accepted = 0
    t_start = time.perf_counter()

    def on_done(task):
        with done_lock:
            done_times.append((time.perf_counter() - t_start) * 1000.0)

    mon = Monitor(proc)
    mon.start()
    gpu_during = gpu_mem_used_mib()
    hs = HealthSampler(BACKEND + "/health") if backend_alive else None
    if hs is not None:
        hs.start()
    backend_mon = Monitor(backend_proc) if (backend_alive and backend_proc is not None) else None
    if backend_mon is not None:
        backend_mon.start()
    for text in docs:
        if svc.submit_index(text, meta={"doc": accepted}, callback=on_done):
            accepted += 1
    drained = svc.wait_idle(120.0)
    t_index_wall = time.perf_counter() - t_start
    if backend_mon is not None:
        backend_mon.stop()
    if hs is not None:
        hs.stop()
    mon.stop()
    stats_after_batch = svc.status_dict()["stats"]
    gpu_after_batch = gpu_mem_used_mib()
    with done_lock:
        lat_done = list(done_times)
    throughput = {
        "docs_submitted": len(docs),
        "accepted": accepted,
        "completed_callbacks": len(lat_done),
        "drained": bool(drained),
        "wall_seconds": round(t_index_wall, 3),
        "docs_per_sec": round(len(lat_done) / t_index_wall, 2) if t_index_wall > 0 else 0.0,
        "avg_ms_per_doc": round(t_index_wall * 1000.0 / max(1, len(lat_done)), 2),
        "job_latency_ms": summarize(lat_done),
        "process_cpu_pct_avg": round(statistics.fmean(mon.proc_cpu), 1) if mon.proc_cpu else 0.0,
        "process_cpu_pct_max": round(max(mon.proc_cpu), 1) if mon.proc_cpu else 0.0,
        "system_cpu_pct_avg": round(statistics.fmean(mon.sys_cpu), 1) if mon.sys_cpu else 0.0,
        "system_cpu_pct_max": round(max(mon.sys_cpu), 1) if mon.sys_cpu else 0.0,
        "process_peak_rss_mb": round(max(mon.proc_rss), 1) if mon.proc_rss else rss_mb(),
        "gpu_mib_during": gpu_during,
        "gpu_mib_after": gpu_after_batch,
        "stats": {k: stats_after_batch.get(k) for k in ("queries", "index_jobs", "failures", "timeouts", "queue_full", "pending")},
    }
    if hs is not None:
        s = summarize(hs.latencies)
        s["errors"] = hs.errors
        s["samples"] = len(hs.latencies)
        throughput["live_health_during_ms"] = s
    if backend_mon is not None:
        throughput["live_backend_cpu_pct_avg"] = round(statistics.fmean(backend_mon.proc_cpu), 1) if backend_mon.proc_cpu else 0.0
        throughput["live_backend_cpu_pct_peak"] = round(max(backend_mon.proc_cpu), 1) if backend_mon.proc_cpu else 0.0
        throughput["live_backend_rss_peak_mb"] = round(max(backend_mon.proc_rss), 1) if backend_mon.proc_rss else None
        throughput["live_backend_rss_avg_mb"] = round(statistics.fmean(backend_mon.proc_rss), 1) if backend_mon.proc_rss else None

    # ---- concurrent retrieval queries while background indexing is paced
    stats0 = svc.status_dict()["stats"]
    paced_done = threading.Event()
    q_under: list[float] = []
    q_under_none = 0
    stop_readers = threading.Event()

    def paced_writer():
        for i in range(240):
            svc.submit_index(f"{mem_texts[i % len(mem_texts)]} (paced {i})", meta={"paced": i})
            time.sleep(0.04)
        paced_done.set()

    def reader_loop():
        nonlocal q_under_none
        idx = 0
        while not paced_done.is_set() or idx < 30:
            t0 = time.perf_counter()
            v = svc.embed_query(queries[idx % len(queries)])
            q_under.append((time.perf_counter() - t0) * 1000.0)
            if v is None:
                q_under_none += 1
            idx += 1
            if idx >= 600:
                break
            time.sleep(0.03)

    wt = threading.Thread(target=paced_writer, daemon=True)
    rt = threading.Thread(target=reader_loop, daemon=True)
    wt.start()
    rt.start()
    wt.join(timeout=60)
    rt.join(timeout=60)
    svc.wait_idle(60.0)
    stats1 = svc.status_dict()["stats"]
    concurrent_q = summarize(q_under)
    concurrent_q.update(
        {
            "none_or_timeout": q_under_none,
            "queue_full_delta": int(stats1.get("queue_full", 0)) - int(stats0.get("queue_full", 0)),
            "timeouts_delta": int(stats1.get("timeouts", 0)) - int(stats0.get("timeouts", 0)),
            "failures_delta": int(stats1.get("failures", 0)) - int(stats0.get("failures", 0)),
        }
    )

    # ---- ConversationMemory: concurrent writes + hybrid reads
    td = Path(tempfile.mkdtemp(prefix="hikasha_perf_"))
    mem_perf: dict = {}
    try:
        m = ConversationMemory(td / "mem.sqlite3", embedding_service=svc, auto_index=True, min_similarity=0.40, relative_score_cutoff=0.89)
        m.initialize()
        # Seed two facts so reads can retrieve before writer finishes.
        m.record_structured_memory(viewer_id="alex", category="profile", key="profile:name", text="Their name is Alex.", value="Alex")
        m.record_structured_memory(viewer_id="sam", category="profile", key="profile:name", text="Their name is Sam.", value="Sam")
        m.flush_embeddings(20.0)
        write_errors = 0
        write_done = threading.Event()
        writer_texts = mem_texts[:60]

        def mem_writer():
            nonlocal write_errors
            for i, text in enumerate(writer_texts):
                v = "alex" if i % 2 == 0 else "sam"
                try:
                    r = m.record_structured_memory(
                        viewer_id=v,
                        category="activity",
                        key=f"activity:perf{i}",
                        text=text,
                        value=text[:60],
                        confidence=0.85,
                        importance=0.7,
                    )
                    if not r.get("ok"):
                        write_errors += 1
                except Exception:
                    write_errors += 1
                time.sleep(0.01)
            write_done.set()

        read_lat: list[float] = []
        read_errors = 0
        read_modes: dict[str, int] = {}
        read_lock = threading.Lock()

        def mem_reader(viewer: str, seed: int):
            nonlocal read_errors
            idx = seed
            while not write_done.is_set() or idx < seed + 20:
                q = queries[idx % len(queries)]
                t0 = time.perf_counter()
                try:
                    ctx, meta = m.build_context(q, session_id=f"perf-{viewer}", viewer_id=viewer, use_embeddings=True)
                    dt = (time.perf_counter() - t0) * 1000.0
                    with read_lock:
                        read_lat.append(dt)
                        mode = str(meta.get("mode") or "none")
                        read_modes[mode] = read_modes.get(mode, 0) + 1
                except Exception:
                    with read_lock:
                        read_errors += 1
                idx += 1
                time.sleep(0.02)

        w = threading.Thread(target=mem_writer, daemon=True)
        r1 = threading.Thread(target=mem_reader, args=("alex", 0), daemon=True)
        r2 = threading.Thread(target=mem_reader, args=("sam", 60), daemon=True)
        t_mem = time.perf_counter()
        w.start()
        r1.start()
        r2.start()
        w.join(timeout=90)
        r1.join(timeout=90)
        r2.join(timeout=90)
        mem_wall = time.perf_counter() - t_mem
        flushed = m.flush_embeddings(40.0)
        es = m.embedding_status()
        mem_perf = {
            "writers_docs": len(writer_texts),
            "write_errors": write_errors,
            "writer_wall_seconds": round(mem_wall, 2),
            "read_errors": read_errors,
            "read_count": len(read_lat),
            "read_latency_ms": summarize(read_lat),
            "read_modes": read_modes,
            "flushed": bool(flushed),
            "facts_active": es.get("facts_active"),
            "facts_embedded_current": es.get("facts_embedded_current"),
            "facts_missing_embedding": es.get("facts_missing_embedding"),
            "facts_stale_embedding": es.get("facts_stale_embedding"),
            "memory_embedding_stats": es.get("memory_embedding_stats"),
            "queue_full_total": svc.status_dict()["stats"].get("queue_full"),
            "timeouts_total": svc.status_dict()["stats"].get("timeouts"),
            "failures_total": svc.status_dict()["stats"].get("failures"),
        }
        m.clear()
        m.close()
    finally:
        shutil.rmtree(td, ignore_errors=True)

    # ---- live backend post-state
    if backend_alive:
        live["during_health_ms"] = throughput.pop("live_health_during_ms", None)
        live["idle_after_health_ms"] = health_latency_ms(40)
        live["gpu_mib_after"] = gpu_mem_used_mib()
        if backend_proc is not None:
            try:
                live["backend_rss_after_mb"] = round(backend_proc.memory_info().rss / (1024 * 1024), 1)
            except Exception:
                pass
        try:
            ha = json.load(urllib.request.urlopen(BACKEND + "/health", timeout=5))
            live["embedding_stats_after"] = ha.get("components", {}).get("embeddings", {}).get("stats", {})
            live["embeddings_loaded_after"] = ha.get("components", {}).get("embeddings", {}).get("loaded")
        except Exception:
            pass

    gpu_end = gpu_mem_used_mib()
    # Ensure no torch/CUDA module was ever imported by the embedding stack.
    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "system": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_logical": os.cpu_count(),
            "model_id": HS_EMBED_MODEL_ID,
            "revision": HS_EMBED_REVISION,
            "model_dir": str(model_dir),
            "torch_imported_after_all_work": "torch" in sys.modules,
        },
        "load": load_info,
        "query_latency_ms": query_latency,
        "index_throughput": throughput,
        "queries_during_indexing": concurrent_q,
        "memory_concurrency": mem_perf,
        "live_backend_impact": live,
        "gpu_mib_end": gpu_end,
        "process_rss_end_mb": rss_mb(),
    }

    t0 = time.perf_counter()
    svc.close()
    result["shutdown_seconds"] = round(time.perf_counter() - t0, 3)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("== Embedding performance audit ==")
    print("load:", json.dumps(load_info))
    print("query latency (ms):", json.dumps(query_latency))
    print("index throughput:", json.dumps({k: throughput[k] for k in ("accepted", "completed_callbacks", "drained", "wall_seconds", "docs_per_sec", "avg_ms_per_doc", "process_cpu_pct_avg", "system_cpu_pct_avg", "process_peak_rss_mb", "gpu_mib_during") if k in throughput}))
    print("index job latency (ms):", json.dumps(throughput["job_latency_ms"]))
    if "live_health_during_ms" in throughput:
        print("live /health during indexing (ms):", json.dumps(throughput["live_health_during_ms"]))
    print("queries during indexing:", json.dumps(concurrent_q))
    print("memory concurrency:", json.dumps(mem_perf))
    print("live backend impact:", json.dumps({k: v for k, v in live.items() if k not in ("embedding_stats_before", "embedding_stats_after")}))
    print("shutdown_seconds:", result["shutdown_seconds"])
    print("saved:", OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
