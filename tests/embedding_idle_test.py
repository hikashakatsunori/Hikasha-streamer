"""Embedding model RAM idle-unload + automatic on-demand reload test (real ONNX model).

Run: python tests/embedding_idle_test.py
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.memory.embeddings import EmbeddingService  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} - {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def wait_for(pred, timeout: float = 6.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.1)
    return bool(pred())


def main() -> int:
    settings = Settings()
    svc = EmbeddingService(
        settings.embedding_model_dir,
        enabled=True,
        required=True,
        max_tokens=512,
        intra_threads=2,
        inter_threads=1,
        batch_size=4,
        max_concurrent=1,
        queue_size=16,
        timeout_ms=8000,
        index_timeout_ms=8000,
        warmup=True,
        idle_unload_seconds=1,
    )
    try:
        base_rss = rss_mb()
        t0 = time.perf_counter()
        check("service loads with real ONNX model", svc.load() is True, f"load={time.perf_counter()-t0:.2f}s error={svc.load_error}")
        st = svc.status_dict()
        loaded_rss = rss_mb()
        check(
            "after load model is resident in RAM and reports idle policy",
            st["model_resident"] is True
            and st["loaded"] is True
            and st["idle_unloaded"] is False
            and st["idle_unload_seconds"] == 1
            and st["execution_provider"] == "CPUExecutionProvider",
            f"resident={st['model_resident']} loaded={st['loaded']} rss={loaded_rss}MB (base {base_rss}MB)",
        )
        v1 = svc.embed_query("Alex is building a Minecraft castle.")
        check("query works before idle unload", v1 is not None and v1.shape == (384,) and abs(float((v1 * v1).sum()) - 1.0) < 1e-3, f"shape={None if v1 is None else v1.shape}")

        unloaded = wait_for(lambda: svc.status_dict().get("idle_unloaded") is True, timeout=6.0)
        time.sleep(0.2)
        gc.collect()
        unloaded_rss = rss_mb()
        st_u = svc.status_dict()
        check(
            "model auto-unloads from RAM after idle and frees embedder object",
            unloaded and svc.embedder is None and st_u["model_resident"] is False and st_u["idle_unloaded"] is True,
            f"unloaded={unloaded} idle_unloads={st_u['stats'].get('idle_unloads')} resident={st_u['model_resident']}",
        )
        check(
            "service stays available/enabled while idle-unloaded (files stay on disk)",
            st_u["loaded"] is True and svc.available is True and st_u["execution_provider"] == "CPUExecutionProvider" and st_u["artifact_verified"] is True,
            f"loaded={st_u['loaded']} available={svc.available} provider={st_u['execution_provider']}",
        )
        check(
            "idle unload releases process RSS toward baseline",
            loaded_rss - unloaded_rss >= 80.0 or unloaded_rss <= base_rss + 80.0,
            f"base={base_rss}MB loaded={loaded_rss}MB idle-unloaded={unloaded_rss}MB drop={round(loaded_rss - unloaded_rss, 1)}MB",
        )

        t1 = time.perf_counter()
        v2 = svc.embed_query("Which video game world am I constructing?")
        reload_ms = (time.perf_counter() - t1) * 1000.0
        st_r = svc.status_dict()
        check(
            "next query automatically reloads model into RAM and returns valid vector",
            v2 is not None and v2.shape == (384,) and svc.embedder is not None and st_r["model_resident"] is True and st_r["idle_unloaded"] is False and int(st_r["stats"].get("idle_reloads", 0)) >= 1,
            f"reload_ms={reload_ms:.0f} idle_reloads={st_r['stats'].get('idle_reloads')} q_ms={st_r['stats'].get('last_latency_ms')}",
        )
        check("reload is fast enough for interactive query timeout", reload_ms < 6000.0, f"{reload_ms:.0f}ms")

        # Wait idle again, then exercise direct batch API lazy reload.
        check("second idle unload occurs", wait_for(lambda: svc.status_dict().get("idle_unloaded") is True, timeout=6.0) and svc.embedder is None)
        batch = svc.embed_batch(["cats", "dogs"])
        st_b = svc.status_dict()
        check(
            "embed_batch (reindex/admin path) also auto-reloads after idle unload",
            batch is not None and batch.shape == (2, 384) and int(st_b["stats"].get("idle_reloads", 0)) >= 2 and st_b["model_resident"] is True,
            f"shape={None if batch is None else batch.shape} idle_reloads={st_b['stats'].get('idle_reloads')}",
        )
    finally:
        t_close = time.perf_counter()
        svc.close()
        close_s = time.perf_counter() - t_close
        st_c = svc.status_dict()
        check("service closes cleanly with idle monitor stopped", st_c["loaded"] is False and svc.embed_query("x") is None, f"close={close_s:.2f}s")

    print("\nEmbedding idle unload tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
