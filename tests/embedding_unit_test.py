"""hs-embed-1 CPU ONNX embedding subsystem tests (model integrity + numerics + worker).

Run: python tests/embedding_unit_test.py
"""

from __future__ import annotations

import math
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.memory.embedding_model import (  # noqa: E402
    EmbeddingModelError,
    HS_EMBED_ARTIFACTS,
    HS_EMBED_DIM,
    HS_EMBED_MODEL_ID,
    HS_EMBED_REVISION,
    check_artifacts,
)
from backend.memory.embeddings import EmbeddingService, HsEmbed1Embedder, normalize_embedding_text  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} - {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


class StubEmbedder:
    loaded = True
    execution_provider = "CPUExecutionProvider"
    embedding_dimension = HS_EMBED_DIM
    ort_version = "stub"
    available_providers = ["CPUExecutionProvider"]
    artifact_check = {"ok": True}
    _output_is_token_level = True

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.batches: list[list[str]] = []
        self._lock = threading.Lock()

    def embed_texts(self, texts, with_stats=False):
        texts = list(texts)
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.batches.append(list(texts))
        v = np.zeros((len(texts), HS_EMBED_DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            # Deterministic pseudo-vector based on length/characters, normalized.
            v[i, 0] = 1.0 + (len(t) % 7)
            v[i, 1] = 0.5 + (sum(map(ord, t)) % 11) / 10.0
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        counts = [max(2, len(t.split()) + 2) for t in texts]
        return (v, counts) if with_stats else v

    def close(self):
        pass


def make_stub_service(*, delay=0.0, queue_size=8, batch_size=4, max_concurrent=1, timeout_ms=100, index_timeout_ms=1000):
    svc = EmbeddingService(
        Path("unused"),
        enabled=True,
        required=False,
        queue_size=queue_size,
        batch_size=batch_size,
        max_concurrent=max_concurrent,
        timeout_ms=timeout_ms,
        index_timeout_ms=index_timeout_ms,
        warmup=False,
    )
    svc.embedder = StubEmbedder(delay=delay)
    svc._loaded = True
    svc._stopping = False
    return svc


def start_workers(svc: EmbeddingService):
    for i in range(svc.max_concurrent):
        t = threading.Thread(target=svc._worker_loop, name=f"test-embed-worker-{i}", daemon=True)
        t.start()
        svc._workers.append(t)


def main() -> int:
    s = Settings()
    model_dir = Path(s.embedding_model_dir)
    check("model dir exists", model_dir.is_dir(), str(model_dir))
    check("no FP16 safetensors in CPU model dir", not (model_dir / "model.safetensors").exists())
    for rel, meta in HS_EMBED_ARTIFACTS.items():
        p = model_dir / rel
        check(f"artifact present: {rel}", p.is_file() and p.stat().st_size == int(meta["size"]), f"size={p.stat().st_size if p.is_file() else 0}")
    chk = check_artifacts(model_dir, verify_hashes=True, check_content=True)
    check("artifact SHA-256 + config/pooling validation", chk["ok"], "; ".join(chk["problems"]))
    manifest_path = model_dir / ".hs_embed_manifest.json"
    check("pinned manifest recorded", manifest_path.is_file() and HS_EMBED_REVISION in manifest_path.read_text(encoding="utf-8"))

    # Offline load: no network calls allowed.
    orig_urlopen = urllib.request.urlopen
    def _no_network(*a, **k):
        raise AssertionError("network access attempted during offline model load")
    urllib.request.urlopen = _no_network
    try:
        t0 = time.perf_counter()
        emb = HsEmbed1Embedder(model_dir, intra_threads=2, inter_threads=1, warmup=True)
        load_s = time.perf_counter() - t0
    finally:
        urllib.request.urlopen = orig_urlopen
    st = emb.status_dict()
    check("offline model load succeeds without network", emb.loaded and load_s < 30.0, f"{load_s:.2f}s")
    check("backend is ONNX Runtime", st["backend"] == "ONNX Runtime", st["backend"])
    check("active execution provider is CPUExecutionProvider only", st["execution_provider"] == "CPUExecutionProvider" and emb._session.get_providers() == ["CPUExecutionProvider"], str(emb._session.get_providers()))
    check("model/revision/dimension metadata", st["model_id"] == HS_EMBED_MODEL_ID and st["revision"] == HS_EMBED_REVISION and st["dimension"] == 384)
    check("token-level output requires single masked mean pooling", st["output_is_token_level"] is True and st["pooling"] == "mean", f"rank3={st['output_is_token_level']} pooling={st['pooling']}")
    check("max tokens configured to 8192", st["max_tokens"] == 8192 and emb._tokenizer.truncation["max_length"] == 8192, str(emb._tokenizer.truncation))
    check("warmup ran", emb.warmup_seconds is not None and emb.warmup_seconds > 0, f"{emb.warmup_seconds:.3f}s")

    # ---- numerical validity ----
    samples = [
        "Alex is building a castle in Minecraft.",
        "Alex has been constructing a large fortress in Minecraft.",
        "Alex is learning to cook pasta.",
        "Maya moved to Lisbon in April.",
        "Maya's brother lives in Porto.",
        "Where did Maya move last spring?",
        "My boss Dana dumped three deadlines on me.",
        "Hikasha baked cinnamon cookies while watching the rain.",
        "The cat knocked the favorite mug off the table.",
        "I need to buy a new redstone torch for the drawbridge.",
        "Sam is training for a charity 5k race in the spring.",
        "Mia writes detective stories set in a lighthouse.",
        "Jordan practices guitar every evening.",
        "I love spicy ramen with mushrooms.",
        "I hate coffee now.",
        "Remember to buy milk on the way home.",
        "What is the weather forecast for tomorrow?",
        "A quiet walk through the park under cherry blossoms.",
        "The library closes at eight on Fridays.",
        "Please remind me to call the dentist.",
        "Machine learning models can run on CPU.",
        "Café naïve résumé",
    ]
    t0 = time.perf_counter()
    vecs, counts = emb.embed_texts(samples, with_stats=True)
    batch_ms = (time.perf_counter() - t0) * 1000.0
    check("20+ realistic samples return 384-dim float32", vecs.shape == (len(samples), 384) and vecs.dtype == np.float32, f"shape={vecs.shape} dtype={vecs.dtype} tokens={sum(counts)} ms={batch_ms:.1f}")
    check("all values finite / no NaN or Inf", bool(np.all(np.isfinite(vecs))))
    check("no all-zero vectors", bool(np.all(np.linalg.norm(vecs, axis=1) > 0.5)))
    check("normalized vectors have unit norm (~1.0)", bool(np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)), f"min={np.linalg.norm(vecs,axis=1).min():.6f} max={np.linalg.norm(vecs,axis=1).max():.6f}")
    check("unrelated inputs are not identical vectors", len({tuple(np.round(v[:8], 4)) for v in vecs}) >= len(samples) - 2)
    same = emb.embed_texts([samples[0], normalize_embedding_text(samples[0])])
    check("identical inputs produce consistent vectors", float(np.max(np.abs(same[0] - same[1]))) <= 1e-5, f"maxdiff={float(np.max(np.abs(same[0]-same[1]))):.2e}")
    single = np.stack([emb.embed_text(t) for t in samples[:6]])
    mixed_batch = emb.embed_texts(samples[:6] + ["a much longer sentence " * 30])
    check("masked mean pooling ignores padding tokens (mixed-length batch)", float(np.max(np.abs(mixed_batch[:6] - single))) <= 1e-4, f"maxdiff={float(np.max(np.abs(mixed_batch[:6]-single))):.2e}")
    # Cosine similarity dot == mathematical cosine for unit vectors.
    dots = single @ single.T
    manual = float(np.dot(single[0], single[1]) / (np.linalg.norm(single[0]) * np.linalg.norm(single[1])))
    check("cosine similarity mathematically correct", abs(float(dots[0, 1]) - manual) < 1e-5, f"{dots[0,1]:.6f} vs {manual:.6f}")

    # empty/whitespace rejected explicitly
    rejected = []
    for bad in ["", "   ", "\n\t", None]:
        try:
            emb.embed_text(bad)  # type: ignore[arg-type]
        except (ValueError, TypeError) as exc:
            rejected.append(type(exc).__name__)
    check("empty/whitespace/non-string inputs rejected explicitly", len(rejected) == 4, str(rejected))
    # long input truncation at 8192 tokens
    long_text = " ".join(["castle"] * 12000)
    lv, lc = emb.embed_texts([long_text], with_stats=True)
    check("long input truncated at 8192 tokens", lc == [8192] and lv.shape == (1, 384) and bool(np.all(np.isfinite(lv))), f"tokens={lc}")

    # ---- semantic sanity ----
    def sim(a, b):
        v = emb.embed_texts([a, b])
        return float(np.dot(v[0], v[1]))
    ab = sim("Alex is building a castle in Minecraft.", "Alex has been constructing a large fortress in Minecraft.")
    ac = sim("Alex is building a castle in Minecraft.", "Alex is learning to cook pasta.")
    check("semantic sanity: paraphrase > unrelated", ab > ac + 0.1, f"AB={ab:.3f} AC={ac:.3f}")
    q = sim("Where did Maya move last spring?", "Maya moved to Lisbon in April.")
    q_unrel = sim("Where did Maya move last spring?", "Maya's brother lives in Porto.")
    check("question-answer similarity > distractor", q > q_unrel + 0.1, f"QA={q:.3f} distractor={q_unrel:.3f}")
    contra = sim("Alex loves coffee.", "Alex hates coffee.")
    neg = sim("Alex is building a castle.", "Alex is not building a castle.")
    check("contradictory/negated statements finite & not identical", 0 < contra < 0.999 and 0 < neg < 0.999, f"contra={contra:.3f} neg={neg:.3f}")
    # Eight supported languages: related pair more similar than unrelated.
    lang_pairs = {
        "en": ("Alex is building a castle in Minecraft.", "Alex has been constructing a large fortress in Minecraft.", "Alex is learning to cook pasta."),
        "es": ("Alex está construyendo un castillo en Minecraft.", "Alex ha estado construyendo una gran fortaleza en Minecraft.", "Alex está aprendiendo a cocinar pasta."),
        "fr": ("Alex construit un château dans Minecraft.", "Alex a construit une grande forteresse dans Minecraft.", "Alex apprend à cuisiner des pâtes."),
        "de": ("Alex baut eine Burg in Minecraft.", "Alex hat eine große Festung in Minecraft gebaut.", "Alex lernt, Nudeln zu kochen."),
        "pt": ("Alex está construindo um castelo no Minecraft.", "Alex tem construído uma grande fortaleza no Minecraft.", "Alex está aprendendo a cozinhar massa."),
        "ja": ("アレックスはMinecraftで城を建てています。", "アレックスはMinecraftで大きな要塞を建てています。", "彼女は台所でパスタの作り方を習っています。"),
        "ko": ("알렉스는 마인크래프트에서 성을 짓고 있습니다.", "알렉스는 마인크래프트에서 거대한 요새를 짓고 있습니다.", "그녀는 부엌에서 파스타 만드는 법을 배우고 있습니다."),
        "zh": ("亚历克斯正在《我的世界》里建造一座城堡。", "亚历克斯一直在《我的世界》里建造一座巨大的堡垒。", "她正在厨房里学习做意大利面。"),
    }
    lang_results = {}
    for lang, (a, b, c) in lang_pairs.items():
        lang_results[lang] = (round(sim(a, b), 3), round(sim(a, c), 3))
    check("multilingual sanity: 8 languages related > unrelated", all(v[0] > v[1] for v in lang_results.values()), str(lang_results))

    # ---- service worker tests with stub embedder ----
    stub_svc = make_stub_service(queue_size=10, batch_size=4, max_concurrent=1)
    callbacks = []
    handles = [stub_svc.submit_index(f"memory {i}", meta={"memory_kind": "fact", "memory_id": i}, callback=lambda t: callbacks.append(t.meta["memory_id"])) for i in range(6)]
    check("bounded queue accepts jobs before worker starts", all(handles))
    start_workers(stub_svc)
    check("worker drains index queue", stub_svc.wait_idle(5.0) and len(callbacks) == 6, f"callbacks={len(callbacks)}")
    check("index jobs are batched up to batch_size", max(len(b) for b in stub_svc.embedder.batches) <= 4 and sum(len(b) for b in stub_svc.embedder.batches) == 6, str([len(b) for b in stub_svc.embedder.batches]))
    qv = stub_svc.embed_query("latest query")
    check("synchronous query embedding returns normalized vector", qv is not None and qv.shape == (384,) and abs(float(np.linalg.norm(qv)) - 1.0) < 1e-4)
    stub_svc.close()
    check("closed service rejects new embedding work", stub_svc.submit_index("x") is False and stub_svc.embed_query("x") is None)

    # queue full + query priority/timeout
    slow = make_stub_service(delay=0.25, queue_size=2, batch_size=4, timeout_ms=40, index_timeout_ms=2000)
    start_workers(slow)
    ok1 = slow.submit_index("first")
    ok2 = slow.submit_index("second")
    ok3 = slow.submit_index("third")
    check("bounded queue rejects work when full", ok1 and ok2 and not ok3, f"{ok1}/{ok2}/{ok3}")
    slow.wait_idle(3.0)
    t0 = time.perf_counter()
    timeout_res = slow.embed_query("query with tiny timeout")
    dt = (time.perf_counter() - t0) * 1000.0
    check("query timeout enforced (fallback signal, no hang)", timeout_res is None and dt < 400, f"{dt:.0f}ms")
    slow.wait_idle(3.0)
    stats = slow.status_dict()["stats"]
    check("timeout and queue-full counters exposed", stats["timeouts"] >= 1 and stats["queue_full"] >= 1, str({k: stats[k] for k in ("timeouts", "queue_full", "pending")}))
    slow.close()
    time.sleep(0.3)

    # real service status / CPU provider / prewarm
    real = EmbeddingService(model_dir, enabled=True, required=True, intra_threads=2, inter_threads=1, queue_size=16, batch_size=4, timeout_ms=2000, warmup=True)
    check("EmbeddingService load", real.load() is True)
    st = real.status_dict()
    check("EmbeddingService reports CPUExecutionProvider + 384 + hs-embed-1", st["execution_provider"] == "CPUExecutionProvider" and st["dimension"] == 384 and st["model_id"] == HS_EMBED_MODEL_ID and st["revision"] == HS_EMBED_REVISION)
    rq = real.embed_query("What is Alex building in Minecraft?")
    check("real service query embedding works", rq is not None and rq.shape == (384,) and abs(float(np.linalg.norm(rq)) - 1.0) < 1e-4)
    real.close()

    # CUDA must not have been initialized by embedding work in this fresh process.
    try:
        import torch
        check("embedding subsystem never initialized CUDA/torch CUDA", not torch.cuda.is_initialized())
    except ImportError:
        check("embedding subsystem imported no CUDA stack", True, "torch unavailable")

    print("\nEmbedding unit tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
