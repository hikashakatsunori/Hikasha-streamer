"""Failure/recovery tests for hs-embed-1 integration (no live backend required).

Run: python tests/embedding_recovery_test.py
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings  # noqa: E402
from backend.memory import ConversationMemory  # noqa: E402
from backend.memory.embedding_model import (  # noqa: E402
    EmbeddingModelError,
    HS_EMBED_ARTIFACTS,
    HS_EMBED_DIM,
    HS_EMBED_MODEL_ID,
    HS_EMBED_REVISION,
    _download_one,
    check_artifacts,
)
from backend.memory.embeddings import EmbeddingService, HsEmbed1Embedder  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} - {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


class SlowStub:
    loaded = True
    execution_provider = "CPUExecutionProvider"
    embedding_dimension = 384
    ort_version = "stub"
    available_providers = ["CPUExecutionProvider"]
    artifact_check = {"ok": True}
    _output_is_token_level = True

    def __init__(self, delay=0.0):
        self.delay = delay

    def embed_texts(self, texts, with_stats=False):
        texts = list(texts)
        if self.delay:
            time.sleep(self.delay)
        v = np.zeros((len(texts), 384), dtype=np.float32)
        for i, t in enumerate(texts):
            v[i, 0] = 1.0 + len(t) % 5
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        counts = [max(2, len(t.split()) + 2) for t in texts]
        return (v, counts) if with_stats else v

    def close(self):
        pass


class FakeResponse:
    def __init__(self, data: bytes, status: int = 200, fail_after: int | None = None):
        self.data = data
        self.status = status
        self.pos = 0
        self.fail_after = fail_after
        self.headers = {}

    def read(self, n: int = -1):
        if self.fail_after is not None and self.pos >= self.fail_after:
            raise OSError("simulated connection drop")
        limit = len(self.data) if n is None or n < 0 else min(len(self.data), self.pos + n)
        if self.fail_after is not None:
            limit = min(limit, self.fail_after)
        out = self.data[self.pos : limit]
        self.pos = limit
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def main() -> int:
    settings = Settings()
    real_model_dir = Path(settings.embedding_model_dir)
    td = Path(tempfile.mkdtemp(prefix="hikasha_emb_recovery_"))
    real_svc: EmbeddingService | None = None
    try:
        # ---------------------------------------------------- missing artifacts
        missing_dir = td / "missing_model"
        missing_dir.mkdir()
        chk = check_artifacts(missing_dir, verify_hashes=False, check_content=True)
        check("missing ONNX/tokenizer reported clearly", not chk["ok"] and any("onnx/model.onnx" in p for p in chk["problems"]) and any("tokenizer.json" in p for p in chk["problems"]), "; ".join(chk["problems"]))
        orig_urlopen = urllib.request.urlopen
        def _no_network(*a, **k):
            raise AssertionError("unexpected network attempt")
        urllib.request.urlopen = _no_network
        try:
            svc_missing = EmbeddingService(missing_dir, enabled=True, required=False, shutdown_timeout_ms=500)
            loaded = svc_missing.load()
            check("missing model degrades gracefully when not required", loaded is False and svc_missing.load_error and "onnx/model.onnx" in svc_missing.load_error and svc_missing.status_dict()["loaded"] is False, svc_missing.load_error or "")
            svc_req = EmbeddingService(missing_dir, enabled=True, required=True)
            raised = False
            try:
                svc_req.load()
            except EmbeddingModelError:
                raised = True
            check("missing model fails clearly when EMBEDDING_REQUIRED=1", raised)
        finally:
            urllib.request.urlopen = orig_urlopen
        # lexical chat/memory keeps working with failed embedding service
        mem_fail = ConversationMemory(td / "fail.sqlite3", embedding_service=svc_missing, auto_index=False)
        mem_fail.initialize()
        res = mem_fail.record_structured_memory(viewer_id="alex", category="profile", key="profile:name", text="Their name is Alex.", value="Alex")
        ctx, meta = mem_fail.build_context("What is the viewer's name?", session_id="s1", viewer_id="alex", use_embeddings=True)
        check("chat memory works via lexical fallback when embedding service unavailable", res.get("ok") and meta.get("mode") == "lexical" and "Alex" in ctx and mem_fail.embedding_status()["facts_embedded_current"] == 0, f"mode={meta.get('mode')} sel={meta.get('selected_ids')}")
        # attach a working service mid-session and reindex without data loss
        real_svc = EmbeddingService(real_model_dir, enabled=True, required=True, intra_threads=2, queue_size=64, batch_size=8, timeout_ms=3000, warmup=True)
        check("real service loads for recovery tests", real_svc.load() is True)
        mem_fail.set_embedding_service(real_svc)
        rr = mem_fail.reindex_embeddings()
        ctx2, meta2 = mem_fail.build_context("What is the viewer's name?", session_id="s1", viewer_id="alex", use_embeddings=True)
        check("model attached during active memory recovers via reindex", rr.get("ok") and rr.get("facts_indexed") == 1 and mem_fail.embedding_status()["facts_embedded_current"] == 1 and meta2.get("mode") == "hybrid" and "Alex" in ctx2, f"reindex={rr} mode={meta2.get('mode')}")
        mem_fail.clear()
        mem_fail.close()

        # ---------------------------------------------------- corrupted ONNX file
        corrupt_dir = td / "corrupt_model"
        corrupt_dir.mkdir()
        for rel in HS_EMBED_ARTIFACTS:
            if rel == "onnx/model.onnx":
                continue
            dst = corrupt_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(real_model_dir / rel, dst)
        onnx_dst = corrupt_dir / "onnx" / "model.onnx"
        onnx_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real_model_dir / "onnx" / "model.onnx", onnx_dst)
        with open(onnx_dst, "r+b") as f:
            f.seek(0)
            f.write(b"\x00\x01\x02\x03")
        chk_corrupt = check_artifacts(corrupt_dir, verify_hashes=True, check_content=True)
        check("corrupted ONNX detected by SHA-256 verification", not chk_corrupt["ok"] and any("sha256 mismatch for onnx/model.onnx" in p for p in chk_corrupt["problems"]), "; ".join(chk_corrupt["problems"]))
        svc_corrupt = EmbeddingService(corrupt_dir, enabled=True, required=False)
        check("corrupted model does not load", svc_corrupt.load() is False and bool(svc_corrupt.load_error))
        shutil.rmtree(corrupt_dir, ignore_errors=True)

        # missing tokenizer specifically
        tok_dir = td / "no_tokenizer"
        tok_dir.mkdir()
        for rel in HS_EMBED_ARTIFACTS:
            if rel in ("onnx/model.onnx", "tokenizer.json"):
                continue
            dst = tok_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(real_model_dir / rel, dst)
        chk_tok = check_artifacts(tok_dir, verify_hashes=False, check_content=True)
        check("missing tokenizer reported clearly", any("tokenizer.json" in p for p in chk_tok["problems"]), "; ".join(chk_tok["problems"]))

        # ---------------------------------------------------- ORT init/provider failures
        orig_session = None
        try:
            import onnxruntime as ort
            orig_session = ort.InferenceSession
            orig_providers = ort.get_available_providers

            def _bad_session(*a, **k):
                raise RuntimeError("simulated ONNX Runtime initialization failure")
            ort.InferenceSession = _bad_session
            svc_bad = EmbeddingService(real_model_dir, enabled=True, required=False, warmup=False)
            check("ONNX Runtime init failure degrades gracefully", svc_bad.load() is False and "initialization failure" in (svc_bad.load_error or ""), str(svc_bad.load_error))
            ort.InferenceSession = orig_session

            ort.get_available_providers = lambda: ["CUDAExecutionProvider"]
            raised = False
            msg = ""
            try:
                HsEmbed1Embedder(real_model_dir, warmup=False)
            except EmbeddingModelError as exc:
                raised = True
                msg = str(exc)
            check("missing CPUExecutionProvider fails CPU-only requirement", raised and "CPUExecutionProvider" in msg, msg)
            ort.get_available_providers = orig_providers
        except ImportError:
            check("ONNX Runtime import available", False)

        # ---------------------------------------------------- download resume / integrity
        content = b"hs-embed-1-test-payload-" * 2048
        digest = hashlib.sha256(content).hexdigest()
        dl_target = td / "download" / "file.bin"
        dl_target.parent.mkdir(parents=True, exist_ok=True)
        part = dl_target.with_name(dl_target.name + ".part")
        part.write_bytes(content[:5000])
        calls = []

        def _fake_resume(url, headers=None, timeout=None):
            # urllib Request passes headers on req
            rng = None
            if hasattr(url, "get_header"):
                rng = url.get_header("Range")
            calls.append(rng)
            start = int(rng.split("=")[1].rstrip("-")) if rng else 0
            return FakeResponse(content[start:], status=206 if start else 200)

        urllib.request.urlopen = _fake_resume
        try:
            changed, status = _download_one("https://example.invalid/file.bin", dl_target, expected_size=len(content), expected_sha256=digest, retries=1)
            check("download resumes from partial .part with HTTP Range + verifies sha256", changed and status == "downloaded" and dl_target.read_bytes() == content and calls and calls[0] == "bytes=5000-", f"calls={calls} size={dl_target.stat().st_size if dl_target.exists() else 0}")
        finally:
            urllib.request.urlopen = orig_urlopen

        # interrupted download then resume on retry
        dl_target2 = td / "download" / "resume.bin"
        attempts = {"n": 0}
        def _drop_then_resume(req, timeout=None):
            attempts["n"] += 1
            rng = req.get_header("Range") if hasattr(req, "get_header") else None
            start = int(rng.split("=")[1].rstrip("-")) if rng else 0
            if attempts["n"] == 1:
                return FakeResponse(content[start:], status=200, fail_after=3000)
            return FakeResponse(content[start:], status=206 if start else 200)
        urllib.request.urlopen = _drop_then_resume
        try:
            changed, status = _download_one("https://example.invalid/resume.bin", dl_target2, expected_size=len(content), expected_sha256=digest, retries=2)
            check("interrupted download resumes on retry and completes", changed and dl_target2.read_bytes() == content and attempts["n"] == 2, f"attempts={attempts['n']}")
        finally:
            urllib.request.urlopen = orig_urlopen

        # corrupted download rejected
        dl_bad = td / "download" / "bad.bin"
        urllib.request.urlopen = lambda req, timeout=None: FakeResponse(b"x" * len(content), status=200)
        try:
            raised = False
            try:
                _download_one("https://example.invalid/bad.bin", dl_bad, expected_size=len(content), expected_sha256=digest, retries=1)
            except EmbeddingModelError as exc:
                raised = True
            check("corrupted download integrity failure raises clear error", raised and not dl_bad.exists())
        finally:
            urllib.request.urlopen = orig_urlopen

        # ---------------------------------------------------- queue full / interrupted jobs / invalid IDs
        slow = EmbeddingService(Path("unused"), enabled=True, queue_size=1, batch_size=2, timeout_ms=50, warmup=False)
        slow.embedder = SlowStub(delay=0.2)
        slow._loaded = True
        # no worker started yet: queue fills after one job
        mem_q = ConversationMemory(td / "queue.sqlite3", embedding_service=slow, auto_index=False)
        mem_q.initialize()
        r1 = mem_q.record_structured_memory(viewer_id="alex", key="profile:name", category="profile", text="Their name is Alex.", value="Alex")
        r2 = mem_q.record_structured_memory(viewer_id="alex", key="profile:job", category="profile", text="They work as a game developer.", value="game developer")
        check("queue full does not lose original memory (facts still persisted)", r1.get("ok") and r2.get("ok") and len(mem_q._facts) == 2 and slow.status_dict()["stats"]["queue_full"] >= 1, f"queue_full={slow.status_dict()['stats']['queue_full']}")
        slow.close(timeout_s=0.05)
        mem_q.close()
        # reopen and recover missing embeddings with real service
        mem_q2 = ConversationMemory(td / "queue.sqlite3", embedding_service=real_svc, auto_index=False)
        mem_q2.initialize()
        rr = mem_q2.reindex_embeddings()
        check("reopen after interrupted embedding jobs repairs missing embeddings", rr.get("ok") and rr.get("facts_indexed") == 2 and mem_q2.embedding_status()["facts_embedded_current"] == 2, str(rr))
        mem_q2.close()

        # invalid memory id / invalid stored dims / model version mismatch
        inv_db = td / "invalid.sqlite3"
        mem_inv = ConversationMemory(inv_db, embedding_service=real_svc, auto_index=False)
        mem_inv.initialize()
        rf = mem_inv.record_structured_memory(viewer_id="alex", key="profile:name", category="profile", text="Their name is Alex.", value="Alex")
        mem_inv.flush_embeddings(10.0)
        fid = int(rf["id"])
        # invalid memory ID in callback
        dummy_vec = np.ones((1, 384), dtype=np.float32)
        dummy_vec /= np.linalg.norm(dummy_vec)
        dummy = SimpleNamespace(error="", vectors=dummy_vec, token_counts=[2], elapsed_ms=1.0)
        mem_inv._handle_embedding_task(dummy, {"kind": "fact", "memory_id": 99999, "viewer_id": "alex", "scope": "viewer", "source_text_hash": "x"})
        check("invalid memory id embedding callback handled safely", mem_inv.embedding_status()["memory_embedding_stats"]["stale"] >= 1)
        # corrupt stored vector dimension/bytes and model mismatch
        con = sqlite3.connect(str(inv_db))
        con.execute("UPDATE memory_embeddings SET embedding_dimension=128, embedding_vector=?, model_revision='old-rev' WHERE memory_id=?", (b"\x00" * 512, fid))
        con.commit()
        con.close()
        mem_inv.close()
        mem_inv2 = ConversationMemory(inv_db, embedding_service=real_svc, auto_index=False)
        mem_inv2.initialize()
        es = mem_inv2.embedding_status()
        estats = mem_inv2.embedding_status()["memory_embedding_stats"]
        check("invalid stored embedding dimensions/model version ignored (not used)", es["facts_embedded_current"] == 0 and es["facts_missing_embedding"] >= 1 and estats["ignored_stored_vectors"] >= 1, str({k: es[k] for k in ("facts_embedded_current", "facts_missing_embedding", "facts_stale_embedding")}) + f" ignored={estats['ignored_stored_vectors']}")
        ctx_i, meta_i = mem_inv2.build_context("What is the viewer's name?", session_id="s", viewer_id="alex", use_embeddings=True)
        check("retrieval still falls back safely with invalid stored embedding", "Alex" in ctx_i and meta_i.get("mode") == "hybrid")
        rr = mem_inv2.reindex_embeddings(force=True)
        es2 = mem_inv2.embedding_status()
        check("explicit reindex replaces invalid/outdated embedding", rr.get("ok") and rr.get("facts_indexed") == 1 and es2["facts_embedded_current"] == 1 and es2["facts_missing_embedding"] == 0, f"rr={rr}")
        mem_inv2.clear()
        mem_inv2.close()

        # ---------------------------------------------------- DB locked / failed write / rollback
        lock_db = td / "locked.sqlite3"
        mem_lock = ConversationMemory(lock_db, embedding_service=real_svc, auto_index=False)
        mem_lock.initialize()
        okf = mem_lock.record_structured_memory(viewer_id="alex", key="profile:name", category="profile", text="Their name is Alex.", value="Alex")
        mem_lock.flush_embeddings(10.0)
        blocker = sqlite3.connect(str(lock_db), timeout=0.1)
        blocker.execute("BEGIN EXCLUSIVE")
        mem_lock._conn.execute("PRAGMA busy_timeout=80")
        t0 = time.perf_counter()
        locked = mem_lock.record_structured_memory(viewer_id="alex", key="profile:job", category="profile", text="They work as a game developer.", value="game developer")
        elapsed = time.perf_counter() - t0
        blocker.rollback()
        blocker.close()
        check("locked database returns error cleanly without partial writes", locked.get("ok") is False and elapsed < 3.0 and len(mem_lock._facts) == 1 and len(mem_lock.get_fact_history(viewer_id="alex", key="profile:job")) == 0, f"result={locked} elapsed={elapsed:.2f}s")
        mem_lock._conn.execute("PRAGMA busy_timeout=5000")
        retry = mem_lock.record_structured_memory(viewer_id="alex", key="profile:job", category="profile", text="They work as a game developer.", value="game developer")
        check("memory write succeeds after lock clears", retry.get("ok") and len(mem_lock._facts) == 2)
        # failed vector write: close DB connection then simulate callback -> fact preserved
        mem_lock.close()
        job = {"kind": "fact", "memory_id": int(retry["id"]), "viewer_id": "alex", "scope": "viewer", "source_text_hash": "x"}
        mem_lock._handle_embedding_task(dummy, job)
        check("failed embedding write after DB close does not crash/lose fact", mem_lock.embedding_status()["memory_embedding_stats"]["failed"] >= 1)
        mem_reopen = ConversationMemory(lock_db, embedding_service=real_svc, auto_index=False)
        mem_reopen.initialize()
        check("fact survives interrupted embedding write and restart", any(f["value"] == "game developer" for f in mem_reopen._facts))
        mem_reopen.clear()
        mem_reopen.close()

        # migration failure leaves original DB untouched
        legacy2 = td / "legacy_fail.sqlite3"
        con = sqlite3.connect(str(legacy2))
        con.executescript(
            """
            CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, category TEXT NOT NULL,
              text TEXT NOT NULL, value TEXT NOT NULL, confidence REAL NOT NULL DEFAULT 0.85,
              source_session TEXT, source_turn TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL,
              active INTEGER NOT NULL DEFAULT 1);
            CREATE TABLE sessions (session_id TEXT PRIMARY KEY, started_at REAL NOT NULL, updated_at REAL NOT NULL, turn_count INTEGER NOT NULL DEFAULT 0);
            INSERT INTO facts(key,category,text,value,created_at,updated_at,active) VALUES('profile:name','profile','Their name is Old.','Old',1,1,1);
            """
        )
        con.commit()
        con.close()
        m_mig = ConversationMemory(legacy2, embedding_service=None, auto_index=False)
        def _boom():
            raise RuntimeError("simulated backup failure")
        m_mig._backup_before_migration_locked = _boom
        raised = False
        try:
            m_mig.initialize()
        except RuntimeError:
            raised = True
        con = sqlite3.connect(str(legacy2))
        uv = int(con.execute("PRAGMA user_version").fetchone()[0])
        cols = {r[1] for r in con.execute("PRAGMA table_info(facts)")}
        val = con.execute("SELECT value FROM facts WHERE key='profile:name'").fetchone()[0]
        con.close()
        check("migration failure leaves original schema/data untouched", raised and uv == 0 and "viewer_id" not in cols and val == "Old", f"uv={uv} val={val}")

        # ---------------------------------------------------- timeout fallback in memory
        class TimeoutService:
            available = True
            enabled = True
            model_id = HS_EMBED_MODEL_ID
            revision = HS_EMBED_REVISION
            dimension = HS_EMBED_DIM
            index_timeout_ms = 1000
            timeout_ms = 50
            embedder = None
            def embed_query(self, text, timeout_ms=None):
                return None
            def submit_index(self, *a, **k):
                return False
            def status_dict(self):
                return {"enabled": True, "loaded": True, "execution_provider": "CPUExecutionProvider", "dimension": 384}
        m_to = ConversationMemory(td / "timeout.sqlite3", embedding_service=TimeoutService(), auto_index=False)
        m_to.initialize()
        m_to.record_structured_memory(viewer_id="alex", key="profile:name", category="profile", text="Their name is Alex.", value="Alex")
        ctx_to, meta_to = m_to.build_context("What is the viewer's name?", session_id="s", viewer_id="alex", use_embeddings=True)
        check("query embedding timeout/unavailable falls back safely to lexical retrieval", meta_to.get("mode") == "lexical_fallback" and meta_to.get("query_embedding_ok") is False and "Alex" in ctx_to, f"mode={meta_to.get('mode')}")
        m_to.clear()
        m_to.close()

        # empty query / very long input / empty memory
        m_empty = ConversationMemory(td / "empty.sqlite3", embedding_service=real_svc, auto_index=False)
        m_empty.initialize()
        ctx_e, meta_e = m_empty.build_context("", viewer_id="alex")
        check("empty query returns explicit empty result (no embedding call)", ctx_e == "" and meta_e.get("facts") == 0 and meta_e.get("episodes") == 0)
        check("empty structured memory text rejected", m_empty.record_structured_memory(viewer_id="alex", text="   ").get("ok") is False)
        long_text = "The viewer is building a " + ("very large " * 4000) + "Minecraft castle."
        rl = m_empty.record_structured_memory(viewer_id="alex", key="activity:long", category="activity", text=long_text, value=long_text, ts=time.time())
        m_empty.flush_embeddings(10.0)
        es_long = m_empty.embedding_status()
        check("extremely long memory text embeds safely (configured token truncation)", rl.get("ok") and es_long["facts_embedded_current"] == 1)
        m_empty.clear()
        m_empty.close()

        # migration during active chat / interrupted shutdown covered above; verify shutdown is bounded
        t0 = time.perf_counter()
        real_svc.close()
        real_svc = None
        check("embedding service shutdown is bounded", time.perf_counter() - t0 < 3.0)
    finally:
        if real_svc is not None:
            try:
                real_svc.close()
            except Exception:
                pass
        shutil.rmtree(td, ignore_errors=True)

    print("\nEmbedding recovery tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
