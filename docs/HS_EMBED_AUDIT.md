# hs-embed-1 Integration — Final Engineering Audit

> **Historical snapshot (2026-12-20) with later updates appended below.**
> Current state (2026-12-23): the brain is Qwen3.5-4B base Q4_K_M
> (was Luna/Llama-3.2-1B in early passes), TTS is 8-bit weight-only (int8,
> TorchAO) and the streaming/Just Chatting audience features are removed.
> Prompt memory is no longer injected as a late `system` message: it has one
> static leading system message, core identity facts are excluded from prompt
> notes, Hikasha's facts are rendered as attributed first-person quotes, Hika
> has a few persistent self facts, and episodes are selective (meaningful
> personal facts/events only). Memory notes + retry/situation hints are
> appended to the current user turn (see `docs/BACKEND_API.md` section 4 and
> `backend/memory/`). The embedding model stays resident by default
> (`EMBEDDING_IDLE_UNLOAD_SECONDS=0`). Memory schema, embedding model/revision,
> retrieval weights and direct recall behavior described here are still current.

**Date:** 2026-12-20  
**Project:** `D:\Hikasha` (Hikasha AI VTuber backend + Electron companion)  
**Runtime home:** `C:\Users\hikasha\HikashaAI`  
**Model:** `hindsight-ai/hs-embed-1` @ `241c31fa81801ed1fedc5370a008b89d8ccba025`  
**Raw evidence:** `docs/HS_EMBED_BENCHMARK_RESULTS.json`, `docs/HS_EMBED_PERF_RESULTS.json`, `docs/HS_EMBED_BASELINE.md`

Status labels used in this report: **PASS** (verified with executed checks), **FAIL** (checked and failed), **BLOCKED** (could not test due to external limitation), **NOT TESTED** (not exercised in this pass).

---

## 1. Executive Summary

**Overall verdict: PASS** for the requested scope on the available CPU-only embedding runtime and local test environment. No known functional FAIL remains in the tested scope; limitations and unexercised scenarios are listed in §19.

- Official pinned INT8 ONNX `hs-embed-1` runs on **ONNX Runtime CPU only** (`CPUExecutionProvider`; `onnxruntime-gpu` absent; embedding stack never imports `torch`, CUDA never initialized). **0 MiB GPU VRAM added** (measured at load, indexing and query).
- Outputs are verified numerically: 384-dim `float32`, finite unit-norm vectors, **single masked mean pooling** over token states (padding excluded; batch == single; max diff ≤ 1e-4), L2 normalization, cosine similarity, deterministic, empty input rejected, 8192-token truncation verified at model layer (service default 512 tokens, configurable).
- Long-term memory persists in **SQLite schema v2** with a pre-migration backup, viewer/scope isolation, stable identity, Hika self memories, event freshness (explicit `event_at` stays fresh until 24 h after the event; events without `event_at` expire after 45 days), versioned corrections that keep superseded versions and re-embed new text, and a `memory_embeddings` table keyed by model/revision/dimension/source hash. Episodes and episode embeddings remain **RAM-only**.
- Bounded priority worker (load once, prewarm, 1 worker, batch 8, queue 64, 2/1 ONNX threads, 5 s query timeout, 30 s index timeout, bounded shutdown) with lexical fallback on missing/corrupt/disabled/timeout/unavailable embeddings; `EMBEDDING_REQUIRED=1` fails startup.
- 120-scenario benchmark: **P@1 1.000, MRR 1.000, Recall@5 0.936, relevant hit rate 1.000, cross-viewer leakage 0, empty-result correctness 16/16, irrelevant injections 1/120 (0.83%)**, mean retrieval **4.78 ms** (latest run) vs lexical baseline P@1 0.000 / MRR 0.070 / Recall@5 0.168 / irrelevant 22 refs / empty correctness 0.
- Live E2E across a real backend restart: **26/26 prepare + 24/24 verify PASS**, including semantic paraphrase recall, viewer isolation, Hika self memory, correction supersession/re-embedding, REST reindex/history/retrieval-debug, and a realtime voice turn under hybrid retrieval. All pre-existing live audits still pass (single-load 18/18, precision OK, privacy 12/12, latency 9/9, control-plane pass, ws_e2e 0 errors, memory_e2e 13/13); hermetic suites 119/32/43/15 + new 45/41/30 + GPU policy 15 PASS; real desktop-flow memory E2E 14/14 + 10/10, VRAM stability 8/8; frontend 48/48, lint clean, build OK.
- **Real conversational mode (desktop flow)** is verified separately from isolated test viewers: `tests/memory_real_mode_e2e_test.py` connects to plain `ws://.../ws/chat` with no `viewer_id` and sends the Electron `start` config; facts/self memories persist in the default `local` scope, embeddings survive a backend restart with no re-embedding, RAM episodes clear on restart, and direct recall + semantic paraphrase + realtime voice turns all work (`14/14` write + `10/10` verify PASS).
- **VRAM growth root cause found & fixed automatically:** PyTorch's CUDA caching allocator was retaining variable-length TTS/ASR temporary blocks forever (no per-call trim); measured reserved VRAM jumped `2188 → 2366 MB` after one voice turn and stayed there (free VRAM fell below 800 MB). New `backend/gpu_memory.py` automatically trims excess cache on TTS/ASR hooks, turn end, and a 30 s guard loop using gap/free-VRAM thresholds with debouncing. Live `vram_stability_test.py`: **8/8 PASS**, reserved stayed `2188 → 2216 MB` (+28 MB max), allocated stable `1894 → 1910 MB`, every voice turn freed ~152 MB, 0 failures.
- **Long memory files split into smaller modules** (no behavior change): `store.py` 1527 → 219 lines (+ `schema.py`, `store_facts.py`, `store_turns.py`, `store_embeddings.py`, `store_reindex.py`, `store_admin.py`); `recall.py` 1253 → 416 lines (+ `direct_recall.py`, `hybrid_recall.py`, `lexical.py`); `embeddings.py` 767 → 13-line facade (+ `embedder.py`, `embedding_service.py`); `extract.py` 530 → 134 lines (+ `fact_candidate.py`, `extract_rules.py`, `extract_events.py`). All hermetic and live suites rerun green.
- Final runtime state: backend stopped gracefully via `/api/shutdown`, ports 8080/8081/8765/9223 closed, no `llama-server` process, runtime DB clean (schema v2, 0 facts / 0 sessions / 0 embeddings; pre-v2 backup retained).

---

## 2. Requirements & Acceptance Matrix

**Status: PASS**

| Requirement | Evidence | Status |
|---|---|---|
| Official CPU INT8 ONNX `hs-embed-1`, pinned revision, no FP16 safetensors/assets | §4; `embedding_unit_test.py` artifact checks; downloader `Verification OK` | PASS |
| CPU-only (`CPUExecutionProvider` only), no `onnxruntime-gpu`, no GPU VRAM | §4, §6, §14; session `.get_providers()==["CPUExecutionProvider"]`; GPU delta 0.0 MiB | PASS |
| 384-dim float32, masked mean pooling once, L2 normalize, cosine, 8192 limit, no prefixes | §7; 45 embedding unit checks; graph/pooling inspection | PASS |
| Numeric/semantic validation, not just loading | §7; 22 samples, batch/single equality, 8-language pairs, paraphrase/QA/negation | PASS |
| Bounded background worker (threads/batch/concurrency/queue/timeout/shutdown) | §6, §14; queue-full/timeout/batch/shutdown unit checks; perf audit | PASS |
| Load once, prewarm, query priority, lexical fallback | §6, §15, §16; single-load audit 18/18; queries p95 5.9–16.5 ms under background indexing, 0 timeouts | PASS |
| Preserve SQLite architecture, existing memory data, privacy, LLM/voice pipelines, API compatibility | §3, §8, §12, §17, §18; legacy migration test; all baseline suites pass | PASS |
| Backup DB before migration; allow disabling embeddings | §8, §18; `.pre_v2.*.bak` created; `EMBEDDING_ENABLED=0` path tested (lexical fallback) | PASS |
| Hybrid retrieval: semantic + BM25 + importance/recency/confidence/evidence + type/status + viewer/scope before ranking | §10, §13; code + 120-scenario benchmark | PASS |
| Empty preferred over false memory; short follow-ups use recent context | §10, §13, §16; empty correctness 16/16; follow-up scenario 8/8; E2E taco follow-up | PASS |
| Stable viewer identity, Hika self memories, episodes RAM-only, corrections preserve superseded versions + re-embed, events expire, no cross-viewer leakage | §9, §11, §12, §13, §16; unit/memory/E2E checks; leakage 0 | PASS |
| Test model integrity/numerics, memory persistence/retrieval/isolation/corrections, failure/recovery, performance/CPU/GPU, regression | §7, §8–§17; scripts listed in §20 | PASS |
| Real conversational mode (desktop WS without `viewer_id`) persists + recalls memory across restart | §16; `memory_real_mode_e2e_test.py` 14/14 + 10/10 | PASS |
| VRAM does not keep growing; memory freed automatically without manual steps | §14.1; `gpu_memory_test.py` 15 PASS, `vram_stability_test.py` 8/8 PASS | PASS |
| Long code files broken into manageable modules with public APIs preserved | §5 module layout; all hermetic + live suites green | PASS |
| Honest PASS/FAIL/BLOCKED/NOT TESTED report | This document, §19 | PASS |

---

## 3. Baseline (Phase 0) & Preserved Behavior

**Status: PASS**

Phase 0 baseline was captured before any edits in `docs/HS_EMBED_BASELINE.md`:
- Hermetic: `conversation_quality_test.py` 119 PASS, `memory_unit_test.py` 32 PASS, `streaming_pipeline_test.py` 43 PASS, `vad_gate_test.py` 15 PASS.
- Frontend: 48/48 tests, lint clean.
- Live: single-load 16/16, precision OK, privacy 12/12, latency 9/9, control-plane pass, `ws_e2e` 0 errors, `memory_e2e` 13/13.
- Baseline memory schema was v1 (`facts`, `sessions` only; no viewer/scope/history/embeddings); episodes RAM-only; no embedding subsystem.

Preserved after integration:
- Same single-process FastAPI backend, WebSocket `/ws/chat`, REST contract, `CallSession` pipeline and prompt placement (memory note as last `system` message after history, before current user).
- Deterministic `direct_recall()` still answers profile/episode questions (~0.1 ms) and coexists with hybrid context retrieval.
- Raw transcripts/episodes never persisted; TTS audio never saved; logs contain no user/assistant text (privacy audit).
- Existing clients omitting `viewer_id` keep working on the default `local` viewer; pre-existing unit tests that don't configure embeddings run in lexical mode unchanged.
- Existing SQLite facts/sessions migrate in place with defaults (`viewer_id='local'`, `scope='viewer'`), preserving IDs/text.
- GPU models and precision policy unchanged (Luna Q8_0, VoXtream3 bf16 16-bit, Audio8-ASR int8 weight-only CUDA, FireRedVAD CPU-only).

One documented baseline nuance: the benchmark's "lexical" column is the legacy lexical selection path **with the new viewer/scope filtering enabled** (otherwise it would leak cross-viewer memories and be an invalid comparison); raw pre-change lexical behavior was global and would have leaked. This is stated explicitly in §13.

---

## 4. Model Provenance, Pinning & Artifact Integrity

**Status: PASS**

- Repo: `hindsight-ai/hs-embed-1`; revision `241c31fa81801ed1fedc5370a008b89d8ccba025`; license MIT; base `hotchpotch/bekko-embedding-v1-a25m` (ModernBERT, hidden 384, 7 layers, max positions 8192); pooling config `pooling_mode_mean_tokens: true`; no query/document prompts.
- Downloaded artifact set (model dir `C:\Users\hikasha\HikashaAI\models\embeddings\hs-embed-1`, total pinned files 186,609,250 bytes), verified by size and SHA-256 against the pinned manifest:

| File | Bytes | SHA-256 |
|---|---:|---|
| `onnx/model.onnx` | 152,245,964 | `ad880bb19889113774d139ca02c20d4eeda936ebefb3e0d647492b20968ce432` |
| `tokenizer.json` | 34,363,286 | `f34b44a6dc8a0eef651bfa10e8325057530152606a69d9c3b6ae02efb1558f0a` |
| `tokenizer_config.json` | 613 | `57fe0be2dd693c002ded76d476e3e4f280f8756f7a9c130bc9d7c6005044dda8` |
| `config.json` | 1,636 | `2085fb758dee656c5081c0273b64b450c2b07c71178a5e9478eac322ce43b4c0` |
| `1_Pooling/config.json` | 297 | `bcba049ffc874982ba08f4f6f92d6fce2f0314c5d99e5db552df0e3bce1340ec` |
| `sentence_bert_config.json` | 55 | `23aa234ef6021d513cdf56947c07aaa6977000d85dcd1fd423f650b3382a39ca` |
| `config_sentence_transformers.json` | 284 | `d5a76f9e9a8fed4c066ed9c2e71ba66494e629ea732f0bce4137f75d55ef4422` |
| `modules.json` | 230 | `0580fad756940809b1bc064ce1e7c1275c8b0dd80869562fe0abeb6f7059cb97` |

- Excluded deliberately: `model.safetensors` (FP16 weights), `assets/*.png`, README. Unit test asserts `model.safetensors` is absent from the CPU model dir.
- Pinned manifest recorded at `.hs_embed_manifest.json` after download; `scripts/download_embedding_model.py` and `scripts/download_models.py` (step 5/5) perform explicit resumable downloads (`.part` + HTTP Range + retries) with size/SHA-256 verification. Runtime startup never downloads; it verifies/loads local artifacts and reports a clear error if missing/corrupt.
- Recovery tests: corrupt ONNX detected via SHA-256 mismatch; missing tokenizer/ONNX reported clearly; interrupted download resumes from `.part` and completes on retry; corrupted payload rejected and not promoted.

---

## 5. Architecture & Integration Points

**Status: PASS**

Added:
- `backend/memory/embedding_model.py` — pinned manifest/hashes, artifact checks, resumable downloader, offline `ensure_artifacts`.
- `backend/memory/embedder.py` — `HsEmbed1Embedder` (tokenizer + ONNX session + pooling/normalization) + `normalize_embedding_text`; `backend/memory/embedding_service.py` — bounded priority worker service; `backend/memory/embeddings.py` is a thin facade.
- `backend/memory/schema.py`, `store_facts.py`, `store_turns.py`, `store_embeddings.py`, `store_reindex.py`, `store_admin.py` — focused modules behind the slim `store.py` facade/composition.
- `backend/memory/direct_recall.py`, `hybrid_recall.py`, `lexical.py` — focused retrieval modules behind `recall.py`.
- `backend/memory/fact_candidate.py`, `extract_rules.py`, `extract_events.py` — focused extraction modules behind `extract.py`.
- `backend/gpu_memory.py` — automatic CUDA caching-allocator maintenance (policy, stats, lazy torch import, no import-time CUDA).
- `scripts/download_embedding_model.py`, `scripts/reindex_memory_embeddings.py`.
- Tests/data: `tests/embedding_unit_test.py`, `tests/memory_embedding_test.py`, `tests/embedding_recovery_test.py`, `tests/embedding_e2e_test.py`, `tests/embedding_performance_audit.py`, `tests/gpu_memory_test.py`, `tests/memory_real_mode_e2e_test.py`, `tests/vram_stability_test.py`, `tests/build_memory_benchmark_dataset.py`, `tests/embedding_retrieval_benchmark.py`, `tests/data/memory_benchmark_dataset.json`.

Module sizes after refactor (lines): `hybrid_recall.py` 543, `embedding_service.py` 526, `recall.py` 416, `store_embeddings.py` 319, `embedding_model.py` 298, `direct_recall.py` 263, `embedder.py` 256, `store_facts.py` 252, `store_turns.py` 237, `text.py` 231, `store_reindex.py` 227, `extract_rules.py` 222, `schema.py` 220, `store_admin.py` 220, `store.py` 219, `fact_candidate.py` 152, `extract.py` 134, `lexical.py` 86, `extract_events.py` 63, `embeddings.py` 13 (was `store.py` 1527, `recall.py` 1253, `embeddings.py` 767, `extract.py` 530). Public imports (`ConversationMemory`, `sanitize_viewer_id`, `canonical_text_hash`, `facts_embedding_text`, `EmbeddingService`, `HsEmbed1Embedder`, `normalize_embedding_text`, `FactCandidate`, `extract_fact_candidates`) are unchanged.

Modified:
- `backend/config.py` — all `EMBEDDING_*` settings/defaults + `GPU_MEMORY_TRIM_ENABLED`, `GPU_CACHE_TRIM_THRESHOLD_MB`, `GPU_LOW_FREE_MB`, `GPU_CRITICAL_FREE_MB`, `GPU_TRIM_MIN_INTERVAL_S`, `GPU_MEMORY_GUARD_INTERVAL_S`.
- `backend/services.py` — embedding service init/close/status, `/health.components.embeddings`, `/api/info.models.embeddings`, memory info schema/endpoints; configures GPU memory manager, uses it for startup/model-load trims, runs periodic guard task, reports `/health.gpu.cache_manager`.
- `backend/tts.py`, `backend/asr.py`, `backend/session/pipeline.py` — automatic `gpu_memory.maybe_trim` hooks (`pre_tts`/`tts_end`, `pre_asr`/`asr_end`, `turn_end`) and explicit tensor-reference release before trimming.
- `backend/memory/store.py` — schema v2 migration/backup, viewer/scope fields, versioned facts, `memory_embeddings`, async embed jobs/callbacks, reindex, history, retrieval debug, scoped clear.
- `backend/memory/recall.py` — viewer/scope-filtered hybrid retrieval, contextual query normalization/expansion, BM25 + cosine + structured scoring/priors/gates, direct recall scoping, debug.
- `backend/memory/extract.py`, `constants.py`, `text.py` — self reminders, activity/goal/event extraction, evidence/importance/confidence/scope, favorite singularization, parsing hardening.
- `backend/api/routes_rest.py`, `routes_ws.py`, `backend/session/{core,controls,pipeline}.py` — viewer identity forwarding, new REST endpoints, metrics (`memory_ids`, `memory_self_facts`, `memory_retrieval_mode`, `memory_query_embedding_ms`, …).
- `scripts/download_models.py`, `requirements.txt` (`onnxruntime>=1.20` CPU, `tokenizers>=0.20`, comment forbidding `onnxruntime-gpu`), `.env.example`.
- `hikasha-frontend/src/companion.js` — memory sheet shows semantic-memory provider/coverage/fallback status and per-fact `· semantic` tag.
- `tests/single_load_audit_test.py` — added embedding load markers/CPU/Dim/health checks.
- `README.md`, `docs/BACKEND_API.md`, `docs/BENCHMARKS.md`, `docs/AUDIT_REPORT.md` — updated for embeddings/schema v2/API/results.

Data flow: WS query → `build_context` (local CPU embedding query + BM25/scoring with the memory lock released before waiting on the worker) → memory note + `direct_recall` → LLM/TTS; after turn → extraction → SQLite facts + async embed job → worker batches → callback checks hash/staleness/model/dim → persists vector; episodes stored only in RAM with RAM-only vector.

---

## 6. CPU-Only Runtime & Worker Design

**Status: PASS**

- Runtime: `onnxruntime==1.32.0` CPU package, `onnxruntime-gpu` not installed; `tokenizers==0.22.2`, `numpy==2.2.6`; active session providers `['CPUExecutionProvider']` (package provider list also includes `AzureExecutionProvider`, a non-CUDA ORT provider; no CUDA/TensorRT provider exists). `torch` is never imported by the embedding stack (`torch_imported_after_all_work: false`; unit test also verifies `torch.cuda.is_initialized()` is false when torch is present).
- Graph: inputs `input_ids`/`attention_mask` int64; output `last_hidden_state` float32 `[batch, seq, 384]` (`output_is_token_level: true`), so masked mean pooling is applied once in Python (pads excluded via attention mask), then L2 normalization. No query/document prefix; tokenizer truncation explicitly set to configured `max_tokens` (no default 512 truncation surprise; model unit test verified 8192).
- Start-up: loaded once before memory in `AppServices.startup`; logs `[MemoryEmbedding] hs-embed-1 loaded successfully`, `Backend: ONNX Runtime`, `Execution provider: CPUExecutionProvider`, `Output dimension: 384`, model/revision/dtype/max_tokens/pooling/threads/workers/batch/queue; prewarm embedding recorded (`warmup_seconds` 0.004–0.011 s). Load wall time **1.17–2.57 s** warm cache.
- Worker: `max_concurrent=1` (configurable up to 4) dedicated threads; index queue FIFO batched up to `batch_size=8`; separate priority query queue served first; query timeout 5000 ms, index timeout 30000 ms; bounded total outstanding jobs (`queue_size=64`); `EMBEDDING_INTRA_THREADS=2`, `INTER=1`; callback `wait_idle`, `close()` bounded by `shutdown_timeout_ms=5000` (measured 0.029–0.055 s).
- Failure policy: `EMBEDDING_ENABLED=0` disables; `EMBEDDING_REQUIRED=0` (default) logs clear reason and serves lexical retrieval if load/verify fails; `EMBEDDING_REQUIRED=1` raises `EmbeddingModelError` and fails startup. Runtime query failures/timeouts also fall back to lexical with `mode='lexical_fallback'` and `query_embedding_ok=false`.
- Unit worker checks: bounded queue accepts pre-start jobs, drains via callbacks (6/6), batched `[4, 2]` for 6 jobs at batch 4, queue-full rejects 3rd job at size 2 (`True/True/False`), query timeout returns `None` within <400 ms and increments `timeouts`, closed service rejects new work, timeout/queue-full/failure counters exposed in status.

---

## 7. Embedding Numerics & Semantic Validation

**Status: PASS**

Executed in `tests/embedding_unit_test.py` (45 PASS) and artifact probe:
- 22 realistic samples → shape `(22, 384)`, dtype `float32`, all finite, no zero vectors, unit norm (`atol 1e-4`), distinct vectors, deterministic identical inputs (max diff ≤ 1e-5), 8-language pairs.
- Masked mean pooling: mixed-length batch (short + long padded sentence) vs single-encoded short vectors max diff ≤ 1e-4 → padding tokens ignored.
- Cosine/dot mathematically consistent with manual cosine for normalized vectors.
- Empty/whitespace/non-string inputs (`""`, `"   "`, `"\n\t"`, `None`) rejected explicitly (4/4).
- Long input 12,000 repeated tokens with model max 8192 → token count `[8192]`, finite 384-dim vector.
- Semantic sanity: paraphrase `0.842` vs unrelated `0.524`; question `"Where did Maya move last spring?"` vs answer `0.682` vs distractor `0.478`; contradiction `"Alex loves coffee."` vs `"Alex hates coffee."` = `0.870`; negation `"Alex is building a castle."` vs `"Alex is not building a castle."` = `0.910` (finite, not identical — cosine alone treats negation as close, so polarity corrections/gates handle this explicitly).
- Multilingual probe (related vs unrelated cosine, latest run):

| Lang | Related | Unrelated | Lang | Related | Unrelated |
|---|---:|---:|---|---:|---:|
| en | 0.842 | 0.524 | ja | 0.990 | 0.712 |
| es | 0.838 | 0.484 | ko | 0.994 | 0.972 |
| fr | 0.801 | 0.541 | zh | 0.976 | 0.946 |
| de | 0.814 | 0.405 | pt | 0.847 | 0.480 |

All 8 languages rank related > unrelated in the unit test. **Honest caveat:** ko/zh absolute similarity remains very high even for the unrelated sentence because all three sentences share the same entity/`Minecraft` tokens under the tokenizer; multilingual precision is not uniform and thresholds were calibrated on English. See §19.

---

## 8. Memory Schema v2 & Migration

**Status: PASS**

- `SCHEMA_VERSION = 2`, `PRAGMA user_version = 2`. Before migrating an existing DB, `_backup_before_migration_locked()` writes `memory.sqlite3.pre_v2.<YYYYMMDD-HHMMSS>.bak` using SQLite backup API. Migration runs in a transaction; failure test (injected backup error) confirmed original schema/data unchanged (`user_version=0`, no `viewer_id`, original value intact).
- Legacy migration test: v1 DB with `facts`/`sessions` → initialized: backup file created
  `...\legacy.sqlite3.pre_v2.<stamp>.bak`; fact preserved (`Their name is Legacy.`) with defaults `viewer_id='local'`, `scope='viewer'`, `last_confirmed_at` set; reopen produces **no duplicate backup** and no data loss.
- Runtime DB migration happened on first post-integration startup: `[Memory] backed up existing database to C:\Users\hikasha\HikashaAI\data\memory\memory.sqlite3.pre_v2.20261220-154041.bak before schema migration v2`; `[Memory] schema migrated to v2 (existing facts/sessions preserved)`; log reports `conversation memory ready ... schema=v2`.
- Final schema:
  - `facts`: original columns + `viewer_id TEXT NOT NULL DEFAULT 'local'`, `scope TEXT NOT NULL DEFAULT 'viewer'`, `importance REAL NOT NULL DEFAULT 0.5`, `event_at REAL`, `evidence TEXT`, `supersedes_id INTEGER`, `superseded_by INTEGER`, `superseded_at REAL`, `last_confirmed_at REAL`. Indexes: `idx_facts_active(active,key)`, `idx_facts_scope(viewer_id,scope,active,key)`, `idx_facts_active_updated(active,updated_at)`.
  - `sessions`: original columns + `viewer_id TEXT NOT NULL DEFAULT 'local'`.
  - `memory_embeddings`: `id`, `memory_kind` (persisted rows are `fact` only), `memory_id`, `viewer_id`, `scope`, `embedding_model_id`, `model_revision`, `embedding_dimension`, `embedding_vector BLOB`, `embedding_dtype` (`float32`), `normalized` (1), `source_text_hash`, `created_at`, `updated_at`, `UNIQUE(memory_kind, memory_id, embedding_model_id, model_revision)`; indexes on memory and model tuple.
  - No `episodes` table exists; canary episode appeared in RAM API but not in SQLite bytes; persisted embedding rows all `memory_kind='fact'`.
- Embedding integrity rules verified: row count equals active facts after async flush; each row has pinned model id/revision, dim 384, 384×4-byte float32 vector, normalized=1, `source_text_hash == canonical_text_hash(facts_embedding_text(fact))`, matching viewer/scope. Stored vectors with wrong dimension/bytes or old model revision are ignored on load (`ignored_stored_vectors≥1`), counted as missing, not used in retrieval, and replaced by explicit reindex. Invalid memory-ID callback increments stale safely. Duplicate identical memory dedupes (no second version/embedding row). Reopen keeps embeddings current (`active=3 current=3 missing=0 stale=0`) without re-embedding; episodes are not reloaded.

---

## 9. Viewer Identity, Scopes & Self/Public Memories

**Status: PASS**

- Viewer identity: WS URL `?viewer_id=<id>`, or `start`/`config` `viewer_id`, sanitized `[a-z0-9_-]` max 64; REST endpoints accept `viewer_id` (default `local`). `CallSession.viewer_id` is forwarded to `record_turn`, `build_context`, `direct_recall`, `clear`; embedding rows carry viewer/scope.
- Scope rules: `viewer` facts only for same viewer; `self` facts only on explicit self-reference (`you/your/hikasha...`); `public` facts only on stream/public references (`stream`, `viewers`, `followers`, `public`, `quiz night`); filtering happens **before** ranking; scope-filtered candidates counted in debug.
- Verified in `memory_embedding_test.py`:
  - Alex query “Which video game world is the viewer constructing?” selects Alex's Minecraft drawbridge fact, not Sam's glass-walls mansion; Sam query selects Sam's, not Alex's.
  - Direct recall `what's my name?` returns Jordan for Alex and Sam for Sam; no cross text.
  - Hika self memory (`Remember that you baked cinnamon cookies...` → `scope=self`, text `Hikasha baked...`) stored separately from viewer facts and retrieved on `What did you bake this afternoon?` with `memory_self_facts=1`, even when a competing viewer episode quotes the reminder (regression test; top self candidate gets +0.12 boost).
  - Ordinary viewer statement (`I cooked pasta for dinner yesterday.`) injects neither Hika self cookies nor another viewer's memories.
  - Public stream event searchable on quiz-night query and absent from unrelated/personal queries.
  - Summary is viewer-scoped; clearing Alex preserves Sam facts/episodes and removes orphaned embedding rows (0); full clear wipes all.
- Verified live after restart in `embedding_e2e_test.py`: Alex/Sam facts remain isolated in summary and paraphrase retrieval; debug API returns `{"available": false}` when requesting a viewer other than the last retrieval's viewer (no cross-viewer debug leak).

---

## 10. Hybrid Retrieval & Prompt Injection

**Status: PASS**

Scoring (per candidate, after viewer/scope/freshness pre-filter):
`0.65 * cosine + 0.35 * BM25_norm + 0.08 * recency(21-day half-life) + 0.07 * importance + 0.04 * confidence + 0.03 * evidence_quality + intent boosts`.
- BM25 over normalized lexical tokens (stemming + synonym expansion); semantic vector from query embedding normalized to unit length.
- Query preprocessing: stored viewer display name → “the viewer”; `Hikasha/Hikasha's` → `you/your`; short/deictic follow-ups (`it/that/them/...` or ≤2 tokens) append last 2 history exchanges (up to 220 chars each) and query (≤1200 chars) into the embedding query.
- Gating: absolute min similarity 0.40 (or lexical ≥ 0.25), min hybrid score 0.30, relative cutoff `top*0.89` (or lexical-only fallback path), declarative non-question statements require semantic ≥ 0.55 unless recall/self/public reference; favorite attribute mismatch (`favorite superhero` when only `favorite food` exists) force-rejects all candidates (`favorite_attribute_mismatch`); event freshness: an event with explicit `event_at` stays fresh until 24 h after the event time (`event_at >= now - 86400`), otherwise events expire 45 days after creation/update; `public` scope activates only on stream/audience wording (`stream`, `streaming`, `viewers`, `followers`, `audience`, `public`, `quiz night`) — the normalized phrase “the viewer” does not open public facts; intent priors: activity verb match +0.10, episodic “what happened/what did...” +0.09 for episodes, profile job/location/study keyword +0.04–0.05, favorite +0.02, top self-memory on self-reference +0.12 (only the single strongest self candidate gets the boost so weaker self memories still face the relative cutoff).
- Empty-or-correct: unknown queries produced 16/16 empty selections in benchmark; E2E `What is the capital of France?` and `What is my favorite superhero?` both selected `[]` (`memory_facts=0, memory_episodes=0`), while replies stayed non-empty (and honest for favorite superhero).
- Short follow-up: E2E `"I'm making tacos for dinner and I can't decide what topping to add."` → `"What topping should I add to it?"` selected `fact:6` (`They are making tacos for dinner.`) with injected taco fact and `tts_audio_ms>0`; benchmark short_followup category 8/8 recall.
- Prompt injection verified with `LunaBrain.build_messages`: memory note is a `system` message placed **after** history and **immediately before** the final `user` message (index `last_user_idx-1`); intended memory text present; other-viewer/conflicting old name absent; direct recall still works alongside injected memory.

---

## 11. Corrections, Versioning, Event Expiry & Re-embedding

**Status: PASS**

- Upsert logic keeps a single active fact per singleton key; when value changes, old row is marked `active=0`, `superseded_by=new_id`, `superseded_at=now`; new row stores `supersedes_id=old_id`, preserving old text/value for history. Non-singleton memories (activities/goals/events) insert new keys; preference polarity flip (love coffee → hate coffee) deactivates the old opposite polarity key.
- Embedding job is enqueued for changed/new facts; callback verifies stored fact still active/hash matches/model tuple matches before writing; stale/old jobs are skipped or recorded `stale`; old superseded vector remains stored for historical row (not used in active retrieval because inactive facts are filtered), new vector has different `source_text_hash`.
- Unit checks: `Alex → Jordan` correction history = old inactive (`value='Alex'`, `superseded_by=9`), new active (`value='Jordan'`, `supersedes_id=1`); retrieval selects new ID only and context has Jordan not Alex; new embedding row present with pinned model/rev/dim and changed hash; preference polarity correction deactivates old love fact and context uses hate fact.
- Live E2E after restart: turn `"Actually my name is Jordan."` produced history `[(1,'Alex',0,None,9), (9,'Jordan',1,1,None)]`; DB had embedding rows for both; fresh query `what's my name?` returned deterministic `"Your name is Jordan — of course I remember!..."` with selected `fact:9` (Jordan) and episode; old active `Their name is Alex.` was absent from summary and injection; `GET /api/memory/history?viewer_id=...&key=profile:name` exposes both versions.
- Reindex REST: `POST /api/memory/reindex?viewer_id=embedtest_alex&force=false` returned `facts_indexed=0, facts_skipped=6, episodes_indexed=0, episodes_skipped=2, failed=0`; `force=true` re-embedded 6 facts + 2 episodes with 0 failures and coverage current; semantic recall still correct afterward. CLI `scripts/reindex_memory_embeddings.py` provided for offline maintenance.
- Event expiry: `_event_is_fresh` implemented and unit-tested in `memory_embedding_test.py`: a fresh explicit-`event_at` event is selected while a 2-day-old explicit event is absent from candidates; an event without `event_at` older than 45 days is absent from candidates and the query returns an empty selection (no public or unrelated fact injected).

---

## 12. Privacy & Security Audit

**Status: PASS**

- Live `privacy_audit_test.py`: **12/12 PASS** on final code:
  - typed canary turn completed with in-memory TTS (`reply_chars=163`, audio 445,440 B in 40 msgs);
  - canary episode visible via `/api/memory` RAM list; `transcripts_persisted=false`, `episodes_storage="ram_memory_only"`, `tts_output_persisted=false`;
  - canary absent from `memory.sqlite3`, `-wal`, `-shm`; SQLite tables are `facts`, `sessions`, `memory_embeddings`, `sqlite_sequence` — no episodes/transcript table;
  - canary/reply text absent from appended and full logs (`backend.log`, stderr/stdout, `llama_server.log`);
  - REST `/api/tts` returned WAV in HTTP; no audio files or new runtime files written to `%HIKASHA_HOME%/data`, `logs`, `tmp`.
- Embedding-specific privacy: `embedding_e2e_test.py` recorded an episode-only canary sentence (`zqxqcanary91...`), verified it visible in RAM episode API (`canary_in_ram=True`) while absent from SQLite DB/WAL/SHM bytes; persisted `memory_embeddings` rows are only `memory_kind='fact'`, no episode rows. Episodes and their embeddings never touch SQLite or disk.
- Persistence note: facts and extracted structured memories persist with a short `evidence` snippet from the source sentence and 384-dim vectors; raw transcripts remain RAM-only. Logs never include query/memory text (debug endpoint exposes last retrieval only in memory via REST, viewer-checked, not logged).
- Final DB hygiene: viewer-scoped and full clears tested; after all audits DB has 0 facts/sessions/embedding rows, WAL checkpointed/truncated and VACUUMed (49,152 bytes DB + 24,576 bytes pre-v2 backup). `PRAGMA secure_delete=ON` retained.

---

## 13. 120-Scenario Retrieval Benchmark Results

**Status: PASS** — raw JSON: `docs/HS_EMBED_BENCHMARK_RESULTS.json`

Dataset: `tests/data/memory_benchmark_dataset.json` generated reproducibly by `tests/build_memory_benchmark_dataset.py`: 72 synthetic memories (facts + episodes across viewers Alex/Sam/Mia, self memories `scope=self`, public event) and 120 scenarios across 15 categories × 8: exact_fact, semantic_paraphrase, short_followup, pronoun_reference, old_episodic, recent_conversation, hika_autobiographical, preference_changes, contradictory_facts, ongoing_activities, unrelated_similar_words, two_viewers_overlapping, multi_session, over_weeks, unknown_answer.

Harness `tests/embedding_retrieval_benchmark.py` builds a fresh schema-v2 DB with the same embedding settings as runtime and evaluates lexical-only vs hybrid with the same dataset. The lexical column uses the preserved legacy selector **with viewer/scope filtering** (viewer filtering must be identical to compare leakage fairly; pre-change code had no viewer identity and would leak across users).

| Metric (104 answerable + 16 empty scenarios) | Lexical baseline (viewer-scoped) | Hybrid (hs-embed-1 + BM25) |
|---|---:|---:|
| Precision@1 | 0.0000 | **1.0000** |
| Precision@3 | 0.0385 | **0.3846** |
| Recall@5 | 0.1683 | **0.9359** |
| Recall@10 | 0.1683 | **0.9359** |
| MRR | 0.0697 | **1.0000** |
| Relevant hit rate | 0.2019 | **1.0000** |
| Irrelevant injection rate (all scenarios) | 0.1083 (22 refs) | **0.0083 (1 ref)** |
| Cross-viewer leakage rate (refs) | 0.0 (0) | **0.0 (0)** |
| Empty-result correctness (16 scenarios) | 0.0 (16 false memories) | **1.0 (0 false)** |
| Latency mean / p50 / p95 | 0.137 / 0.129 / 0.173 ms | **4.903 / 4.630 / 6.528 ms** |
| Query embedding mean | — | **4.115 ms** |

Hybrid per-category highlights: P@1 = 1.0 in all 13 answerable categories; empty correctness 1.0 in both unknown_answer and unrelated_similar_words; recall@5 1.0 for exact_fact, short_followup, pronoun_reference, recent_conversation, hika_autobiographical, contradictory_facts, over_weeks; 0.9375 old_episodic/preference_changes/two_viewers_overlapping; 0.875 multi_session; 0.7917 ongoing_activities; 0.6875 semantic_paraphrase.

Interpretation and honest caveats:
- **P@3 0.3846** is capped by the ranking design: a relevant fact/episode pair (same fact exists both as structured fact and as episode where it was learned) often yields only one relevant ref in top-3, and precision@3 is `|top3 ∩ relevant| / 3`; MRR/hit rate are 1.0 because the first selected item was always relevant.
- **Recall@5 <1 (0.9359)** occurs where both a fact and its equivalent episode are marked relevant but the conservative relative cutoff selects only one. This is deliberate precision-first behavior; no scenario missed the first relevant memory (MRR 1.0).
- Only 1 irrelevant injection in 120 scenarios (sc104 `What happened at work with Alex's boss?` selects Alex's boss episode plus the structured boss fact; the dataset expects only the episode). The boss fact is factually relevant, but it is counted as an irrelevant ref under the episodic-intent labeling; documented as a known precision limitation.
- 512-token default truncation did not affect benchmark texts (all short); long-memory 8192-token behavior verified separately at model layer.

---

## 14. Performance, Resource & Concurrency Audit

**Status: PASS** ? raw JSON: `docs/HS_EMBED_PERF_RESULTS.json` (`tests/embedding_performance_audit.py`, final run after the memory-module refactor)

Environment: Intel Core 5 210H (8C/12T), 16 GB RAM, Windows 11, RTX 4050 Laptop 6 GB, Python 3.12.16, ONNX Runtime 1.32.0, CPU threads 2 intra / 1 inter, 1 worker, batch 8. Earlier runs on the same host were ~2? slower during background Windows activity (query mean 6.3 ms, 111 docs/s); the latest run was back near the fast baseline. Both passed with 0 failures/timeouts.

| Measurement | Final run (`HS_EMBED_PERF_RESULTS.json`) |
|---|---:|
| Model load wall / ONNX load / warmup | 1.175 s / 1.171 s / 0.004 s (live startup markers 1.17?2.57 s) |
| Process RSS before ? after load (delta) | 45.8 ? 289.4 MB (**+243.6 MB**) |
| Peak RSS during 200-doc burst | 299.4 MB |
| GPU memory before / after load / during burst / after | 4827 / 4827 / 4827 / 4827 MiB (**?0**) |
| `torch` imported by embedding process | false |
| Query latency (120 realistic queries, 10 warmup) mean / p50 / p95 / p99 / max | **3.547 / 3.537 / 4.052 / 4.303 / 4.321 ms** |
| 200-memory background indexing: wall / throughput / accepted/completed | **0.786 s / 254.6 docs/s / 200/200** |
| Index job latency mean / p95 / max (queue wait included) | 430 / 758 / 785 ms |
| Process CPU avg during burst (2 threads) | 167.9% (~1.7 cores) |
| System CPU avg during burst (12 logical CPUs) | 21.4% |
| Queries under paced background indexing: count / timeouts / queue-full / failures | 281 / 0 / 0 / 0 |
| Query latency during indexing: mean / p50 / p95 / p99 / max | 4.208 / 3.994 / 5.769 / 7.984 / 8.793 ms |
| ConversationMemory concurrent writers/readers: write/read errors | 0 / 0 |
| Hybrid reads during concurrency: count / modes / mean / p95 / max | 50 / hybrid 50 / 6.332 / 10.791 / 14.454 ms |
| Final embedding coverage (active facts current / missing / stale) | 62 / 0 / 0 |
| Total embedding stats in test service: submitted/completed/failed/queue_full | 73/73/0/0 |
| Worker shutdown wall | 0.026 s (bounded by 5 s config) |
| Live backend `/health`: idle p95 ? during separate synthetic index stress p95 ? after p95 | 20.4 ? 16.3 ? 19.7 ms (0 errors, 12 samples during 0.8 s burst) |
| Live backend RSS before ? after / GPU before ? after | 4744.5 ? 4744.6 MB / 4827 ? 4827 MiB |
| Live backend embedding stats before vs after stress | unchanged (separate service used by script) |

Notes:
- Live backend working set varied (1319?4903 MB) due to OS working-set trimming/restarts across the session; within each run it was unchanged across the local stress. The embedding test process added **~244 MB RSS** over a 46 MB baseline.
- CPU usage is bounded to 2 ONNX threads (+ small worker/py overhead), ~1.7?2.0 cores peak; system-wide CPU stayed ~19?21% during the synthetic burst. The live backend stayed responsive and served `/health` with 0 errors while the separate embedding process was saturated. Concurrent chat + async indexing inside the backend is covered by E2E/latency metrics (query embedding 4?20 ms warm) and the ConversationMemory concurrency test.
- GPU memory stability is also supported by code/unit checks: embedding modules never import torch/CUDA or load CUDA providers; `nvidia-smi` variation across runs (4667?4923 MiB at idle) comes from the OS/desktop/GPU apps, and load/index/query deltas within each run are exactly 0.0 MiB.
- `EMBEDDING_MAX_TOKENS=512` default keeps CPU indexing latency low; an 8,010-token document at the 8192 limit took ~18.7 s CPU in an ad-hoc probe, so extreme documents are intentionally bounded and asynchronous (query latency unaffected; index timeout 30 s).

### 14.1 VRAM growth investigation & automatic GPU memory management

**Status: PASS** ? root cause reproduced, automatic fix implemented and verified live.

**Observed symptom (before fix):** with the previous code, PyTorch's CUDA caching allocator deliberately never called `torch.cuda.empty_cache()` after TTS/ASR (`tts.py`/`asr.py` notes said the bounded allocator cache was kept for speed). Live probe over a mixed conversation (typed turns + one realtime voice turn):

| Point | process allocated | process reserved | cache gap | device used / free |
|---|---:|---:|---:|---:|
| After startup/clear | 1902 MB | 2188 MB | 286 MB | 5162 / 979 MiB |
| After 10 typed turns | 1918 MB | 2216 MB | 298 MB | 5228 / 913 MiB |
| After 1 voice turn | 1918 MB | **2366 MB** | **448 MB** | 5380 / 761 MiB |

Reserved memory stepped upward (`2188 ? 2216 ? 2366 MB`) on variable-length TTS/ASR peaks and never came back down; allocated live tensors/weights stayed flat (`1902 ? 1918 MB`), proving the growth was cached/freed temporary blocks, not a live-tensor leak. On a 6 GB card with Windows desktop + llama-server using the rest of VRAM, repeated long/short voice turns can keep ratcheting the reserved pool toward paging/OOM. `llama-server` runs in its own process with a fixed 3072 context and did not show per-turn growth.

**Automatic fix (`backend/gpu_memory.py` + hooks):**
- New policy module (lazy torch import, thread-safe, exception-safe, not armed until `AppServices` configures it so CPU-only/VAD startup and hermetic tests never initialize CUDA):
  - trim (`gc.collect()` + `torch.cuda.empty_cache()`) when `reserved - allocated >= GPU_CACHE_TRIM_THRESHOLD_MB` (default 384 MB), or when `free < GPU_LOW_FREE_MB` (default 800 MB) and gap ? 64 MB;
  - critical `free < GPU_CRITICAL_FREE_MB` (default 350 MB) bypasses the debounce;
  - 3 s debounce (`GPU_TRIM_MIN_INTERVAL_S`) avoids per-sentence allocator churn, except `turn_end`/`periodic` maintenance may trim immediately when over the gap threshold;
  - `GPU_MEMORY_TRIM_ENABLED=1` by default; no manual clearing required.
- Hooks: `pre_tts`/`tts_end` in `TTSService.synthesize`, `pre_asr`/`asr_end` after releasing ASR GPU input/output references, non-blocking `turn_end` in the reply pipeline, startup/model-load trims, and an automatic 30 s async guard loop (`GPU_MEMORY_GUARD_INTERVAL_S`, `_gpu_memory_guard_loop`, cancelled on shutdown).
- Diagnostics: `/health.gpu.cache_manager` exposes config + `{trims, skips, failures, last_trim_reason, last_trim_at, last_freed_mb, total_freed_mb, last_* counters}`; every effective trim logs `[GPUMemory] auto-trim reason=... freed=...MB reserved=before->after...`.

**Verification:**
- `tests/gpu_memory_test.py` ? **15 PASS** using a fake CUDA object: within-budget skip, gap threshold trim, debounce, turn-end bypass, critical bypass, low-free trigger, disable/force, empty_cache failure containment, busy-lock skip, no-CUDA skip, and lazy import/unconfigured guard.
- `tests/vram_stability_test.py --confirm-clear` (live, 3 long typed turns + 5 realtime voice turns): **8/8 PASS**:
  - baseline reserved 2188 MB ? max/final **2216 MB** (+28 MB, far below +256 allowance); allocated 1894 ? **1910 MB** max (no tensor leak); cache gap max **314 MB** (< 384 threshold); free VRAM min/final **929 MB**;
  - automatic trims 3 ? **8**, total freed **760 MB** (?152 MB per voice turn at `asr_end`), 62 debounced/within-budget skips, **0 failures**; voice ASR 214?232 ms, TTS audio succeeded every turn;
  - reserved stayed completely flat across voice3?voice5 after trimming (previously it stayed at the raised peak).
- Real-mode E2E (`memory_real_mode_e2e_test.py`) also confirms `/health.gpu.cache_manager` active with 0 failures and bounded reserved memory during live typed+voice turns.
- Note: base steady-state usage on this 6 GB laptop remains ~5.1?5.2 GiB while the Windows desktop + backend + llama-server are resident (free ~930?990 MiB); the fix prevents the backend's reserved pool from creeping upward and automatically reclaims cache when free VRAM drops below 800 MiB. Closing unrelated GPU apps remains the only way to raise base headroom further.

---

## 15. Failure & Recovery Matrix

**Status: PASS** — `tests/embedding_recovery_test.py` (30 PASS) + worker unit checks

| Scenario | Tested behavior | Status |
|---|---|---|
| Missing ONNX/tokenizer/config artifacts | `check_artifacts` lists each missing file; service logs clear error; `EMBEDDING_REQUIRED=0` → loads false, memory uses lexical; `EMBEDDING_REQUIRED=1` → `EmbeddingModelError` | PASS |
| Corrupted ONNX file | SHA-256 mismatch reported; service refuses to load; no crash | PASS |
| Missing tokenizer specifically | Reported clearly in problems list | PASS |
| ONNX Runtime initialization failure | Simulated `InferenceSession` exception → graceful not-loaded + load_error, memory still lexical | PASS |
| CPUExecutionProvider unavailable | Provider list without CPU → `EmbeddingModelError` mentions CPUExecutionProvider requirement | PASS |
| Empty/whitespace query / empty memory | Empty query returns explicit empty context/meta without waiting on embeddings; empty text memory rejected; empty DB safe | PASS |
| Query timeout | Stub worker delay 0.25 s vs 40 ms timeout → `embed_query` returns None in 0 ms, `timeouts` counter increments; memory with timeout stub → `mode=lexical_fallback`, `query_embedding_ok=false`, lexical result correct | PASS |
| Queue full | Bounded queue accepts 2, rejects 3rd (`queue_full` increments); original facts still persisted; reopen + reindex repairs missing embeddings | PASS |
| Worker shutdown / interrupted jobs | Close with pending queue rejects/completes bounded; shutdown 0.03–0.06 s; reopen reindexes missing | PASS |
| Invalid memory ID callback | Callback for non-existent fact handled safely → counted stale, no crash/corruption | PASS |
| Invalid stored dimension/bytes & model revision mismatch | Ignored on load (`ignored_stored_vectors`), counted missing, retrieval lexical-fallback safe then hybrid after reindex; explicit `reindex(force=True)` replaces | PASS |
| Failed vector write (DB closed) | Callback catches error (`failed≥1`), fact still exists after restart | PASS |
| DB locked during memory write | `BEGIN EXCLUSIVE` + 80 ms busy timeout → write returns `{ok:false}` cleanly in <3 s, no partial write/history row; after unlock retry succeeds | PASS |
| Migration failure | Injected backup failure leaves original v1 DB schema/data untouched (`user_version=0`, old value intact) | PASS |
| Interrupted download | `.part` with 5,000 bytes → HTTP Range `bytes=5000-`, SHA-256 verified; connection drop mid-stream retried with Range and completed; corrupted payload → `EmbeddingModelError`, target not promoted | PASS |
| Model attached during active memory (mid-session) | Existing ConversationMemory with failed service → `set_embedding_service(real_svc)` + reindex → 1 fact indexed, hybrid mode restored, data intact | PASS |
| Empty/very long memory | Empty/whitespace text rejected; 8,010-token text embedded safely with configured truncation | PASS |
| Model init during active live chat/TTS turn | Not explicitly forced as a live fault injection during a TTS turn; equivalent in-process recovery tested; live model loaded once at startup | NOT TESTED |
| DB completely unavailable / read-only volume / permission denied | Locked-DB path tested; file-level permission/removal not simulated | NOT TESTED |

---

## 16. Live End-to-End & Restart Persistence Tests

**Status: PASS** — `tests/embedding_e2e_test.py` (26/26 prepare + 24/24 verify)

Flow: fresh backend (schema v2, backup present, clean DB, embeddings loaded CPU-only) → WS turns as isolated viewers `embedtest_alex` / `embedtest_sam` → backend restart via `start_backend.ps1` → verify phase → cleanup.

**Prepare (26/26 PASS):**
- Startup/info: embeddings loaded (`CPUExecutionProvider`, ONNX Runtime, 384-dim, pinned revision, artifact_verified, providers `[AzureExecutionProvider, CPUExecutionProvider]` with no CUDA), `/api/info` device cpu / precision `int8 ONNX (CPU)`, memory schema v2 privacy flags; pre-v2 backup exists; DB tables correct.
- Live Alex turns: fact/activity extraction (`Their name is Alex.`, job, favorite ramen, Minecraft drawbridge activity), Hika self memory (`scope=self` `Hikasha baked cinnamon cookies...`), taco episode; async flush `active=6 current=6 missing=0 stale=0`; `memory_embeddings` rows=6 all model/rev/dim/hash/normalized valid; episode-only canary visible in RAM episodes but absent from SQLite; follow-up `"What topping should I add to it?"` selected taco fact + TTS audio; retrieval-debug API returned mode hybrid, query normalization, candidate scores/rejection reasons/latency (`q_ms=18.3`, total 18.7 ms, 5 candidates).
- Sam turn: name + mansion fact indexed; `active=8 current=8`.
- Semantic paraphrase: Alex `"Which video game world am I constructing?"` selected Alex's Minecraft episode/castle text (`facts=0, episodes=1` because RAM episode held the same info) and not Sam's glass walls; Sam's query selected Sam's mansion fact/episode, not Alex's castle.
- Unknown/favorite mismatch: `"What is the capital of France?"` and `"What is my favorite superhero?"` both selected `[]` (`memory_facts=0, memory_episodes=0`), with explicit rejected candidates reason `favorite_attribute_mismatch` for the favorite query.
- Self query `"What did you bake this afternoon?"`: `memory_self_facts=1`, selected `fact:5` (self cookies) + episode:2; reply produced.

**Verify (24/24 PASS after restart):**
- Fresh process confirmation (uptime ~1.8 s, new llama start time), embeddings loaded CPU-only, schema v2.
- Persistence: active=8, embedded_current=8, missing=0, stale=0; **episodes=0** and `episodes_total=0` after restart (RAM-only proven); summary viewer isolation Alex facts=6 (5 viewer + 1 self), Sam facts=3 (2 viewer + 1 self) with no cross-viewer content.
- Semantic paraphrase after restart: selected `fact:4` (Minecraft drawbridge) and `fact:2` (job) from persisted vectors, no re-embedding; query embed 4–7 ms.
- Correction `"Actually my name is Jordan."`: history links old ID 1 (Alex, inactive, superseded_by=9) → new ID 9 (Jordan, active, supersedes_id=1); both embedding rows exist with pinned model metadata and different hashes; summary exposes only active Jordan; `what's my name?` replied `"Your name is Jordan — of course I remember!..."` with `fact:9` selected, old name not injected.
- REST reindex: force=false `facts_indexed=0, facts_skipped=6, episodes_skipped=2, failed=0`; force=true `facts_indexed=6, episodes_indexed=2, failed=0`, status active=8 current=8; semantic recall still correct.
- Isolation after restart + correction: Sam query selected only Sam's mansion; debug for `local` viewer returned `{"available": false}`.
- Realtime voice turn (`user_turn_1.wav` via WebSocket): `asr_ms=256.1`, `llm_ms=271.8`, `tts_audio_ms=3040.0`, audio_bytes=145,920, `memory_retrieval_mode=hybrid`, `memory_facts=1`, `memory_episodes=0`, `q_ms=11.47`, `tts_errors=0`.
- Final service stats: queries 6, index_jobs 6, failures 0, timeouts 0, queue_full 0, pending 0, avg_query 4.6 ms; embedding load time unchanged during verify (no reload).
- Cleanup: viewer-scoped clears leave only the shared self fact temporarily; full clear yields facts=0, episodes=0, embedding_rows=0.

### 16.1 Real conversational mode (desktop flow, default `local` viewer)

**Status: PASS** — `tests/memory_real_mode_e2e_test.py --confirm-clear` (14/14 write + 10/10 verify) + `vram_stability_test.py` (8/8).

This verifies persistent memory in the exact connection style the Electron companion uses, not only with explicit test viewer ids:
- Plain `ws://127.0.0.1:8765/ws/chat` (no `?viewer_id=`), followed by the desktop `start` config `{barge_in:true, voice:"hikasha", language:"en", thinking:false}`; viewer resolves to `local` in both WS and `/api/memory`.
- Write phase: 4 typed turns + 1 realtime voice turn created 6 persisted facts (name, job, favorite ramen, Minecraft castle activity, piano activity, Hikasha self cookies) and 5 RAM episodes; summary showed `scopes=[('hikasha','self'),('local','viewer')]`, embeddings `6/6` facts + `5/5` episodes current, SQLite rows=6 all valid fact vectors with pinned model/revision/dim/normalized, no episodes table/rows. Fresh default sessions recalled Minecraft semantically (`sel=['fact:4','fact:2','episode:2']`) and name deterministically (`direct_recall=True`, reply `Your name is Alex — of course I remember!`).
- Restart + verify phase: fresh process (uptime 1.3 s) loaded the same 6 facts with `active=6 current=6 missing=0 stale=0` and **no re-embedding**; RAM episodes cleared to 0; SQLite still had only the 6 fact embedding rows. Fresh default sessions after restart recalled Minecraft (`sel=['fact:4','fact:2']`, `q_ms=7.2`), answered name deterministically (`sel=['fact:1']`), recalled Hikasha's self memory (`self_facts=1`, `sel=['fact:5']`), and completed a voice turn in hybrid mode (`asr_ms=223.8`, `tts_ms=4240`, `tts_errors=0`, automatic GPU trim `asr_end` freed 152 MB). Cleanup cleared runtime memory to 0 facts/episodes/rows.
- Note: in one post-restart paraphrase turn the 1.5B Luna model produced an off-topic refusal-sounding reply even though retrieval metrics/debug showed the correct memories were injected; this is a model-generation limitation, not a memory persistence/retrieval failure (see §19).

---

## 17. Regression Suite Results

**Status: PASS**

| Suite | Type | Result |
|---|---|---|
| `tests/conversation_quality_test.py` | Hermetic | **119 PASS / 0 FAIL** |
| `tests/memory_unit_test.py` | Hermetic | **32 PASS / 0 FAIL** |
| `tests/streaming_pipeline_test.py` | Hermetic | **43 PASS / 0 FAIL** |
| `tests/vad_gate_test.py` | Hermetic | **15 PASS / 0 FAIL** |
| `tests/embedding_unit_test.py` | Hermetic model/numerics/worker | **45 PASS / 0 FAIL** |
| `tests/memory_embedding_test.py` | Hermetic memory integration | **41 PASS / 0 FAIL** |
| `tests/embedding_recovery_test.py` | Failure/recovery | **30 PASS / 0 FAIL** |
| `tests/gpu_memory_test.py` | Hermetic GPU auto-trim policy | **15 PASS / 0 FAIL** |
| `tests/conversation_memory_test.py` | Hermetic conversation memory/extraction/topics/retention | **26 PASS / 0 FAIL** |
| `tests/embedding_idle_test.py` | Real-model idle RAM unload/lazy reload | **11 PASS / 0 FAIL** |
| `tests/single_load_audit_test.py` | Live single-load (fresh log) | **18/18 PASS** (embedding load markers counted once; CPU/provider/dim checks; load durations unchanged; 3 WS sessions; typed+voice turns; REST chat/TTS/voices reload) |
| `tests/precision_check.py` | Live policy check | **Precision policy: OK** (8 PASS: ASR int8 CUDA, TTS bf16 unquantized, Luna Q8_0, VAD CPU-only shared, voices prewarmed, memory persistent/injected) |
| `tests/privacy_audit_test.py` | Live privacy | **12/12 PASS** |
| `tests/latency_audit_test.py` | Live transport/pipeline | **9/9 PASS** (health p95 3.2 ms, WS ping p95 0.18 ms, typed/voice turns + audio accounting + coalescing) |
| `tests/ws_control_test.py` | Live control plane | **All control-plane checks passed** (expected errors only: invalid_json, invalid_voice, unknown_message_type) |
| `tests/ws_e2e_test.py` | Live WS E2E | **0 errors**; 6 turns (voice/typed/barge-in) metrics report `memory_retrieval_mode=hybrid`, query embedding 21–76 ms under full pipeline |
| `tests/memory_e2e_test.py --confirm-clear` | Live memory E2E | **13/13 PASS** (all recalls correct in fresh sessions; memory cleared) |
| `tests/embedding_e2e_test.py` | Live semantic E2E | **26/26 + 24/24 PASS** (rerun after refactor) |
| `tests/memory_real_mode_e2e_test.py --confirm-clear` | Live desktop-flow memory E2E (default WS viewer, restart) | **14/14 write + 10/10 verify PASS** |
| `tests/vram_stability_test.py --confirm-clear` | Live VRAM growth/trim audit | **8/8 PASS** |
| `hikasha-frontend` `npm test` | Node test runner | **48/48 PASS** |
| `hikasha-frontend` `npm run lint` | ESLint | **clean** |
| `hikasha-frontend` `npm run build` | Vite | **built successfully** |
| `tests/vad_cpu_benchmark.py` | CPU-only VAD benchmark | NOT TESTED in this pass (unrelated to embedding changes; earlier recorded result RTF 0.5079 in `docs/AUDIT_REPORT.md`) |
| `tests/long_conversation_test.py` | Long conversation harness | NOT TESTED in this pass (multi-turn live quality/VRAM sweep not rerun after integrations) |
| `tests/brain_chat.py` | Brain-only harness | NOT TESTED in this pass |

---

## 18. API, Frontend & Configuration Changes

**Status: PASS**

- Config (`backend/config.py` / `.env.example`): `EMBEDDING_ENABLED=1`, `EMBEDDING_REQUIRED=0`, `EMBEDDING_MODEL_DIR=<runtime>/models/embeddings/hs-embed-1`, `EMBEDDING_INTRA_THREADS=2`, `EMBEDDING_INTER_THREADS=1`, `EMBEDDING_BATCH_SIZE=8`, `EMBEDDING_MAX_CONCURRENT=1`, `EMBEDDING_QUEUE_SIZE=64`, `EMBEDDING_TIMEOUT_MS=5000`, `EMBEDDING_INDEX_TIMEOUT_MS=30000`, `EMBEDDING_SHUTDOWN_TIMEOUT_MS=5000`, `EMBEDDING_MAX_TOKENS=512` (model supports 8192), `EMBEDDING_AUTO_INDEX=1`, `EMBEDDING_HYBRID_ENABLED=1`, `EMBEDDING_SEMANTIC_WEIGHT=0.65`, `EMBEDDING_LEXICAL_WEIGHT=0.35`, `EMBEDDING_RECENCY_HALF_LIFE_DAYS=21`, `EMBEDDING_MIN_SIMILARITY=0.40`, `EMBEDDING_MIN_HYBRID_SCORE=0.30`, `EMBEDDING_RELATIVE_SCORE_CUTOFF=0.89`.
- GPU memory auto-maintenance config: `GPU_MEMORY_TRIM_ENABLED=1`, `GPU_CACHE_TRIM_THRESHOLD_MB=384`, `GPU_LOW_FREE_MB=800`, `GPU_CRITICAL_FREE_MB=350`, `GPU_TRIM_MIN_INTERVAL_S=3.0`, `GPU_MEMORY_GUARD_INTERVAL_S=30` (≤0 disables the periodic guard loop). All automatic; no manual VRAM clearing required.
- REST additions/changes (documented in `docs/BACKEND_API.md`):
  - `GET /api/memory?viewer_id=&recent_episodes=` — scoped summary + embedding metadata/coverage.
  - `POST /api/memory/clear?viewer_id=` — scoped clear; no param clears all (legacy).
  - `POST /api/memory/reindex?force=&viewer_id=` — explicit re-embed; 503 with load_error when embeddings unavailable.
  - `GET /api/memory/history?viewer_id=&key=` — active/superseded versions.
  - `GET /api/memory/retrieval-debug?viewer_id=` — last retrieval candidates/scores/rejections/latency for that viewer only.
  - `GET /health` adds `components.embeddings` (loaded, provider, model/revision/dim, max tokens, threads, queue/batch/timeouts, artifact_verified, stats), memory `schema_version`/embedding status, and `gpu.cache_manager` (auto-trim config/stats: trims, skips, failures, freed MB, last reason); `GET /api/info` adds `models.embeddings` (cpu, int8 ONNX (CPU), loaded, revised fields) and updated memory metadata.
- WebSocket: `?viewer_id=` query, `start`/`config` accept `viewer_id`, session scoping, metrics add `memory_ids`, `memory_self_facts`, `memory_retrieval_mode`, `memory_query_embedding_ms`, `memory_retrieval_latency_ms`; `ready`/protocol v1 events unchanged; existing clients remain compatible.
- Frontend: memory sheet summary displays `hs-embed-1 (CPU, 384-dim) · N/M facts indexed` or lexical fallback notice; fact rows show `· semantic` when embedded. No breaking UI changes; tests/lint/build pass.
- Docs updated: `README.md`, `docs/BACKEND_API.md`, `docs/BENCHMARKS.md`, `docs/AUDIT_REPORT.md`, `docs/HS_EMBED_BASELINE.md` addendum, this report.

---

## 19. Known Limitations, Blocked & NOT TESTED

**Status: documented honestly**

Limitations:
- **Multilingual precision is not uniform.** 8-language related>unrelated sanity passed, but ko/zh shared-entity unrelated pairs scored 0.972/0.946 (related 0.994/0.976); thresholds were tuned on English and memory text is mostly English persona context. Do not market as uniform multilingual retrieval quality.
- **Negation/contradiction similarity is high** (0.870–0.910 cosine). Corrections rely on extraction polarity handling + versioned deactivation, not on embedding distance alone.
- **Conservative recall trade-off:** fact+episode duplicates and multi-fact queries often select only the top item (Recall@5 0.9359, P@3 0.3846) while P@1/MRR/empty correctness are perfect. Episodic “what happened” query can include the matching structured fact as an extra ref (1/120 scenarios).
- **LLM reply fidelity:** the 1.5B model sometimes gives a generic/fallback reply (e.g., “Sorry, I didn't quite catch that…”) or doesn't echo an injected self-memory verbatim even though retrieval metrics/debug prove the correct memory was injected; deterministic `direct_recall` answers (name/job/favorite/boss etc.) remained exact. This is model-bound, not an embedding failure; live reply-level quality was not systematically scored.
- **Default truncation 512 tokens** keeps CPU latency low; long memories beyond that are truncated at embedding time (configurable up to model’s 8192 limit; 8,010-token probe took ~18.7 s CPU background time).
- **Host-load variance:** CPU benchmark latency varied ~2× between runs (query p50 3.5 vs 6.1 ms; indexing 260 vs 111 docs/s) depending on background Windows activity; both passed with 0 timeouts/failures.
- **Working-set reporting:** Windows trimmed the idle backend working set between runs (1.3–4.9 GB); embedding-specific RSS was measured in a fresh process (+243.8 MB, peak 299.7 MB). GPU telemetry comes from `nvidia-smi` (WDDM hides per-process VRAM usage; delta across embedding load/index/query was 0 MiB).
- **Live concurrent GPU pipeline + embedding saturation:** E2E/live turns exercised hybrid query embedding alongside LLM/TTS (query 4–20 ms warm), and synthetic 2-thread stress ran while the live backend stayed responsive; a combined simultaneous live turn + artificial CPU saturation soak was not run.
- **VRAM base footprint & guards:** on the 6 GB RTX 4050 with the desktop + backend + llama-server resident, steady camera-ready state is ~5.1–5.2 GiB used (~930–990 MiB free); the automatic guard keeps the backend's PyTorch reserved pool from creeping upward and trims when free < 800 MB, but cannot free llama-server/desktop memory — close other GPU-heavy apps for more headroom. Automatic trimming happens inside TTS/ASR locks or the periodic guard; it is policy-tested with a fake CUDA object and live stability-tested over 8 turns; longer multi-hour soak not tested.
- **LLM reply generation quirks:** logs occasionally show `Luna streaming attempt 1 produced no committable sentence(s); retrying`, and in a few live turns the 1.5B model replied off-topic (e.g. "mind wandered", a privacy-refusal-style line) even though retrieval metrics/debug proved the correct memories were injected and direct recall answered deterministically. No backend ERROR/Traceback was present in final logs; this is bounded by the existing cleanup/retry/fallback pipeline and small model.

Blocked:
- None for the requested scope. `pytest`/`sentence-transformers`/`uv pip` are not installed in the runtime venv; tests were implemented as standalone Python scripts using `onnxruntime` + `tokenizers` + `numpy`, matching project convention.

NOT TESTED in this pass:
- `tests/long_conversation_test.py` and `tests/brain_chat.py` (not rerun after integration; existing model/quality stack unchanged).
- `tests/vad_cpu_benchmark.py` (unchanged VAD code; baseline numbers remain in `docs/AUDIT_REPORT.md`).
- Model-init failure injected during an active live TTS/LLM turn (in-process attachment/recovery and startup failure paths tested).
- DB file removed/read-only/permission-denied (locked-DB path tested).
- Multi-hour continuous voice conversation VRAM soak (8-turn live mixed audit passed; periodic guard loop runs every 30 s).
- Frontend Electron UI manual visual check of the new memory-sheet semantic status line (JS tests/lint/build pass; string generated from verified API shape).

---

## 20. Final Verdict & Reproduce

**Final verdict: PASS** (tested scope), with the limitations in §19 documented and no FAIL/BLOCKED items in executed checks.

Reproduce (backend stopped; runtime home defaults to `C:\Users\hikasha\HikashaAI`):

```powershell
$py = 'C:\Users\hikasha\HikashaAI\venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'

# 1. Model artifacts (explicit offline downloader, verifies size + SHA-256)
& $py D:\Hikasha\scripts\download_embedding_model.py

# 2. Hermetic suites (no backend)
foreach ($t in 'conversation_quality_test.py','memory_unit_test.py','streaming_pipeline_test.py','vad_gate_test.py','embedding_unit_test.py','memory_embedding_test.py','embedding_recovery_test.py','gpu_memory_test.py') {
  & $py "D:\Hikasha\tests\$t"
}

# 3. Retrieval benchmark + CPU performance/resource audit
& $py D:\Hikasha\tests\embedding_retrieval_benchmark.py --out D:\Hikasha\docs\HS_EMBED_BENCHMARK_RESULTS.json
& $py D:\Hikasha\tests\embedding_performance_audit.py

# 3b. Live VRAM stability audit (backend + CUDA running; clears memory)
& $py D:\Hikasha\tests\vram_stability_test.py --confirm-clear

# 3c. Real desktop-flow memory persistence across restart (clears memory)
& $py D:\Hikasha\tests\memory_real_mode_e2e_test.py --phase write --confirm-clear
#   restart backend, then:
& $py D:\Hikasha\tests\memory_real_mode_e2e_test.py --phase verify --confirm-clear

# 4. Live E2E with backend restart
powershell -NoProfile -ExecutionPolicy Bypass -File D:\Hikasha\scripts\start_backend.ps1 -TimeoutSeconds 220
& $py D:\Hikasha\tests\embedding_e2e_test.py --phase prepare
powershell -NoProfile -ExecutionPolicy Bypass -File D:\Hikasha\scripts\start_backend.ps1 -TimeoutSeconds 220
& $py D:\Hikasha\tests\embedding_e2e_test.py --phase verify

# 5. Baseline live audits on a fresh backend (run single_load first)
powershell -NoProfile -ExecutionPolicy Bypass -File D:\Hikasha\scripts\start_backend.ps1 -TimeoutSeconds 220
& $py D:\Hikasha\tests\single_load_audit_test.py
& $py D:\Hikasha\tests\precision_check.py
& $py D:\Hikasha\tests\privacy_audit_test.py
& $py D:\Hikasha\tests\latency_audit_test.py
& $py D:\Hikasha\tests\ws_control_test.py
& $py D:\Hikasha\tests\ws_e2e_test.py
& $py D:\Hikasha\tests\memory_e2e_test.py --confirm-clear

# 6. Frontend
Push-Location D:\Hikasha\hikasha-frontend
npm.cmd test; npm.cmd run lint; npm.cmd run build
Pop-Location

# 7. Stop cleanly
powershell -NoProfile -ExecutionPolicy Bypass -File D:\Hikasha\scripts\stop_backend.ps1
```

Final workspace/runtime state: backend stopped; ports 8080/8081/8765/9223 closed; no `llama-server` process; runtime memory DB schema v2 with 0 facts/0 sessions/0 embedding rows (49,152 bytes) plus pre-migration backup `memory.sqlite3.pre_v2.20261220-154041.bak` (24,576 bytes); model artifacts verified in `models\embeddings\hs-embed-1`; new tests/docs in `D:\Hikasha\tests` and `D:\Hikasha\docs`.


---

## 21. Follow-up Pass (2026-12-21) ? Conversation Memory, RAM Auto-Free, Cleanup

**Status: PASS**

Triggered by a real 19-turn user session (default desktop flow, `local` viewer) where only 3 facts (two of them from a question ?Do I like cats??) were persisted and the memory panel appeared mostly empty after restart. Root causes found and fixed one at a time, each verified by hermetic tests plus live local backend interaction.

### 21.1 Extraction & conversation memory fixes
- **Question clauses are no longer mined as facts:** `extract_fact_candidates` splits utterances into declarative sentences, skips questions (`?`, leading auxiliaries/wh-words, recall-question patterns) and still allows declarative statements/adjoined reminders; ?Do I like cats? ? I like cats more than dogs.? now stores only the declarative preference. Mixed turns (?What's my name? My name is Alex and I work??) still extract new facts.
- **Natural phrasing coverage:** preference regexes accept ?I think I feel ??, ?I also/usually/really ? enjoy/like/love/prefer/hate??, ?I'm really into ??, ?I'm a big fan of ??; coordinated first-person clauses split correctly; events allow adjectives (?I have a big presentation at work next week? ? event with `event_at`), goals cover ?I'm planning a hiking trip??, ?I want to build??, and people/pets extract ?my sister Elena??, ?my best friend Marcus?, ??adopted a tiny kitten named Nori?. Preferences normalize ?my friends? ? ?their friends?.
- **Raw transcript privacy preserved:** auto-extracted facts no longer store the raw user sentence as `evidence` (derived tag instead), and raw episodes stay RAM-only. `privacy_audit_test.py` 12/12 PASS after changes (canary absent from SQLite/WAL/SHM and logs).
- **Persistent conversation topics (automatic):** `backend/memory/store_topics.py` maintains one compact summary per session (`category='topic'`, key `topic:session:<id>`, e.g. `Earlier conversation topics included: cats, fps, open, world, ?`). It is **derived only from extracted structured fact values** (so arbitrary transcript canaries cannot leak into SQLite), updated in place (no version bloat), embedded via hs-embed-1 into `memory_embeddings`, survives restarts/RAM episode eviction, and is pruned automatically beyond `MEMORY_MAX_TOPIC_MEMORIES=200` per viewer along with its embedding rows. Memory panel shows these as `conversation topic` entries.
- **Retrieval intent fixes:** short complete questions no longer blindly append previous history to the embedding query (?What games do I enjoy?? after a pets question now searches itself, not cats); preference/interest queries boost preference facts, suppress the ?game developer? lexical trap and keep relevant preferences past the relative cutoff; auto topic summaries require a stronger match unless the user asks about earlier conversation. E2E follow-up context still works for deictic fragments (?What topping should I add to it??).
- **Deterministic direct recall expanded:** ?what did we talk about?? answers from persisted topic summary; ?what games do I enjoy??/movies/books/music/food queries return matching positive preferences (excluding favorites unless asked); ?what do I want to build in Minecraft?? answers from goal facts; ?what do you know about my pets?? lists pet facts. Question-only turns no longer create topic summaries.
- **Live long-conversation validation (local backend, desktop WS protocol, 20 turns + restart):** 16-turn typed conversation with natural phrasing produced **23 active persisted facts** (name, location, job, self memory, 3 preference facts incl. FPS/cats/open-world, retro platformers, sci-fi books, horror movies, quiet cafes/loud parties, activities, favorite food, people Elena/Marcus, cat Nori, presentation event, hiking goal, cabin goal, and a topic summary), all **23/23 embedded current**, 15 RAM episodes embedded; after real backend restart: 23 facts/topic/embeddings persisted with 0 missing/stale, episodes=0, and deterministic replies: games ? ?You like the open world mixed with the action genre; you like the FPS; you like retro platformers??, build ? ?Your goal is to build a cozy cabin in Minecraft??, pets ? ?your cat is named Nori?, talk ? topic summary, name ? Alex. The test conversation was rolled back from the user's DB backup afterwards, preserving the user's original 3 memories.

### 21.2 Automatic embedding-model RAM release (disk ? RAM on demand)
- Root cause of permanent RAM use: ONNX embedder (~244 MB RSS) stayed resident forever after startup.
- `EmbeddingService` now unloads the model from RAM after `EMBEDDING_IDLE_UNLOAD_SECONDS` (default **180 s**, 0 disables) while `loaded/available` stay true and model files remain on disk; next `embed_query`, background `submit_index` batch or direct `embed_batch` transparently reloads (~1 s warm disk; no hash re-verification on reload after verified startup). Worker threads/queue stay bounded; shutdown stops the idle monitor. `/health.components.embeddings` and `/api/info.models.embeddings` expose `model_resident`, `idle_unloaded`, `idle_unload_seconds`, `idle_unloads`, `idle_reloads`, `last_idle_unload_at`, `last_reload_at` while keeping `execution_provider: CPUExecutionProvider`, `loaded: true`, `artifact_verified: true`.
- **Verification:** `tests/embedding_idle_test.py` **11 PASS** (real model, 1 s idle): RSS `40.3 ? 284.8 MB` after load ? **71.7 MB** after idle unload (?213.1 MB), embedder object freed, service stays available; next query auto-reloads in **972 ms** and returns unit vector; direct `embed_batch` also auto-reloads; close clean in 0.03 s. Live backend with `EMBEDDING_IDLE_UNLOAD_SECONDS=20`: idle-unloaded state observed and next memory query reloaded in ~968 ms (`q_ms=968.44`), reply/retrieval correct, 0 failures; backend RSS reflected the ~208 MB reload. Persisted fact embedding vectors remain disk-backed in SQLite (`memory_embeddings`).
- **Cleanup:** removed unused imports/locals across memory modules, `asr.py`, `brain.py`, `session/core.py`, `session/pipeline.py`, `tts.py`; fixed missing `Optional` typing import in `lexical.py` found by Ruff F821; no unreferenced backend modules remained; removed `.ruff_cache`, `__pycache__` folders and temporary test logs; frontend memory label shows `conversation topic`.
- **Final regression (2026-12-21 after all changes):** hermetic 119/32/43/15 + 45/41/30 + GPU policy 15 + conversation memory 26 + embedding idle 11 PASS; live single-load 18/18, precision OK, privacy 12/12, latency 9/9, control-plane pass, ws_e2e 0 errors, memory_e2e 13/13, embedding E2E 26/26 + 24/24, real-mode memory E2E 14/14 + 10/10, VRAM stability 8/8; frontend 48/48 + lint + build; benchmark P@1 1.0/MRR 1.0/Recall@5 0.9359/empty 16/16/leakage 0 (latest latency 4.784/4.521/6.518 ms, query embed 4.011 ms); perf audit latest: load 1.177 s, RSS +243.8 MB, GPU ?0, query mean 3.65 ms/p95 4.33, 260 docs/s burst, 280 queries under indexing 0 failures/queue-full/timeouts. Runtime DB restored to the user's original 3 memories (integrity ok), backend stopped, ports closed, no llama-server process.

---

## 22. Follow-up Pass 2 (2026-12-21) ? Hika brain swap, runtime model controls, TTS quality

- Brain replaced with **Llama-3.2-1B-Instruct Q8_0** (`bartowski/Llama-3.2-1B-Instruct-GGUF`, verified cached file SHA-256 `432f310a...f0c3`), old Luna GGUF removed.
- Persona/style rebuilt as **Hika** (lowercase playful teasing best friend; creator/audience/hometown identity; dynamic 5-example selection; best-of-3 candidate scoring; display keeps emojis/lowercase, speech cleanup in TTS sanitizer; no forced question/tail).
- Core identity facts seeded for default `local` viewer (4 new profile facts: name/location/developer/companion) and embedded with hs-embed-1: final DB 7 active facts (3 original + 4 core), 7/7 embeddings current, integrity ok. Removed the `I'm <word>` name-extraction bug (`I'm serious.` no longer overwrites `profile:name`). Deterministic identity direct-recall branches added (creator/audience/hometown).
- Runtime model controls: `GET /api/models`, `POST /api/models/load`, `POST /api/models/unload` + Electron IPC + Models card Load/Unload UI; busy guard 409; live model-controls E2E 31/31 PASS. Embeddings unload/load and idle auto-unload still pass (`embedding_idle_test` PASS, memory/hermetic suites PASS).
- TTS quality: gain 1.0, temp 0.8/topk 40/speaking_rate 5.0, sentence coalescing (320 chars), streaming silence smoother (480 ms cap, 80 ms lead, 160 ms tail, fades, soft limiter). ASR round-trip word-perfect on 5/5 generated probes; live WS audio clean (no clipping, max pause ?0.6 s).
- Final runtime state: backend stopped; original user memories preserved plus 4 core identity facts.

---

## 23. Follow-up Pass 3 (2026-12-22) - active-conversation embedding memory + tagged plain-ASCII Hika

- **In-call hybrid recall verified:** a live WS session with 4 natural statements ("I'm building a treehouse with my dad this weekend, it's gonna have a rope ladder", "my favorite snack lately is honey toast", "work has been really busy this week and I'm pretty tired", "I'm trying to learn the piano too, practicing every evening") followed by 4 recall questions answered correctly from the hybrid lexical + `hs-embed-1` path: treehouse (`episode:1` + fact), honey toast (`favorite` fact), piano (`activity` fact), dad (`episode:1` + facts). `memory_retrieval_mode=hybrid`, `direct_recall=true`, retrieval-debug lists embedding+lexical candidates with `sem`/`lex`/`score`.
- **Extraction/direct recall:** "I'm trying to learn/play ..." now extracts an `activity` fact; the direct-recall `What am I learning/practicing/trying...` branch ranks activities by query overlap; trivial greeting/filler turns are not stored as episodes; vague "Someone remember what." returns a `clarify` hint instead of fabricating; episode/fact fallback uses embedding+lexical similarity; identity direct recall (name/creator/audience/hometown) kept. Runtime DB final: original 3 user facts + 4 seeded core identity facts = 7 active facts, 7/7 embeddings current.
- **Hika reply layer (supersedes §22 style notes):** every reply carries one `[tag]` from 11 canonical moods driving TTS expression + avatar emotion; display text is plain ASCII (no emojis/emoticons/kaomoji); concise talkative/leading persona; 48-entry tagged plain-ASCII style bank; best-of-4 candidate draws with heuristic scoring + targeted retry + plain-ASCII mood fallbacks; Llama hash-embedding model itself is unchanged and still CPU-only/idle-unloading (all embedding unit/idle/memory suites PASS).

---

## 24. Follow-up Pass 4 (2026-12-22) - role grounding, longer live history, negation-aware empathy (embedding memory unchanged)

- Embedding stack and hybrid retrieval are unchanged: in-call 4-statement probe again answered treehouse (episode+fact), honey toast (favorite), piano (activity) and dad (episode) correctly on the final build, `memory_retrieval_mode=hybrid`, 7/7 embeddings current.
- Conversation-layer changes that affect prompts around memory: persona + a late `Who is who` system note (Hika = I, Hikasha = you), memory-note header now says "he is the person you are talking to, so use 'you/your' for him", and the live history window is now 16 messages / 3600 chars plus a 12-line bridge labelled `Hikasha (the user)` / `Hika (you)`. Memory notes remain inserted after history and before the grounding note; `memory_embedding_test` updated for the grounding note index and PASS.
- No changes to extraction persistence, embeddings, idle unload, or runtime DB contents (final DB: original 3 user facts + 4 core identity facts = 7 active facts, 7 embeddings, integrity ok).

