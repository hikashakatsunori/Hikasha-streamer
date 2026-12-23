# hs-embed-1 Integration — Baseline Report (Phase 0)

> **Historical Phase 0 baseline (2026-12-20).** Kept for the memory/embedding
> integration record only. The current brain is Qwen3.5-4B base Q4_K_M,
> TTS is 8-bit weight-only, the streaming/Just Chatting features are removed,
> and memory notes are appended to the current user turn (with core identity
> excluded and Hika's own self facts separated). See `docs/BACKEND_API.md` and
> `docs/BENCHMARKS.md` for current architecture and numbers.

**Date:** 2026-12-20  
**Scope:** Read-only baseline before any hs-embed-1 embedding integration changes.  
**Project root:** `D:\Hikasha`  
**Runtime home:** `C:\Users\hikasha\HikashaAI`

## 1. Existing architecture (verified in current code)

- **Entry point:** `backend/main.py` → `backend/api/app.py` (`create_app`, lifespan) → `AppServices.startup()`.
- **Startup order (`backend/services.py`):**
  1. CPU-only FireRedVAD Stream-VAD engine (loaded once).
  2. SQLite conversation memory (`ConversationMemory.initialize`).
  3. Voice reference preparation + batch FireRedVAD validation.
  4. Luna brain prewarm, VoXtream3 TTS load/offload, Audio8-ASR load, llama-server start.
- **WebSocket:** `/ws/chat` in `backend/api/routes_ws.py`; generates a random 10-hex `session_id` per connection and creates `CallSession`. There is no viewer/user identity field in WS or REST APIs.
- **REST:** `/health`, `/api/info`, `/api/chat`, `/api/tts`, `/api/memory`, `/api/memory/clear`, `/api/voices/reload`, `/api/shutdown`. CORS is open (`allow_origins=["*"]`) on a `127.0.0.1` server.
- **Conversation pipeline:** `CallSession` (`backend/session/core.py`, `controls.py`, `pipeline.py`) → VAD/ASR or typed text → `ReplyPipelineMixin._run_reply`.
  - Calls `ConversationMemory.build_context()` then `direct_recall()`.
  - Direct recall hits bypass the LLM.
  - Otherwise `LunaBrain.generate()` builds prompt = persona system prompt + 8 few-shot pairs + trimmed history + memory system note + user text.
  - Streaming reply → sentence cleanup → VoXtream3 TTS → WS events/binary PCM.
  - After a completed turn: `_append_history()` then `memory.record_turn()`.
- **Memory package (`backend/memory/`):**
  - `store.py`: `ConversationMemory`; SQLite facts + RAM-only episodes + session counters.
  - `extract.py`: conservative regex fact extraction from `user_text` only (`profile`, `preference`, `favorite`, `person`, `pet`, `explicit`, `event`).
  - `recall.py`: fact/episode selection, deterministic `direct_recall`, `build_context` with 1500-char budget.
  - `text.py`, `constants.py`: normalization/tokenization/pronouns/recall regexes/stopwords.
- **LLM prompt construction (`backend/brain/brain.py`):** `_trim_history` keeps ≤12 messages and ≤4200 chars; memory context is injected as a `system` message after trimmed history, before current user text. Memory facts are third-person lines; episodes are `Earlier (...) they told you: "..."`; footer includes up to 2 generated Q/A examples and privacy/pronoun instructions.
- **Frontend memory UI (`hikasha-frontend/src/companion.js`):** lists facts (`category`, `text`) and recent RAM episodes (`user_text`, `assistant_text`) from `/api/memory`; supports refresh and Clear all only.
- **Audio pipeline:** mic 16 kHz PCM → frontend `VoiceGate`/`bargeGate` → WS → CPU FireRedVAD → CUDA Audio8-ASR → pipeline → CUDA VoXtream3 TTS → WS PCM → `PcmPlayer`. VAD CPU-only; ASR int8 weight-only CUDA; TTS bfloat16 16-bit CUDA; Luna Q8_0 llama-server CUDA; embeddings not present yet.
- **Livestream/chat integration:** BotRix widget is embedded in the separate chat panel (`chat.html` / `src/chat.js`); it is display-only and is not connected to backend memory or conversation pipeline.

## 2. Current SQLite schema (`%HIKASHA_HOME%\data\memory\memory.sqlite3`)

```sql
facts(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  key TEXT NOT NULL, category TEXT NOT NULL,
  text TEXT NOT NULL, value TEXT NOT NULL,
  confidence REAL NOT NULL DEFAULT 0.85,
  source_session TEXT, source_turn TEXT,
  created_at REAL NOT NULL, updated_at REAL NOT NULL,
  active INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX idx_facts_active ON facts(active, key);

sessions(
  session_id TEXT PRIMARY KEY,
  started_at REAL NOT NULL, updated_at REAL NOT NULL,
  turn_count INTEGER NOT NULL DEFAULT 0
);
```

- `PRAGMA secure_delete=ON`, `journal_mode=WAL`, `synchronous=NORMAL`.
- No `viewer_id`, embedding table, schema version, fact history/version table, importance, event time, or evidence field.
- `_episodes` live only in Python RAM (≤2000; cleared on restart); transcripts are not persisted by design.

## 3. Existing working functionality (baseline verified)

- Backend startup, single model load, WebSocket voice/typed turns, streaming LLM→TTS, barge-in/interrupt, reset/stop, memory clear.
- Deterministic direct recall for stored profile facts / RAM episodes.
- Rule-based fact extraction for covered patterns; same-session episode exclusion; 45-day prompt filter for events.
- Privacy design: facts in SQLite, transcripts/episodes RAM-only, TTS in memory/HTTP only, logs redacted.
- Existing audit caveats from the memory audit remain (global single-user memory, no viewer IDs, singleton overwrite, retrieval threshold/prompt budget issues, no self-memory). These were **not** changed in this phase.

## 4. Existing test baseline (run before any changes)

Hermetic backend tests (Python `C:\Users\hikasha\HikashaAI\venv\Scripts\python.exe`):

| Test | Exit | Result |
|---|---:|---|
| `tests/conversation_quality_test.py` | 0 | **119 PASS / 0 FAIL** |
| `tests/memory_unit_test.py` | 0 | **32 PASS / 0 FAIL** |
| `tests/streaming_pipeline_test.py` | 0 | **43 PASS / 0 FAIL** |
| `tests/vad_gate_test.py` | 0 | **15 PASS / 0 FAIL** |

Frontend (`hikasha-frontend`):

| Command | Exit | Result |
|---|---:|---|
| `npm test` | 0 | **48/48 PASS** |
| `npm run lint` | 0 | **clean** |

Live backend audits (`start_backend.ps1`, ready in 89.5 s on baseline run):

| Test | Exit | Result |
|---|---:|---|
| `tests/single_load_audit_test.py` | 0 | **16/16 PASS** |
| `tests/precision_check.py` | 0 | **Precision policy: OK** (8 PASS checks) |
| `tests/privacy_audit_test.py` | 0 | **12/12 PASS** |
| `tests/latency_audit_test.py` | 0 | **9/9 PASS** |
| `tests/ws_control_test.py` | 0 | **All control-plane checks passed** |
| `tests/ws_e2e_test.py` | 0 | **0 errors** |
| `tests/memory_e2e_test.py --confirm-clear` | 0 | **13/13 PASS**, memory cleared |

Raw baseline logs are stored in `C:\Users\hikasha\HikashaAI\tmp\baseline_*.log`.

## 5. GPU/CPU execution configuration (baseline)

- FireRedVAD: CPU-only (`use_gpu=False`; `cuda_initialized_by_vad=False`).
- Audio8-ASR: CUDA, TorchAO `int8_weight_only`, 177 linear layers 8-bit weights, bf16 compute.
- VoXtream3: CUDA, bfloat16 16-bit, not quantized (217 weight tensors bf16); prompt encoders offloaded to CPU.
- Luna: llama-server CUDA, Q8_0 GGUF, context 3072, single slot.
- **Embeddings: none yet.** Environment already has `onnxruntime==1.32.0` (CPU build; `onnxruntime-gpu` NOT installed), `tokenizers==0.22.2`, `transformers==4.57.6`, `huggingface-hub==0.36.2`, `numpy==2.2.6`, `torch==2.8.0+cu128`; `sentence-transformers` and `pytest` are not installed.

## 6. Model repository reconnaissance (`hindsight-ai/hs-embed-1`)

- HF model id: `hindsight-ai/hs-embed-1`
- Pinned revision: `241c31fa81801ed1fedc5370a008b89d8ccba025` (latest commit at audit time: “Point the FP32 note at the fp32 tag”, 2026-11-25; previous release commit `3164caa4db95a03faac8a327f914f7c8f42d2f98`).
- License: MIT; base model `hotchpotch/bekko-embedding-v1-a25m`; ModernBERT architecture (`hidden_size=384`, 7 layers, `max_position_embeddings=8192`).
- Pooling config: `pooling_mode_mean_tokens: true`, no CLS/max/weighted/last-token pooling.
- Similarity: cosine; no query/document prompts (`config_sentence_transformers.json` prompts are empty).
- Tokenizer: `tokenizer.json` (34,363,286 bytes), `tokenizer_config.json` (`max_length=8192`, right padding/truncation).
- Official CPU ONNX artifact: `onnx/model.onnx` (152,245,964 bytes, LFS sha256 `ad880bb19889113774d139ca02c20d4eeda936ebefb3e0d647492b20968ce432` per repo tree).
- Files deliberately excluded: `model.safetensors` (FP16 GPU weights), `assets/*.png`, README.

## 7. Potential regression risks

- Startup time increase / model load failure blocking backend readiness if embedding init is synchronous or raises; embedding load should be isolated and configurable.
- GPU VRAM must not increase: verify `onnxruntime` uses `CPUExecutionProvider` only and no CUDA provider/package exists.
- CPU contention with real-time ASR/LLM/TTS: thread counts, bounded worker queue, timeouts and prewarm required.
- Memory DB migration must preserve existing facts/sessions and keep `transcripts_persisted=false`, `episodes_storage="ram_memory_only"`, `tts_output_persisted=false`.
- Existing direct recall and prompt budget behavior must remain intact when embeddings are disabled or unavailable.
- Frontend memory UI must remain compatible and must not expose cross-viewer memories.

---

## 8. Post-integration addendum (2026-12-20, final)

This file remains the historical **Phase 0 baseline before edits**. The
integration is complete and audited in **`docs/HS_EMBED_AUDIT.md`**; raw results
are in `docs/HS_EMBED_BENCHMARK_RESULTS.json` and `docs/HS_EMBED_PERF_RESULTS.json`.

Summary of changes versus this baseline:
- Added pinned `hs-embed-1` CPU ONNX embedder/worker (`embedding_model.py`,
  `embeddings.py`), download/reindex scripts, config/env, health/info status.
- Memory DB migrated to **schema v2** with pre-migration backup, viewer/scope
  isolation, versioned corrections, event freshness, and `memory_embeddings`;
  episodes + episode embeddings remain RAM-only.
- Hybrid retrieval (semantic 0.65 + BM25 0.35 + structured priors/gates) with
  lexical fallback; direct recall and prompt placement preserved.
- New REST endpoints: `/api/memory/reindex`, `/api/memory/history`,
  `/api/memory/retrieval-debug`; viewer-scoped `/api/memory` and clear; WS
  `viewer_id`; frontend memory sheet semantic status.
- Final verification: hermetic 119/32/43/15 + new 45/41/30 + GPU policy 15 PASS;
  live single-load 18/18, precision OK, privacy 12/12, latency 9/9,
  control-plane pass, ws_e2e 0 errors, memory_e2e 13/13, embedding E2E 26/26 +
  24/24, real desktop-flow memory E2E 14/14 + 10/10, VRAM stability 8/8;
  frontend 48/48 + lint + build; hybrid benchmark P@1 1.0 / MRR 1.0 /
  Recall@5 0.9359 / empty correctness 16/16 / cross-viewer leakage 0; CPU-only
  with 0 MiB VRAM added. Automatic GPU cache trimming keeps reserved VRAM flat
  (2188→2216 MB max across 8 mixed turns, 0 failures). Memory modules were
  split into focused files (largest ~543 lines) with public imports unchanged.
  Runtime left clean (schema v2, 0 facts/sessions/embeddings, WAL checkpointed)
  and backend stopped gracefully; ports closed.
- **2026-12-21 follow-up:** natural extraction fixes, automatic persistent
  conversation topic summaries (derived from structured facts only), direct
  recall for topics/preferences/goals/pets, automatic ONNX embedder idle RAM
  unload + lazy reload (`EMBEDDING_IDLE_UNLOAD_SECONDS=180`, RSS −213 MB),
  dead-code/import cleanup and another full live regression pass. See
  `docs/HS_EMBED_AUDIT.md` §21. User's original runtime memory DB (3 memories)
  was restored from backup after live tests; backend stopped, ports closed.
