# Hika Companion - Audit Report

**Last updated:** 2026-12-23
**Hardware:** Intel Core 5 210H (8C/12T), 16 GB RAM, NVIDIA RTX 4050 Laptop
GPU (6 GB, driver 621.47), Windows 11.
**Runtime:** Python 3.12 venv at `C:\Users\hikasha\HikashaAI\venv` (PyTorch
2.8.0+cu128), llama.cpp CUDA build `b13412`, project root `D:\Hikasha`,
runtime home `C:\Users\hikasha\HikashaAI`.

This report reflects the current companion-focused codebase. Earlier
Luna-1.5B/1B and Just Chatting / YouTube Go Live / TTS tag-modulation passes
are superseded; those features and their code/tests/docs were removed.

---

## 1. Executive summary

| Area | Result | Evidence |
|---|---|---|
| Brain | **PASS** | `unsloth/Qwen3.5-4B-GGUF` (`Qwen3.5-4B-Q4_K_M.gguf`, 2.74 GB) served by llama-server on `127.0.0.1:8080`. Selected from 10 local 2B-4B candidates after raw benchmarking plus an integrated conversation comparison; the base 4B was warmer, more coherent, answered questions better and kept Hikasha/Hika roles straight vs the shorter RpRMax 4B, at ~1 s LLM/turn. |
| Persona / identity / UI | **PASS** | Rewritten Hika persona: young woman, warm, cute, a little silly/ditzy but not stupid, simple everyday English, answers questions first, leads when Hikasha is stuck, never invents shared memories or fake pets/jobs/family. Prompt/memory no longer inject "Your name is Hikasha" notes. Panel/brand/caption/preview labels now say **Hika** (assistant) instead of Hikasha (user). |
| Memory | **PASS** | Core identity facts excluded from prompt notes (kept for direct recall); user facts rendered as attributed first-person quotes (`Hikasha said: "My favorite snack is ..."`) under an explicit "about HIM, not about you" header; Hika has persistent self facts (`self:core:*`); episodes are selective (meaningful personal facts/events/plans only, small talk and meta chatter skipped); low-value chatter facts extracted previously (e.g. goal "talk") are filtered and cleaned up; embeddings (`hs-embed-1` CPU INT8 ONNX) stay resident by default and coverage is 12/12 current on the clean DB. Direct recall answers both Hikasha and Hika memories. |
| TTS 8-bit | **PASS** | VoXtream3 quantized with TorchAO `int8_weight_only` (`TTS_QUANT=int8` default; `fp8` optional; `none` opts out): 221 linear weights at 8-bit, bf16 compute (MoG `proj_mus` kept bf16 because it reads its weight raw). Process GPU allocation dropped from ~1900 MB to ~1500 MB; warmup succeeds; 3.2 s sample: peak 0.307, RMS 0.069, no clipping, ~0.7 s synthesis. |
| Precision policy | **PASS** | `tests/precision_check.py`: **Precision policy: OK**. Brain Q4_K_M GGUF; TTS int8 weight-only 8-bit (221 layers); ASR int8 weight-only 8-bit (177 layers); FireRedVAD CPU-only; embeddings hs-embed-1 INT8 ONNX loaded/current/resident on CPU. |
| Removed streaming features | **PASS** | YouTube Go Live/RTMP/FFmpeg, stream key storage, stream-safe scene, chat extraction, Just Chatting audience mode, idle chatter and TTS tag modulation are removed from backend, Electron main/preload/renderers, tests and docs. The floating BotRix chat window remains as a display-only chat reader. |
| Prompt/latency | **PASS** | One static leading system message + raw history with hysteresis + per-turn memory/situation/retry tail. Base 4B latency audit: typed turn `assistant_final` 1163.8 ms (server llm 880.8 ms), first binary TTS +0.90 ms transport overhead; voice turn estimated 2402 ms to first audio including 400 ms endpoint. Base 60-turn live run: avg turn metric 1263.8 ms, median 1194.8 ms, 3 fallbacks, 8 retries, 0 duplicates, 0 repeated closing questions. |
| TTS model unload/reload | **PASS** | `TTSService._extract_generator` resets CUDAGraphed wrappers and clears heavy generator attributes on unload. `model_controls_e2e_test.py` 31/31 with base model + quantized TTS; after unload/load all, process allocated ~1530 MB (no TTS leak). |
| Hermetic backend tests | **PASS** | `conversation_quality_test.py`, `streaming_pipeline_test.py`, `memory_unit_test.py`, `conversation_memory_test.py`, `memory_embedding_test.py`, `embedding_unit_test.py`, `embedding_idle_test.py`, `embedding_recovery_test.py`, `vad_gate_test.py`, `gpu_memory_test.py` all PASS. |
| Live backend checks | **PASS** | `precision_check.py` OK; `single_load_audit_test.py` 18/18; `privacy_audit_test.py` 12/12; `latency_audit_test.py` 9/9; `ws_control_test.py` passed; `ws_e2e_test.py` 0 errors; `model_controls_e2e_test.py` 31/31; `long_conversation_test.py --mode ws --turns 60 --clear-memory` clean. |
| Frontend | **PASS** | `node --test tests/` 58/58, `npm run lint` clean, `npm run build` succeeds. Tests cover Hika UI naming, 8-bit voice model card, removed streaming UI/files, barge-in off default, floating chat, transcript guards, helper modules. |
| Runtime state | **PASS** | Clean memory DB restored and pruned: 12 active facts (4 core identity for direct recall, 3 preserved user preferences, 5 core Hika self facts), 12 current embeddings, 0 episodes, only `memory.sqlite3` in the memory dir. Old/broken model downloads (`qwen-3.5-4b-rprmax`, bench dir) removed. Backend and llama-server stopped; ports 8765/8080 closed. |

---

## 2. Changes in this pass

### 2.1 TTS 8-bit quantization
- Added `TTS_QUANT` (`int8` default, `fp8` optional, `none` opts out) in
  `backend/config.py` and TorchAO weight-only quantization in `backend/tts.py`
  for `generator.model` and `generator.mimi`.
- Skips `proj_mus` (MoG sampler reads `weight` raw and reshapes; AQTs only
  support same-shape/-1 views). Initial bug caused warmup failure; fixed with a
  custom `filter_fn` that also retains the `nn.Linear` check.
- Status `/health.components.tts` and `/api/info` report `quantized`,
  `quantization`, `quantized_linear_layers=221`, `weight_bits=8`, dtype
  `int8 weight-only (8-bit weights, bf16 compute)`.
- `tests/precision_check.py` updated to require TTS 8-bit and embedding
  loaded/current/resident.

### 2.2 Persona, role grounding and UI naming
- `config/persona.md` / `DEFAULT_PERSONA_PROMPT`: Hika is a young woman and
  Hikasha's closest friend; warm, cute, slightly silly/ditzy but not stupid;
  simple everyday English; 1-3 short sentences; answers questions first; leads
  the conversation when Hikasha is stuck; never repeats questions; does not
  make up shared memories ("that time we...") or fake pets/jobs/family; a few
  simple likes/self details. Removed the embedded example dialogue because the
  model copied it verbatim.
- `_situation_directive` in `backend/brain/brain.py` adds cache-friendly
  nudges: answer Hikasha's question first; when he says "you go first"/"share
  your thoughts", Hika talks first; when he is stuck/low-content, Hika leads
  with a rotated everyday topic; when he complains about repetition, apologize
  and say something different.
- Reply gates (`backend/brain/fallbacks.py`): reject role swaps, assistant
  boilerplate, self-pity/no-friends breaks (including "feel lonely" only for
  first-person; empathy for the user is allowed), invented shared memories,
  fake pets/jobs/family, repeated questions (same/near-same question in the
  last 8 replies), near-duplicate whole replies, recycled substantial
  sentences, and repeated distinctive content bigrams across the last 10
  replies unless Hikasha's message is about that topic.
- Fallback pools updated with varied conversation-leading lines and apology
  lines; generic "what's on your mind?" not used as fallback.
- UI labels switched from Hikasha to **Hika** for the assistant in
  `companion.html`, `index.html`, `src/companion.js`, `src/hikasha-overlay.js`
  and tray/window labels in `electron/main.js`; preview text uses "Hey, I'm
  Hika"; voice model card shows int8 8-bit weights.

### 2.3 Memory system overhaul
- Fixed identity confusion: old seeded core facts used second-person text
  ("Your name is Hikasha.") inside memory notes addressed to Hika. Core facts
  are now third-person canonical, excluded from prompt notes
  (`_allowed_facts_locked`), and remain available to direct recall.
- Viewer facts in prompt notes are rendered as attributed quotes:
  `Hikasha told you these things about himself. They are about HIM, not about
  you (Hika)` followed by `- Hikasha said: "My favorite snack is ..."`.
- Hika self memories use explicit Hika subjects (`Hika baked cinnamon cookies
  yesterday.`) under `Your own recorded memories (you are Hika, not Hikasha)`;
  legacy "Hikasha ..." self text is normalized for prompt display.
- Extraction filters: `_is_low_value_fact` blocks trivial goals ("I want to
  talk" -> no goal "talk"), transient cooking/reading/etc activities from
  durable facts, and bad preferences. Startup cleanup deactivates old
  low-value facts from existing DBs.
- Selective episodic memory: `_is_memoryworthy_episode` stores only personal
  facts, events/plans, feelings, stories or fact-bearing turns; skips
  greetings/filler/questions/meta chatter/empty conversation and duplicate
  texts. The 9-turn memory probe stored 1 episode for 9 turns; the user's log
  scenario no longer fills memory with every exchange.
- Seeded persistent Hika self facts (rainy days, sweet snacks, cats, favorite
  food ramen, clumsy in the kitchen) and added direct recall for Hika's own
  memories: "what did you bake?", "what do you like?", "what is your favorite
  food?".
- Direct recall now also handles "do you remember what I do for work?" and
  activity questions properly (removed "play" from query stopwords).
- Self-memory scope in hybrid recall now triggers only for genuine
  self-reference questions, not every message containing "you" (previously
  "you good" injected Hika's baked-cookies fact).
- Embedding model stays resident by default
  (`EMBEDDING_IDLE_UNLOAD_SECONDS=0`) so retrieval never goes lexical-only.
- Cleaned the test-contaminated runtime DB back to the preserved user prefs
  plus core identity/self facts and pruned inactive rows/orphan embeddings.

### 2.4 Model switch
- Downloaded `unsloth/Qwen3.5-4B-GGUF` Q4_K_M (2.74 GB) and compared the same
  scripted conversation with seed 42 against the RpRMax 4B: base 4B gave
  warmer, longer, more coherent and better-grounded replies, answered
  questions directly, respected role grounding with memory quotes, and showed
  continuity without the RpRMax oddity/terseness. It is ~1 s/turn raw LLM (vs
  ~0.5 s) and remains responsive with 8-bit TTS/ASR on the 6 GB GPU.
- Updated `backend/config.py` to `unsloth/Qwen3.5-4B-GGUF` /
  `Qwen3.5-4B-Q4_K_M.gguf` / `qwen-3.5-4b-base`, plus services/brain/prompts/
  scripts/frontend/docs/precision check. Moved selected weights to
  `C:\Users\hikasha\HikashaAI\models\qwen-3.5-4b-base\Qwen3.5-4B-Q4_K_M.gguf`;
  removed old RpRMax model dir and bench downloads.

---

## 3. Final verification details

### 3.1 Hermetic backend tests
All PASS: `conversation_quality_test.py`, `streaming_pipeline_test.py`,
`memory_unit_test.py`, `conversation_memory_test.py`,
`memory_embedding_test.py`, `embedding_unit_test.py`,
`embedding_idle_test.py`, `embedding_recovery_test.py`, `vad_gate_test.py`,
`gpu_memory_test.py`.

New checks include: TTS quantization config aliases, embedding resident
default, self-pity/empathy guard, invented shared memory/persona guard,
repeated question detection, low-value goal/transient activity rejection,
small-talk episode gating, core identity excluded from prompt but direct recall
works, Hika self memory recall, and "what do you like?" direct recall.

### 3.2 Live backend audits
- **Precision:** OK (Qwen3.5-4B base Q4_K_M; TTS int8 weight-only 221 layers;
  ASR int8 177 layers; VAD CPU-only; embeddings resident/current; memory
  persistent).
- **Single-load:** 18/18 checks passed on a fresh backend (one startup
  sequence, one llama-server, no reloads on traffic, VAD CPU-only, embeddings
  CPU-only).
- **Privacy:** 12/12 passed after updating the canary turn to a
  memory-worthy personal sentence (so it is stored as a RAM-only episode and
  verified absent from SQLite/logs; TTS returned in memory; no runtime files).
- **Latency:** 9/9 passed. REST `/health` p95 3.04 ms, `/api/info` p95 2.52 ms,
  WS ping p95 0.29 ms, connect->ready 26.1 ms, transport overhead +0.90 ms;
  typed turn send->`assistant_final` 1163.8 ms (server llm 880.8 ms), first
  TTS binary 1352.5 ms; voice turn ASR 678.5 ms + LLM 885.5 ms + TTS first
  frame 373.7 ms = 2402 ms estimated voice-to-first-audio incl. 400 ms
  endpoint.
- **WS control / e2e:** control-plane checks passed; e2e session 0 errors;
  barge-in opt-in cancellation and new-turn audio verified.
- **Model controls:** 31/31 passed; unload/load all leaves all models loaded;
  TTS reloads quantized with 221 int8 layers; GPU process allocated ~1530 MB
  (vs ~3300 MB with the old unload leak).
- **Long conversation (60 turns, base Q4_K_M):** avg turn metric 1263.8 ms,
  median 1194.8 ms, summary elapsed 75.8 s, wall 198.5 s including TTS pacing,
  fallbacks 3, retries 8, exact/near duplicates 0/0, repeated closing
  questions 0, multi-question 5, unique sentences 186/187, mean overlap 1.32.
- **Memory probe:** 9 turns stored 1 episode and 2 viewer facts + topic
  summary; embeddings 19/19 current, resident true; direct recall answered
  favorite snack (mango sticky rice), learning piano, Hika's likes (cats;
  sweet snacks) and Hika's baked cookies correctly.
- **Empty-conversation probe (user-log scenario):** base model produces
  varied cute/ordinary stories when asked to lead, no "what's on your mind?"
  loop, no role swap, question turns are answered; 0 rejections in the final
  17-turn run.
- **Clean runtime DB:** 12 active facts (3 prefs + 4 core identity + 5 Hika
  self facts), 12/12 embeddings current, 0 episodes, only `memory.sqlite3`
  present; backend/llama-server stopped, ports closed.

### 3.3 Frontend
- `node --test tests/`: 58 pass, 0 fail.
- `npm run lint`: clean.
- `npm run build`: built `index.html`, `companion.html`, `chat.html` and
  chunks successfully.

---

## 4. Runtime notes / limitations

- **VRAM headroom:** 4B Q4_K_M (2.74 GB) + 8-bit VoXtream3 + 8-bit Audio8
  leave more headroom after TTS quantization (process GPU allocation ~1.5 GB;
  ~0.9 GB free at startup in recent runs). Streaming TTS is used when free
  VRAM is >=320 MB; otherwise the turn waits for the full reply before TTS.
- **Model variance:** the base 4B is warmer and more consistent but still
  occasionally generic, quirky, or invents small fictional details about
  herself; guards, retries and deterministic recall bound the damage. It is
  also slower than RpRMax (~1.26 s avg turn metric vs 0.67 s), a deliberate
  trade for better conversation quality.
- **Historical memory docs:** `docs/HS_EMBED_AUDIT.md` and
  `docs/HS_EMBED_BASELINE.md` are annotated as historical snapshots; current
  prompt/model/memory details are in `docs/BACKEND_API.md`,
  `docs/BENCHMARKS.md` and `docs/CONVERSATION_CONSISTENCY.md`.
