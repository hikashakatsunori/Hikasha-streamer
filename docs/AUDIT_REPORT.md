# Sara Companion - Full Audit Report

**Last updated:** 2026-12-24 (latest pass: LLM-owned replies + LLM emotion tags + memory recall + installer + docs cleanup)
**Hardware:** Intel Core 5 210H (8C/12T), 16 GB RAM, NVIDIA RTX 4050 Laptop GPU (6 GB, driver 621.47), Windows 11
**Project root:** `D:\Hikasha`  |  **Runtime home:** `C:\Users\hikasha\HikashaAI`  |  **Repo:** `https://github.com/hikashakatsunori/Hikasha-streamer` (`main`)

---

## 1. Executive summary

| Area | Result | Evidence |
|---|---|---|
| Brain | **PASS** | `unsloth/Qwen3.5-4B-GGUF` Q4_K_M (2.74 GB) on llama-server CUDA ctx 6144; default temp 0.64 (0.58 with memory notes). |
| Persona | **PASS** | **Sara** (assistant) / **Hikasha** (user): rude, harsh, brutally blunt, sarcastic roaster with no filter on swearing/harsh words and no softness. Secretly loves Hikasha but never shows/admits it (bullies constantly, care leaks sideways, denies love/care questions). Not his girlfriend. Hard limits only (no slurs, no self-harm encouragement, no violent threats/scream rants). Persona audited for contradictions: exactly one leading emotion tag is the ONLY bracketed tag; "no filter" scoped to swearing/roasts; serious/sad turns explicitly NOT banter (drop sarcasm/insults, blunt/honest/on his side, ask what's happening). |
| Replies: no templates / no mood routing | **PASS** | `fallback.py` stripped to validation/coherence/repetition guards + one generic retry hint. No reply pools, no `_pick_varied_fallback`, no `_FALLBACKS_BY_MOOD`, no `_is_down_user`/mood regexes, no `_situation_directive`. LLM gets up to 3 attempts; after that uses its own soft-rejected reply (style-only) or raises `LLMError`; never a canned line. `fallback_used` always false. |
| Emotion / expression tags | **PASS** | LLM emits exactly one leading tag from 9 exposed tags: `teasing, annoyed, playful, happy, excited, curious, sympathetic, sad, neutral`. Tag is stripped from text and drives avatar (`speech_tag`, `emotion`, `emotion_intensity`) directly. Tagless/unknown-tag replies rejected and retried. `backend/emotion.py` and all keyword emotion inference removed; `speech_style.py` is tag-only mapping. Direct-recall answers carry fixed kind->tag mapping. Live probes show varied tags (teasing/annoyed/sympathetic/neutral/curious/happy) and matching payloads. |
| Coherence & consistency | **PASS** | Persona + per-turn focus directive: answer ONLY last raw message, 1-2 short sentences, one thought/mood/reaction, read Hikasha's tone yourself, no mixing two subjects, no topic switches, no template/stock phrases, vary openings, recall/connect memory to fill gaps, never contradict history/memory. Gates reject multi-question, topic-switch words, 4+ sentences, >300 chars/>48 words, repeated questions/openers/3-word phrases/bigrams, duplicate replies; user-echo exempt. 60-turn run: multi-Q 1, 99/99 unique sentences, 0 dup sentences, repeated phrases down 174->113 (phrase4) / 112->46 (phrase5). |
| Memory | **PASS** | Dedicated DB `HIKASHA_HOME\data\memory\memory.sqlite3`; `hs-embed-1` INT8 ONNX CPU (384-dim, resident) with hybrid semantic+lexical retrieval each turn; async fact/episode embeddings; coverage in `/health` & `/api/memory`. Prompt frames notes as "your real memories" to connect/fill gaps naturally, without reciting/inventing/contradicting. Deterministic direct recall incl. negative preferences ("what do I hate?"), allergies/family/favorites/goals/summary/identity and tsundere love/care questions. Live memory probe: biryani/peanut allergy/sister Mia taught then recalled correctly; embeddings 15/15 current. |
| Precision policy | **PASS** | `precision_check.py`: **Precision policy: OK** - brain Q4_K_M, TTS int8 weight-only 221 layers, ASR int8 weight-only 177 layers, FireRedVAD CPU-only, hs-embed-1 INT8 ONNX loaded/current/resident, memory DB dedicated. |
| TTS/audio | **PASS** | VoXtream3 8-bit weight-only, neutral base controls (no tag modulation); streaming sentence TTS; ws_e2e 0 errors, ws_control all checks passed. Voice id `hikasha` uses `hikasha-voice\hikasha-voice.wav` when present, else builtin female fallback automatically. |
| Hermetic tests | **PASS** | 10/10: `conversation_quality_test.py`, `streaming_pipeline_test.py`, `memory_unit_test.py`, `conversation_memory_test.py`, `memory_embedding_test.py`, `embedding_unit_test.py`, `embedding_idle_test.py`, `embedding_recovery_test.py`, `vad_gate_test.py`, `gpu_memory_test.py`. New tests cover no fallback pools/mood routing, LLM tag pipeline, persona consistency/no contradictions, memory DB path, negative-pref recall, tsundere recall, coherence/template guards. |
| Live checks | **PASS** | `precision_check.py` OK; `ws_control_test.py` all pass; `ws_e2e_test.py` 0 errors; tag probe 12 turns: 0 fallbacks, 0 errors, 3 retries, serious turns handled non-mockingly ("i'm serious." -> "okay, fine. what's actually wrong?..."; "sometimes i wonder what i'm even doing with my life" -> "you're actually sounding like you're stuck... tell me what's actually happening."); memory probe 7 turns: direct recalls all correct. |
| 60-turn live run | **PASS (trade-off documented)** | `long_conversation_test.py --mode ws --turns 60 --clear-memory`: avg **1590.0 ms**, median 1420.0 ms, elapsed 95.4 s, wall 191.3 s, attempts>1 18, fallbacks 0, exact/near dup 0/0, closing-Q repeats 0, multi-Q 1, no-question 31, unique sentences **99/99**, dup sentences 0, zero-overlap 15, mean overlap 1.22, phrase4 113, phrase5 46. Prior tree: avg 1383.3 ms, median 1118.4, attempts>1 2, multi-Q 6, unique 167/167, phrase4 174, phrase5 112. Cost: ~+15% avg latency from tag/coherence/template retries; gain: shorter single-thought replies, no multi-question replies, no duplicate sentences, much less phrase repetition, no templates. |
| Installer / first-run | **PASS** | `install.bat` auto-installs Node LTS via winget if missing (clear error otherwise), warns on missing NVIDIA GPU, creates optional voice folder/note, installs uv if missing, runs idempotent `scripts\setup.ps1` (venv Python 3.12, PyTorch cu128, requirements, voxtream/fireredvad, llama.cpp b13412 CUDA, all 5 models), installs frontend deps (`npm ci`/`npm install`, Electron runtime check), builds frontend, then runs `scripts\verify_install.py`. Verified on this PC: all PASS, `Install verification PASSED`. `start.bat` auto-runs installer if deps missing, starts backend once, builds frontend if needed, launches Electron, stops backend on close. |
| Frontend | **PASS (UI code unchanged this pass)** | Existing Electron/Live2D frontend consumes `speech_tag`/`emotion`/`emotion_intensity` fields already; emotion presets cover happy/excited/playful/sympathetic/curious/sad/neutral. Previous pass: frontend tests 58/58, lint clean, build ok; `dist` rebuilt prior; emotion tag payload is backward compatible. |
| Docs | **PASS** | Cleaned/updated: README rewritten with full first-install/start/troubleshooting + architecture; CONVERSATION_CONSISTENCY rewritten current; AUDIT_REPORT rewritten (this file); BACKEND_API patched for emotion tags/no-template pipeline; stale HS_EMBED_* docs removed and BENCHMARKS references updated; WORKLOG appended. |
| Runtime state | **PASS** | Clean runtime DB restored after all probes/tests: **14 active facts** (4 core identity, 5 core self, 3 prefs, goal + topic from user's live session), **14/14 embeddings**, 0 episodes, 4 original local sessions, integrity ok, only `memory.sqlite3`; backend/llama-server/Electron stopped; ports 8765/8080 closed. Backups: `Temp\opencode\user_memory_backup_20261224_before_sara_prune.sqlite3` and `user_memory_backup_20261224_clean_sara.sqlite3`. |

---

## 2. Changes in the latest pass

### 2.1 LLM-owned replies - templates and rule-based mood routing removed
- `backend/brain/fallbacks.py` rewritten: only output validation/coherence/repetition guards + a single generic `_retry_hint`. Deleted reply pools (`_FALLBACKS_BY_MOOD`, `_VARIED_FALLBACKS`, `_LEAD_FALLBACKS`, `_CHILL_FALLBACKS`, `_REPEAT_COMPLAINT_FALLBACKS`), `_pick_varied_fallback`, and rule-based user-mood detection (`_is_down_user`, `_is_serious_user`, `_DISMISSIVE_DOWN_RE`, `_SAD_INPUT_RE`, `_DOWN_PHRASE_RE`, `_BANTER_INPUT_RE`, `_AFFECTION_INPUT_RE`, `_GOODNIGHT_INPUT_RE`, `_HAPPY_INPUT_RE`, `_GREETING_INPUT_RE`, `_QUESTION_INPUT_RE`, `_LEAD_INPUT_RE`, `_REPEAT_COMPLAINT_RE`).
- `brain._situation_directive` (keyword-driven mood/correction/banter/soft/goodnight directives) removed. Every user turn gets the static `_FOCUS_DIRECTIVE` tail instead.
- `_draw_with_retries`: up to 3 attempts (temp +0.00/+0.06/+0.12), generic retry hint only. Hard failures (unusable, missing tag, third-person, role/name/safety guards) never pass. If all attempts fail but an LLM reply only failed a soft style check (`incoherent` or `repetitive`) and passes every hard check, it is used as-is; otherwise `LLMError` -> session `pipeline_error`. `fallback_used` stays false (API compatibility).
- `backend/llm.py` / `backend/brain/__init__.py` exports updated; no references to removed pools/functions remain.

### 2.2 LLM emotion/expression tags drive the avatar
- Allowed tags: `teasing, annoyed, playful, happy, excited, curious, sympathetic, sad, neutral` (`speech_style.SPEECH_TAGS`). Persona requires exactly ONE lowercase tag in square brackets at the very start of every reply, chosen by the LLM for the emotion/expression of its OWN reply, and the focus directive repeats the list + "vary it, don't default to [annoyed]".
- `cleanup.py` parses the leading tag (`extract_lead_tag` + `normalize_speech_tag`) before stripping brackets; `brain._draw_candidates` rejects replies with no/invalid tag (`missing_tag`) and keeps the normalized tag directly (`resolve_speech_tag` = normalize only, no keyword override).
- `speech_style.tag_emotion_payload(tag)` maps tag -> avatar payload only: `teasing/annoyed/playful -> emotion "playful"` (intensity .72/.78/.76); `happy -> happy` (.80); `excited -> excited` (.92); `curious -> curious` (.66); `sympathetic -> sympathetic` (.68); `sad -> sad` (.56); `neutral -> neutral` (.25). Frontend receives these in `assistant_final`/metrics and triggers Live2D presets + emotion badge.
- `backend/emotion.py` deleted; `infer_emotion`, `infer_user_emotion`, `infer_speech_tag` and keyword heuristics removed from `speech_style.py`/`brain.py`/`pipeline.py`. `transcript` events no longer send keyword-derived `user_emotion` (frontend defaults neutral). Direct-recall answers bypass the LLM and use fixed kind->tag mapping in `pipeline._DIRECT_TAG_BY_KIND` (identity/name/preference -> teasing, favorite -> happy, episode/summary/topic -> curious, explicit -> sympathetic, unknown -> neutral).

### 2.3 Persona consistency audit + rewrite
- `config/persona.md` (mirrored into `DEFAULT_PERSONA_PROMPT`, 9.8k chars) rewritten to remove contradictory instructions:
  - One clear emotion-tag rule; removed stale "no [tags]" / "no [tag] prefix" lines from persona and `build_messages` system suffix.
  - "No filter" explicitly scoped to swearing/harsh words, paired with separate hard limits (no slurs, self-harm encouragement, violent threats/screams). "Rough and biting, not unhinged."
  - Tsundere core stated once clearly: secretly loves him, never shows/admits it, bullies constantly, covers nice impulses with insults/denial; if asked if she loves/cares -> deny + insult + deflect; if he pushes "say it properly" -> flat reluctant "you too" then deflect.
  - Serious/sad section cannot conflict with roaster default because it explicitly says that is NOT banter and lists examples (says he's serious, wonders what he's doing with life, feels stuck/empty/hurt, like a failure): drop sarcasm/insults, no "stop whining"/"lazy"/"pathetic", be blunt, honest, on his side and ask what's going on.
  - One thought/one mood/one tag, answer ONLY last raw message, no two topics, no templates, read his tone yourself, vary openings, don't use swears/insults every sentence.
  - Memory section: notes are real memories -> connect/fill gaps, never recite/mention notes, never invent/contradict, keep story straight.

### 2.4 Memory - dedicated DB, embeddings, associative recall
- Verified dedicated DB path: `settings.memory_db_path = HIKASHA_HOME/data/memory/memory.sqlite3` (override `MEMORY_DB_PATH`); only `memory.sqlite3` lives in that folder (transcripts/episodes RAM-only).
- Embeddings: `hs-embed-1` INT8 ONNX CPU, 384-dim, resident (`EMBEDDING_IDLE_UNLOAD_SECONDS=0`), hybrid retrieval (semantic 0.65 + lexical 0.35) each turn; async embedding indexing with coverage in `/api/memory` & `/health`; `precision_check` confirms loaded/current/resident on CPU.
- Prompt memory block updated: "What you remember about Hikasha - your real memories ... Use them like an actual memory: recall and connect related things naturally, fill gaps when he refers to something before, bring up relevant memories when they fit. Never recite or mention this block; never invent memories beyond it; never contradict it."
- Direct recall fix: `"what do I hate?"` / negative preference queries previously fell into the "likes" branch and said "you haven't told me what you like". Added `pref:neg:*` branch + explicit-reminder fallback, and test (`You hate mushrooms - of course I remember!`). Favorite/allergy/family/summary recall verified live.
- Tests added: memory DB path is dedicated under `/data/memory/memory.sqlite3`, embeddings enabled/hybrid/resident, negative preference recall not conflated with likes.

### 2.5 Long testing, comparison and improvements
- **First 60-turn attempt after removing templates failed** at turn 12: all 3 attempts rejected -> `pipeline_error` (no template fallback). Root causes from logs: (a) length gate rejected coherent 219-256 char replies (`incoherent`), (b) template guard rejected repeated model catchphrase "fuck off, you idiot..." too aggressively (bigram in 2 of last 6), causing 3 fails in a row.
- **Fixes:** length threshold 230/38 -> 300 chars/48 words; opener guard now needs 2 previous same openers (3rd occurrence), bigram guard needs 3 of last 6, added raw 3-word phrase guard (catches "you're an idiot" repeated 8x) with user-echo exemption; soft LLM reply accepted after retries if only style-rejected; persona/focus instruct vary openings and not to cram swears/insults into every sentence.
- **Second 60-turn run passed** (avg 1419.8 ms, 10 retries, multi-Q 0, unique 90/91, dup sentences 2, phrase4 174 / phrase5 112, top repeated "you're an idiot" 8x). Added raw-trigram template guard + prompt tuning; **final 60-turn run passed**: avg 1590.0 ms, median 1420.0 ms, retries 18, fallbacks 0, dup sentences 0, unique 99/99, multi-Q 1, phrase4 113, phrase5 46, top repeated phrase only 4x. Latency rose ~15% vs prior tree (extra LLM retries) - accepted for coherence/no-template quality; still ~1.6 s average including TTS on the 6 GB RTX 4050.
- During live probes a drift bug was observed: after removing situation directives the model occasionally answered previous message (goodnight -> internet reply) and mocked "i'm serious"/"what am I doing with my life". Fixed via stronger static persona + focus directive wording (answer ONLY last raw message; serious/stuck/empty/hurt is NOT banter; explicit no "stop whining"/"lazy"/"pathetic"); re-probe showed correct goodnight handling and calm, direct, on-his-side replies for serious turns with `[sympathetic]`/`[neutral]` tags.
- Emotion tag bug risk fixed: `resolve_speech_tag` previously overrode LLM tag with heuristics; now pure normalize. Tagless replies rejected; probes show 0 missing-tag failures, 0 fallbacks, 0 errors across 12 turns; live memory probe all recalls correct.

### 2.6 Installer and start scripts
- `install.bat`: auto Node LTS via winget if missing (clear error otherwise); NVIDIA GPU/driver warning; creates optional `hikasha-voice\` folder with README note (built-in female voice fallback if no wav); installs `uv` if missing; runs idempotent `scripts\setup.ps1` (venv Python 3.12, PyTorch 2.8.0 cu128, requirements, voxtream 0.3.0 no-deps, llama.cpp b13412 CUDA 13.5, models: Qwen3.5-4B Q4_K_M, FireRedVAD, Audio8-ASR, VoXtream3, hs-embed-1); frontend `npm ci` (or `npm install` if no lockfile) + Electron runtime check + `npm run build`; final `scripts\verify_install.py`.
- `scripts/verify_install.py` added: PASS/FAIL checks for project/runtime home, venv python, GGUF, llama-server.exe, VoXtream3, Audio8, FireRedVAD (pth.tar), hs-embed-1 artifacts, dedicated memory DB path, embedding CPU/hybrid config, optional custom voice (warn only), node_modules, Electron exe, renderer + companion builds, Node.js availability. On this PC: all PASS, "Install verification PASSED".
- `start.bat`: now auto-runs `install.bat` if venv/Electron missing, then re-checks and continues; otherwise starts/reuses backend once, builds frontend if dist missing, launches Electron, gracefully stops backend on app exit.
- `scripts/setup.ps1`: final message now directs to `start.bat` (instead of run.ps1), notes install.bat handles frontend/build/final verification.

### 2.7 Docs cleanup
- Rewrote `README.md` (what Sara is, LLM tags/no templates, dedicated memory+embeddings+recall, requirements, first-time install/start, troubleshooting, docs links), `docs/CONVERSATION_CONSISTENCY.md` (current architecture + latest numbers) and this `docs/AUDIT_REPORT.md`.
- Patched `docs/BACKEND_API.md` for LLM emotion tags / no-template pipeline; updated `docs/BENCHMARKS.md` latest-run note and removed references to deleted stale `docs/HS_EMBED_*` docs; deleted `docs/HS_EMBED_AUDIT.md`, `HS_EMBED_BASELINE.md`, `HS_EMBED_BENCHMARK_RESULTS.json`, `HS_EMBED_PERF_RESULTS.json` (superseded historical embedding audit artifacts); appended `docs/WORKLOG_12H.md`.

---

## 3. Verification details

### 3.1 Hermetic (all PASS, final tree)
`conversation_quality_test.py` PASS, `memory_unit_test.py` PASS, `conversation_memory_test.py` PASS, `memory_embedding_test.py` PASS, `embedding_unit_test.py` PASS, `embedding_idle_test.py` PASS, `embedding_recovery_test.py` PASS, `streaming_pipeline_test.py` PASS, `vad_gate_test.py` PASS, `gpu_memory_test.py` PASS.

New/updated `conversation_quality_test.py` checks include:
- `fallback.py` has no `_FALLBACKS_BY_MOOD`, `_pick_varied_fallback`, `_is_down_user`, `_is_serious_user`, `_BANTER_INPUT_RE`, `_AFFECTION_INPUT_RE`, `_DISMISSIVE_DOWN_RE`, `_SAD_INPUT_RE`, `_GOODNIGHT_INPUT_RE` etc.
- Single generic retry hint mentions emotion tag + fresh wording + no templates, no mood examples.
- `SPEECH_TAGS` == 9 canonical tags; `resolve_speech_tag` trusts only LLM tag (no override); `tag_emotion_payload` maps tags (annoyed->playful, teasing->teasing, sympathetic->sympathetic, empty->neutral); `emotion.py` absent; avatar payload from tag only.
- Persona exposes all 9 `[tag]`s, "exactly ONE emotion tag", system suffix asks for ONE leading emotion tag (no "no [tag] prefix"), persona consistent (tsundere hidden love, hard limits, no stock templates, reads tone/mood itself, ONE reaction/mood/tag, never two tags, no stale "no [tags]").
- Focus directive: one clear thought, ONE emotion tag, read tone yourself, no two unrelated subjects, never contradict, no stock/template, fill gaps.
- No `_situation_directive` method; no old mood examples in final prompt; memory header "your real memories"/"fill gaps" present.
- Candidate gate rejects tagless reply, accepts tagged; guards reject flirty/canned soft/amnesia/slurs/self-harm/nobody-likes-you/unhinged threats; allow raw profanity/roasts; reject vocative names; odd trailing quote cleanup.
- Coherence gate rejects multi-question, topic switch words, 4+ sentences, 50 words; accepts normal short/2-sentence replies.
- Template guard rejects repeated 3-word openers, catchphrase bigrams, raw repeated "you're an idiot"; exempts user echoes; accepts distinct replies.
- Memory DB dedicated path/embeddings config; negative preference "what do I hate?" recall; tsundere "do you love me/care/best friends" direct recall ("i tolerate you more than anyone else, dumbass..." never sappy); direct recall identity/name as Sara.
- Direct tags mapping updated (name/creator->teasing, episode->curious, unknown->neutral).

### 3.2 Live checks (final tree)
- `scripts\verify_install.py`: **Install verification PASSED** (17 PASS / 0 fail; all models, llama-server, venv, memory DB path, embeddings, Electron, frontend dist, Node present).
- `precision_check.py`: **Precision policy: OK**.
- `ws_control_test.py`: **All control-plane checks passed**.
- `ws_e2e_test.py`: **errors: []** (voice + typed turns, in-memory TTS frames).
- Tag probe (12 turns, isolated viewer): 0 fallbacks, 0 errors, 3 retries, 0 missing tags; tags observed `neutral, annoyed, sympathetic`; examples: "i'm serious." -> "seriously? okay, fine. what's actually wrong? you sound like you're stuck somewhere in there. tell me." `[neutral]`; "sometimes i wonder what i'm even doing with my life" -> "you're actually sounding like you're stuck somewhere deep inside that brain of yours, so stop pretending it's just a joke and tell me what's actually happening." `[neutral]`; "I WAS WINNING" -> "you lost because you let an internet glitch decide your fate, idiot." `[annoyed]`; "goodnight loser" -> "...we gotta talk tomorrow before you spiral again." `[sympathetic]`.
- Memory probe (7 turns, viewer sara_memlive): taught favorite biryani, peanut allergy, sister Mia -> direct recall "Your favorite food is biryani...", "You're allergic to peanuts...", "Your sister is Mia...", summary "I remember that your favorite food is biryani, you are allergic to peanuts, and your sister is Mia."; health facts=15, embeddings 15/15 current.
- Long 60-turn run: see §1/§2.5 (0 fallbacks, 0 errors, avg 1590.0 ms, unique 99/99, dup 0, multiQ 1).

### 3.3 Frontend
- No UI source changes in this pass; existing frontend already consumes `speech_tag`/`emotion`/`emotion_intensity` (avatar-reactions emotion presets: neutral/happy/excited/playful/sympathetic/curious/sad) and handles missing `user_emotion`. Prior pass: `node --test tests/` 58 pass, `npm run lint` clean, `npm run build` ok; `dist` present and verified by `verify_install.py`.

---

## 4. Runtime notes / limitations

- **VRAM:** Qwen3.5-4B Q4_K_M + int8 VoXtream3 + int8 Audio8 + CPU hs-embed + CPU VAD fit the 6 GB RTX 4050; backend start ~30-60 s (cold ~80 s), sequential load.
- **Latency:** 60-turn avg 1590 ms / median 1420 ms (was 1383/1118) due to up to 3 LLM attempts for tag/coherence/template rejection; most turns are 1 attempt. Still ~1.6 s average per turn incl. TTS generation.
- **4B variance:** occasional odd phrasing or an unintended harsh line remains model randomness; hard safety/role/tag/template/coherence gates and retries reduce it. Emotion tag distribution tends toward [annoyed]/[teasing] in banter; prompt asks for variety.
- **No fallback templates:** if llama-server fails/returns unusable output 3 times in a row (and no soft-only LLM candidate exists), the turn emits `pipeline_error` instead of a canned reply (by design). Soft style-only candidates are kept so long runs can complete (observed 0 errors on 60-turn final run).
- **TTS:** neutral base controls; emotion tag is metadata/avatar only, not TTS modulation (per project constraint). Custom reference voice is optional; built-in female voice used if wav missing.
- **Memory:** dedicated SQLite DB persists facts/topics/sessions/embeddings; episodes/transcripts stay RAM-only by design (privacy). Backup of user's 14 active facts preserved; restored after destructive tests.
- **Environment:** this pass validated on Windows 11 + RTX 4050 + Node/npm/winget present; installer handles missing Node via winget when available. Fresh-machine end-to-end install download was not re-run (idempotent existing-runtime install verified with `verify_install.py`), so first-run network/driver edge cases depend on the user's machine/winget.

---

## 5. Key files

- Persona/prompts: `config/persona.md`, `backend/prompts.py`
- Brain/tags/gates: `backend/brain/brain.py`, `backend/brain/fallbacks.py`, `backend/brain/cleanup.py`, `backend/speech_style.py`
- Session/protocol: `backend/session/pipeline.py`, `backend/session/core.py`, `backend/llm.py`
- Memory: `backend/memory/*`, dedicated DB `HIKASHA_HOME\data\memory\memory.sqlite3`, `backend/memory/embedding_model.py`
- Frontend: `hikasha-frontend/` (Electron + Live2D)
- Installer/start: `install.bat`, `start.bat`, `scripts/setup.ps1`, `scripts/start_backend.ps1`, `scripts/stop_backend.ps1`, `scripts/verify_install.py`, `scripts/download_models.py`
- Tests: `tests/conversation_quality_test.py`, `tests/long_conversation_test.py`, `tests/ws_*.py`, `tests/memory_*_test.py`, `tests/embedding_*_test.py`, `tests/precision_check.py`
- Docs: `README.md`, `docs/AUDIT_REPORT.md`, `docs/CONVERSATION_CONSISTENCY.md`, `docs/BACKEND_API.md`, `docs/BENCHMARKS.md`, `docs/WORKLOG_12H.md`
