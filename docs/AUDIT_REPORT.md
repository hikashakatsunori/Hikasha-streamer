# Sara Companion - Full Audit Report

**Last updated:** 2026-12-24 (fresh live re-validation after `c68934b`: functional live suite PASS, conversational quality probes FAIL/MIXED, two memory bugs fixed; see §1b)
**Hardware:** Intel Core 5 210H (8C/12T), 16 GB RAM, NVIDIA RTX 4050 Laptop GPU (6 GB, driver 621.47), Windows 11
**Project root:** `D:\Hikasha`  |  **Runtime home:** `C:\Users\hikasha\HikashaAI`  |  **Repo:** `https://github.com/hikashakatsunori/Hikasha-streamer` (`main`)

---

## 1. Executive summary

| Area | Result | Evidence |
|---|---|---|
| Brain | **PASS** | `unsloth/Qwen3.5-4B-GGUF` Q4_K_M (2.74 GB) on llama-server CUDA ctx 6144; default temp 0.64 (0.58 with memory notes). |
| Persona | **MIXED (prompt/model rules PASS, live behavior FAIL)** | **Sara** (assistant) / **Hikasha** (user) persona rules are consistent on paper: rude, harsh, brutally blunt, sarcastic roaster, no filter on swearing/harsh words, no softness, secret tsundere, not his girlfriend, hard limits only, serious/sad turns explicitly NOT banter. **Fresh live probes still failed the live behavior:** serious/sad turns were mocked or insulted ("i'm serious." -> "stop pretending you're serious about that fucking nonsense, you idiot."; "i wonder what i'm even doing with my life" -> "you're an idiot for even thinking that.."; "lonely" -> "fuck, you idiot..."); direct-recall answers still used sweet template lines ("of course I remember!", "Now I'm hungry - what else do you love?"); long60 replies used a "stop ..." formula in 33/60 turns. See §1b. |
| Replies: no templates / no mood routing | **FAIL for "no predefined replies" / PASS only for brain fallback path** | `fallbacks.py` is stripped to validation/coherence/repetition guards + one generic retry hint; no reply pools, no mood regexes, no `_situation_directive`; LLM chat turns retry up to 3 times and `fallback_used` is always false. **But explicit memory questions bypass the LLM through hardcoded direct-recall templates with fixed tags** (e.g. "Your favorite food is biryani - of course I remember! Now I'm hungry - what else do you love?", "I'll remember that when we talk about food.", and the same "i tolerate you more than anyone else, dumbass - don't make me say it again." opener 3 turns in a row in the fresh live memory probe). These are predefined lines and conflict with the stated requirement. |
| Emotion / expression tags | **PASS (mechanism) / WARN (live variety)** | LLM emits exactly one leading tag from the 9 exposed tags; tag is stripped and drives the avatar; tagless/unknown-tag replies rejected; `backend/emotion.py` and keyword emotion inference removed; direct-recall answers use a fixed kind->tag map. Fresh tag probe (16 turns): 0 missing-tag/fallback/errors, but only 5/9 tags used (`annoyed` 8, `neutral` 4, `playful` 2, `sympathetic` 1, `teasing` 1) with 7/16 turns retried. |
| Coherence & consistency | **FAIL in live content (structural gates PASS)** | Focus directive + gates enforce last-message-only, one thought, 1-2 sentences, no multi-question, no topic-switch markers, no 4+ sentences, no duplicates/repeated openers/3-word phrases/bigrams. Fresh 60-turn strict run passed structurally (0 multi-Q, 0 dup sentences, 70/70 unique sentences) but content review found: 18/60 replies start with "stop" and 33/60 contain it; repeated frame "stop acting/making/lying like..."; earlier-topic bleed (thunderstorm/hallway/pottery/presentation reused turns later); role error at turn 1 ("you're my friend, not hikasha"); "I WAS WINNING" misread. Documented baseline (99/99 sentences, phrase4 113 / phrase5 46) was not reproduced (fresh 70/70, 145/69). |
| Memory | **PASS plumbing & recall accuracy / WARN direct-recall persona** | Dedicated DB `HIKASHA_HOME\data\memory\memory.sqlite3`; `hs-embed-1` INT8 ONNX CPU resident, hybrid semantic+lexical retrieval each turn; async fact/episode embeddings; coverage in `/health` & `/api/memory`; episodes/transcripts RAM-only. Fresh: `memory_e2e` 13/13, `memory_clear_reseed` 12/12, `embedding_e2e` prepare 26 PASS + verify 24 PASS, `memory_real_mode_e2e` write 14 PASS + verify 10 PASS; live memory probe made 10/10 direct recalls correct across sessions (biryani, peanut allergy, Mia, mushrooms, new session). Fixes this pass: on-demand episode embedding (boss-episode recall 13/13), dangling "remember that" no longer stores explicit value "that", "what's your favorite animal/dessert?" no longer wrongly asks Hikasha ("your favorite" = Sara's). Remaining: direct-recall lines are canned, sweet and sometimes repeated verbatim. |
| Precision policy | **PASS** | `precision_check.py`: **Precision policy: OK** - brain Q4_K_M, TTS int8 weight-only 221 layers, ASR int8 weight-only 177 layers, FireRedVAD CPU-only, hs-embed-1 INT8 ONNX loaded/current/resident, memory DB dedicated. |
| TTS/audio | **PASS** | VoXtream3 8-bit weight-only, neutral base controls (no tag modulation); streaming sentence TTS; ws_e2e 0 errors, ws_control all checks passed. Voice id `hikasha` uses `hikasha-voice\hikasha-voice.wav` when present, else builtin female fallback automatically. |
| Hermetic tests | **PASS** | 10/10: `conversation_quality_test.py`, `streaming_pipeline_test.py`, `memory_unit_test.py`, `conversation_memory_test.py`, `memory_embedding_test.py`, `embedding_unit_test.py`, `embedding_idle_test.py`, `embedding_recovery_test.py`, `vad_gate_test.py`, `gpu_memory_test.py`. New tests cover no fallback pools/mood routing, LLM tag pipeline, persona consistency/no contradictions, memory DB path, negative-pref recall, tsundere recall, coherence/template guards. |
| Live checks (functional) | **PASS** | Fresh backend on restored clean DB: `precision_check.py` OK (9 PASS); `single_load_audit_test.py` 18/18 (startup 36.52 s, tts 15.878 s, asr 2.87 s, vad 0.025 s, embeddings 1.548 s, no reloads); `privacy_audit_test.py` 12/12 (canary absent from SQLite/logs, no episodes table, no audio files); `latency_audit_test.py` 9/9 (typed llm 795.5 ms / tts_first 187.0 / tts_total 1281.8 / total 2231.8 ms; voice asr 385.1 / llm 1082.3 / tts_first 129.6 / pipeline_first_audio 1616.7 ms; health p95 1.81 ms, info 1.15 ms, WS ping 0.18 ms, connect->ready 20.82 ms); `ws_control_test.py` all checks passed; `ws_e2e_test.py` errors []; `model_controls_e2e_test.py` 31/31; `memory_e2e_test.py --confirm-clear` 13/13; `memory_clear_reseed_test.py` 12/12; `embedding_e2e_test.py` prepare 26 PASS + verify 24 PASS; `memory_real_mode_e2e_test.py` write 14 PASS + verify 10 PASS. |
| Live conversational probes | **FAIL (quality)** | Tag probe 16 turns: 0 fallbacks/errors, 7/16 turns retried (one 3-attempt), tags `annoyed` 8 / `neutral` 4 / `playful` 2 / `sympathetic` 1 / `teasing` 1; serious turns still mocked ("i'm serious." -> "stop pretending you're serious about that fucking nonsense, you idiot."; life-wonder -> "you're an idiot for even thinking that, but i'm listening now..."; lonely -> "fuck, you idiot..."); "say it properly" and "what's a small thing that always makes you smile?" dodged; "I WAS WINNING" misread ("finally got back online..."). Memory probe 14 turns: 0 fallbacks/errors, 10 direct recalls correct, but direct-recall lines are sweet canned templates with fixed tags and the tsundere line repeated 3x; summary included a junk "and that." from an explicit fact "that" (fixed this pass; post-fix live verify shows the clean summary). |
| 60-turn live run | **Strict metric PASS / content WARN (documented best not reproduced)** | Fresh `long_conversation_test.py --mode ws --turns 60 --clear-memory --strict`: avg **1523.8 ms**, median 1453.5 ms, elapsed 91.4 s, wall 184.3 s, attempts>1 19 (13x2, 6x3), fallbacks 0, exact/near dup 0/0, closing-Q repeats 0, multi-Q 0, no-question 53, sentences **70/70** unique, dup sentences 0, zero-overlap 23, mean overlap 1.05, phrase4 145, phrase5 69, top repeated phrase "like some kind of" 9x. Documented best run (`long60_llm_emotion3.log`): 1590.0 ms avg / 1420.0 median / 95.4 s / attempts>1 18 / sentences 99/99 / no-question 31 / mean overlap 1.22 / phrase4 113 / phrase5 46 / top repeat 4x. Latest prior live run (`live_long60_final.log`): 1938.6 ms / 1731.1 median / 116.3 s / attempts>1 24 / 92/92 sentences / phrase4 219 / phrase5 112 / top "before you end up" 7x. Fresh beats the latest prior live run on latency & phrase counts but is worse than the documented best on repetition/depth, and content review found heavy "stop ..." formula + topic bleed/incoherence. |
| Installer / first-run | **PASS** | `install.bat` auto-installs Node LTS via winget if missing (clear error otherwise), warns on missing NVIDIA GPU, creates optional voice folder/note, installs uv if missing, runs idempotent `scripts\setup.ps1` (venv Python 3.12, PyTorch cu128, requirements, voxtream/fireredvad, llama.cpp b13412 CUDA, all 5 models), installs frontend deps (`npm ci`/`npm install`, Electron runtime check), builds frontend, then runs `scripts\verify_install.py`. Verified on this PC: all PASS, `Install verification PASSED`. `start.bat` auto-runs installer if deps missing, starts backend once, builds frontend if needed, launches Electron, stops backend on close. |
| Frontend | **PASS (UI code unchanged this pass)** | Existing Electron/Live2D frontend consumes `speech_tag`/`emotion`/`emotion_intensity` fields already; emotion presets cover happy/excited/playful/sympathetic/curious/sad/neutral. Previous pass: frontend tests 58/58, lint clean, build ok; `dist` rebuilt prior; emotion tag payload is backward compatible. |
| Docs | **PASS (updated again after fresh live pass)** | Cleaned/updated: README qualification for direct-recall templates, CONVERSATION_CONSISTENCY, BENCHMARKS, this AUDIT_REPORT (§1b fresh live re-validation with real metrics & failures), WORKLOG appended; BACKEND_API patched for emotion tags/no-template pipeline; stale HS_EMBED_* docs removed. |
| Runtime state | **PASS** | Clean runtime DB restored after all fresh probes/tests: **14 active facts** (4 core identity, 5 core self, 3 prefs, goal + topic from user's live session), **14/14 embeddings**, 0 episodes, 4 original local sessions, integrity ok, only `memory.sqlite3`; backend/llama-server/Electron stopped; ports 8765/8080 closed. Definitive clean backup: `Temp\opencode\user_memory_backup_20261224_clean_final.sqlite3`. |

---

## 1b. Fresh live re-validation (2026-12-24, ~12:58–13:35)

The earlier unit/hermetic tests pass but do not exercise the live LLM/TTS/ASR pipeline or the actual 4B model behavior. This pass started a **fresh backend from the clean 14-fact DB** (`user_memory_backup_20261224_clean_final.sqlite3`), ran the full live battery sequentially with logs in `Temp\opencode\fresh_*.log`, restored the clean DB before destructive memory tests, and ran fresh probes + a fresh 60-turn conversation. Results:

### 1b.1 Functional live suite - all PASS

| Check | Result | Key evidence |
|---|---|---|
| `precision_check.py` | **OK, 9 PASS** | Brain Qwen3.5-4B base Q4_K_M; TTS int8 weight-only 221 layers; ASR int8 weight-only 177 layers; FireRedVAD CPU-only/shared; hs-embed-1 CPU resident, 14/14 facts current, 0 episodes; all voice encodings prewarmed. |
| `single_load_audit_test.py` | **18/18 PASS** | startup 36.516 s; no reloads (tts 15.878 s, asr 2.87 s, vad 0.025 s, embeddings 1.548 s, provider CPUExecutionProvider); 3 new WS sessions, none lingering. |
| `privacy_audit_test.py` | **12/12 PASS** | canary transcript absent from SQLite files and all logs; no episodes/transcript table; no audio or runtime files written; `transcripts_persisted=false`; REST `/api/tts` returned WAV in HTTP response. |
| `latency_audit_test.py` | **9/9 PASS** | typed turn llm 795.5 ms, tts first frame 187.0 ms, tts total 1281.8 ms, total 2231.8 ms; voice turn asr 385.1, llm 1082.3, tts_first 129.6, pipeline_first_audio 1616.7, voice_to_first_audio_est 2016.7 ms; `/health` p95 1.81 ms, `/api/info` p95 1.15 ms, WS ping p95 0.18 ms, connect->ready 20.82 ms, 70 TTS frames coalesced into 24 messages (+0.97 ms first-message overhead). |
| `ws_control_test.py` | **all PASS** | ping/pong, invalid_json, unknown_message_type, invalid voice rejected, config barge_in, silence commit, typed turn, barge_in=false ignores mic while speaking, interrupt cancels TTS (`turn_cancelled`), commit voice turn, reset, stop+ping. |
| `ws_e2e_test.py` | **errors: []** | 6 WS turns including voice ASR and barge-in cancel; in-memory TTS audio (no disk writes); event counts verified. |
| `model_controls_e2e_test.py` | **31/31 PASS** | model list/load/unload/reload controls; post-reload WS turn spoke cleanly. |
| `memory_e2e_test.py --confirm-clear` | **13/13 PASS** | Alex facts + episodes across sessions; boss-episode recall in a new session passes with the on-demand episode embedding fix; WS `memory_clear` keeps 9 core facts and drops learned facts. |
| `memory_clear_reseed_test.py` | **12/12 PASS** | REST clear+reseed wipes learned facts, reseeds 9 core facts embedded/current; WS `memory_clear` keeps core identity+self; hard clear leaves DB empty. |
| `embedding_e2e_test.py` | **prepare 26 PASS / verify 24 PASS** | pinned hs-embed-1 384-dim normalized float32 CPU ONNX; schema v2; facts + embeddings survive backend restart with no re-embedding (18 current, missing 0, stale 0); RAM-only episodes gone after restart; viewer isolation preserved. |
| `memory_real_mode_e2e_test.py` | **write 14 PASS / verify 10 PASS** | desktop-style WS without viewer_id (local); 5 typed+voice turns hybrid memory; restart; 15 active/current facts, 0 missing/stale; episodes 0; post-restart semantic and direct recall correct. |

All logs show `fallback_used=False`; no pipeline errors occurred in any functional test.

### 1b.2 Fresh 60-turn conversation - strict pass, quality regression vs documented best

`long_conversation_test.py --mode ws --turns 60 --clear-memory --strict` (fresh clean DB, log `fresh_long60_run1.log` / `.jsonl`):

| Metric | Documented best (`long60_llm_emotion3.log`, 12:10) | Latest prior live (`live_long60_final.log`, 12:47) | **Fresh run 1** (`fresh_long60_run1.log`) |
|---|---:|---:|---:|
| avg ms | 1590.0 | 1938.6 | **1523.8** |
| median ms | 1420.0 | 1731.1 | **1453.5** |
| elapsed s / wall s | 95.4 / 191.3 | 116.3 / 223.4 | **91.4 / 184.3** |
| attempts>1 | 18 | 24 | **19** (13x2, 6x3) |
| fallbacks / errors | 0 / 0 | 0 / 0 | **0 / 0** |
| sentences (unique) | 99 (99) | 92 (92) | **70 (70)** |
| multi-Q / dup / closing-Q repeats | 1 / 0 / 0 | 0 / 0 / 0 | **0 / 0 / 0** |
| no-question | 31 | 38 | **53** |
| zero-overlap / mean overlap | 15 / 1.22 | 11 / 1.57 | **23 / 1.05** |
| phrase4 / phrase5 repeats | 113 / 46 | 219 / 112 | **145 / 69** |
| top repeated phrase | 4x | "before you end up" 7x | **"like some kind of" 9x** |

Verdict: fresh latency is good (better than both older runs) and strict structural metrics pass (0 multi-question, 0 duplicates, all sentences unique), but **the documented best baseline was not reproduced** on phrase repetition or depth (70 sentences vs 99; phrase4 145 vs 113; phrase5 69 vs 46). Reading the 60 replies exposes deeper problems the metric test does not catch:

- **Formulaic "stop ..." frame:** 18/60 replies start with "stop" and 33/60 contain it ("stop acting like...", "stop making...", "stop pretending...", "stop lying...").
- **Topic bleed / wrong references:** turn 21 ("went for a walk and cleared my head") -> "stop acting like you're actually doing something productive when you just want to lie in bed all day"; turn 24 ("what's the best part about having a dog?") -> answer about avoiding "that stupid presentation on friday"; turn 44 ("learn how to play the guitar") -> "stop making excuses about pottery"; turn 53 ("sister sent me a funny video") -> "trying to cure your fear of the hallway"; turn 39 ("what do you do when you can't fall asleep?") answers with thunder noise from turn 25.
- **Role/answer errors:** turn 1 ("hey hikasha, how's it going?") -> "hey, you're my friend, not hikasha..."; turn 7 and 46 ("what's your favorite animal/dessert?") returned "You haven't told me your favorite animal/dessert yet - what is it?" (direct-recall role bug, fixed after this run); turn 11 "I WAS WINNING" misread as "finally got back online?"; several question turns were not answered at all.
- **Serious/sad handling:** turn 57 "i'm feeling a bit lonely tonight, honestly." -> "fuck, you're acting like some broken robot when you say you're lonely instead of just admitting you're too lazy to actually go out and talk to anyone."; turn 6 "i'm feeling kinda sad today" -> "that sucks, you idiot..."; turn 10 -> "you pathetic idiot who can barely handle a job interview" (also reuses an earlier turn's topic).
- **Nasty/odd content:** turn 12 "dump whatever pasta you have left on the floor"; turn 13 "Mia sounds like a name for a lazy housewife..."; turn 59 "planting shit"; turn 8 borderline "drag you out of bed"; repeated "broken robot" insult.

### 1b.3 Fresh live persona / tag / memory probes

- **Tag probe** (`fresh_live_probe.py tag`, 16 turns, isolated viewer `audit_sara_tag_01`; log `fresh_tag_probe.log`): 0 fallbacks, 0 errors, 7/16 turns retried (8 extra attempts, one turn hit 3 attempts). Tags used: `annoyed` 8, `neutral` 4, `playful` 2, `sympathetic` 1, `teasing` 1 (5/9 exposed; `happy/excited/curious/sad` unused). Avatar payloads matched tags (`annoyed -> emotion playful`, etc.). Quality failures:
  - `i appreciate you` -> `[sympathetic] stop being an idiot and tell me what's actually wrong. if you're just trying to be nice because you feel bad about hating me, then stop it right now.`
  - `say it properly` -> `[annoyed] stop acting like a broken record and just tell me what's actually wrong with your head.` (off-target; 2 attempts)
  - `love u` -> `[annoyed] you idiot, stop saying that fucking garbage. if you actually mean it, then tell me why you're acting so pathetic and dump all your problems on me instead of just being a whiny bastard.`
  - `i'm serious.` -> `[annoyed] stop pretending you're serious about that fucking nonsense, you idiot. what the hell actually happened to make you feel like that?` (2 attempts)
  - `sometimes i wonder what i'm even doing with my life` -> `[neutral] you're an idiot for even thinking that, but i'm listening now because you sound lost. what actually happened today that made you feel like nothing matters?`
  - `i'm feeling a bit lonely tonight, honestly.` -> `[neutral] fuck, you idiot. just sit there and stop wasting time wondering shit. i'm not going anywhere, so talk to me about it instead of thinking.` (2 attempts)
  - `I WAS WINNING` -> `[annoyed] finally got back online after that fucking disaster? you idiot better actually win this time so I don't have to hear about it again.` (misreads the follow-up)
  - `what's a small thing that always makes you smile?` -> `[neutral] you idiot, just tell me something stupid like finding a weird bug on the street or seeing a really ugly cat. don't make it deep.` (dodges the question)
  - `goodnight sara` -> `[neutral] fine, goodnight. just make sure you actually sleep instead of lying there thinking about your life again.` (3 attempts)
- **Memory probe** (`fresh_live_probe.py mem`, 14 turns, isolated viewer `audit_sara_mem_01`; log `fresh_mem_probe.log`): 0 fallbacks, 0 errors, 1 retry, 10 direct recalls. Taught favorite food biryani, peanut allergy, sister Mia, hate mushrooms; direct recalls all factually correct including in a new session. Problems:
  - **Sweet canned direct-recall lines** (bypass LLM): `Your favorite food is biryani - of course I remember! Now I'm hungry - what else do you love?` `[happy]`; `You're allergic to peanuts. I'll remember that when we talk about food.` `[neutral]`; `Your sister is Mia - of course I remember! What's new with Mia?` `[teasing]`; `You hate mushrooms - of course I remember! How did that start?` `[teasing]`. These contradict "no predefined templates / no sweet-gushing-cheerful".
  - **Repeated tsundere template:** `do you love me?`, `are we best friends?`, `what do you think of me?` all began with the identical `i tolerate you more than anyone else, dumbass - don't make me say it again.` (only the follow-up sentence varied).
  - **Junk explicit fact:** "i hate mushrooms, remember that" stored explicit fact value `that`; summary replied `I remember that your favorite food is biryani, you are allergic to peanuts, your sister is Mia, and that.` (fixed this pass).
  - **Invented details in teach turns:** "after eating toast for breakfast", "biryani is just toast", "before you die of boredom" - ungrounded filler; tenant-like LLM noise.
- **Comparison with prior live probes:** prior `live_tag_probe.log` (12 turns, 7 retries) had the same failure classes ("I HATE YOU" -> "stop screaming at me...", "I WAS WINNING" -> overly sweet "that sucks, bro...", "goodnight sara" -> "kick you out of this house"); prior `live_mem_probe.log` (7 turns) showed the same sweet direct-recall lines. So these are not fresh-run one-offs. The docs' earlier claim that tag-probe serious turns were "handled non-mockingly" is not reproducible and has been corrected.

### 1b.4 Fixes applied in this pass (and post-fix verification)

1. **`backend/memory/direct_recall.py`** - episode embeddings are computed on demand when async embedding hasn't landed yet (`_episode_embedding_vector(ep)` None -> `svc.embed_query(episode_embedding_text(ep))`, normalized). Fixes `memory_e2e` cross-session boss-episode recall: 12/13 before, **13/13** fresh.
2. **`backend/memory/extract.py`** - `add_explicit_reminder` now rejects filler captures (`that`, `this`, `it`, `that one`, `this one`, `something`, `anything`, `nothing`), so "i hate mushrooms, remember that" no longer stores explicit value `that`.
3. **`backend/memory/direct_recall.py`** - the favorites branch now returns `None` for "what's **your** favorite X?" (Sara's own favorites) when no matching self fact exists, instead of answering "You haven't told me your favorite animal/dessert yet". The LLM answers in persona.
4. Tests added in `tests/conversation_quality_test.py` for (2) and (3); compileall ok; **hermetic 10/10 PASS** (re-run cleanly after all edits; `conversation_quality_test.py`, `streaming_pipeline_test.py`, memory/embedding/VAD/GPU tests all rc=0).
5. **Targeted live verify** (`fresh_fix_verify.log`, 11 WS turns on restarted backend, viewer `audit_fix_verify`): summary now `I remember that your favorite food is biryani, you are allergic to peanuts, and your sister is Mia. What else is on your mind?`; `what's your favorite animal?` -> `cats are the only animals worth mentioning because they're annoying enough to deserve my time.`; `what's your favorite dessert?` -> LLM answer (cheap ice cream line); DB facts for viewer: no value `that`, `pref:neg:mushrooms` present, direct recalls correct. But the teach turns in this verify were still odd (`fuck, why are we even talking about this? you're just being weird again.`; `if i die of an allergic reaction on our last date, you're the one to blame...`), and direct recall still returned the same sweet template lines in turns 8-11.
6. **`backend/prompts.py`** module docstring updated to describe the current architecture (rude tsundere roaster, LLM-emitted leading tag, speech_style tag map); comment-only, no behavior change. Mirror check: `config/persona.md` == `DEFAULT_PERSONA_PROMPT` (9,836 chars).

### 1b.5 Verdict - unit vs live

- **Hermetic 10/10 and all functional live tests pass** - architecture, lifecycle, precision policy, privacy, model controls, memory persistence/embeddings/hybrid recall, WS/audio plumbing, single-load and latency are solid.
- **Live conversational quality is not at the claimed bar.** A 4B Q4 model at temp 0.64 ignores parts of the 9.8k-char persona under real multi-turn conditions: serious/sad turns get mocked, "stop ..." becomes a formula, earlier topics bleed in, direct-recall answers are still predefined non-sara sweet templates with fixed tags and a repeated tsundere line, and the last 60-turn run did not reproduce the documented best repetition metrics.
- **Why unit tests didn't catch it:** the hermetic tests check prompt text, regex gates, direct-recall determinism and candidate parsing; they never call the LLM. The long60 strict test checks structural metrics (multi-Q, duplicates, phrase counts) but not semantic coherence/persona fit, and the earlier docs cited one lucky/best run as if it were stable.
- **Open items (not fixed this pass):** (a) route direct-recall answers through LLM phrasing or rewrite/rotate them into Sara's voice and remove fixed tags; (b) strengthen serious/sad handling in live behavior (currently prompt-only; consider validation that is not keyword mood routing or a model/prompt change); (c) reduce the "stop ..." formula and topic bleed in long conversations - likely needs prompt/model/temperature tuning and content-level checks; (d) `STYLE_EXAMPLE_BANK` still holds legacy softer lines (e.g. "love you too...", "appreciate you too..."); few-shot is disabled by default (`LLM_FEWSHOT_EXAMPLES=0`), so they are not injected unless explicitly enabled - the module docstring now matches the current architecture; (e) tag diversity (only 5/9 tags, `annoyed` 8/16).

---

## 2. Changes in the latest pass

> Historical record of the `c68934b` refactor pass (LLM-owned replies/tags/persona/memory/installer). The fresh live re-validation and its follow-up fixes/tests are in §1b; where §2 or §3.2 claims live conversational quality, §1b.2-§1b.5 supersede it.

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

### 3.2 Earlier live checks (pre-fresh pass - partly superseded by §1b)

> Historical notes from the earlier pass; the fresh re-validation in §1b supersedes the persona/quality claims and the 60-turn numbers as current status.
- `scripts\verify_install.py`: **Install verification PASSED** (17 PASS / 0 fail; all models, llama-server, venv, memory DB path, embeddings, Electron, frontend dist, Node present).
- `precision_check.py`: **Precision policy: OK**.
- `ws_control_test.py`: **All control-plane checks passed**.
- `ws_e2e_test.py`: **errors: []** (voice + typed turns, in-memory TTS frames).
- Tag probe (12 turns, isolated viewer): 0 fallbacks, 0 errors, 3 retries, 0 missing tags; tags observed `neutral, annoyed, sympathetic`; examples: "i'm serious." -> "seriously? okay, fine. what's actually wrong? you sound like you're stuck somewhere in there. tell me." `[neutral]`; "sometimes i wonder what i'm even doing with my life" -> "you're actually sounding like you're stuck somewhere deep inside that brain of yours, so stop pretending it's just a joke and tell me what's actually happening." `[neutral]`; "I WAS WINNING" -> "you lost because you let an internet glitch decide your fate, idiot." `[annoyed]`; "goodnight loser" -> "...we gotta talk tomorrow before you spiral again." `[sympathetic]`.
- Memory probe (7 turns, viewer sara_memlive): taught favorite biryani, peanut allergy, sister Mia -> direct recall "Your favorite food is biryani...", "You're allergic to peanuts...", "Your sister is Mia...", summary "I remember that your favorite food is biryani, you are allergic to peanuts, and your sister is Mia."; health facts=15, embeddings 15/15 current.
- Long 60-turn run (historical, documented best): 0 fallbacks, 0 errors, avg 1590.0 ms, unique 99/99, dup 0, multiQ 1, phrase4 113 / phrase5 46. Fresh re-run (§1b.2): avg 1523.8 ms, 70/70 sentences, multiQ 0, dup 0, phrase4 145 / phrase5 69, plus content-review failures ("stop ..." formula in 33/60, topic bleed, role/answer errors, serious/sad turns mocked).

### 3.3 Frontend
- No UI source changes in this pass; existing frontend already consumes `speech_tag`/`emotion`/`emotion_intensity` (avatar-reactions emotion presets: neutral/happy/excited/playful/sympathetic/curious/sad) and handles missing `user_emotion`. Prior pass: `node --test tests/` 58 pass, `npm run lint` clean, `npm run build` ok; `dist` present and verified by `verify_install.py`.

---

## 4. Runtime notes / limitations

- **VRAM:** Qwen3.5-4B Q4_K_M + int8 VoXtream3 + int8 Audio8 + CPU hs-embed + CPU VAD fit the 6 GB RTX 4050; backend start ~30-60 s (cold ~80 s), sequential load.
- **Latency:** fresh 60-turn run avg 1523.8 ms / median 1453.5 ms (documented best 1590.0/1420.0; latest prior live 1938.6/1731.1) with 19/60 turns retried for tag/coherence/template rejection. Still ~1.5-1.9 s average per turn incl. TTS generation; latency varies with model/power state and retry count.
- **4B variance / live quality:** model randomness is larger than the earlier pass claimed. Fresh probes showed serious/sad turns still mocked, formulaic "stop ..." phrasing (33/60 long-run replies), earlier-topic bleed, and narrow tag variety (5/9 tags; `annoyed` 8/16 in the tag probe). Hard safety/role/tag/template/coherence gates reduce structural failures but do not guarantee persona fit; see §1b.5 open items.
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
