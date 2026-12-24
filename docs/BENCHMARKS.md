# Benchmarks & Measurements - RTX 4050 Laptop (6 GB) / Core 5 210H / 16 GB RAM

**Last updated:** 2026-12-24

> **Current stack:** brain **Qwen3.5-4B base, Q4_K_M
> GGUF** (2.74 GB), TTS **VoXtream3 8-bit weight-only** (TorchAO
> `int8_weight_only`, 221 linear weights with 8-bit weights, bf16 compute), ASR
> **Audio8-ASR-0.1B 8-bit weight-only** (TorchAO `int8_weight_only`, 177 linear
> layers, bf16 compute), **FireRedVAD Stream-VAD CPU-only** (loaded once and
> shared), and **hs-embed-1 INT8 ONNX** memory embeddings on
> **CPUExecutionProvider** (384-dim, pinned revision, resident in RAM by
> default, no added VRAM).
>
> Numbers were measured on this laptop; latency varies roughly +/-15-25% with
> power state and background GPU load. Historical Luna/1.5B/Q8 measurements are
> superseded and removed from this document.

Environment: Windows 11, NVIDIA driver 621.47, RTX 4050 Laptop GPU (6 GB),
PyTorch 2.8.0+cu128, Python 3.12, llama.cpp CUDA build `b13412`,
`llama-server -ngl 99 -c 6144 -np 1 -fa auto`, 400 ms VAD endpoint, cloned
voice `hikasha` (4.78 s reference).

---

## 1. Brain model selection (24-turn consistent conversation benchmark)

Tool: `tools/benchmarks/model_benchmark.py` with
`tools/benchmarks/conversation_eval_turns.txt` (24 fixed turns covering
greetings, work stress, food, pets, memory callbacks, correction, good news
and identity questions). Each candidate was loaded in its own llama-server on
port 8080 with raw `/v1/chat/completions` (temperature 0.7, own chat template)
so the comparison reflects model quality rather than pipeline heuristics.

| Candidate | Size | Avg ms/turn | Median ms | Avg words | Avg sentences | Question replies | Zero-overlap turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen35_4b_rprmax_q4 | 2.71 GB | 496.6 | 444.2 | 14.1 | 2.33 | 8 | 12 |
| **qwen35_4b_base_q4 (selected)** | 2.74 GB | 927.0 | 894.3 | 33.5 | 2.67 | 10 | 10 |
| qwen35_4b_erebus_q4 | 2.78 GB | 978.2 | 935.8 | 35.4 | 3.75 | 19 | 9 |
| gemma3_4b_q4 | 2.49 GB | 975.8 | 958.6 | 31.8 | 3.79 | 21 | 15 |
| qwen3_4b_2507_q4 | 2.50 GB | 1204.1 | 1215.8 | 50.8 | 4.58 | 16 | 10 |
| current_2b_rp (Qwen3.5-2B roleplay Q6_K) | 1.61 GB | 820.0 | 772.2 | 52.6 | 5.54 | 23 | 5 |
| qwen35_2b_base | 1.57 GB | 646.3 | 634.3 | 42.2 | 3.29 | 20 | 9 |
| qwen35_2b_trelis | 1.56 GB | 653.4 | 650.8 | 40.7 | 4.62 | 13 | 10 |
| rpmini_3b_q5 | 2.32 GB | 2170.5 | 2417.3 | 98.5 | 6.67 | 16 | 8 |

No exact or near-duplicate replies or empty replies were produced by the 24-turn
runs. Supporting older 1.7B-2.6B scenario runs (LFM2.5-2.6B, LFM3-1.7B,
Llama-3.2-1B, Spark-1.7B, Qwen3.5-2B conversational/Q8) were also evaluated
and did not beat the 4B candidates on conversational naturalness.

**Selection rationale:** The raw 24-turn comparison first picked
`qwen35_4b_rprmax_q4` because it was the most concise/fastest 4B (496 ms/turn),
while the base 4B was warmer but a little more verbose (927 ms/turn). After
integrating the new persona, role-grounding prompt, selective memory and reply
guards, an integrated empty-conversation test showed RpRMax often produced
very short/childish lines and lost conversational richness, while
`qwen35_4b_base_q4` was clearly warmer, answered questions better, kept the
user/Sara roles straight, handled memory notes naturally ("your favorite snack
is mango sticky rice"), and kept conversational continuity. Its ~1 s raw LLM
turn (roughly +0.4 s over RpRMax) is still responsive with the 8-bit TTS on the
6 GB card, so the base 4B Q4_K_M is the final brain. Erebus was chatty and
asked too many questions; Gemma3 fabricated shared family memories;
Qwen3-2507 was verbose; RP-mini-3B produced long roleplay narration and was
slow; the 2B models were verbose/hallucinatory and the old 2B roleplay model
was rejected by the user. The earlier base-model quirks (invented job,
calling the user "Sara", an off-topic remark) are now directly addressed by
the rewritten persona, identity/memory layout and reply guards.

The chosen weights were moved to
`%HIKASHA_HOME%\models\qwen-3.5-4b-base\Qwen3.5-4B-Q4_K_M.gguf`
and integrated with `backend/config.py` (`LLM_REPO_ID`, `LLM_MODEL_FILENAME`,
`LLM_MODEL_DIRNAME`).

---

## 2. Integrated pipeline (4B + TTS + ASR + VAD + embeddings on 6 GB)

Typed WebSocket conversation on the live backend (persona, memory retrieval,
streaming TTS, 8-bit TTS):

| Metric | Measured |
|---|---:|
| Cold first LLM reply | ~1.0-2.0 s (first prompt prefill + warmup) |
| Warm LLM reply (normal turns) | **0.6-1.3 s**, longer replies up to ~2.4 s |
| Warm prompt eval per turn | **~150-320 ms** (KV prefix reuse) |
| Wall time send -> `assistant_final` | **~0.81 s** (fresh latency audit; server llm_ms 795.5 ms) |
| Wall time send -> first TTS audio | **~1.14 s** (fresh audit; pipeline_first_audio 1136.7 ms; full typed turn incl. TTS synthesis 2231.8 ms, tts_first 187.0 / tts_total 1281.8) |
| Direct recall turns (name/job/pasta/sister/coding project/self likes) | ~0.1 ms LLM, 0.5-1.1 s wall incl. TTS |
| TTS first frame / synthesis | ~186 ms first frame; ~1.9 s wall to synthesize 7.6 s audio (8-bit weights) |
| Memory query embedding (CPU) | ~12-55 ms warm |
| 60-turn live long conversation (documented best run, `long60_llm_emotion3.log`, 12:10) | 1590.0 ms avg turn metric, 1420.0 ms median, 95.4 s elapsed / 191.3 s wall, 0 fallbacks, 18 retries (3-attempt tag/coherence/template gate), 0 dup sentences, 99/99 unique sentences, 1 multi-question, phrase4 repeats 113, phrase5 46 (prior pass with templates/fallback pools: 1330.9 ms avg, 0 fallbacks, 2 retries, 167/167 unique) |
| 60-turn live long conversation (fresh re-validation, `fresh_long60_run1.log`, 13:17) | **1523.8 ms avg, 1453.5 ms median, 91.4 s elapsed / 184.3 s wall, 0 fallbacks, 19 retries, 0 multi-Q, 0 dup sentences, 70/70 unique sentences, 53 no-question, mean overlap 1.05, phrase4 repeats 145, phrase5 69, top "like some kind of" 9x.** Strict metrics pass, but content review found 18/60 replies starting with "stop" (33/60 contain it), topic bleed, role/answer errors, and serious/sad turns mocked; the documented best phrase-repetition/depth numbers were not reproduced. Latest prior live run (`live_long60_final.log`, 12:47): 1938.6 ms avg / 1731.1 median / 116.3 s / 24 retries / 92/92 sentences / phrase4 219 / phrase5 112. |
| 100-turn live long conversation | 1455.2 ms avg, 1657.4 ms median, 346.9 s wall, 0 fallbacks, 3 retries, 0 dup/closing-Q repeats, 305/308 unique sentences |
| Backend startup to `/health` ready | ~20-50 s recent runs |
| GPU after warm-up | process allocated ~1500 MB (8-bit TTS + 8-bit ASR); ~0.9 GB free at startup in recent runs |

Key latency fix: the prompt keeps one static leading `system` message and raw
`user`/`assistant` history (up to 80 messages / 12000 chars, gently trimmed to
~80% when full), while memory notes and generic retry hints (no mood/situation
directives) are appended to the current user turn. Before
this change the dynamic memory note lived in the system message (and the
history window slid every turn), and later a verbose older-turn recap was also
appended each turn, so llama-server re-evaluated ~800-1100 prompt tokens per
turn (~2.5-3.3 s LLM). After removing both sources of tail churn, only the
small new tail is evaluated on warm turns.

TTS quantization (TorchAO `int8_weight_only`, 221 linear layers, `proj_mus`
kept bf16 for its raw weight view) reduced process GPU allocation from ~1900 MB
to ~1500 MB while preserving healthy output (3.2 s sample: peak 0.307, RMS
0.069, no clipping; synthesis ~0.7 s).

VRAM note: the 4B Q4 brain, 8-bit VoXtream3 and 8-bit Audio8 fit alongside the
Windows desktop on the 6 GB card with more headroom after TTS quantization
(process allocated ~1.5 GB vs ~1.9 GB before; device free ~0.9 GB at startup
in recent runs). Streaming TTS is enabled when free VRAM is above ~320 MB;
below that the pipeline falls back to generating the full reply before TTS.
Close GPU-heavy apps (games, browsers with hardware acceleration, NVIDIA
Broadcast filters) for best latency.

---

## 3. Precision policy

`tests/precision_check.py` against a live backend: **Precision policy: OK**

- LLM: Qwen3.5-4B base Q4_K_M GGUF, llama-server CUDA
- TTS: VoXtream3 int8 weight-only (8-bit weights, bf16 compute,
  221 quantized linear layers), CUDA; quantized TTS output verified (healthy
  level, no clipping, similar latency to bf16)
- ASR: Audio8-ASR-0.1B int8 weight-only (8-bit weights, bf16 compute,
  177 quantized linear layers), CUDA
- VAD: FireRedVAD stream engine CPU-only, loaded once and shared
- Embeddings: hs-embed-1 INT8 ONNX on CPUExecutionProvider, 384-dim
- Memory: persistent SQLite facts + embeddings; direct recall and prompt
  injection verified

---

## 4. Memory / embedding benchmarks

Hybrid retrieval weights (`semantic 0.65`, `lexical 0.35`,
`min_similarity 0.40`, `min_hybrid_score 0.30`, `relative_cutoff 0.89`) and the
hs-embed-1 integration were calibrated with
`tools/benchmarks/build_memory_benchmark_dataset.py` and
`tools/benchmarks/embedding_retrieval_benchmark.py`. Historical raw result
files and the detailed memory integration audit remain in
`docs/AUDIT_REPORT.md` (note the prompt/model updates recorded at the top of
that audit).

VAD CPU benchmark: `tools/benchmarks/vad_cpu_benchmark.py` (no CUDA init;
real-time factor well below 1 on CPU).

---

## 5. Historical validation probes (2026-12-23 evening, Qwen3.5-4B base + 8-bit TTS)

> Historical snapshot. For the latest fresh live re-validation (2026-12-24) and
> the live conversational quality failures found there, see
> `docs/AUDIT_REPORT.md` §1b and §2 above.

Run against the rebuilt backend on the latest code (fresh `probe_*` viewers,
text over the real WebSocket pipeline, TTS streaming active):

| Probe | Turns | Result |
|---|---:|---|
| Replayed user log (`logfix3`) | 43 | 0 fallbacks; 0 role swaps / stray "he" / "Sara" vocatives / random self-fact injections; accepts "Little Do You Know" after correction; ramen/bath/heater/honey-tea continuity holds; 1 meaningful episode stored, no bogus cat preference/topic |
| Natural conversation (`probe_nat2`) | 35 | 0 fallbacks; 14/14 direct recalls (name, job, snack, favorite update, guitar, bookshelf, summary, creator, location, self likes, finished project); self reminder acknowledged as Sara's own; false beach memory answered honestly ("I don't remember us going to the beach last week"); 7 meaningful episodes, clean facts |
| Local-path acceptance (`local`, restored clean DB) | 12 | name/location/creator/preferences ("what do I like?", "what kind of games do I like?", "do you remember what I like?"), self likes/favorite food all correct; "what did you bake?" honest; "you go first" leads; 0 new episodes, 12/12 embeddings current |
| Timing on probes | 43 / 35 / 12 | ~2.8 s / ~2.1 s / ~1.5 s wall sample per turn including TTS pacing (LLM ~0.6-1.3 s; direct recall ~0.1 ms + TTS) |
| VRAM stability audit (`--confirm-clear`) | 8 mixed | 8/8 PASS (final battery): reserved flat 1912 MB, allocated 1533 MB flat, min free 982 MB, 0 failures, memory cleared |
| Memory E2E cross-session (`--confirm-clear`) | 2 sessions | 13/13 PASS: facts + 2 episodes, recall name/job/favorite/boss/episode in a new session, clean clear |
| Electron app smoke (real UI via CDP) | 1 typed turn | overlay Live2D + Sara panel rendered, WS connected, typed message streamed reply "Yes, I heard you loud and clear..." (reply 1.4 s, audio 4.2 s), 0 renderer errors, 0 new episodes |

Known residual 4B variance: occasional small self-contradiction ("I do not know
the song ... but I like the piano version"), invented tiny details about Sara
alone, or slightly awkward phrasing. Role/memory/continuity errors seen in the
user's original log are guarded and no longer reproduced in these probes.
