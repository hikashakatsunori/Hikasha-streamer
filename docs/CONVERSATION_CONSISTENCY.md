# Brain Consistency & Long-Conversation Testing

**Last updated:** 2026-12-23

This document describes the current Hika conversation pipeline and the
long-conversation/identity testing used to keep her natural, warm, consistent
and responsive. Older Luna-1.5B/1B/RpRMax notes were superseded and removed.

---

## 1. Current pipeline

- **Model:** `unsloth/Qwen3.5-4B-GGUF` (`Qwen3.5-4B-Q4_K_M.gguf`, 2.74 GB),
  served by llama-server's OpenAI-compatible `/v1/chat/completions` with the
  Qwen3.5 chat template and native thinking disabled. The base 4B was chosen
  after integrated conversation testing showed warmer, richer, better-grounded
  replies than the raw-benchmark-fastest RpRMax 4B (~1 s raw LLM/turn vs
  ~0.5 s; still responsive with the 8-bit TTS on the 6 GB card).
- **Persona (`config/persona.md`):** Hika is a young woman, Hikasha's closest
  friend, made by Hikasha, living with him in Nantan, Kyoto. Warm, cute, a
  little silly/ditzy but not stupid; simple everyday English; short sentences;
  answers questions first; leads when Hikasha has nothing to say; does not
  repeat questions; never invents shared memories or fake pets/jobs/family;
  has a few simple consistent likes (rainy days, sweet snacks, cats, ramen,
  clumsy in the kitchen; stays home, no pets). No example dialogue is embedded
  in the prompt (the model copied it verbatim).
- **Prompt layout (prefix-cache friendly):**
  - One static leading `system` message: persona + `Who is who` grounding +
    plain-ASCII/no-tags rules. Nothing dynamic is placed in the system message
    (Qwen3.5 also rejects late system messages).
  - Raw conversation history (`user`/`assistant`) up to 32 messages / 6400
    chars with **hysteresis trimming** to about half when full.
  - Per-turn dynamic tail after the raw user text: retrieved memory notes,
    retry hint, and a small **situation directive**:
    - asks Hikasha's question to be answered first;
    - if Hikasha says "you go first"/"share your thoughts", tells Hika to talk
      first with a small thought (never asks "what's on your mind?");
    - if Hikasha has nothing to say ("I don't know", "nothing", "empty brain",
      low-content), tells Hika to lead with one simple thought from a rotated
      everyday topic (drink/snack, song/movie, weather, clumsy moment, small
      plan);
    - if Hikasha complains about repetition, tells Hika to apologize simply,
      not ask a question, and share something different.
- **Memory notes and identity:**
  - Core identity facts (`profile:name`, `location`, `developer`,
    `companion`, seeded with `source_session=core-identity`) are kept in
    SQLite for deterministic direct recall but **excluded from prompt notes**
    (identity is in the system prompt; old "Your name is Hikasha" memory lines
    caused Hika to confuse herself with Hikasha).
  - Hikasha's viewer facts are rendered as **attributed first-person quotes**:
    `Hikasha told you these things about himself. They are about HIM, not
    about you (Hika)` then `- Hikasha said: "My favorite snack is mango sticky
    rice."` This prevents Hika from saying "my favorite snack is..." using
    user facts.
  - Hika's own few self facts are seeded in `scope=self`
    (`self:core:rain/snacks/cats/favorite_food/clumsy`) and rendered under a
    separate `Your own recorded memories (you are Hika, not Hikasha)` section.
    User reminders like "remember that you baked..." are stored as Hika's
    memories, not Hikasha's.
  - Episodes are **selective**: only personal facts, plans, events, feelings
    with context, or stories are stored in RAM. Small talk, filler, questions,
    meta-chatter ("you go first", "I want to talk", "nothing much") and
    duplicate turns are skipped. A 9-turn probe created 1 episode (the single
    meaningful personal statement), not 9.
  - Embeddings (`hs-embed-1` CPU ONNX) are kept resident by default
    (`EMBEDDING_IDLE_UNLOAD_SECONDS=0`), and facts/episodes are embedded
    asynchronously with coverage reported in `/api/memory` and `/health`.
- **Generation, gates and fallbacks:**
  - Default one candidate draw, `LLM_N_PREDICT=220`, temp 0.72.
  - `_reply_is_conversational` rejects empty/letterless output, assistant
    boilerplate, role swaps, self-pity/no-friends persona breaks, invented
    shared memories ("that time we...", "we went... last week"), and fake
    persona details (my cat/job/family).
  - `_reply_is_repetitive` rejects repeated questions (same/near-same
    normalized question in the last 8 replies), near-duplicate whole replies,
    recycled substantial sentences, and repeated distinctive content bigrams
    across the last 10 replies unless Hikasha's current message is about that
    topic.
  - One retry with a short natural hint, then natural fallbacks (including
    conversation-leading lines when Hikasha is stuck and an apology line when
    he complains about repetition).
  - Cleanup strips stray bracket tags, markdown, stage directions/narration,
    meta leaks and non-ASCII, caps at five sentences; no keyword scoring gates.
- **Direct recall:** deterministic answers for Hikasha's name/job/study/
  favorites/pets/people/activities/identity/episodes and Hika's own facts
  ("what did you bake?", "what do you like?", "what is your favorite food?").
  Direct recall bypasses the LLM (~0.1 ms) and takes the normal TTS path.
- **Sentence streaming to TTS:** chosen reply sentences go to deltas + TTS
  worker in order; `assistant_final` is authoritative. TTS is 8-bit
  weight-only (int8, TorchAO) and frees VRAM headroom for streaming.

---

## 2. Harnesses

- `tests/conversation_quality_test.py` - hermetic cleanup, gates, repetition,
  prompts, memory extraction/noise filtering, episode gating, core identity
  prompt exclusion, self-memory and direct recall tests.
- `tests/streaming_pipeline_test.py` - hermetic pipeline/TTS/events/guards.
- `tests/memory_unit_test.py`, `tests/conversation_memory_test.py`,
  `tests/memory_embedding_test.py`, `tests/embedding_*_test.py` - memory and
  embedding behavior.
- `tests/long_conversation_test.py` - 60-turn scripted conversation through
  the full WebSocket pipeline (`--mode ws`) or directly against llama-server.
  Fixtures: `tests/fixtures/long_conversation_turns.txt` (153 turns) and
  `tests/fixtures/repetition_stress_turns.txt` (40 low-content turns).
- `tools/benchmarks/model_benchmark.py` + `conversation_eval_turns.txt` -
  consistent 24-turn raw model comparison (see `docs/BENCHMARKS.md`).

### Reproduce the live long run

```powershell
$env:PYTHONUTF8 = '1'
C:\Users\hikasha\HikashaAI\venv\Scripts\python.exe tests\long_conversation_test.py `
  --mode ws --turns 60 --clear-memory
```

The run is destructive to memory (it clears it); restore/rebuild memory
afterward if needed.

---

## 3. Final live results (60 turns, full WS pipeline, Qwen3.5-4B base Q4_K_M)

| Metric | Result |
|---|---:|
| Summary elapsed (`total_turn_ms` sum) | 75.8 s |
| Average turn metric | **1263.8 ms** |
| Median turn metric | **1194.8 ms** |
| Wall clock for 60 turns (incl. TTS pacing) | 198.5 s |
| Fallback replies | 3 |
| Retries (attempts > 1) | 8 |
| Exact / near duplicates | 0 / 0 |
| Repeated closing questions (all / window 8) | 0 / 0 |
| Multi-question replies | 5 |
| Replies without a question | 21 |
| Unique sentences / total sentences | 186 / 187 |
| Mean user/reply lexical overlap | 1.32 |
| Zero-overlap turns | 21 |

Latency audit (base Q4_K_M + 8-bit TTS): REST `/health` p95 3.04 ms,
`/api/info` p95 2.52 ms, WS ping p95 0.29 ms, connect->ready 26.1 ms;
typed turn `assistant_final` 1163.8 ms (server llm 880.8 ms), first binary TTS
frame +0.90 ms transport overhead; voice turn ASR 678.5 ms + LLM 885.5 ms +
TTS first frame 373.7 ms = 2402 ms estimated voice-to-first-audio including
400 ms endpoint.

---

## 4. Qualitative checks and remaining variance

- The user-log scenario (long stretches of "I don't know", "empty brain",
  "you go first", "you're repeating") now gets varied leading thoughts and
  simple apologies instead of the same "what's on your mind?" question; role
  swaps and fake shared memories are rejected by guards.
- Memory probe (9 turns): one episode stored (only the meaningful personal
  statement), facts `favorite:snack` and `activity` extracted, embeddings
  current 19/19, and direct recall answered favorite snack / learning piano /
  Hika's likes / Hika's baked cookies correctly.
- Remaining variance is normal 4B behavior: occasional generic or quirky
  wording, occasional repetition that gets retried/fallback, and invented
  small details (a movie, a song) that are about Hika alone. These are bounded
  by the prompt and guards rather than eliminated.
