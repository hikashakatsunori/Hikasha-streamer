# Hikasha Backend — Integration Contract (v1)

This backend is UI-agnostic. It exposes one realtime WebSocket for a phone-call
session and a few REST helpers. The avatar/UI can be built independently and
talk to this service at `http://127.0.0.1:8765`.

```
Browser / UI  <──WebSocket + REST──>  FastAPI backend (127.0.0.1:8765)
                                          ├─ FireRedVAD Stream-VAD     (CPU)
                                          ├─ hs-embed-1 INT8 ONNX      (CPU, 384-dim memory embeddings)
                                          ├─ Audio8-ASR-0.1B           (CUDA or CPU)
                                          ├─ llama-server              (Qwen3.5-4B base Q4_K_M / Sara, 127.0.0.1:8080)
                                          └─ VoXtream3 + voice cloning (CUDA)
```

- **WebSocket:** `ws://127.0.0.1:8765/ws/chat` (optional `?viewer_id=<id>`; also accepted in `start`/`config` messages; defaults to `local`)
- **REST base:** `http://127.0.0.1:8765`
- **OpenAPI docs:** `http://127.0.0.1:8765/docs`
- One WebSocket connection = one call session (its own VAD state and chat history).

---

## 1. Audio formats

| Direction | Format |
|---|---|
| UI → backend (binary WS frames) | **16 kHz, mono, signed 16-bit little-endian PCM** (`s16le`). Send 20–40 ms chunks (640 or 1280 bytes) continuously while the call is active. |
| Backend → UI (binary WS frames) | **24 kHz, mono, signed 16-bit little-endian PCM** (`s16le`), 80 ms frames (1920 samples = 3840 bytes). These frames belong to the most recent `tts_start`. |

Microphone capture requirements in the UI:

- Use `getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } })`.
- Browser AudioContext commonly runs at 44.1 or 48 kHz. Downmix to mono and resample to **16000 Hz**, convert Float32 `[-1, 1]` to Int16, and send `ArrayBuffer`s over the WebSocket. (An AudioWorklet with linear/polyphase resampling works well; an OfflineAudioContext/ScriptProcessor fallback at ~20 ms chunks is fine too.)
- Keep sending silence chunks while the call is connected: FireRedVAD needs silence after speech to detect the endpoint. If the UI stops capturing/streaming during a pause, VAD cannot close the turn.
- Speaker playback must go through the same AudioContext/device while `echoCancellation` is on so the assistant's voice is cancelled from the mic signal. Keep playback volume moderate.

Text frames (`string`) are JSON control messages. Binary frames are always audio.
There is no JSON wrapper around audio.

---

## 2. Typical turn

```
UI:  [binary PCM ...]                 (user talks)
S:   {"type":"state","state":"user_speaking"}
S:   {"type":"vad","speech":true,"prob":0.81}
UI:  [more binary PCM ... then silence]
S:   {"type":"state","state":"thinking","turn_id":"ab12-t1","source":"voice"}
S:   {"type":"transcript","role":"user","text":"Hey, are you there?","final":true,"empty":false,"turn_id":"ab12-t1","source":"voice","asr_ms":266.0,"audio_ms":3155.0}
S:   {"type":"assistant_start","turn_id":"ab12-t1"}
S:   {"type":"assistant_delta","turn_id":"ab12-t1","delta":"i'm here. rough day, huh? what happened?"}
S:   {"type":"tts_start","turn_id":"ab12-t1","sample_rate":24000,"format":"s16le","channels":1,"voice":"hikasha"}
S:   [binary 24 kHz PCM frames ... 80 ms each]   (may begin while the reply is still streaming)
S:   {"type":"assistant_delta","turn_id":"ab12-t1","delta":"What happened at work?"}
  {"type":"assistant_final","turn_id":"ab12-t1","text":"i'm here. rough day, huh? what happened?","llm_ms":628.5,"llm_first_reply_ms":44.6,"llm_first_sentence_ms":210.3,"streaming_tts":true,"attempts":1,"fallback_used":false,"speech_tag":"sympathetic","emotion":"sympathetic","emotion_intensity":0.72}
S:   {"type":"state","state":"speaking","turn_id":"ab12-t1"}
S:   [binary 24 kHz PCM frames ...]
S:   {"type":"tts_end","turn_id":"ab12-t1","audio_ms":2000.0,"frames":25,"sample_rate":24000}
S:   {"type":"metrics","turn_id":"ab12-t1","source":"voice","asr_ms":331.1,"llm_ms":628.5,"tts_first_frame_ms":340.7,"tts_total_ms":609.5,"tts_audio_ms":2000.0,"tts_errors":0,"endpoint_silence_ms":400.0,"pipeline_first_audio_ms":1300.3,"voice_to_first_audio_est_ms":1700.3,"total_turn_ms":1571.3,"speech_tag":"sympathetic"}
S:   {"type":"state","state":"listening"}
```

Normal chat turns are sentence-streamed: cleaned sentences arrive as
`assistant_delta` one sentence at a time after HikaBrain picks a usable
candidate (default 1 draw, `LLM_CANDIDATES=1`; the chosen reply's cleaned
sentences are emitted in order; TTS may already be speaking earlier
sentences), then `assistant_final`. Raw model tokens and any stray leading
`[tag]` markers are never forwarded. Direct-recall turns and the low-VRAM
non-streaming fallback send a single delta with the full reply. Treat
`assistant_final.text` as the authoritative reply text (plain ASCII, no
emojis/tags).

---

## 3. Client → server control messages (JSON text frames)

### `start` (optional)
Sent after connecting to configure the session. The server already sends
`ready` with defaults, so this is optional.
```json
{"type":"start","config":{"barge_in":false,"voice":"hikasha","language":"en","thinking":false,"viewer_id":"local"}}
```
`viewer_id` is optional (also accepted as a top-level `start` field or in
`config`, and as `?viewer_id=` on the WebSocket URL); it scopes long-term
memory reads/writes to a stable viewer while `hikasha` self memories stay in
their own `self` scope. Sanitized to `[a-z0-9_-]`, max 64 chars.
Server replies:
```json
{"type":"started","session_id":"ab12cdef01","barge_in":false,"thinking":false,"voice":"hikasha","language":"en"}
```
Valid voices are listed in `ready.voices` / `GET /api/info`: `hikasha` (cloned
from `hikasha-voice/hikasha-voice.wav`), `builtin_female`, `builtin_male`.
`barge_in: false` is the **default** (half-duplex, matching `BARGE_IN=0` and
the desktop UI): microphone frames are ignored while Hikasha is thinking or
speaking, so speaker echo can never cancel her reply or be transcribed as a
user turn. With headphones you can opt in to `barge_in: true`, which lets a
sustained loud near-field voice interrupt the assistant (an echo guard still
raises the backend start RMS floor to `barge_min_rms`, default 0.05, while TTS
is audible); with `false`, use `interrupt`, `text`, or wait.

### `config`
Change settings mid-call (takes effect immediately, history is kept):
```json
{"type":"config","config":{"barge_in":true,"voice":"builtin_female","language":"en","thinking":true}}
```
Server replies `{"type":"config_updated","barge_in":true,"thinking":true,"voice":"builtin_female","language":"en"}`.
An invalid voice id produces an `error` with `code:"invalid_voice"`.
`thinking` (default `false`) controls the private plan. OFF: no planning call
is made and `assistant_final.thought` is omitted (faster). ON: a separate
one-shot private request asks Sara for a 3-line plan, sanitized to
`1. INTENT: …\n2. STATE: …\n3. PLAN: …` and carried in
`assistant_final.thought`. The thought is shown only in the Thought box; it is
never spoken, added to prompt history, sent to TTS, or stored in memory.

### `text`
Typed message; skips VAD/ASR and goes straight to Sara + TTS. Any active
assistant turn is cancelled and the mic VAD buffer is reset.
```json
{"type":"text","text":"What are you up to right now?"}
```
The server does **not** echo a `transcript` for typed input; it responds with
`state:thinking`, `assistant_start`, `assistant_delta`, `assistant_final`,
`tts_start`, audio frames, `tts_end`, `metrics`, `state:listening`.

### `interrupt`
Immediately cancel the assistant's in-flight turn (thinking or speaking):
```json
{"type":"interrupt"}
```
If a turn was active, the server sends `tts_cancel` (when TTS had started) and
`turn_cancelled` with `reason:"user_interrupt"`. If nothing was active it sends
`{"type":"interrupted","had_active_turn":false}`.

### `commit`
Push-to-talk / manual endpoint. Feed this if the UI uses push-to-talk instead
of (or in addition to) automatic VAD. The server feeds synthetic silence to
FireRedVAD and closes the current utterance immediately. If no utterance was
open it replies `{"type":"commit_ack","utterance":false}`.

### `reset`
Cancel any active turn, clear chat history, reset VAD buffers:
```json
{"type":"reset"}
```
Response: `turn_cancelled` (if needed), `state:listening`, `{"type":"reset_done","session_id":"..."}`.

### `stop`
Cancel the active turn and reset VAD/VAD audio buffers but keep the WebSocket
open. Response: `state:listening`, `{"type":"stopped","session_id":"..."}`.
(The UI can simply close the WebSocket instead.)

### `ping`
Response: `{"type":"pong","ts":1797500000.123}`.

Malformed JSON or unknown types produce an `error` event; they never close the socket.

---

## 4. Server → client events

All JSON events have `"type"`. Most also contain `turn_id` (format
`<session_id>-t<n>`). Events are delivered in order over one writer queue.

| Event | Fields | Meaning |
|---|---|---|
| `ready` | `session_id, protocol_version, input, output, barge_in, thinking, voice, voices, default_voice, language, endpoint_ms` | Sent after per-session VAD state is created (the CPU engine is loaded once at startup). `voice` is the full voice info object (`id, quality, warning, ...`). |
| `state` | `state, ts` (+ `turn_id`, `source` for `thinking`/`speaking`; `emotion`, `emotion_intensity` on `speaking`) | `listening` · `user_speaking` · `thinking` · `speaking`. Drive avatar/UI state from this. Typed turns emit `thinking` immediately with `source:"text"`; voice turns emit `thinking` only after ASR returns non-empty text (empty/noise segments skip it). |
| `vad` | `speech, prob` | Throttled to ~10 Hz during activity and on transitions. `speech` is VAD's current speech state; `prob` is smoothed speech probability. Use for mic level/glow if desired. |
| `transcript` | `role:"user", text, final:true, empty, turn_id, source, asr_ms?, audio_ms?, user_emotion?, user_emotion_intensity?` | Voice recognition result (`source:"voice"`). `empty:true` means ASR found no usable speech; ignore that turn. An empty transcript never changes playback or emits `thinking`. Only emitted for voice input (never for typed text). `user_emotion` (`neutral`,`happy`,`excited`,`tired`,`stressed`,`sad`,`angry`) is a deterministic read of the user's words for expressions/follow-up context. |
| `assistant_start` | `turn_id` | Assistant reply is about to arrive. |
| `assistant_delta` | `turn_id, delta` | Reply text chunk. Normal chat turns are sentence-streamed: one delta per cleaned sentence arrives after a usable candidate is selected (TTS may already be speaking earlier sentences), then `assistant_final` carries the authoritative full text. Non-streaming turns (direct recall, GPU-low-memory fallback) send one delta with the full reply. Deltas never include leading `[tag]` markers. |
| `assistant_final` | `turn_id, text, llm_ms, llm_first_reply_ms, llm_first_sentence_ms, streaming_tts, attempts, fallback_used, speech_tag, emotion, emotion_intensity, source`, optional `thought` | Final cleaned spoken reply. `speech_tag` is the canonical inferred/parsed mood label (`playful, teasing, happy, excited, warm, soft, sympathetic, curious, annoyed, sad, neutral`) and is never part of `text`; `emotion`/`emotion_intensity` are the matching avatar cue (`neutral, happy, excited, playful, sympathetic, curious, sad`). `attempts` is 1 or 2 (initial draw + optional retry); `fallback_used:true` means all candidates were rejected and a natural fallback reply was used. `source` is `voice` or `text`. `thought` is present only when `thinking` is enabled in config (private and never spoken). `llm_first_reply_ms` is time to the first reply token after the prompt; `llm_first_sentence_ms` is time to the first cleaned sentence; `streaming_tts:true` means `tts_start`/audio may have begun before this event. |
| `tts_start` | `turn_id, sample_rate:24000, format:"s16le", channels:1, voice` | Emitted only when the first real audio frame exists (never a fake start for a failed/zero-frame synthesis). Each reply is sanitized and split into <= 320-char sentence/clause chunks; each chunk is retried and failed chunks are skipped so remaining chunks still play. All following binary messages belong to this turn until `tts_end`/`tts_cancel`. For streamed turns this can arrive before `assistant_final`; for non-streamed turns it arrives after. |
| *(binary)* | continuous 24 kHz mono s16le byte stream | Playback audio. The **first** binary message after `tts_start` carries the first 80 ms frame (low time-to-first-audio); the backend then coalesces up to 3 consecutive 80 ms frames (~240 ms, ~11.5 KB) per message to cut WS/IPC overhead ~3×. Streamed turns append sentences into the same continuous stream (each sentence is synthesized in sequence by one TTS worker; no new `tts_start`). Treat every binary message as an arbitrary-length chunk of one continuous PCM stream — do **not** assume fixed 3840-byte frames. |
| `tts_end` | `turn_id, audio_ms, frames, sample_rate` | Audio for this turn is complete. `audio_ms` is total audio duration. |
| `metrics` | `turn_id, source, asr_ms, llm_ms, llm_first_sentence_ms, tts_first_frame_ms, tts_total_ms, tts_audio_ms, tts_errors, endpoint_silence_ms, pipeline_first_audio_ms, voice_to_first_audio_est_ms, total_turn_ms, streaming_tts, memory_facts, memory_episodes, memory_chars, memory_ids, memory_self_facts, memory_retrieval_mode, memory_query_embedding_ms, direct_recall, thinking, speech_tag, emotion, emotion_intensity` | Per-turn latency + memory/emotion/tag report. `source` is `voice` or `text`. `tts_errors` counts failed/unspeakable TTS chunks (0 when all audio succeeded; >0 with `tts_audio_ms==0` means `error(code="tts_error")` was emitted without `tts_start`/`tts_end`). See section 7. `direct_recall:true` means the reply came from deterministic memory recall (`llm_ms` ~ 0). `pipeline_first_audio_ms` is measured wall-clock from the turn's pipeline start (endpoint after ASR for voice, message receipt for typed) to the first TTS frame queued; with streamed TTS it is much lower than `llm_ms + tts_first_frame_ms` because generation and synthesis overlap. |
| `tts_cancel` | `turn_id, reason` | Flush/drop all queued and currently playing TTS audio immediately. |
| `turn_cancelled` | `turn_id, reason` | The turn is abandoned. Discard its provisional transcript/reply/audio in the UI. |
| `error` | `code, message`, optional `turn_id` | Non-fatal error; `code` examples: `invalid_json`, `unknown_message_type`, `empty_text`, `invalid_voice`, `pipeline_error`, `audio_error`, `tts_error`. `tts_error` means every TTS chunk failed (zero frames): no `tts_start`/`tts_end` is sent, `metrics.tts_errors > 0`, and the WebSocket stays open. |
| `started` / `config_updated` | `barge_in, thinking, voice, language` | Acknowledgements for `start` / `config` (`started` also has `session_id`). |
| `commit_ack` | `utterance:false` | `commit` was sent but no speech utterance was open. |
| `interrupted` | `had_active_turn:false` | `interrupt` arrived with no active turn. |
| `reset_done` / `stopped` | `session_id` | Acknowledgements. |
| `pong` | `ts` | Reply to `ping`. |

`turn_cancelled.reason` values: `barge_in`, `user_continued`, `new_text`,
`user_interrupt`, `reset`, `call_stopped`, `new_utterance`, `commit`.

### How VAD / pause merging works (important for UI)

- FireRedVAD uses 400 ms of trailing silence (`endpoint_ms: 400`) to close a
  user utterance.
- If the user pauses long enough to close the segment, then resumes **before**
  the assistant has started speaking (before `tts_start`), the backend treats it
  as the same utterance: it cancels the provisional turn (`turn_cancelled`
  with `reason:"user_continued"`) and merges the audio. A new turn follows with
  the complete transcript.
- Therefore, a UI may see a provisional `transcript` / `thinking` turn followed
  by `turn_cancelled(reason="user_continued")` and then a replacement turn.
  **Render turns keyed by `turn_id`; drop a turn's provisional user transcript
  and any assistant text when it receives `turn_cancelled`.**
- If the user starts speaking **after** `tts_start`, that is a real barge-in:
  the backend sets `tts_cancel` then `turn_cancelled` (`reason:"barge_in"`),
  stops generation, and starts a fresh voice turn when the user finishes.
  The UI must flush its playback queue and stop audio on `tts_cancel`, and
  ignore late binary frames until the next `tts_start`.
- If `barge_in` is disabled (`false`), microphone frames are ignored while the
  assistant is in `thinking`/`speaking`; use `interrupt`, `text`, or wait.
- **Playback outlives generation:** VoXtream streams audio faster than real time,
  so `tts_end`, `metrics` and `state:"listening"` can arrive while seconds of
  audio are still queued in the client. The backend clears its active turn at
  `tts_end`; if the user starts speaking during that remaining local playback,
  the backend simply starts a new `user_speaking` voice turn (no `tts_cancel` is
  sent). Because a provisional `state:"user_speaking"` can still end in an empty
  ASR segment (noise/echo), **do not cut local playback on `state:"user_speaking"`
  alone**, and do not cut on voice `state:"thinking"` alone either. Flush the
  queue when speech is confirmed: a non-empty final `transcript`, a typed turn
  (`state:"thinking"` with `source:"text"`), `tts_cancel`, `turn_cancelled`
  (`barge_in`/interrupt/reset/etc.), `error`, or a client `interrupt`/flush.
  Keep the "speaking" UI alive until the queue drains. While TTS is audible the
  bundled frontend raises a local echo-guard gate (`bargeGate`: higher floor,
  4-chunk onset) so speaker echo cannot trigger false turns while loud barge-in
  still works; when `barge_in:false` the mic sends nothing during playback.
  The guard is also synced immediately on `state:speaking` and on every audio
  enqueue, not only on animation frames.
- **Turn/audio queue isolation:** when a turn is cancelled or superseded (or a
  new turn begins), the backend drops any PCM frames still waiting in the
  writer queue before queueing `tts_cancel`/`turn_cancelled`/new events, so a
  previous turn's audio can never be sent after cancellation or bleed into the
  next turn. Each WebSocket session also owns separate VAD buffers/caches,
  chat history and active-turn state.
- **Persistent memory & privacy:** every completed reply is kept as an
  **in-memory-only** episode (RAM; never written to SQLite, logs, or any file —
  episodes are cleared when the backend restarts) and rule-based extraction
  updates structured **facts** (name, location, work/study, people, pets,
  preferences, favorites, activities, goals, events, explicit "remember …" and
  Sara self reminders), which are persisted in SQLite across restarts. Questions
  are never mined as facts; explicit `remember` reminders still work. Each
  session also maintains one compact **conversation topic summary**
  (`category:"topic"`, key `topic:session:<session_id>`, e.g.
  `Earlier conversation topics included: cats, fps, open, world, …`) derived
  only from extracted structured facts (never raw transcript sentences), stored
  in SQLite and embedded with hs-embed-1 so old conversation context survives
  restarts/RAM episode eviction; oldest topic summaries beyond
  `MEMORY_MAX_TOPIC_MEMORIES` (default 200 per viewer) are pruned automatically
  with their embedding rows. Facts, topic summaries and relevant RAM episodes
  are injected as a compact `system` note placed after live history and right
  before the current user message, with an ownership footer stating the notes
  belong only to the friend. Recall questions ("do you remember what my favorite
  food is?") never create or overwrite facts. Retrieval defaults to **hybrid**:
  `hs-embed-1` cosine similarity (CPU ONNX, 384-dim) + BM25 lexical +
  recency/importance/confidence/evidence, with viewer/scope filtering **before**
  ranking, intent priors (preference questions keep relevant preference facts;
  auto topic summaries require stronger matches unless asking about earlier
  conversation), a relative cutoff and conservative empty-result gating
  (unknown attributes such as an unrecorded favorite return no memory).
  Structured facts/self memories/goals/activities/events/people/pets persist in
  SQLite **schema v2** with viewer/scope/versions; corrections mark the old row
  inactive, link `supersedes_id`/`superseded_by` and embed the new text.
  Embeddings of persisted facts are stored in `memory_embeddings` keyed by
  model/revision/dimension/source hash; episode transcripts and their embeddings
  stay in RAM only. If embeddings are disabled (`EMBEDDING_ENABLED=0`), missing,
  corrupt or timeout, retrieval falls back to the original lexical path and
  `/health` reports the reason (`components.embeddings`). **Automatic RAM
  free:** the ONNX model stays on disk and after `EMBEDDING_IDLE_UNLOAD_SECONDS`
  (default 180 s) with no work is unloaded from RAM (`model_resident:false`,
  `idle_unloaded:true`, `idle_unloads` counter) and transparently reloaded on
  the next query/index (`idle_reloads`; ~1 s observed, RSS drops ~213 MB while
  idle). Direct memory questions are answered deterministically by
  `ConversationMemory.direct_recall()` (facts + RAM episodes, you/your pronouns,
  follow-up question, ~0.1 ms LLM time; `metrics.direct_recall:true`) including
  names/jobs/favorites, pets, events, goals ("what do I want to build in
  Minecraft?"), preference domains ("what games do I enjoy?") and "what did we
  talk about?"; unknown fields answer honestly.
  `reset` keeps long-term memory; `memory_clear` / `POST /api/memory/clear`
  wipes the current viewer's memory (REST without `viewer_id` clears all
  viewers/facts/sessions/self memories, legacy behaviour). The in-app
  "Forget everything & clear chat" action (Electron / WS `memory_clear` for
  the default `local` viewer) re-seeds Hikasha/Sara **core identity + core
  self facts** right after the wipe (`?reseed=1` on REST): learned user
  facts, preferences, episodes and chat history are erased, while Hikasha's
  name/location/creator and Sara's few static traits stay so "what's my
  name?" / "what do you like?" keep working. `/health` and
  `/api/memory` expose `transcripts_persisted:false`,
  `episodes_storage:"ram_memory_only"`, `tts_output_persisted:false`, plus
  `schema_version:2` and embedding coverage.
  Backend logs never contain user/assistant text, and tests only save TTS WAVs
  when `--save-audio` is explicitly passed.
- **Reply style & sentence streaming:** Sara runs on **Qwen3.5-4B base Q4_K_M** via llama-server's `/v1/chat/completions` endpoint (Qwen3.5 chat template, native thinking disabled) with the persona in `config/persona.md` (rude, harsh, brutally blunt, sarcastic roaster with no filter and no softness; roasts and curses freely with strong language like fuck/shit/dumbass/asshole/shut the fuck up/i fucking hate you, calls him out, acts unimpressed, has strong opinions, talks like a real friend on a late-night call with lowercase casual 1-3 short sentences and raw direct comebacks, is not sweet or gushy, drops the jokes and is blunt/honest/on his side when he is serious or sad, stays platonic and is not his girlfriend, leads the conversation, never invents shared memories or fake pets/jobs/family; hard limits: no slurs, no self-harm encouragement, no violent threats or screaming rants). The prompt has one static leading `system` message (persona + `Who is who` role grounding: Sara replies as 'I/me/my', Hikasha is the user and 'you/your', Hikasha built Sara; never third person) and raw conversation turns as `user`/`assistant` history, up to 80 messages / 12000 chars (`LLM_MAX_HISTORY_MESSAGES=80`, `LLM_MAX_HISTORY_CHARS=12000`) with gentle hysteresis trimming to ~80% when full. Per-turn dynamic context is appended after the raw text of the current user turn: memory notes, a retry hint, and a small situation directive (answer a question first; if Hikasha has nothing to say or says 'you go first', take the lead with one simple thought instead of asking 'what's on your mind?' repeatedly; if he corrects you or gives a name like 'the song name is...' / 'you mean the ... one?' / 'do you know that song?', accept his exact words and don't guess another title or ask him to repeat; if he says you lost track like 'what are you talking about' / 'you were cooking...', don't claim amnesia or blame your brain, just pick the thread back up; 'remember that you ...' is a reminder about Sara herself, acknowledged in first person; if he asserts a past shared event like 'that time we...', agree only if it is really in memory/history, otherwise say you don't remember and don't invent details). Memory notes render Hikasha's facts as quoted first-person statements under an explicit "about HIM, not about you" header; core identity facts are excluded from notes (they are in the system prompt and deterministic direct recall), while Sara's own few self facts use a separate `Your own recorded memories` section. Episodes are selective: only meaningful personal facts, events, plans and stories are stored in RAM (small talk, meta chatter, caring instructions aimed at Sara like 'be careful while cooking' / 'let me know when you're done', 'remember that you ...' self reminders and duplicate turns are skipped). Extraction is negation-aware ('I didn't say I like cats' is not stored as a preference) and favorite updates strip filler ('is now X' -> X). Durable personal facts are extracted conservatively (allergies, birthday, vegetarian/vegan/pescatarian diet, 'I don't eat/drink X' restrictions, family names with modifiers like 'my older sister Mia' / 'I have a younger sister named Mia'), skipping denials and temporary statements ('I don't eat right now'). Explicit reminders support corrections ("actually my passport expires in April, not March") that supersede the old reminder while preserving it in fact history. Embeddings (`hs-embed-1`) stay resident and current on CPU. Replies are plain ASCII (no emojis, emoticons, kaomoji or markdown) and **no mood `[tag]` prefix is required**; any stray bracketed tag is stripped and `speech_style.infer_speech_tag` / `tag_emotion_payload` derive `speech_tag` + avatar `emotion`/`emotion_intensity` downstream. Each turn draws `LLM_CANDIDATES` (default 1) reply; `_best_candidate` / `_reply_is_conversational` reject unusable output (empty/letterless, assistant boilerplate and memory-meta talk like 'I'll update my memory', role swap including 'I made you', Sara calling the user 'Sara' or the old 'Hika', self-pity/no-friends breaks, flirty or physical offers and romantic-fluster clichés like 'sit on my lap' / 'blushing' / 'my heart is racing', canned scripted softness like 'fine, i love/appreciate you too' / 'don't expect me to hug you back' / 'don't get emotional on me', hard-limit abuse only ('kill yourself' / 'go die' / 'nobody likes you' / protected-class slurs - `_CRUEL_RE`), unhinged escalation ('throw ... at your face' / 'kick your ass out' / 'listen to me scream' - `_UNHINGED_RE`), and on serious/down turns dismissive mockery like 'that's pathetic' / 'you're overthinking it' / 'grow up' - raw profanity, harsh roasts and strong language are allowed and encouraged, invented shared memories, fake pets/jobs/family, stray third-person 'he/him/his' when no third person is in context, Sara talking about herself in the third person, amnesia lines like 'my brain got fuzzy' / 'my brain just glitched' / 'I forgot what we were doing', repeated questions/near-duplicate whole replies/recycled substantial sentences). Repeated topic words/bigrams (ramen, heater, same activity) are allowed: staying on topic is continuity, not repetition. A rejected/missing reply triggers one retry with a short natural hint, then a natural fallback (conversation-leading lines when Hikasha is stuck). Cleanup strips thinking/tag artifacts, markdown and roleplay stage directions, keeps plain ASCII and caps replies at five sentences; the session never appends canned follow-up questions. The chosen reply's cleaned sentences are handed to TTS/deltas in order, then `assistant_final` carries the authoritative joined text. **TTS is not tag-modulated:** VoXtream3 always uses the neutral tuned base controls (`temperature 0.8`, `topk 40`, `top_p 0.9`, `cfg_gamma 2.0`, `speaking_rate 5.0`, `gain 1.0`, `tts_max_chars 320`, pause cap 480 ms) and 8-bit weight-only weights (int8 default); `speech_tag` is metadata only. Chunks are retried (up to 3 start attempts) and guarded (`tts_max_audio_ms`, wall clock, open/mid silence caps); partial audio is kept and never retried. Deterministic direct recall answers identity/name/job/favorites/preferences ('what do I like?', 'do you remember what I like?', 'what kind of games do I like?')/activities/episodes, 'what do you know about me?' summaries (profile/favorites/activities/goals) and Sara's own memories (explicit self-experience questions only, so 'do you know that song?' never triggers a self fact) in ~0.1 ms. Lifecycle scripts (`scripts/stop_backend.ps1` / `start_backend.ps1`) stop the backend gracefully via `POST /api/shutdown` first (works even when the process was started elevated), wait for ports 8765/8080 to close, refuse to launch if the port is still busy, and abort if the launcher exits early, so a stale backend can never be mistaken for a fresh one. If free GPU memory is below ~320 MB the turn uses the non-streaming path (full reply first, then TTS). `assistant_final.thought` is omitted unless thinking mode is ON.
- **Avatar emotion cues:** `assistant_final.emotion` plus `transcript.user_emotion`
  are stable strings intended for expression mapping. On the bundled Hiyori
  frontend, `excited/happy/playful/curious` drive eye-smile + cheek + brow/tilt
  layers (plus one authored `TapBody` reaction for lively emotions), while
  `sympathetic/sad` — or a stressed/sad user transcript — produce attentive
  concerned brows and a softer mouth; `ParamMouthOpenY` lip sync follows the
  actual playback RMS envelope, not token arrival time.

---

## 5. REST endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Small JSON banner with links. |
| `GET` | `/health` | 200 when ready (503 while loading). Component status (effective ASR/TTS precision, VAD CPU-only engine status, embeddings loaded/model_resident/idle_unloaded/provider/dimension/stats, memory schema/embedding coverage), load times, voices, active connections, `gpu` (device, total/used/free device MB, process allocated/reserved MB, `cache_manager` auto-trim config/stats). |
| `GET` | `/api/info` | Protocol info, model list with effective precision (ASR int8 8-bit, TTS int8 8-bit weight-only, brain Qwen3.5-4B base Q4_K_M, embeddings hs-embed-1 CPU INT8 ONNX 384-dim), voices (with voice-reference quality), default settings (incl. `barge_in:false`, `thinking:false`). |
| `POST` | `/api/chat` | Stateless text-only chat with Sara (no audio); 503 `model_unloaded` if brain is unloaded. |
| `POST` | `/api/tts` | Synthesize text with a chosen voice; returns `audio/wav` @ 24 kHz mono. Returns 503 `model_unloaded` if voice is unloaded. |
| `POST` | `/api/voices/reload` | Re-read `hikasha-voice.wav`, re-run validation, clear cached voice encodings. |
| `GET` | `/api/memory` | Viewer-scoped memory summary: `?viewer_id=local&recent_episodes=20`; facts (with `scope`, `has_embedding`, model metadata), recent RAM episodes, `embedding` coverage/status. |
| `POST` | `/api/memory/clear` | Clear memory; optional `?viewer_id=<id>` scopes deletion to that viewer (other viewers and shared self/public facts kept). Without `viewer_id` clears everything (legacy). Optional `?reseed=1` (with no `viewer_id` or `viewer_id=local`) re-seeds 4 core identity + 5 core self facts after the wipe; used by the desktop app's "Forget everything & clear chat". |
| `POST` | `/api/memory/reindex` | Re-embed missing/stale memories with hs-embed-1; `?force=false\|true&viewer_id=`. Returns `ok, facts_indexed, facts_skipped, episodes_indexed, episodes_skipped, failed, total_candidates`. 503 if embeddings unavailable. |
| `GET` | `/api/memory/history` | `?viewer_id=&key=` — active + superseded fact versions (`active`, `supersedes_id`, `superseded_by`, `superseded_at`). |
| `GET` | `/api/memory/retrieval-debug` | `?viewer_id=` — last hybrid retrieval for that viewer: query/normalized/embedding query, candidate semantic/lexical/recency/importance/confidence/score/boost, `selected`, `rejection_reason`, selected IDs, latency. `{"available":false}` if last retrieval belonged to another viewer. |
| `GET` | `/api/models` | Runtime model load state: `{models: {llm, tts, asr, embeddings, vad}, busy, ready}` with `loaded`, `label`, `device`, `controllable` flags. |
| `POST` | `/api/models/load` | Load a model at runtime: body `{"model": "llm|tts|asr|embeddings|all"}`. Returns `{ok, action, model, results, error, models}`. 409 `busy` during an active call turn. |
| `POST` | `/api/models/unload` | Unload a model at runtime to free VRAM/RAM: body `{"model": "llm|tts|asr|embeddings|all"}`. Returns same shape as load. 409 `busy` during an active call turn. |
| `POST` | `/api/shutdown` | Gracefully stop the backend: returns `{"status":"shutting_down"}`, stops `llama-server`, closes SQLite and exits uvicorn. Used by the Electron app on quit. |

`gpu.cache_manager` (also in `/health.gpu`) is automatic and needs no client
action: `{config: {enabled, cache_trim_threshold_mb, low_free_mb,
critical_free_mb, min_trim_interval_s, low_free_min_gap_mb}, stats: {trims,
skips, failures, last_trim_reason, last_trim_at, last_freed_mb,
total_freed_mb, last_allocated_mb, last_reserved_mb, last_gap_mb,
last_free_mb, last_used_mb}}`. The backend trims PyTorch's reserved CUDA cache
at TTS/ASR/turn boundaries and on a 30 s guard when the cache gap exceeds
`GPU_CACHE_TRIM_THRESHOLD_MB` (384 MB) or free VRAM is below `GPU_LOW_FREE_MB`
(800 MB; critical <350 MB bypasses debounce), keeping VRAM flat across long
conversations. Tune via `GPU_MEMORY_*` env settings (see `.env.example`).

### `POST /api/chat`
```json
{"text":"hey, are you there?","history":[]}
```
`history` is optional and uses the same format the WebSocket stores internally:
`[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]`.
Messages are sent to llama-server's OpenAI-compatible chat endpoint, which renders the model's Qwen3.5 chat template (native thinking disabled).
For multi-turn chat with memory, use the WebSocket; `/api/chat` is mainly for
quick tests.

Response (thinking mode OFF by default → `thought` is `""`):
```json
{
  "reply":"Yup! What about you? How's it going?",
  "thought":"",
  "raw":"yup! what about you? how's it going?",
  "llm_ms":296.6,
  "llm_first_reply_ms":44.6,
  "tokens_predicted":24,
  "finish_reason":"eos",
  "attempts":1,
  "dropped_sentences":0,
  "fallback_used":false,
  "speech_tag":"playful",
  "persona_source":"D:\\Hikasha\\config\\persona.md"
}
```
`raw` is the unmodified Sara completion (any leading `[tag]` is stripped from `reply`; the private Thinking plan is a separate call). `speech_tag` is the canonical emotion label inferred/parsed for the reply.

sanitized private 3-line plan (`1. INTENT / 2. STATE / 3. PLAN`) from a
separate planning call.

### `POST /api/tts`
```json
{"text":"Yeah, I'm here. Rough day, huh?","voice":"hikasha","language":"en","tag":"sympathetic"}
```
Returns 24 kHz mono 16-bit WAV (`Content-Type: audio/wav`) with headers
`X-Audio-Sample-Rate: 24000` and `X-Voice-Id: hikasha`.
Omit `voice` to use the default (`hikasha`). Synthesizing with a different

Optional `tag` is accepted for backwards compatibility only and is reported as metadata; it does **not** modulate audio. VoXtream3 is loaded in bfloat16 and quantized with TorchAO weight-only 8-bit (`TTS_QUANT=int8` default, `fp8` optional, `none` opts out; 221 linear weights at int8, bf16 compute) and always synthesizes with the neutral tuned base controls (`temperature 0.8`, `topk 40`, `top_p 0.9`, `cfg_gamma 2.0`, `speaking_rate 5.0`, `gain 1.0`, max pause cap 480 ms); the effective values are reported in `/health.components.tts.last_synthesis`.
voice for the first time adds a one-time encoding cost (~0.5 s).

### `POST /api/voices/reload`
Call this after replacing `hikasha-voice/hikasha-voice.wav` while the backend
is running. It re-reads the reference files, re-runs CPU batch-VAD validation
and re-encodes all available voices using the already-loaded VoXtream3 model
(no model reload). Returns the refreshed `voices` list, `default_voice`, and
`encoded_voices`.

Example with PowerShell:
```powershell
# Text-only brain test
Invoke-RestMethod http://127.0.0.1:8765/api/chat -Method Post -ContentType 'application/json' -Body '{"text":"hey, are you there?"}'

# Save a voice-cloned TTS preview
Invoke-WebRequest http://127.0.0.1:8765/api/tts -Method Post -ContentType 'application/json' -Body '{"text":"Hey, I am here. What is up?"}' -OutFile preview.wav
```

---

## 6. Voice cloning and `hikasha-voice.wav`

- Default reference: `D:\Hikasha\hikasha-voice\hikasha-voice.wav` (override with `TTS_VOICE_PATH`).
- On startup, the backend converts it to a mono 44.1 kHz WAV under
  `%HIKASHA_HOME%\data\voices\hikasha.ref.wav`, trims edge silence, caps it at
  20 s, checks headroom, and validates it with FireRedVAD's batch model.
- `ready.voice.quality` is `"ok"` for speech; if no speech is detected it
  becomes `"no_speech_detected"` with a warning (the backend still runs, but
  the UI should show the warning and ask for a 3–15 s clean recording).
- To replace the voice while running: overwrite `hikasha-voice.wav`, then call
  `POST /api/voices/reload` (or restart the backend).
- Built-in fallback voices: `builtin_female`, `builtin_male` (VoXtream3 example
  prompts). They are useful for demos or if the reference file is broken.

---

## 7. Latency fields

Measured on the RTX 4050 Laptop (6 GB) + Core 5 210H, warm models, ASR 8-bit
(weight-only int8, CUDA), TTS 8-bit weight-only (int8 weights, bf16 compute),
brain Qwen3.5-4B base Q4_K_M.  JSON field values in the illustrative
examples above stay valid; the typical ranges now are:

| Field | Typical | Notes |
|---|---:|---|
| `endpoint_silence_ms` | 400 ms | configured trailing silence before voice endpoint |
| `asr_ms` | 200–260 ms live (current runs) | Audio8-ASR 8-bit weight-only (int8 weights, bf16 compute) + inner Qwen2 decoder SDPA on a ~3 s utterance. Higher under GPU contention; standalone 2.96 s fixture measured ~1.1–1.2 s with cold/eager variance. |
| `llm_ms` | 900-1600 ms typical | Qwen3.5-4B base Q4_K_M (default single candidate), warm KV prefix cache: ~90-200 new prompt tokens + ~10-40 reply tokens per turn. First call after idle/startup can take ~2-3 s while system prompt + first history prefill. Retries add one more draw; thinking ON adds a separate 3-line plan call (~+0.4-0.7 s). Low GPU headroom or a history trim (full re-prefill) can be slower. |
| `llm_first_sentence_ms` | 200–450 ms | time to the first cleaned sentence (streamed turns) |
| `tts_first_frame_ms` | 50–170 ms | time to first 80 ms audio frame of the first synthesized sentence (warm, enough GPU headroom) |
| `tts_total_ms` | sum of per-sentence synthesis time | audio is generated faster than real time once CUDA graphs are warm |
| `tts_audio_ms` | 1-8 s | spoken reply length (Sara's short 1-2 sentence replies; up to ~8 s for longer ones) |
| `tts_errors` | 0 | failed or unspeakable TTS chunks; `>0` with `tts_audio_ms==0` means the turn emitted `error(code="tts_error")` and no `tts_start`/`tts_end` |
| `pipeline_first_audio_ms` | 0.3–0.8 s typed; 0.5–0.8 s voice | wall-clock from turn pipeline start to first TTS frame queued (streaming overlaps LLM generation with TTS; non-streaming fallback ≈ `llm_ms + tts_first_frame_ms`) |
| `voice_to_first_audio_est_ms` | pipeline + 400 ms | adds the configured VAD endpoint silence (~0.9–1.2 s typical) |
| `total_turn_ms` | 1.1–2.2 s | from turn start until the last TTS sentence finishes generating (audio streams during this) |
| `memory_retrieval_mode` | `hybrid` (or `lexical_fallback`/`lexical`) | retrieval path actually used for this turn |
| `memory_query_embedding_ms` | ~4–20 ms warm | CPU hs-embed-1 query embedding; `null` in lexical mode |
| `memory_ids` / `memory_self_facts` | list / int | selected memory IDs (`fact:<id>`, `episode:<id>`) and Sara-owned self memories injected |
| `memory_retrieval_latency_ms` | ~5–25 ms warm | full retrieval (embedding + BM25 + scoring + rendering) |
| End-to-end WebSocket first binary frame | see `tests/ws_e2e_test.py` timestamps | includes scheduling/serialization overhead |

Precision is reported in `/api/info` (`models.asr`, `models.tts`, `models.llm`,
`models.embeddings`) and `/health` (`components.asr`, `components.tts`,
`components.vad`, `components.embeddings`, `components.memory`).

`tts_end` arrives shortly after `tts_start` because VoXtream generates 3–6 s of
audio faster than real time (RTF ≈ 0.15–0.4 once warm). The UI must queue the
binary frames and pace playback itself; do not assume each frame arrives in
real time.

---

## 8. Minimal client sketch (browser JS)

```js
// 1) Connect
const ws = new WebSocket("ws://127.0.0.1:8765/ws/chat");
ws.binaryType = "arraybuffer";

// 2) Playback: queue 24 kHz mono s16le frames and play them gaplessly.
const audioCtx = new AudioContext({ sampleRate: 24000 });
let nextPlayTime = 0;
let activeTtsTurn = null;

ws.onmessage = (ev) => {
  if (typeof ev.data !== "string") {
    if (!activeTtsTurn) return;                 // ignore late frames
    const i16 = new Int16Array(ev.data);
    const f32 = Float32Array.from(i16, (v) => v / 32768);
    const buf = audioCtx.createBuffer(1, f32.length, 24000);
    buf.copyToChannel(f32, 0);
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    const when = Math.max(audioCtx.currentTime + 0.03, nextPlayTime);
    src.start(when);
    nextPlayTime = when + buf.duration;
    return;
  }
  const msg = JSON.parse(ev.data);
  switch (msg.type) {
    case "tts_start": activeTtsTurn = msg.turn_id; break;
    case "tts_end": activeTtsTurn = null; break;
    case "tts_cancel":
    case "turn_cancelled":
      if (msg.turn_id === activeTtsTurn) { activeTtsTurn = null; /* flush queued sources + reset nextPlayTime */ }
      break;
    case "state":
      /* provisional user_speaking: don't cut playback yet; flush only when a
         non-empty transcript or typed thinking confirms the new turn */
      break;
    case "transcript": /* msg.text, msg.turn_id, ignore if msg.empty */ break;
    case "assistant_final": /* final reply text */ break;
  }
};

// 3) Microphone: produce 16 kHz mono Int16 PCM in 20-40 ms chunks and send:
//    ws.send(int16Chunk.buffer)
```

A complete runnable reference client (streams WAV files as fake microphone
input, prints every event, saves returned TTS audio) lives in
`tests/ws_e2e_test.py`.

---

## 9. Connection / error behaviour

- **Single model load at startup:** before accepting sessions the backend loads
  everything once — the CPU-only FireRedVAD Stream-VAD engine (`use_gpu=False`,
  `cuda_initialized_by_vad:false`), the batch VAD validator, all TTS voice
  encodings, VoXtream3 + CUDA-graph warmup (+ prompt-encoder CPU offload),
  Audio8-ASR (8-bit weight-only quantized + warmup), and llama-server
  (Qwen3.5-4B base Q4_K_M, Sara brain). The GPU stack loads **sequentially**
  (VoXtream → ASR → llama-server) with cache clears in between so peak VRAM
  stays near the steady-state footprint instead of OOMing on a shared 6 GB
  card. `/health` and `/api/info` become available when ready (~19–90 s on this
  laptop depending on GPU load; first run after install/caches can take longer).
  If another GPU app occupies most of the card, model loading can fail with
  CUDA out of memory — close other GPU-heavy apps first.
- **Human-speech VAD gate:** FireRedVAD's acoustic start/end events pass a
  second-stage voice-energy gate (`VAD_MIN_RMS`, default 0.015; recent-energy
  check requires >= 5 of the last ten 20 ms frames above the floor and a peak
  >= 1.6x the floor). Clicks, bumps and noise bursts are ignored without
  changing state (`step.dropped_noise`); `/health.components.vad` reports
  `speech_min_rms` and `energy_gate:true`. Voice turns emit
  `state:"thinking"` only after ASR returns non-empty text, so noise segments
  never flicker the thinking UI or cut playback.
- **Connecting never loads models:** each WebSocket session only allocates fresh
  lightweight VAD state (buffers, streaming post-processor, DFSMN caches) from
  the shared CPU FireRedVAD engine, plus its own chat history. `/health` →
  `components.vad` reports `device:"cpu"`, `uses_gpu:false`,
  `loaded_at_startup:true`, `shared_across_sessions:true`.
- If the server somehow cannot create per-session VAD state it sends
  `error(code="vad_load_failed")` and closes with code 1011.
- If a model fails during a turn, the server sends
  `error(code="pipeline_error"|"audio_error", message, turn_id?)` and returns to
  `listening`/`user_speaking`; the WebSocket stays open.
- Closing the WebSocket cancels any active LLM/TTS turn and frees that session's
  lightweight VAD/chat state (shared model weights stay resident).
- CORS is open (`*`) so a UI on any local port (or a Tauri/Electron dev server)
  can call the REST endpoints; WebSockets are unrestricted.
- **Electron frontend (`hikasha-frontend/`):** the main process owns the single
  WebSocket + REST connection (`electron/hikasha-backend.js`, polls `/health`
  and caches `/api/info`, reconnects automatically and forwards events/audio
  over IPC), so the renderer windows stay strictly CSP-locked. The overlay
  captures the mic (getUserMedia -> 16 kHz `AudioContext` + ScriptProcessor
  512 -> mono PCM) behind a local **speech gate** (`VoiceGate`): 10-chunk
  calibration learns the floor, onset needs sustained loud chunks, speech
  flushes a 360 ms pre-roll and streams through a 650 ms hangover so FireRedVAD
  can endpoint at 400 ms; steady room noise never opens it. While TTS is audible
  (backend `speaking` or local playback) a stricter `bargeGate` (5-chunk onset,
  higher floor, threshold scaled from the calibrated noise floor with hard
  caps) blocks speaker echo while still allowing loud barge-in; barge-in is
  **off by default** (half-duplex) and can be enabled in Settings for headphone
  users. The backend also applies an echo guard (`BARGE_MIN_RMS=0.05`) while
  its TTS playback timeline is active. `PcmPlayer` serializes chunk enqueues
  in arrival order and tags them with a playback generation so
  `flush()`/`tts_cancel` drops in-flight stale chunks. The overlay does not cut
  playback on provisional `state:"user_speaking"` or voice `thinking`; it
  flushes on a fresh confirmed non-empty voice `transcript` (non-voice or
  duplicate transcript events for the current caption turn are ignored), typed
  `thinking` (`source:"text"`), `tts_cancel`, barge-in `turn_cancelled`, or
  error. Voice preview is disabled during calls/assistant turns and cancelled
  on call start or `thinking`/`speaking`/`tts_start`; the main-process bridge
  re-checks `_previewBlocked()` before and after `/api/tts` and the renderer
  re-checks after decode, so preview audio cannot overlap call audio or bleed
  into the microphone. The overlay queues 24 kHz TTS frames gaplessly
  (latency-compensated lip-sync envelope, `ParamMouthOpenY` forced closed when
  silent and owned by lip sync while speaking), grows the caption text from
  streamed `assistant_delta` events, and shows **only** the character + bottom
  subtitle captions (no call/mic/chat controls in the overlay container;
  toolbar has a phone button that opens the call panel, no chat button). The
  call panel (`companion.html`) provides call/mute/CircleStop interrupt
  controls, transcript keyed by `turn_id`, text composer, **microphone &
  speaker device detection/selection** (mic hot-swap + `AudioContext.setSinkId`
  output routing), **Thinking mode (show thoughts)** toggle + scrollable
  Thought box, voice preview, captions/barge-in toggles, backend URL, memory
  inspector/clear, model Load/Unload card, and the only button that opens the
  floating BotRix chat window. Companion window resize limits: 340-560 x
  520-900. The floating BotRix chat window (`chat.html` + `src/chat.js`) embeds
  the official BotRix widget for reading Twitch/YouTube/Kick chat and viewer
  counts; it is display-only and its rows are never sent to the backend. There
  is no Just Chatting/audience mode, no stream scene window, no RTMP/FFmpeg Go
  Live and no stream-key storage. The reply meta chip shows
  `voice/typed · reply <first-audio>s · audio <duration>s` with a tooltip
  (`model`s, TTS first frame ms, audio duration, sentence-streamed flag).
  `/api/info` is cached by the bridge and refreshed only when needed; steady
  polling hits only `/health`.
- **Secure settings & shutdown:** Hikasha settings (incl. device IDs, thinking
  toggle, captions/barge-in) are stored in SQLite (`aivtuber.db`) encrypted via
  Electron `safeStorage` (DPAPI on Windows) as secret `hikasha_settings_v1`;
  the BotRix widget URL (`botrix_widget_url`) is stored encrypted the same way.
  Legacy `hikasha-settings.json` is migrated and removed. On quit, `before-quit`
  stops chat polling, calls `POST /api/shutdown` and waits for the backend to
  stop (falling back to `scripts/stop_backend.ps1`), so no `llama-server` or
  Python process remains.
- **Audit & tests:** `docs/AUDIT_REPORT.md` contains the full verification
  report. `tests/single_load_audit_test.py` proves no model reloads on traffic,
  `tests/privacy_audit_test.py` proves transcripts/TTS never touch disk, and
  `tests/latency_audit_test.py` measures loopback transport vs model latency.
