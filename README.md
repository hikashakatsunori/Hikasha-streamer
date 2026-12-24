# Hikasha AI Companion

A local, realtime AI companion for Hikasha: a Live2D desktop overlay, a voice
call / chat panel, persistent memory and a floating BotRix chat window for
reading live chat. Sara is an owned companion, not a stream tool - streaming is
handled outside this app (for example OBS) and the app contains no YouTube /
RTMP / FFmpeg streaming or auto-reply code.

| Role | Model | Source |
|---|---|---|
| Brain (LLM) | **Qwen3.5-4B base Q4_K_M GGUF** (`Qwen3.5-4B-Q4_K_M.gguf`, ~2.7 GB) served by `llama-server` chat completions | `unsloth/Qwen3.5-4B-GGUF` |
| Voice activity detection | **FireRedVAD** streaming DFSMN (`Stream-VAD`) + batch `VAD` for reference-voice checks - CPU only | `FireRedTeam/FireRedVAD` |
| Speech recognition | **Audio8-ASR-0.1B** - 8-bit weight-only quantized (int8 weights, bf16 compute) on CUDA, Mistral regex fix enabled | `Edge0/Audio8-ASR-0.1B` |
| Text-to-speech + voice cloning | **VoXtream3** `model.safetensors` (946 MB), 8-bit weight-only quantized (int8 weights, bf16 compute) | `herimor/voxtream3` |
| Long-term memory embeddings | **hs-embed-1 INT8 ONNX** - CPU only, 384-dim, pinned revision | `hindsight-ai/hs-embed-1` |

Sara is Hikasha's closest friend, created and developed by Hikasha; both are
from Nantan, Kyoto, Japan. She only talks to Hikasha. She is written as a
rude, harsh, brutally blunt, sarcastic roaster with no filter and no softness:
she roasts him, curses freely (fuck, shit, dumbass, asshole, shut the fuck up,
i fucking hate you, etc.), calls him out, acts unimpressed, has strong
opinions, and talks like a real friend on a late-night call or text (raw and
direct instead of cushioned), not like an assistant or therapist. She keeps
only hard limits (no slurs, no self-harm encouragement, no violent threats or
screaming rants), and when something is genuinely wrong she drops the jokes and
is blunt, honest and on his side. She uses simple everyday English, takes the
lead in conversation, and never swaps roles with Hikasha. Replies are
plain ASCII: no emojis, emoticons, kaomoji or markdown. The model is not
prompted to emit `[tag]` prefixes; emotion/speech labels are inferred
downstream for the avatar.
The 4B brain was selected after benchmarking ten local 2B-4B models on the same
24-turn conversation script (`tools/benchmarks/model_benchmark.py`) for natural,
grounded replies while staying responsive on the 6 GB RTX 4050.

The integrated Electron/Live2D desktop app lives in
[`hikasha-frontend/`](hikasha-frontend/README.md). See
[`docs/BACKEND_API.md`](docs/BACKEND_API.md) for the WebSocket/REST contract.

```
mic PCM -> FireRedVAD (CPU) -> Audio8-ASR -> Qwen3.5-4B base brain (llama-server, CUDA)
                                                   |
speaker <- 24 kHz PCM <- VoXtream3 streaming TTS <-+   (emotion/avatar cues inferred downstream)
```

---

## Features

- **Conversational brain:** Qwen3.5-4B base Q4_K_M via llama-server
  `/v1/chat/completions` (model chat template, native thinking disabled).
  Persona in `config/persona.md`; optional few-shot examples (off by default);
  single candidate draw with light quality gates, one retry, natural fallbacks
  and deterministic direct recall for identity/memory questions. Prompt
  prefix caching stays hot across turns (static system prompt, raw history,
  dynamic memory notes appended to the current user turn).
- **Voice pipeline:** CPU-only FireRedVAD streaming endpointing, 8-bit Audio8
  ASR and 8-bit weight-only VoXtream3 cloned voice (int8 weights, bf16 compute)
  with sentence-streamed TTS. TTS uses neutral tuned controls with retries,
  per-chunk audio/wall/silence guards, partial-audio preservation and
  guaranteed `tts_end`.
- **Half-duplex audio by default:** barge-in is **OFF** by default (matching
  backend `BARGE_IN=0` and the Settings toggle) so speaker echo/room noise can
  never cut Sara off or become a false user turn. Headphone users can enable
  "Allow interruptions (barge-in)" in Settings; a stricter echo guard
  (`BARGE_MIN_RMS=0.05` backend, higher frontend `bargeGate`) still applies
  while TTS is audible.
- **Human-speech gating:** the frontend `VoiceGate` calibrates the room floor,
  requires sustained onset, flushes a 360 ms pre-roll and streams through a
  650 ms hangover so FireRedVAD can endpoint at 400 ms. The backend adds a
  recent-energy check (`VAD_MIN_RMS=0.015`: >=5 of ten 20 ms frames above the
  floor and peak >=1.6x).
- **Memory:** SQLite schema v2 facts + selective RAM-only episodes + topic
  summaries, hybrid semantic (`hs-embed-1` CPU ONNX, kept resident) + BM25
  retrieval and deterministic direct recall. Only meaningful personal facts
  (including durable facts like allergies, birthday, diet, food restrictions,
  family members), events and plans are saved as episodes (small talk and meta
  chatter are skipped). Core identity lives in the system prompt rather than
  memory notes, and Sara has a few persistent self facts for her own persona.
  Direct recall answers both Hikasha's facts and Sara's own memories with
  correct pronouns. **Settings & memory -> Forget everything & clear chat**
  erases learned facts/preferences/episodes and chat history, then re-seeds
  core identity + Sara's static self facts so she still knows who she is and
  who Hikasha is.
- **Desktop UI:** transparent always-on-top Hiyori Live2D overlay (character +
  subtitle captions only), **Sara** call/settings panel with transcript,
  device pickers, thinking toggle, memory inspector, model Load/Unload controls,
  and the floating BotRix multistream chat window for reading chat only.
- **Privacy:** transcripts/episodes and TTS audio stay in RAM; profile facts
  persist in SQLite; desktop settings are stored in local SQLite; closing the
  app shuts down the backend and llama-server cleanly.

---

## Quick start

The machine is already set up. From `D:\Hikasha`:

```powershell
# One-click: backend + desktop app (reuses a healthy backend without reloading models)
.\start.bat

# Foreground backend (Ctrl+C stops backend + its llama-server)
powershell -ExecutionPolicy Bypass -File .\run.ps1

# Or detached, waits until /health is ready
powershell -ExecutionPolicy Bypass -File .\scripts\start_backend.ps1

# Stop a detached backend
powershell -ExecutionPolicy Bypass -File .\scripts\stop_backend.ps1
```

- API root: `http://127.0.0.1:8765`
- WebSocket: `ws://127.0.0.1:8765/ws/chat`
- Health: `http://127.0.0.1:8765/health`, info: `/api/info`, docs: `/docs`

### Desktop app

```powershell
cd D:\Hikasha\hikasha-frontend
cmd /c "npm.cmd run build"
node electron\launch.js
# development: cmd /c "npm.cmd run dev"
```

Use **Start call** for a voice call (or type below), and open **Settings &
memory** for voice, devices, call behavior, models and memory. The header's
**BotRix chat** button opens the floating chat panel for reading your BotRix
multistream chat; it is display-only. If the chat panel was closed last
session, only the avatar overlay opens on start - click the tray icon and
choose **Sara companion...** (or **Show companion**) to reopen the panel.

---

## Runtime layout

```
D:\Hikasha
  backend\                  FastAPI backend (WS session, brain, TTS/ASR/VAD, memory, speech_style)
  config\persona.md         Sara persona prompt
  hikasha-frontend\         Electron + Vite + PixiJS Live2D desktop app
  hikasha-voice\            cloned voice reference WAV
  scripts\                  setup/start/stop/download/reindex scripts
  tests\                    hermetic Python tests + live backend verification scripts
  tools\benchmarks\         model / memory / embedding / VAD benchmark tools
  docs\                     BACKEND_API.md, AUDIT_REPORT.md, HS_EMBED_AUDIT.md, ...
  %USERPROFILE%\HikashaAI\  runtime home: venv, models, llama.cpp bin, caches, logs, memory DB
```

The brain resolves from `LLM_MODEL_PATH`, `%HIKASHA_HOME%\models\qwen-3.5-4b-base\`,
or the Hugging Face cache (`models--unsloth--Qwen3.5-4B-GGUF`).
`scripts/download_models.py` downloads the same pinned models on a fresh PC.

---

## Useful commands

```powershell
# Health / info
Invoke-RestMethod http://127.0.0.1:8765/api/info | ConvertTo-Json -Depth 6

# Text-only brain test
Invoke-RestMethod http://127.0.0.1:8765/api/chat -Method Post -ContentType 'application/json' -Body '{"text":"hey, are you there?"}' | ConvertTo-Json

# Hermetic backend tests (no backend/GPU needed)
$py = 'C:\Users\hikasha\HikashaAI\venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
& $py tests\streaming_pipeline_test.py
& $py tests\conversation_quality_test.py
& $py tests\vad_gate_test.py
& $py tests\memory_unit_test.py
& $py tests\conversation_memory_test.py
& $py tests\embedding_unit_test.py
& $py tests\embedding_idle_test.py
& $py tests\embedding_recovery_test.py
& $py tests\gpu_memory_test.py

# Frontend tests / lint / build
cd D:\Hikasha\hikasha-frontend
node --test tests\
cmd /c "npm.cmd run lint"
cmd /c "npm.cmd run build"

# Live audits (backend running; single_load first on a fresh backend)
& $py tests\precision_check.py
& $py tests\ws_control_test.py
& $py tests\ws_e2e_test.py
& $py tests\model_controls_e2e_test.py
& $py tests\single_load_audit_test.py
& $py tests\privacy_audit_test.py
& $py tests\latency_audit_test.py
& $py tests\memory_clear_reseed_test.py
& $py tests\memory_e2e_test.py --confirm-clear
& $py tests\vram_stability_test.py --confirm-clear
& $py tests\embedding_e2e_test.py --phase prepare   # restart between phases
& $py tests\embedding_e2e_test.py --phase verify
& $py tests\memory_real_mode_e2e_test.py --phase write --confirm-clear  # restart between phases
& $py tests\memory_real_mode_e2e_test.py --phase verify --confirm-clear
& $py tests\long_conversation_test.py --mode ws --turns 60 --clear-memory

# Consistent multi-model conversation benchmark (starts its own llama-server on :8080)
& $py tools\benchmarks\model_benchmark.py --model my_model="C:\path\to\model.gguf"
```

Verification results and current architecture notes are in
[`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md),
[`docs/BACKEND_API.md`](docs/BACKEND_API.md),
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and
[`docs/CONVERSATION_CONSISTENCY.md`](docs/CONVERSATION_CONSISTENCY.md).
Historical memory-embedding audit/benchmark details are in
[`docs/HS_EMBED_AUDIT.md`](docs/HS_EMBED_AUDIT.md).

---

## Notes & limitations

- **4B on a 6 GB laptop GPU:** the 4B Q4 brain, 8-bit TTS, 8-bit ASR and
  Windows desktop share the 6 GB card (process GPU allocation ~1.5 GB; roughly
  0.9 GB free at startup in recent runs after TTS quantization). Close other
  GPU-heavy apps for best latency. If free VRAM drops below ~320 MB the session
  falls back to waiting for the full reply before TTS and `/health.gpu`
  reports headroom.
- **Model variance:** Qwen3.5-4B base is warm and natural most of the time,
  but occasional quirky or off-topic replies remain possible; retries,
  fallbacks and deterministic recall bound the damage.
- **Privacy:** raw transcripts and TTS audio are never written to disk by this
  app; only structured facts, topic summaries and settings persist locally.
- **No built-in streaming:** use OBS or your preferred tools for streaming;
  this project only keeps the floating BotRix chat reader.
