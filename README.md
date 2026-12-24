# Hikasha AI - Sara Companion

A local, realtime desktop companion for Hikasha: a Live2D overlay, a voice-call/chat panel, persistent memory with CPU embeddings, and an optional floating BotRix chat reader. **Sara** is the assistant; **Hikasha** is the user. Everything runs locally on Windows with an NVIDIA GPU (built for a 6 GB RTX 4050 Laptop).

## What Sara is like

Sara is Hikasha's rude, harsh, brutally blunt, sarcastic, roaster best friend with no filter and no softness. She swears freely, roasts him, calls him out, insults him and never sugarcoats. Under all of it she secretly loves him - she just never shows it or admits it; her care only leaks out sideways. She is **not his girlfriend** (no pet names, flirting or physical offers). When Hikasha is genuinely serious, sad or in a bad spot she drops the sarcasm and is blunt, honest and on his side. Hard limits only: no protected-class slurs, no self-harm encouragement, no violent threats or screaming rants, no invented shared memories.

- **LLM decides everything:** no predefined reply templates, no fallback pools, no keyword-based mood routing in LLM chat turns. If a reply is rejected by the quality gate the LLM simply tries again (up to 3 attempts) with a generic hint; after that a soft style-rejected LLM reply is used rather than a canned line. (Note: explicit memory questions are answered by deterministic direct-recall code with hardcoded lines - see the audit report for known persona/template gaps.)
- **LLM emotion tags drive the avatar:** every reply starts with exactly one tag the LLM chooses for its own emotion/expression: `[teasing]`, `[annoyed]`, `[playful]`, `[happy]`, `[excited]`, `[curious]`, `[sympathetic]`, `[sad]`, `[neutral]`. The tag is stripped from the spoken text and mapped straight to the avatar expression (`emotion`, `emotion_intensity`, `speech_tag`). There is no keyword emotion inference in the reply path.
- **One thought, one mood:** replies stay on Hikasha's latest message, 1-2 short sentences, one mood and one emotion tag, no mixing two unrelated topics and no repeating earlier wording/openers/insults.

## Stack

| Component | Implementation |
|---|---|
| Brain | `unsloth/Qwen3.5-4B-GGUF` `Qwen3.5-4B-Q4_K_M.gguf` (2.74 GB) via llama-server CUDA, ctx 6144, temp 0.64 |
| TTS | VoXtream3 8-bit weight-only (TorchAO int8, 221 layers), neutral controls, streaming per sentence |
| ASR | Audio8-ASR-0.1B 8-bit weight-only (177 layers), CUDA |
| VAD | FireRedVAD Stream-VAD, CPU-only, loaded once |
| Memory | Dedicated SQLite DB `HIKASHA_HOME\data\memory\memory.sqlite3` + `hs-embed-1` INT8 ONNX CPU embeddings (384-dim, resident, hybrid semantic+lexical recall) |
| UI | Electron + Vite + PixiJS Live2D overlay, call/chat panel, settings, memory inspector, tray |

## Requirements

- Windows 11 x64, NVIDIA GPU with ~6 GB VRAM and a recent driver.
- Internet for the first install (~7 GB of models + packages).
- `install.bat` installs what is missing: `uv` + Python 3.12 venv, Node.js LTS (via winget when absent), Python packages, llama.cpp CUDA server, all models, frontend dependencies + Electron, and builds the frontend. Node.js 22.12+ may be installed automatically if `winget` is available; otherwise install it from https://nodejs.org.

## First-time install

```bat
install.bat
```

The installer is idempotent (re-run safely; existing venv/models are reused). It finishes by running `scripts\verify_install.py`, which checks the Python venv, llama-server, every model file, the dedicated memory DB path, embeddings, Electron runtime and frontend build. `runtime home` defaults to `%USERPROFILE%\HikashaAI` (override with `HIKASHA_HOME`).

Optional custom voice: put a clean 3-15 second `hikasha-voice.wav` in `hikasha-voice\` before/after install. Without it, the built-in female voice is used automatically.

## Start

```bat
start.bat
```

`start.bat` checks the installation (and runs `install.bat` automatically if dependencies are missing), starts the backend/llama-server once, builds the frontend if `dist` is missing, launches the Electron companion and stops the backend cleanly when you close the app. Ports: backend `8765`, llama-server `8080`.

## Memory - dedicated DB, embeddings, actual recall

- **Dedicated DB:** `HIKASHA_HOME\data\memory\memory.sqlite3` (`MEMORY_DB_PATH` overrides). Episodes/transcripts stay RAM-only; facts, topics, sessions and embeddings live in this dedicated DB.
- **Embedding model:** `hs-embed-1` INT8 ONNX on CPU (`CPUExecutionProvider`, 384-dim, resident by default). Facts/episodes are embedded asynchronously; every turn does hybrid semantic + lexical retrieval (`EMBEDDING_HYBRID_ENABLED=1`), so related memories are recalled even when Hikasha's wording differs.
- **Recall, not just storage:** retrieved memories are injected as "your real memories" with instructions to recall/connect related things naturally, fill gaps when he refers to something earlier, and never contradict them or invent beyond them. Deterministic direct recall answers name/job/favorites/negative preferences ("what do I hate?"), allergies, family, goals, "what do you remember about me?" summaries, Sara's own facts, identity traps and tsundere "do you love me / are we friends?" questions (hardcoded template lines with fixed tags, LLM bypassed; see the audit report for known gaps).
- **Clear memory:** Settings -> *Forget everything & clear chat* erases learned facts/preferences/episodes/chat and re-seeds only core identity + Sara's core self facts.

## Docs

- [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) - full current audit report, validation, comparisons, known limitations.
- [`docs/CONVERSATION_CONSISTENCY.md`](docs/CONVERSATION_CONSISTENCY.md) - current prompt/pipeline, emotion tags, quality gates, long-run testing.
- [`docs/BACKEND_API.md`](docs/BACKEND_API.md) - WebSocket/REST contract.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) - model/latency benchmarks.
- [`docs/WORKLOG_12H.md`](docs/WORKLOG_12H.md) - chronological work log.

## Troubleshooting

- `install.bat` fails on models: re-run it; downloads resume/reuse `HIKASHA_HOME\models` and `HIKASHA_HOME\hf`.
- No GPU / old driver: install current NVIDIA drivers; run `nvidia-smi` and check `scripts\verify_install.py`.
- Backend takes ~20-90 s to start (first load loads TTS, ASR, VAD, embeddings and llama-server sequentially); check `HIKASHA_HOME\logs\backend.log`.
- Voice: if no reference wav is present, `default_voice` automatically becomes `builtin_female`.
- Reset app window settings: delete `%APPDATA%\vtuber-frontend-live2d\aivtuber.db` (or remove via Settings).
