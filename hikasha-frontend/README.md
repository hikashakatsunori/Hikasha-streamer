# Hikasha Frontend - Live2D Desktop Companion

An always-on-top, transparent **Live2D Cubism desktop companion** built with
**Electron + PixiJS + pixi-live2d-display**, paired with the local Hikasha voice
backend. It includes a call/settings panel and a separate floating **BotRix
multistream chat window** for reading chat (display-only; no built-in
streaming, RTMP/FFmpeg, Just Chatting or auto-reply features).

The companion sits on top of everything, is click-through everywhere except
the character herself, breathes naturally with the Cubism framework runtime,
tracks the cursor with her eyes/head, plays Hiyori's own authored motions, and
can be dragged, scaled and pinned anywhere on your screen. It is set up for
**Hiyori** (`Hiyori/Hiyori.model3.json`) with her full authored Idle motion set
and `TapBody` reaction.

## Features

- **Transparent, borderless, always-on-top overlay window** - the renderer
  hit-tests the character and toggles window interactivity over IPC, so clicks
  on empty space fall through to whatever app is underneath.
- **Live2D Cubism 4 rendering** via [pixi-live2d-display](https://github.com/guansss/pixi-live2d-display)
  on PixiJS 6, with full SDK physics (hair, ribbons, clothes) kept live.
- **Smooth authored-motion idle** - only the model's own motions are used. All
  of Hiyori's Idle motions play in shuffled cycles at a calm 0.85x pace, each
  fading into the next with long overlapping crossfades; her `TapBody` reaction
  blends in/out on click. Cursor tracking uses the built-in smoothed
  `FocusController` look system.
- **Interactions** - click/poke triggers Hiyori's own `TapBody` reaction with a
  crossfade, drag to move, toolbar scaling.
- **Edit mode** - drag, resize and reposition the companion with on-screen
  handles; position survives restarts.
- **Hikasha AI voice companion** - integrated with the local Hikasha backend
  (`http://127.0.0.1:8765`, see `../docs/BACKEND_API.md`). The overlay keeps
  only the character and a **bottom subtitle caption bar** (no call/mute/mic/
  chat controls inside the character container; a hover toolbar offers
  pin/resize/track/edit/move, a phone button that opens the call panel, and
  close). The separate **Hika** call panel (`companion.html`) provides
  Start/End call, mute, interrupt (CircleStop icon), transcript keyed by
  `turn_id` (handles pause-merging and barge-in), typed chat, **Thinking mode
  (show thoughts)** toggle with an auto-opened scrollable Thought box, voice
  preview, captions/barge-in settings, backend URL, a long-term memory
  inspector/clear action, model Load/Unload controls, and the **only** button
  that opens the BotRix chat window. Voice output is cloned from
  `D:\Hikasha\hikasha-voice\hikasha-voice.wav` by the backend.
- **Natural conversation flow** - Hika replies with 1-3 casual sentences,
  reacts specifically to Hikasha, shares her own opinions/jokes and does not
  force a follow-up question every turn. Replies are sentence-streamed to TTS
  and captions grow with each `assistant_delta`; the reply meta chip shows
  `voice/typed · reply <s> · audio <s>` with a tooltip for model time, TTS
  first frame and streaming. Retries, light cleanup and natural fallbacks
  bound unusable/repeated output. Direct memory questions ("what's my name?",
  "what's my favorite food?", "do you remember what my boss did?") are
  answered deterministically from stored facts + RAM episodes in ~0.1 ms with
  correct pronouns.
- **Speech-gated microphone** - `VoiceGate` (in `src/voice-audio.js`) keeps the
  mic stream closed while the room is quiet: no audio is sent while silent, a
  10-chunk calibration learns the room floor, onset needs 2 consecutive loud
  20 ms chunks, speech flushes a 360 ms pre-roll, trailing silence keeps
  flowing for a 650 ms hangover so the backend FireRedVAD can endpoint the turn
  at 400 ms, then the gate closes again. While TTS is audible (backend
  `speaking` or local playback) a stricter `bargeGate` suppresses speaker echo
  while still allowing loud barge-in; if the barge-in setting is off, no mic
  audio is sent during playback. Playback is not cut on provisional
  `state:user_speaking` or voice `thinking`; it flushes only on a fresh
  non-empty voice `transcript`, typed `thinking` (`source:text`),
  `tts_cancel`, barge-in `turn_cancelled`, or error. Debug info
  (`window.__hikashaDebug().micGate`) exposes gate stats.
- **No component bleed** - microphone capture is zero-gain monitored in a
  separate `AudioContext` from the TTS player, and the echo guard syncs
  immediately on `state:speaking` and on every audio enqueue. Voice preview is
  disabled during calls/assistant turns and cancelled when a call or
  `tts_start`/`speaking`/`thinking` begins; the main-process bridge re-checks
  before and after `/api/tts`, and the renderer re-checks before starting
  playback, so preview audio cannot overlap call TTS or bleed into the mic.
- **Microphone & speaker selection** - the call panel and Settings sheet
  detect audio devices via Chromium media enumeration: pick a microphone
  (hot-swaps capture during a call, falls back to system default if unplugged)
  and a speaker/output (`AudioContext.setSinkId` routes TTS and voice
  previews); choices persist in the encrypted SQLite settings store.
- **Privacy-first audio/memory** - structured profile facts persist locally so
  she remembers you, while raw conversation transcripts/episodes stay in RAM
  only (never written to SQLite/logs/files); TTS audio is played from memory,
  never saved.
- **Conversation-aware Live2D acting** - `ParamMouthOpenY` is owned solely by
  lip sync: it follows the latency-compensated RMS envelope of the TTS audio
  actually being heard while speaking, and is forced closed when silent so
  authored Idle/TapBody mouth curves cannot open her mouth. An emotion layer
  (`avatar-reactions.js`) drives eye-smile, cheek blush, mouth form, brows,
  head tilt and body sway for `excited / happy / playful / sympathetic /
  curious / sad` and listens attentively.
- **Main-process backend bridge** - `electron/hikasha-backend.js` owns the
  single WebSocket + REST connection, polls `/health`, caches `/api/info`,
  reconnects automatically after backend restarts and forwards events/audio
  over IPC, so both renderers stay strictly CSP-locked. Hikasha preferences
  (incl. thinking toggle, captions, barge-in, device IDs) persist in SQLite
  encrypted with Electron `safeStorage` (DPAPI on Windows).
- **Clean shutdown** - closing the app calls `POST /api/shutdown` on the
  backend (waiting until it is done, with `stop_backend.ps1` fallback) so no
  `llama-server` or Python process is left running.
- **Floating multistream chat window** - embeds the official BotRix widget
  page, aggregating **Twitch + YouTube + Kick chat**, with per-platform viewer
  counts polled from BotRix's REST API. It opens only from the call panel (no
  chat entry in the tray or overlay toolbar), and is display-only: chat rows
  are never forwarded to Hika or stored by this app. The widget URL is
  configured in the panel's settings sheet and stored encrypted in the local
  SQLite database (OS keystore), not in a `.env` file.
- **Tray menu** - pin/unpin, track mouse, edit modes, Hika companion,
  settings & memory, start/end voice call, mute mic, quit (no chat item); the
  overlay survives renderer crashes (auto-reload) and logs errors to
  `error.log`.
- **CSP-locked renderer** - `script-src 'self'`, no remote code; model files
  are served through a custom `vtuber-model://` protocol in dev *and* packaged
  builds, with fuzzy path resolution for archives with mojibake filenames.
- **Models & precision card:** shows Brain (Qwen3.5-4B base Q4_K_M),
  Voice (VoXtream3 int8 8-bit weight-only), Speech recognition (Audio8 int8)
  and Memory embeddings (hs-embed-1 CPU) with live Loaded/Unloaded state and
  per-model **Load / Unload** buttons plus **Unload all / Load all** (Electron
  IPC `getModels` / `manageModel` -> REST `/api/models`). Buttons are disabled
  only while a backend request is in flight; the backend rejects concurrent
  operations during an active turn with `409 busy`.

## Architecture

| Piece | What it does |
| --- | --- |
| `electron/main.js` | Main process: overlay + companion + chat windows, tray, click-through IPC, `vtuber-model://` protocol, encrypted settings migration, BotRix widget window/polling, Hikasha bridge wiring, microphone permission handler, clean backend shutdown |
| `electron/hikasha-backend.js` | Main-process Hikasha backend bridge: WebSocket call session, cached REST info / memory / voices / TTS preview, reconnect/polling, persisted settings (incl. mic/speaker ids), preview isolation guards, PCM routing |
| `electron/chat-widget.js` | BotRix panel helpers: widget URL frame checks, injected panel-theme CSS, viewer badge observer script |
| `electron/model-files.js` | Live2D model file scanning and fuzzy path/URL helpers |
| `electron/preload.js` | Overlay preload: `window.overlay` API + `window.hikashaOverlay` (state/events/TTS audio/16 kHz mic PCM/audio device enumeration reporting) |
| `electron/hikasha-preload.js` | Companion panel preload (`window.hikasha` IPC bridge) |
| `electron/chat-preload.js` | Floating chat window preload (`window.chatPanel`: widget URL, viewer counts) |
| `electron/db.js` | SQLite persistence (`app_state` + OS-keystore-encrypted `secrets`) via built-in `node:sqlite` |
| `electron/widget-url.js` | Widget URL validation / bid extraction / legacy `.env` parsing helpers |
| `src/main.js` | Renderer entry: PixiJS stage, Hiyori Live2D model attach, controls toolbar, overlay controller wiring |
| `src/motion-director.js` | MotionDirector - continuous crossfaded idle playlist of all authored Idle motions plus the layered TapBody reaction |
| `src/avatar-reactions.js` | Conversation-aware expression/lip-sync layer applied in `beforeModelUpdate` (emotions, attentive listening, thinking pose) |
| `src/voice-audio.js` | `MicStreamer` (getUserMedia -> 16 kHz `AudioContext` + ScriptProcessor -> Int16 chunks) with local speech-gating (`VoiceGate` / `bargeGate`), and `PcmPlayer` (serialized gapless 24 kHz queue, generation-tagged `flush()` drop, latency-compensated RMS mouth envelope) |
| `src/hikasha-overlay.js` | Overlay-side Hikasha controller: captions, mic/TTS lifecycle, event handling, call state (no overlay call/mic/chat buttons) |
| `src/overlay.js` | Overlay UX: hit-testing (character, toolbar, caption bar), pokes, hover states |
| `src/edit-mode.js` | Move/scale edit mode with resize handles |
| `companion.html` + `src/companion.js` + `src/companion.css` | Hika call/chat/settings/memory panel |
| `chat.html` + `src/chat.js` | Floating BotRix chat window (widget iframe + viewer pills) |
| `public/live2d/` | `live2dcubismcore.min.js` - Live2D Cubism Core runtime |
| `tests/` | Node tests: DB/secrets, widget URL, Hikasha backend bridge, preview isolation, resampler/audio helpers, `VoiceGate`, `PcmPlayer`, overlay playback-guard/flush policy, avatar reactions, chat widget helpers, model files, static UI/secure-store/shutdown/component-isolation/removed-streaming checks |

## Getting started

### Prerequisites

- [Node.js](https://nodejs.org) 22.12+ (Vite 7 requires 20.19+/22.12+;
  `npm test` uses Node's built-in `node:sqlite`)
- A **Live2D Cubism 4 model** you have the rights to use (see below)

### Install

```bash
cd D:\Hikasha\hikasha-frontend
npm install
```

### Add the Live2D model

Models are **not** bundled with this repo - Live2D models are copyrighted by
their creators/riggers, so ship your own. The app targets Hiyori at
`character_models/Hiyori/Hiyori.model3.json` **inside the project root** (if
Hiyori is absent it falls back to the first `.model3.json` found):

```
Hikasha/hikasha-frontend/
+-- character_models/
|   +-- Hiyori/
|       +-- Hiyori.model3.json
|       +-- Hiyori.moc3
|       +-- Hiyori.physics3.json
|       +-- Hiyori.pose3.json
|       +-- Hiyori.2048/
|       +-- motions/
|       +-- ...
+-- electron/
+-- src/
+-- ...
```

Hiyori comes from the official [Live2D sample data](https://www.live2d.com/en/learn/sample/);
grab the Cubism 4 sample there (or use any Cubism 4 rig you own under the
`Hiyori/` folder).

### Hikasha AI backend connection

The AI companion needs the Python backend running first:

```powershell
powershell -ExecutionPolicy Bypass -File D:\Hikasha\scripts\start_backend.ps1
```

The backend loads Qwen3.5-4B base Q4_K_M (Hika), FireRedVAD
(CPU-only), Audio8-ASR (8-bit weight-only) and VoXtream3 (8-bit weight-only)
**once** at startup and serves `http://127.0.0.1:8765` (WebSocket
`ws://127.0.0.1:8765/ws/chat`). The app polls `/health` and connects
automatically - startup takes roughly half a minute to a minute; no frontend
restart is needed when the backend finishes loading or restarts.

- **Voice call:** press **Start call** in the Hika call panel (the overlay
  itself only shows the character + captions; its toolbar phone button opens
  the panel). Speak naturally; pauses longer than ~0.4 s are merged if you keep
  talking before she replies, and talking over her interrupts playback when
  barge-in is enabled. Microphone access is granted only to the overlay window
  by the main process. Hikasha can talk back only from the same WebSocket; the
  companion window stays open for the transcript and controls.
- **Chat / transcript:** type in the call panel at any time. Typed turns are
  also spoken aloud (the overlay plays the 24 kHz TTS stream, lip-syncs and
  shows captions). Profile facts extracted from what you say persist in the
  backend; raw exchanges stay in backend RAM only.
- **Thinking mode:** toggle **Thinking mode (show thoughts)** in Settings &
  memory (off by default). When on, Hika writes a separate private 3-line plan
  (intent/state/plan) shown in an auto-opened scrollable Thought box above each
  reply; it is never spoken, added to history or saved.
- **Settings & memory:** the gear icon in the panel header selects the voice
  (preview available), toggles barge-in (OFF by default, opt in with
  headphones) / captions / thinking, changes the backend URL, reloads voice
  references and shows/clears persistent facts and recent RAM-only
  conversations. **Audio devices** (also available as quick pickers directly
  under the Start/End call buttons) lists microphones and speakers; press the
  refresh button in Settings if names are hidden until mic permission is
  granted. Switching the speaker routes both TTS replies and voice previews.
  The companion window can be resized within 340-560 x 520-900.
- **BotRix chat panel:** opens only from the chat button in the call panel
  header (there is no chat icon on the overlay toolbar or chat item in the
  tray). It is for reading chat only.

### Optional: floating chat panel

Open the chat panel from the chat button in the Hika call panel header, paste
your widget URL from <https://botrix.live> (sign in -> Widgets -> copy the
widget URL) into the settings sheet and press **Save**.
The URL contains a private session id (`bid`); it is validated and stored
encrypted in the local SQLite database (see Privacy & security below), so
there is no `.env` file to manage. The panel saves the URL on this device and
reuses it on future launches.

### Run

```bash
npm run dev    # Vite dev server + Electron with hot reload
npm start      # production build + launch
npm run build  # vite build only (dist/renderer)
```

## Scripts

| Command | Description |
| --- | --- |
| `npm run dev` | Vite dev server (127.0.0.1:5173) + Electron, concurrently |
| `npm run build` | Production build to `dist/renderer` |
| `npm start` | Build then launch via `electron/launch.js` |
| `npm run lint` | ESLint |
| `npm test` | Unit tests (Node test runner) |
| `npm run format` | Prettier write |

## Privacy & security notes

- Preferences and configuration live in a local SQLite database at
  `app.getPath('userData')/aivtuber.db`
  (`%APPDATA%\vtuber-frontend-live2d\aivtuber.db` on Windows). **Both** the
  BotRix widget URL / private `bid` (`botrix_widget_url`) and the Hikasha
  settings JSON (`hikasha_settings_v1`: backend URL, voice, barge-in,
  captions, thinking toggle, mute, `micDeviceId`, `speakerDeviceId`, window
  bounds) are encrypted at rest with Electron `safeStorage` (DPAPI on Windows,
  Keychain on macOS, libsecret on Linux) before being written; only ciphertext
  is stored in the `secrets` table. A legacy plaintext `hikasha-settings.json`
  and `.env` `BOTRIX_WIDGET_URL` are migrated once and then removed. If OS
  encryption is unavailable, secrets are not written to plaintext files.
- Chat messages are **never** stored on disk by this app - they exist only
  inside the embedded widget iframe while the panel is open. They are not sent
  to Hika.
- Microphone audio is captured only while a Hikasha voice call is active and is
  streamed over the local WebSocket to the backend on `127.0.0.1` for VAD/ASR.
  TTS audio is played, not saved, by the frontend. Structured profile facts and
  session counters are stored by the backend in SQLite under
  `C:\Users\hikasha\HikashaAI\data\memory`; raw transcripts/episodes stay in
  RAM only (cleared on backend restart) and logs are redacted. Memory can be
  inspected/cleared from the companion panel.
- On first launch after upgrading, a legacy `.env` (`BOTRIX_WIDGET_URL`), the
  old `hikasha-settings.json` and the old `overlay-state.json` are imported
  into the database once; the env file is removed after the encrypted import
  succeeds and the JSON files are deleted/renamed. The `.env` config system is
  no longer read at runtime.
- On quit, the main process calls the backend's `/api/shutdown` endpoint and
  waits for it to exit (falling back to `scripts/stop_backend.ps1`), so closing
  the desktop app stops both the Python backend and its `llama-server` child.
- The renderer runs under a strict CSP (`script-src 'self'`, sandboxed
  renderer, popups/navigation denied); all model I/O goes through the
  `vtuber-model://` protocol, not arbitrary `file://` access.
- Unexpected main-process errors are appended to `error.log` under the
  Electron `userData` directory for post-mortem debugging.

## License

All rights reserved by the author for now - add a `LICENSE` file before
others reuse the code.
