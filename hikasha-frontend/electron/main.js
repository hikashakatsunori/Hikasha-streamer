/**
 * Electron main process: a borderless, transparent, always-on-top overlay
 * window (airi-vtuber style) that hosts the Live2D Cubism companion.
 *
 * - The window is click-through by default; the renderer hit-tests the character
 *   and toggles interactivity over IPC, so clicks on empty space fall through
 *   to whatever app is underneath.
 * - Model files are served over a custom `vtuber-model://` protocol so the
 *   renderer can fetch them in both dev and packaged builds.
 * - Some shipped models have mojibake filenames that don't match the paths
 *   their own model3.json references (a broken archive extraction), so the
 *   protocol resolves requested paths FUZZILY: exact match first, then a
 *   segment-by-segment walk matching directory entries by extension and digit
 *   skeleton (mojibake corruption preserves ASCII digits and punctuation, so
 *   "1208+e++1-12.20 - ¦»+¡.moc3" resolves from the referenced
 *   "1208阮梅1-12.20 - 动画.moc3" — same digits, same extension).
 */

const { app, BrowserWindow, ipcMain, screen, session, protocol, net, Tray, Menu, nativeImage, safeStorage } = require('electron');

// Allow TTS (Web Audio) to start from typed replies or auto-started calls
// without requiring a prior click inside the overlay window. Clicking the
// dock still unlocks the audio context where the platform requires it.
app.commandLine.appendSwitch('autoplay-policy', 'no-user-gesture-required');
const path = require('node:path');
const fs = require('node:fs');
const { spawn } = require('node:child_process');
const { pathToFileURL } = require('node:url');
const db = require('./db');
const { HikashaBackend } = require('./hikasha-backend');
const {
  normalizeWidgetUrl,
  extractBid,
  parseLegacyEnvWidgetUrl,
} = require('./widget-url');
const { createModelFiles } = require('./model-files');
const {
  isWidgetFrameUrl: frameMatchesWidgetOrigin,
  buildChatWidgetCss,
  buildChatWidgetObserverJs,
} = require('./chat-widget');

// Isolated profile directory for automated tests / portable runs. Must be set
// before app.whenReady() so SQLite, settings and the single-instance lock use it.
if (process.env.HIKASHA_USER_DATA_DIR) {
  try {
    const customDataDir = path.resolve(process.env.HIKASHA_USER_DATA_DIR);
    fs.mkdirSync(customDataDir, { recursive: true });
    app.setPath('userData', customDataDir);
  } catch (err) {
    console.error('[startup] invalid HIKASHA_USER_DATA_DIR:', err.message);
  }
}

// Models live inside the project root (character_models/Hiyori/...), not in
// a sibling folder.
const MODELS_DIR = path.resolve(__dirname, '..', 'character_models');
const MODEL_SCHEME = 'vtuber-model';
const WINDOW_W = 630;
const WINDOW_H = 840;
// The renderer's fit math cannot work below this (it skips degenerate
// viewports); a floor keeps the window from being parked there. The edit
// mode's resize handles enforce the same minimums in the renderer.
const MIN_WIN_W = 160;
const MIN_WIN_H = 200;

/* ------------------------------------------------------ error visibility ---
 * An always-on overlay that fails SILENTLY is the worst failure mode: one
 * uncaught exception in the main process and the companion just stops, with
 * no on-screen trace and often a single hidden console line. These handlers
 * log loudly to the console AND append to a persistent error.log in userData,
 * so a crash is visible and diagnosable after the fact. Recovery is
 * best-effort: an uncaughtException in the main process doesn't kill the
 * always-on overlay (a renderer crash is handled separately via
 * render-process-gone, which auto-reloads).
 */
function logUnexpected(where, err) {
  const msg = err && err.stack ? err.stack : String(err);
  console.error(`[${where}] ${msg}`);
  try {
    const dir = app.isReady() ? app.getPath('userData') : null;
    if (dir) {
      fs.appendFileSync(
        path.join(dir, 'error.log'),
        `\n${new Date().toISOString()} [${where}]\n${msg}\n`,
      );
    }
  } catch {
    /* best-effort — never let logging itself crash */
  }
}

process.on('uncaughtException', (err) => logUnexpected('uncaughtException', err));
process.on('unhandledRejection', (reason) => logUnexpected('unhandledRejection', reason));

let win = null;
let chatWin = null;
let hikashaWin = null;
let tray = null;
let dragOffset = null;
let isQuitting = false;
let backendShutdownDone = false;
let backendShutdownPending = false;
/** @type {HikashaBackend | null} */
let hikasha = null;
// Audio devices enumerated by the overlay renderer (the only window granted
// microphone permission, so it gets real device labels). Relay to both windows.
let audioDevices = { inputs: [], outputs: [], updatedAt: 0 };

const state = {
  x: null,
  y: null,
  w: WINDOW_W,
  h: WINDOW_H,
  pinned: true,
  trackMouse: true, // stream the global cursor position to the renderer
  model: null, // rel path of the active .model3.json file
  // Character size multiplier (bigger/smaller toolbar buttons, 0.4-2.5).
  // Persisted like every other user preference so a chosen size survives
  // app restarts.
  scaleMul: 1,
  // Character offset inside the window, fractions of the window size
  // (survives window resizes). The window itself is the container the
  // character is fitted into — resizing it re-fits her live.
  charOffset: { x: 0, y: 0 },
};

// Chat panel window state (persisted separately from the character overlay,
// same SQLite state row). The panel embeds the official BotRix multistream
// widget (the exact page an OBS browser source loads) when a widget URL is
// configured (stored encrypted in SQLite). Panel default: hidden until the
// user enables it.
const chatState = {
  x: null,
  y: null,
  w: 340,
  h: 480,
  pinned: true,
  transparent: true,
  open: false, // remember across restarts whether the panel was shown
};

// Chat messages themselves are NEVER stored anywhere: no buffer, no disk,
// no database — they exist only inside the panel window's DOM while it is
// open, and die with it when it closes.

// Edit mode is session-only: always start with the overlay locked.
let editMode = 'off'; // 'off' | 'container' | 'character'

/* ------------------------------------------------------------------ state */

// OS-keystore encryption adapter for electron/db.js. On Windows this is
// DPAPI, on macOS the Keychain, on Linux libsecret/kwallet. The Linux
// `basic_text` backend is a hardcoded password and is treated as unavailable
// so secrets are never stored with effectively no encryption.
const secretStorage = {
  isAvailable() {
    try {
      if (!safeStorage.isEncryptionAvailable()) return false;
      if (
        process.platform === 'linux' &&
        typeof safeStorage.getSelectedStorageBackend === 'function'
      ) {
        const backend = safeStorage.getSelectedStorageBackend();
        if (backend === 'basic_text' || backend === 'unknown') return false;
      }
      return true;
    } catch {
      return false;
    }
  },
  encrypt(text) {
    return safeStorage.encryptString(text).toString('base64');
  },
  decrypt(data) {
    return safeStorage.decryptString(Buffer.from(data, 'base64'));
  },
};

const numOrNull = (v) => {
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
};
const clampNum = (v, lo, hi, fallback) => {
  const n = Number(v);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : fallback;
};

/** Apply a persisted state object with defensive sanitization. Any
 * hand-edited/corrupt value falls back to the boot constant instead of
 * wedging the windows, the fit math, or the IPC handlers with NaN/null. */
function applySavedState(saved) {
  if (!saved || typeof saved !== 'object') return;
  state.x = numOrNull(saved.x);
  state.y = numOrNull(saved.y);
  const w = numOrNull(saved.w);
  const h = numOrNull(saved.h);
  state.w = w !== null ? Math.max(MIN_WIN_W, Math.round(w)) : WINDOW_W;
  state.h = h !== null ? Math.max(MIN_WIN_H, Math.round(h)) : WINDOW_H;
  state.pinned = saved.pinned !== false;
  state.trackMouse = saved.trackMouse !== false;
  // A model saved by an older version pointed at a .vrm — drop it so the
  // scan picks a fresh default.
  state.model =
    typeof saved.model === 'string' && saved.model.endsWith('.model3.json')
      ? saved.model
      : null;
  const mul = Number(saved.scaleMul);
  state.scaleMul = Number.isFinite(mul) && mul >= 0.4 && mul <= 2.5 ? mul : 1;
  const off = saved.charOffset && typeof saved.charOffset === 'object' ? saved.charOffset : {};
  state.charOffset = {
    x: clampNum(off.x, -4, 4, 0),
    y: clampNum(off.y, -4, 4, 0),
  };
  if (saved.chat && typeof saved.chat === 'object') {
    const chat = saved.chat;
    chatState.x = numOrNull(chat.x);
    chatState.y = numOrNull(chat.y);
    const cw = numOrNull(chat.w);
    const ch = numOrNull(chat.h);
    chatState.w = cw !== null ? Math.max(240, Math.round(cw)) : 340;
    chatState.h = ch !== null ? Math.max(320, Math.round(ch)) : 480;
    chatState.pinned = chat.pinned !== false;
    chatState.transparent = chat.transparent !== false;
    chatState.open = Boolean(chat.open);
  }
}

/** One-time import of the legacy `.env` widget URL into the encrypted DB.
 * The plaintext file is removed only after the encrypted write succeeds. */
function migrateLegacyEnvWidgetUrl() {
  try {
    if (db.hasSecret('botrix_widget_url')) return;
    const envPath = path.join(__dirname, '..', '.env');
    if (!fs.existsSync(envPath)) return;
    const raw = parseLegacyEnvWidgetUrl(fs.readFileSync(envPath, 'utf8'));
    if (!raw) return;
    const { url, error } = normalizeWidgetUrl(raw);
    if (error || !url) {
      console.warn('[db] legacy .env BOTRIX_WIDGET_URL is invalid — not migrated');
      return;
    }
    db.setBotrixWidgetUrl(url);
    console.log('[db] migrated legacy .env widget URL into encrypted storage');
    try {
      fs.unlinkSync(envPath);
    } catch (err) {
      console.warn('[db] could not remove legacy .env after migration:', err.message);
    }
  } catch (err) {
    console.error('[db] legacy .env migration failed:', err.message);
  }
}

function loadState() {
  let saved = null;
  try {
    saved = db.loadState();
  } catch (err) {
    logUnexpected('state-load', err);
  }
  if (saved) {
    applySavedState(saved);
  } else {
    // First run on the DB schema: import the legacy JSON state file once.
    try {
      const legacyFile = path.join(app.getPath('userData'), 'overlay-state.json');
      if (fs.existsSync(legacyFile)) {
        const legacy = JSON.parse(fs.readFileSync(legacyFile, 'utf8'));
        applySavedState(legacy);
        writeState();
        try {
          fs.renameSync(legacyFile, legacyFile + '.migrated');
        } catch {
          /* keep the old file if it cannot be renamed */
        }
        console.log('[db] migrated legacy overlay-state.json into SQLite');
      }
    } catch (err) {
      console.error('[db] legacy state migration failed:', err.message);
    }
  }
  migrateLegacyEnvWidgetUrl();
}

let saveTimer = null;
function writeState() {
  try {
    db.saveState({
      x: state.x,
      y: state.y,
      w: state.w,
      h: state.h,
      pinned: state.pinned,
      trackMouse: state.trackMouse,
      model: state.model,
      scaleMul: state.scaleMul,
      charOffset: state.charOffset,
      chat: chatState,
    });
  } catch (err) {
    console.error('[state] failed to save:', err.message);
  }
}
function saveState() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    saveTimer = null;
    writeState();
  }, 250);
}
function flushState() {
  if (saveTimer !== null) {
    clearTimeout(saveTimer);
    saveTimer = null;
    writeState();
  }
}

/* ----------------------------------------------------------------- models */

const modelFiles = createModelFiles({
  modelsDir: MODELS_DIR,
  scheme: MODEL_SCHEME,
  logger: console,
});
const { modelUrl, resolveModelRel, resolveModelSubdir, resolveModelPath } = modelFiles;

/* ------------------------------------------------------------------ tray */

function createTrayIcon() {
  // 16x16 pink dot, drawn as raw BGRA. createFromBitmap is Windows-only,
  // which is the only platform this overlay targets for now.
  const size = 16;
  const buf = Buffer.alloc(size * size * 4);
  const c = (size - 1) / 2;
  const r = 6.5;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const d = Math.hypot(x - c, y - c);
      if (d > r) continue;
      const i = (y * size + x) * 4;
      buf[i] = 0x9d; // B
      buf[i + 1] = 0x6b; // G
      buf[i + 2] = 0xff; // R
      buf[i + 3] = d > r - 1 ? Math.round(255 * (r - d)) : 255;
    }
  }
  if (typeof nativeImage.createFromBitmap === 'function') {
    return nativeImage.createFromBitmap(buf, { width: size, height: size });
  }
  return nativeImage.createEmpty();
}

function buildTrayMenu() {
  return Menu.buildFromTemplate([
    {
      label: 'Pinned on top',
      type: 'checkbox',
      checked: state.pinned,
      click: (item) => setPinned(item.checked),
    },
    {
      label: 'Track mouse',
      type: 'checkbox',
      checked: state.trackMouse,
      click: (item) => setTrackMouse(item.checked),
    },
    {
      label: 'Resize window',
      type: 'checkbox',
      checked: editMode === 'container',
      click: (item) => setEditMode(item.checked ? 'container' : 'off'),
    },
    {
      label: 'Move character',
      type: 'checkbox',
      checked: editMode === 'character',
      click: (item) => setEditMode(item.checked ? 'character' : 'off'),
    },
    { type: 'separator' },
    { label: 'Hika companion…', click: () => setHikashaOpen(true) },
    { label: 'Hika settings & memory…', click: () => openHikashaSettings() },
    {
      label: hikasha && hikasha.callActive ? 'End voice call' : 'Start voice call',
      enabled: Boolean(hikasha && hikasha.backend.ready),
      click: () => toggleCallFromTray(),
    },
    {
      label: 'Mute microphone',
      type: 'checkbox',
      checked: Boolean(hikasha && hikasha.muted),
      enabled: Boolean(hikasha && hikasha.callActive),
      click: (item) => {
        if (hikasha) hikasha.setMuted(item.checked);
        refreshTray();
      },
    },
    { type: 'separator' },
    { label: 'Quit', click: () => app.quit() },
  ]);
}

function createTray() {
  tray = new Tray(createTrayIcon());
  tray.setToolTip('Hika — AI companion overlay');
  tray.setContextMenu(buildTrayMenu());
  // Left-click / double-click the tray icon reopens the companion chat panel.
  tray.on('click', () => {
    if (!hikashaOpen()) setHikashaOpen(true);
    else if (win && !win.isDestroyed()) win.show();
  });
}

function refreshTray() {
  if (tray) tray.setContextMenu(buildTrayMenu());
}

/* ----------------------------------------------------------------- window */

// Minimum px of the window that must stay on-screen on each axis. Like any
// normal app window, the overlay may be dragged so it hangs off ANY screen
// edge — half of it (or more) off-screen is fine — but it can never be
// pushed FULLY off-screen: a visible, grabbable portion always remains so it
// can't be lost. `getDisplayNearestPoint` also handles a position saved on a
// monitor that is no longer attached by snapping to the nearest real display.
// The size defaults to the boot-time constants but callers that know the
// LIVE window size must pass it — the window is resizable.
const MIN_WIN_VISIBLE_PX = 100;
function clampToDisplay(x, y, w = WINDOW_W, h = WINDOW_H) {
  const area = screen.getDisplayNearestPoint({ x, y }).workArea;
  const keepX = Math.min(MIN_WIN_VISIBLE_PX, w);
  const keepY = Math.min(MIN_WIN_VISIBLE_PX, h);
  return {
    // Left/right: at least keepX px of the window stay inside the display.
    x: Math.min(Math.max(x, area.x - (w - keepX)), area.x + area.width - keepX),
    // Top/bottom: at least keepY px of the window stay inside the display.
    y: Math.min(Math.max(y, area.y - (h - keepY)), area.y + area.height - keepY),
  };
}

function setPinned(pinned) {
  state.pinned = pinned;
  if (win && !win.isDestroyed()) {
    win.setAlwaysOnTop(pinned, pinned ? 'screen-saver' : 'normal');
  }
  if (hikashaWin && !hikashaWin.isDestroyed()) {
    hikashaWin.setAlwaysOnTop(pinned, pinned ? 'screen-saver' : 'normal');
  }
  refreshTray();
  saveState();
  broadcastState();
}

function setTrackMouse(enabled) {
  state.trackMouse = enabled;
  refreshTray();
  saveState();
  broadcastState();
}

function setEditMode(mode) {
  editMode = mode === 'container' || mode === 'character' ? mode : 'off';
  refreshTray();
  broadcastState();
}

/** Persist the character size multiplier (bigger/smaller buttons). The
 * renderer owns the live fit; the main process owns persistence. The
 * value is clamped to the same 0.4-2.5 range the renderer applies, so a
 * corrupt/stale saved file can never wedge the fit with NaN. */
function setScaleMul(mul) {
  const n = Number(mul);
  state.scaleMul = Number.isFinite(n) ? Math.min(2.5, Math.max(0.4, n)) : 1;
  saveState();
  return state.scaleMul;
}

function broadcastState() {
  if (win && !win.isDestroyed()) {
    win.webContents.send('overlay:state-changed', {
      pinned: state.pinned,
      trackMouse: state.trackMouse,
      editMode,
      chatOpen: Boolean(chatWin && !chatWin.isDestroyed()),
      hikashaOpen: Boolean(hikashaWin && !hikashaWin.isDestroyed()),
    });
  }
  if (hikasha) sendHikashaState();
}

/* ------------------------------------------------------ Hikasha AI bridge --- */

function sendToWC(wc, channel, payload) {
  if (!wc || wc.isDestroyed()) return;
  try {
    wc.send(channel, payload);
  } catch {
    /* window is going away */
  }
}

function hikashaOpen() {
  return Boolean(hikashaWin && !hikashaWin.isDestroyed());
}

function hikashaPublicState() {
  if (!hikasha) {
    return {
      backend: { status: 'connecting', ready: false, error: null, url: 'http://127.0.0.1:8765', wsUrl: '', info: null },
      connected: false,
      sessionId: null,
      callActive: false,
      muted: false,
      bargeIn: false,
      captions: true,
      thinking: false,
      voice: null,
      voices: [],
      voicesDetail: [],
      defaultVoice: null,
      voiceInfo: null,
      conversationState: 'idle',
      lastUserText: '',
      lastAssistantText: '',
      lastEmotion: null,
      lastError: null,
      micDeviceId: '',
      speakerDeviceId: '',
      audioDevices,
      settings: {
        backendUrl: 'http://127.0.0.1:8765',
        voice: '',
        bargeIn: false,
        muted: false,
        captions: true,
        thinking: false,
        micDeviceId: '',
        speakerDeviceId: '',
        companionOpen: hikashaOpen(),
      },
      micActive: false,
      companionOpen: hikashaOpen(),
      streamChatOpen: Boolean(chatWin && !chatWin.isDestroyed()),
      pinned: Boolean(state.pinned),
    };
  }
  return {
    ...hikasha.getState(),
    audioDevices,
    companionOpen: hikashaOpen(),
    streamChatOpen: Boolean(chatWin && !chatWin.isDestroyed()),
    pinned: Boolean(state.pinned),
  };
}

function sanitizeAudioDevices(raw) {
  const cleanList = (arr, kind) => {
    const out = [];
    const seen = new Set();
    if (!Array.isArray(arr)) return out;
    for (const item of arr) {
      if (!item || typeof item !== 'object') continue;
      const id = typeof item.id === 'string' ? item.id.trim().slice(0, 256) : '';
      if (!id || seen.has(id)) continue;
      seen.add(id);
      const label = typeof item.label === 'string' ? item.label.trim().slice(0, 160) : '';
      out.push({ id, label: label || `${kind === 'input' ? 'Microphone' : 'Speaker'} ${out.length + 1}` });
      if (out.length >= 32) break;
    }
    return out;
  };
  return {
    inputs: cleanList(raw && raw.inputs, 'input'),
    outputs: cleanList(raw && raw.outputs, 'output'),
    updatedAt: Date.now(),
  };
}

function sendHikashaState() {
  const st = hikashaPublicState();
  if (win && !win.isDestroyed()) sendToWC(win.webContents, 'hikasha:state', st);
  if (hikashaWin && !hikashaWin.isDestroyed()) sendToWC(hikashaWin.webContents, 'hikasha:state', st);
}

function wireHikasha() {
  if (!hikasha) return;
  let lastTrayKey = '';
  hikasha.on('event', (ev) => {
    if (win && !win.isDestroyed()) sendToWC(win.webContents, 'hikasha:event', ev);
    if (hikashaWin && !hikashaWin.isDestroyed()) sendToWC(hikashaWin.webContents, 'hikasha:event', ev);
  });
  hikasha.on('audio', (buf) => {
    if (win && !win.isDestroyed()) sendToWC(win.webContents, 'hikasha:tts-audio', buf);
  });
  hikasha.on('flush-audio', () => {
    if (win && !win.isDestroyed()) sendToWC(win.webContents, 'hikasha:flush-audio');
  });
  hikasha.on('state', (st) => {
    sendHikashaState();
    const key = `${st.callActive ? 1 : 0}:${st.muted ? 1 : 0}:${st.backend.ready ? 1 : 0}:${st.connected ? 1 : 0}`;
    if (key !== lastTrayKey) {
      lastTrayKey = key;
      refreshTray();
    }
    if (!st.callActive && Boolean(st.backend.ready)) {
      // no-op hook for future tray badges
    }
  });
}

function installMediaPermissions() {
  const ses = session.defaultSession;
  const isAudioPerm = (permission) =>
    permission === 'media' || permission === 'audioCapture' || permission === 'microphone';
  const isOverlay = (wc) => Boolean(wc && win && !win.isDestroyed() && wc === win.webContents);
  const isCompanion = (wc) => Boolean(wc && hikashaWin && !hikashaWin.isDestroyed() && wc === hikashaWin.webContents);
  try {
    ses.setPermissionCheckHandler((webContents, permission, _origin, details) => {
      if (permission === 'speaker-selection') return isOverlay(webContents) || isCompanion(webContents);
      if (!isAudioPerm(permission)) return true;
      // Only the character overlay captures microphone audio. Deny if a video
      // device was requested as well.
      const types = details && Array.isArray(details.mediaTypes) ? details.mediaTypes : [];
      if (types.includes('video')) return false;
      return isOverlay(webContents);
    });
    ses.setPermissionRequestHandler((webContents, permission, callback, details) => {
      if (permission === 'speaker-selection') {
        callback(isOverlay(webContents) || isCompanion(webContents));
        return;
      }
      if (!isAudioPerm(permission)) {
        callback(true);
        return;
      }
      const types = details && Array.isArray(details.mediaTypes) ? details.mediaTypes : [];
      const wantsVideo = types.includes('video');
      callback(isOverlay(webContents) && !wantsVideo);
    });
  } catch (err) {
    logUnexpected('media-permissions', err);
  }
}

/* ------------------------------------------------ secure settings store --- */

/**
 * Hikasha settings are stored in the local SQLite DB, encrypted with the OS
 * keystore (Electron safeStorage / DPAPI) instead of a plaintext JSON/.env
 * file. A legacy `hikasha-settings.json` is migrated once and removed.
 */
function createHikashaSettingsStore() {
  const legacyPath = path.join(app.getPath('userData'), 'hikasha-settings.json');
  const secretKey = 'hikasha_settings_v1';
  const readLegacy = () => {
    try {
      if (!fs.existsSync(legacyPath)) return null;
      const parsed = JSON.parse(fs.readFileSync(legacyPath, 'utf8'));
      return parsed && typeof parsed === 'object' ? parsed : null;
    } catch {
      return null;
    }
  };
  const writeLegacyFallback = (settings) => {
    try {
      fs.writeFileSync(legacyPath, JSON.stringify(settings, null, 2), 'utf8');
    } catch (err) {
      logUnexpected('hikasha-settings-fallback', err);
    }
  };
  return {
    load() {
      try {
        if (db.canEncrypt()) {
          const raw = db.getSecret(secretKey);
          if (raw) return JSON.parse(raw);
        }
      } catch (err) {
        logUnexpected('hikasha-settings-load', err);
      }
      const legacy = readLegacy();
      if (legacy) {
        try {
          if (db.canEncrypt()) {
            db.setSecret(secretKey, JSON.stringify(legacy));
            try {
              fs.unlinkSync(legacyPath);
            } catch {
              /* ignore */
            }
          }
        } catch (err) {
          logUnexpected('hikasha-settings-migrate', err);
        }
        return legacy;
      }
      return null;
    },
    save(settings) {
      try {
        if (db.canEncrypt()) {
          db.setSecret(secretKey, JSON.stringify(settings));
          return;
        }
      } catch (err) {
        logUnexpected('hikasha-settings-save', err);
      }
      writeLegacyFallback(settings);
    },
  };
}

/** Gracefully stop the local Hikasha backend when the desktop app exits. */
function shutdownBackendForExit() {
  const base = (hikasha && hikasha.httpBase) || 'http://127.0.0.1:8765';
  let origin = base;
  try {
    origin = new URL(base).origin;
  } catch {
    origin = 'http://127.0.0.1:8765';
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  return (async () => {
    try {
      if (typeof fetch === 'function') {
        await fetch(`${origin}/api/shutdown`, { method: 'POST', signal: AbortSignal.timeout(1500) });
      }
    } catch {
      /* backend already stopped or unreachable */
    }
    const deadline = Date.now() + 2800;
    let stillUp = false;
    while (Date.now() < deadline) {
      await sleep(200);
      try {
        const res = await fetch(`${origin}/health`, { signal: AbortSignal.timeout(700) });
        stillUp = res.status === 200;
        if (stillUp) continue;
      } catch {
        stillUp = false;
      }
      break;
    }
    if (stillUp) {
      try {
        const script = path.join(__dirname, '..', '..', 'scripts', 'stop_backend.ps1');
        if (fs.existsSync(script)) {
          const child = spawn(
            'powershell.exe',
            ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script, '-Quiet'],
            { detached: true, stdio: 'ignore', windowsHide: true },
          );
          child.unref();
          await sleep(700);
        }
      } catch (err) {
        logUnexpected('backend-kill-fallback', err);
      }
    }
  })();
}

/* --------------------------------------------------- Hikasha companion UI --- */

function createHikashaWindow() {
  if (!hikasha) return null;
  if (hikashaWin && !hikashaWin.isDestroyed()) return hikashaWin;
  const display = screen.getPrimaryDisplay();
  const area = display.workArea;
  const saved = hikasha.settings.companionBounds;
  const w = saved && Number.isFinite(saved.w) ? Math.max(340, Math.min(560, saved.w)) : 390;
  const h = saved && Number.isFinite(saved.h) ? Math.max(520, Math.min(900, saved.h)) : 700;
  let x;
  let y;
  if (saved && Number.isFinite(saved.x) && Number.isFinite(saved.y)) {
    const near = screen.getDisplayNearestPoint({ x: saved.x, y: saved.y }).workArea;
    x = Math.max(near.x, Math.min(saved.x, near.x + near.width - w));
    y = Math.max(near.y, Math.min(saved.y, near.y + near.height - h));
  } else {
    x = Math.round(area.x + 24);
    y = Math.round(area.y + area.height - h - 24);
  }

  const panelWin = new BrowserWindow({
    width: w,
    height: h,
    minWidth: 340,
    minHeight: 520,
    maxWidth: 560,
    maxHeight: 900,
    x,
    y,
    frame: false,
    transparent: true,
    backgroundColor: '#00000000',
    hasShadow: true,
    resizable: true,
    maximizable: false,
    minimizable: true,
    fullscreenable: false,
    skipTaskbar: true,
    alwaysOnTop: state.pinned,
    roundedCorners: false,
    show: false,
    title: 'Hika',
    webPreferences: {
      preload: path.join(__dirname, 'hikasha-preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      backgroundThrottling: false,
    },
  });
  hikashaWin = panelWin;
  if (state.pinned) panelWin.setAlwaysOnTop(true, 'screen-saver');

  panelWin.once('ready-to-show', () => {
    if (!panelWin.isDestroyed()) panelWin.show();
  });

  const persistBounds = () => {
    if (panelWin.isDestroyed() || !hikasha) return;
    try {
      const [wx, wy] = panelWin.getPosition();
      const [ww, wh] = panelWin.getSize();
      hikasha.setCompanionBounds({ x: wx, y: wy, w: ww, h: wh });
    } catch {
      /* best effort */
    }
  };
  panelWin.on('moved', persistBounds);
  panelWin.on('resized', persistBounds);
  panelWin.on('show', () => {
    broadcastState();
    sendHikashaState();
  });
  panelWin.on('closed', () => {
    if (hikashaWin === panelWin) hikashaWin = null;
    if (!isQuitting && hikasha) {
      hikasha.setCompanionOpen(false);
    }
    broadcastState();
    sendHikashaState();
  });

  const devUrl = process.env.VITE_DEV_SERVER_URL;
  lockDownWebContents(panelWin.webContents, allowedAppPrefixes(devUrl));
  if (devUrl) {
    panelWin
      .loadURL(new URL('companion.html', devUrl).toString())
      .catch((err) => console.error('[hikasha-ui] failed to load:', err && err.message ? err.message : err));
  } else {
    panelWin
      .loadFile(path.join(__dirname, '..', 'dist', 'renderer', 'companion.html'))
      .catch((err) => console.error('[hikasha-ui] failed to load:', err && err.message ? err.message : err));
  }
  panelWin.webContents.on('console-message', (event) => {
    console.log(`[hikasha-ui:${event.level}] ${event.message}`);
  });
  panelWin.webContents.on('did-finish-load', () => {
    sendHikashaState();
    sendToWC(panelWin.webContents, 'hikasha:initial-sync', {
      state: hikashaPublicState(),
      settings: hikasha.getSettings(),
    });
  });
  panelWin.webContents.on('preload-error', (_e, preloadPath, error) => {
    console.error('[hikasha-ui] preload-error', preloadPath, error);
  });
  panelWin.webContents.on('did-fail-load', (_e, code, desc) => {
    console.error('[hikasha-ui] did-fail-load', code, desc);
  });
  let lastCrashAt = 0;
  panelWin.webContents.on('render-process-gone', (_e, details) => {
    logUnexpected('hikasha-ui-render-gone', `${details && details.reason} (exitCode ${details && details.exitCode})`);
    if (!hikashaWin || panelWin.isDestroyed() || panelWin.isBeingDestroyed()) return;
    const now = Date.now();
    if (now - lastCrashAt < 8000) return;
    lastCrashAt = now;
    try {
      panelWin.webContents.reload();
    } catch (err) {
      logUnexpected('hikasha-ui-reload', err);
    }
  });

  if (hikasha) hikasha.setCompanionOpen(true);
  broadcastState();
  sendHikashaState();
  return panelWin;
}

function setHikashaOpen(open, opts = {}) {
  if (open) {
    if (!hikashaWin || hikashaWin.isDestroyed()) {
      createHikashaWindow();
    } else {
      if (opts.show !== false) hikashaWin.show();
      if (opts.focus !== false) hikashaWin.focus();
    }
  } else if (hikashaWin && !hikashaWin.isDestroyed()) {
    hikashaWin.close();
    return false;
  }
  return hikashaOpen();
}

function openHikashaSettings() {
  if (!hikashaWin || hikashaWin.isDestroyed()) createHikashaWindow();
  if (!hikashaWin || hikashaWin.isDestroyed()) return;
  const wc = hikashaWin.webContents;
  const send = () => sendToWC(wc, 'hikasha:open-settings');
  if (wc.isLoading()) wc.once('did-finish-load', send);
  else send();
  if (!hikashaWin.isDestroyed()) {
    hikashaWin.show();
    hikashaWin.focus();
  }
}

function toggleCallFromTray() {
  if (!hikasha) return;
  if (hikasha.callActive) {
    hikasha.endCall();
  } else {
    const res = hikasha.startCall();
    if (!res.ok) setHikashaOpen(true);
  }
  refreshTray();
  sendHikashaState();
}

/** Harden a renderer's webContents: deny popups/new windows and block
 * top-level navigation away from the app's own origin. (Iframe navigations
 * inside the chat panel are subframe navigations and are unaffected.) */
function lockDownWebContents(wc, allowedPrefixes) {
  wc.setWindowOpenHandler(() => ({ action: 'deny' }));
  wc.on('will-navigate', (event, url) => {
    if (allowedPrefixes.some((prefix) => url.startsWith(prefix))) return;
    event.preventDefault();
  });
}

function rendererDirUrlPrefix() {
  return pathToFileURL(path.join(__dirname, '..', 'dist', 'renderer')).toString() + '/';
}

function allowedAppPrefixes(devUrl) {
  if (!devUrl) return [rendererDirUrlPrefix()];
  try {
    return [new URL(devUrl).origin];
  } catch {
    return [devUrl];
  }
}

function createWindow() {
  const display = screen.getPrimaryDisplay();
  const { width: sw, height: sh } = display.workArea;

  // Restore the size the user last gave her (edit-mode resize or native
  // edge drag); guard against a hand-edited/corrupt state file.
  const w = Number.isFinite(Number(state.w)) ? Math.max(MIN_WIN_W, Math.round(state.w)) : WINDOW_W;
  const h = Number.isFinite(Number(state.h)) ? Math.max(MIN_WIN_H, Math.round(state.h)) : WINDOW_H;

  let x;
  let y;
  if (Number.isFinite(state.x) && Number.isFinite(state.y)) {
    ({ x, y } = clampToDisplay(state.x, state.y, w, h));
  } else {
    x = Math.round(display.workArea.x + sw - w - 40);
    y = Math.round(display.workArea.y + sh - h - 20);
  }

  win = new BrowserWindow({
    width: w,
    height: h,
    minWidth: MIN_WIN_W,
    minHeight: MIN_WIN_H,
    x,
    y,
    frame: false,
    transparent: true,
    backgroundColor: '#00000000',
    hasShadow: false,
    // Resizable/maximizable so the companion can be scaled to taste; the
    // renderer re-fits her position on every size change so she stays centered
    // and never clips. Kept non-minimizable: with `skipTaskbar` a minimized
    // overlay would have no way to be restored.
    resizable: true,
    maximizable: true,
    minimizable: false,
    fullscreenable: false,
    skipTaskbar: true,
    alwaysOnTop: state.pinned,
    roundedCorners: false,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      backgroundThrottling: false,
    },
  });

  if (state.pinned) win.setAlwaysOnTop(true, 'screen-saver');
  win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  // Start click-through; the renderer re-enables input when the pointer is
  // over the character or the controls.
  win.setIgnoreMouseEvents(true, { forward: true });

  const mainWindow = win;
  mainWindow.once('ready-to-show', () => {
    if (!mainWindow.isDestroyed()) mainWindow.show();
  });

  mainWindow.on('moved', () => {
    if (mainWindow.isDestroyed()) return;
    const [wx, wy] = mainWindow.getPosition();
    state.x = wx;
    state.y = wy;
    saveState();
  });

  mainWindow.on('resized', () => {
    if (mainWindow.isDestroyed()) return;
    // A maximize fires this too — persist the user's real size, which the
    // un-maximize resize delivers, not the maximized one.
    if (mainWindow.isMaximized()) return;
    const [ww, wh] = mainWindow.getSize();
    state.w = ww;
    state.h = wh;
    saveState();
  });

  mainWindow.on('closed', () => {
    win = null;
  });

  const devUrl = process.env.VITE_DEV_SERVER_URL;
  lockDownWebContents(mainWindow.webContents, allowedAppPrefixes(devUrl));
  if (devUrl) {
    mainWindow.loadURL(devUrl).catch((err) => {
      console.error('[did-fail-load]', err && err.message ? err.message : err);
    });
  } else {
    mainWindow
      .loadFile(path.join(__dirname, '..', 'dist', 'renderer', 'index.html'))
      .catch((err) => {
        console.error('[did-fail-load]', err && err.message ? err.message : err);
      });
  }

  // Forward renderer console output here so `npm run dev` shows everything.
  // Single-argument form: Electron picks the legacy (level, message, ...)
  // signature when the listener declares extra parameters, which is deprecated.
  mainWindow.webContents.on('console-message', (event) => {
    console.log(`[renderer:${event.level}] ${event.message}`);
  });
  mainWindow.webContents.on('preload-error', (_e, preloadPath, error) => {
    console.error('[preload-error]', preloadPath, error);
  });
  mainWindow.webContents.on('did-fail-load', (_e, code, desc) => {
    console.error('[did-fail-load]', code, desc);
  });
  // Self-healing overlay: if the renderer process crashes (or OOMs), reload
  // the window so the companion comes back instead of leaving a frozen,
  // transparent blank over the desktop. Guarded against a tight crash loop
  // by only reloading if the last crash was more than a few seconds ago.
  let lastRendererCrashAt = 0;
  mainWindow.webContents.on('render-process-gone', (_e, details) => {
    logUnexpected('render-process-gone', `${details?.reason} (exitCode ${details?.exitCode})`);
    if (!win || win.isDestroyed() || win.isBeingDestroyed()) return;
    const now = Date.now();
    if (now - lastRendererCrashAt < 8000) {
      console.error('[companion] renderer kept crashing — not auto-reloading');
      return;
    }
    lastRendererCrashAt = now;
    try {
      win.webContents.reload();
    } catch (err) {
      logUnexpected('render-reload', err);
    }
  });
}

/* ----------------------------------------------------------- chat panel --- */

/**
 * The multistream chat panel: a SEPARATE frameless window (never inside the
 * character renderer). Styled by its own page (chat.html) to match the
 * companion theme. Features per panel:
 *   - header drag handle moves it, window edges resize it (native resizable)
 *   - pin button: always-on-top overlay mode, like the character window
 *   - transparency button: translucent glass vs solid background
 *   - the BotRix multistream widget iframe renders live messages itself
 *   - settings sheet: paste/save the widget URL (encrypted in SQLite)
 * Bounds persist in the shared SQLite state row across restarts.
 */
function createChatWindow() {
  const display = screen.getPrimaryDisplay();

  const w = Number.isFinite(chatState.w) ? Math.max(240, Math.round(chatState.w)) : 340;
  const h = Number.isFinite(chatState.h) ? Math.max(320, Math.round(chatState.h)) : 480;
  let x;
  let y;
  if (Number.isFinite(chatState.x) && Number.isFinite(chatState.y)) {
    // Clamp into the display NEAREST the saved spot, not the primary: a
    // panel saved on a secondary monitor must restore there, and a spot
    // saved on a monitor that is no longer attached snaps to the nearest
    // real display (the same rule the character window's clampToDisplay
    // uses). max() on the outside: a window wider/taller than the
    // display's work area anchors at its top-left corner instead of being
    // pushed off-screen (area.x + area.width - w goes negative there).
    const area = screen.getDisplayNearestPoint({
      x: chatState.x,
      y: chatState.y,
    }).workArea;
    x = Math.max(area.x, Math.min(chatState.x, area.x + area.width - w));
    y = Math.max(area.y, Math.min(chatState.y, area.y + area.height - h));
  } else {
    x = Math.round(display.workArea.x + 24);
    y = Math.round(display.workArea.y + 24);
  }

  const panelWin = new BrowserWindow({
    width: w,
    height: h,
    minWidth: 240,
    minHeight: 320,
    x,
    y,
    frame: false,
    transparent: true,
    backgroundColor: '#00000000',
    hasShadow: true, // the chat card wants its soft shadow
    resizable: true,
    maximizable: false,
    minimizable: false,
    fullscreenable: false,
    skipTaskbar: true,
    alwaysOnTop: chatState.pinned,
    roundedCorners: false,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'chat-preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      // The panel embeds the BotRix widget iframe — keep timers smooth while
      // the panel is visible.
      backgroundThrottling: false,
    },
  });
  chatWin = panelWin;

  if (chatState.pinned) panelWin.setAlwaysOnTop(true, 'screen-saver');

  panelWin.once('ready-to-show', () => {
    if (!panelWin.isDestroyed()) panelWin.show();
  });

  panelWin.on('moved', () => {
    if (panelWin.isDestroyed()) return;
    const [wx, wy] = panelWin.getPosition();
    chatState.x = wx;
    chatState.y = wy;
    saveState();
  });
  panelWin.on('resized', () => {
    if (panelWin.isDestroyed()) return;
    const [ww, wh] = panelWin.getSize();
    chatState.w = ww;
    chatState.h = wh;
    saveState();
  });
  panelWin.on('closed', () => {
    stopViewerPolling();
    stopWidgetThemePolling();
    if (chatWin === panelWin) chatWin = null;
    // Only a user-initiated close clears the persisted "open" flag; during
    // app quit the panel should reopen next session as it was left.
    if (!isQuitting) {
      chatState.open = false;
      saveState();
      broadcastState(); // let the character window's chat button go inactive
    }
  });

  const devUrl = process.env.VITE_DEV_SERVER_URL;
  lockDownWebContents(panelWin.webContents, allowedAppPrefixes(devUrl));
  if (devUrl) {
    panelWin.loadURL(new URL('chat.html', devUrl).toString()).catch((err) => {
      console.error('[chat] failed to load:', err && err.message ? err.message : err);
    });
  } else {
    panelWin
      .loadFile(path.join(__dirname, '..', 'dist', 'renderer', 'chat.html'))
      .catch((err) => {
        console.error('[chat] failed to load:', err && err.message ? err.message : err);
      });
  }

  // viewer counts: poll while the panel is open, stop when it closes
  startViewerPolling();

  panelWin.webContents.once('did-finish-load', () => {
    // Theme the embedded widget (panel-matched look) once its frame appears.
    startWidgetThemePolling();
  });

  chatState.open = true;
  saveState();
}

function setChatOpen(open) {
  if (open) {
    if (!chatWin || chatWin.isDestroyed()) createChatWindow();
  } else if (chatWin && !chatWin.isDestroyed()) {
    chatWin.close(); // 'closed' handler clears state + broadcastState
    return;
  }
  broadcastState();
}

/** Decrypted BotRix multistream widget URL from the SQLite secrets store.
 * Returns null when not configured or when decryption fails. */
function getBotrixWidgetUrl() {
  try {
    return db.getBotrixWidgetUrl();
  } catch {
    return null;
  }
}

/** Validate + persist a widget URL change (encrypted in SQLite) and restart
 * viewer polling for the new session id. Empty input clears the stored URL. */
function updateWidgetUrl(raw) {
  const { url, error } = normalizeWidgetUrl(raw);
  if (error) return { ok: false, error };
  try {
    if (url) db.setBotrixWidgetUrl(url);
    else db.clearBotrixWidgetUrl();
  } catch (err) {
    console.error('[chat] failed to save widget URL:', err && err.message ? err.message : err);
    return { ok: false, error: err && err.message ? err.message : 'Failed to save widget URL.' };
  }
  stopViewerPolling();
  if (chatWin && !chatWin.isDestroyed()) {
    startViewerPolling();
    // The chat renderer swaps the iframe after this IPC returns; re-poll so
    // the new widget frame gets the panel theme injected too.
    startWidgetThemePolling();
  }
  return { ok: true, url };
}

/* -------------------------------------------------- viewer counts --- */

// BotRix's viewers widget uses plain REST polling (decoded from their
// bundle): /api/widgets/viewers?platform=X&bid=Y returns the live count
// per platform. We poll the same endpoint from the main process and push
// the counts to the chat panel's header — same bid, same session.
const VIEWER_POLL_S = 30; // the widget's own cadence
let viewerTimer = null;
let viewerPollGen = 0;
let viewerPollInFlight = false;

async function fetchPlatformViewers(bid, platform) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 10000);
  try {
    // NOTE: no Referer header. A custom Referer is a fetch-spec forbidden
    // header that Electron's network service rejects outright in some
    // contexts (ERR_BLOCKED_BY_CLIENT — the whole poll fails with it), and
    // the live endpoint returns the identical body without it (verified:
    // {"viewerCount":N,"ok":...} both ways), so it was never needed. The
    // browser UA stays — plain net.fetch sends the Electron UA otherwise.
    const url = new URL('https://botrix.live/api/widgets/viewers');
    url.searchParams.set('platform', platform);
    url.searchParams.set('bid', bid);
    const res = await net.fetch(url.toString(), {
      headers: { 'User-Agent': 'Mozilla/5.0' },
      signal: controller.signal,
    });
    if (!res.ok) return 0;
    const data = await res.json();
    const n = Number(data && data.viewerCount);
    return Number.isFinite(n) && n > 0 ? n : 0; // -1 (offline) and 0 read as 0
  } catch {
    return 0;
  } finally {
    clearTimeout(timeout);
  }
}

/** Poll all platforms' viewer counts and push them to the chat panel.
 * Failure of any platform just reads as 0 — the poller never crashes.
 * When no widget URL/bid is configured the poll never arms itself, so it
 * does not wake every 30 s to do nothing. */
async function pollViewerCounts() {
  const bid = getBotrixBid();
  if (!bid) {
    stopViewerPolling();
    return;
  }
  if (viewerPollInFlight) return;
  viewerPollInFlight = true;
  const gen = viewerPollGen;
  try {
    const [twitch, youtube, kick] = await Promise.all([
      fetchPlatformViewers(bid, 'twitch'),
      fetchPlatformViewers(bid, 'youtube'),
      fetchPlatformViewers(bid, 'kick'),
    ]);
    if (gen !== viewerPollGen) return; // poll stopped/restarted while pending
    const total = twitch + youtube + kick;
    const payload = { total, twitch, youtube, kick };
    if (chatWin && !chatWin.isDestroyed()) {
      chatWin.webContents.send('chat:viewers', payload);
    }
  } finally {
    viewerPollInFlight = false;
  }
}

/** Extract the bid from the configured widget URL (single source of truth:
 * the encrypted widget URL carries the session id). */
function getBotrixBid() {
  return extractBid(getBotrixWidgetUrl());
}

function startViewerPolling() {
  if (viewerTimer) return;
  // Arm the timer only when there is a bid to poll; checking inside the async
  // poll would run after the interval below had already been created.
  if (!getBotrixBid()) return;
  viewerPollGen++;
  pollViewerCounts(); // immediate first count
  viewerTimer = setInterval(pollViewerCounts, VIEWER_POLL_S * 1000);
}

function stopViewerPolling() {
  viewerPollGen++;
  viewerPollInFlight = false;
  if (viewerTimer) {
    clearInterval(viewerTimer);
    viewerTimer = null;
  }
}

/** True when a frame URL belongs to the currently configured widget origin. */
function isWidgetFrameUrl(frameUrl) {
  return frameMatchesWidgetOrigin(frameUrl, getBotrixWidgetUrl());
}

/* ------------------------------------------- chat widget panel-theme --- */

// Widget-frame theme injection poll: the widget iframe loads asynchronously
// after the panel page (and is replaced when the configured URL changes), so
// poll until the frame is up and has rendered real chat rows, then stop. The
// 30 s cap ends the poll for widgets that never load at all.
let themePollTimer = null;
let themePollCap = null;

function stopWidgetThemePolling() {
  if (themePollTimer) {
    clearInterval(themePollTimer);
    themePollTimer = null;
  }
  if (themePollCap) {
    clearTimeout(themePollCap);
    themePollCap = null;
  }
}

function startWidgetThemePolling() {
  stopWidgetThemePolling();
  const tick = () => {
    if (!chatWin || chatWin.isDestroyed()) {
      stopWidgetThemePolling();
      return;
    }
    if (!injectChatWidgetStyle()) return; // widget frame not up yet
    widgetHasChatRows()
      .then((hasRows) => {
        if (!hasRows) return; // keep polling until real messages exist
        stopWidgetThemePolling();
        injectChatWidgetStyle(); // one final injection, then stop
      })
      .catch(() => {});
  };
  themePollTimer = setInterval(tick, 1500);
  themePollCap = setTimeout(stopWidgetThemePolling, 30000);
}

/** Inject (or re-theme) the panel-theme style + platform tagger inside the
 * embedded BotRix widget frame. The panel window is the embedder, so it may
 * script the cross-origin frame. Re-running replaces the same style tag, so
 * the transparency toggle re-themes the widget live.
 * Returns true when the widget frame was found and injected into. */
function injectChatWidgetStyle() {
  if (!chatWin || chatWin.isDestroyed()) return false;
  const css = buildChatWidgetCss({ transparent: chatState.transparent });
  const observerJs = buildChatWidgetObserverJs();
  const code = `(() => {
    const id = 'hikasha-widget-style';
    let el = document.getElementById(id);
    if (!el) { el = document.createElement('style'); el.id = id; }
    el.textContent = ${JSON.stringify(css)};
    (document.head || document.documentElement).appendChild(el);
    ${observerJs}
  })()`;
  let frames;
  try {
    frames = chatWin.webContents.mainFrame.frames;
  } catch {
    return false;
  }
  let injected = false;
  for (const frame of frames) {
    if (frame && isWidgetFrameUrl(frame.url)) {
      injected = true;
      Promise.resolve(frame.executeJavaScript(code, false)).catch(() => {});
    }
  }
  return injected;
}

/** True when the embedded BotRix widget frame has rendered at least one
 * real chat row (.chatMsg) — the "widget is fully up" stop condition for
 * the styling poll. Resolves false when the frame isn't up yet (or on any
 * error: keep polling until the 30 s cap). */
async function widgetHasChatRows() {
  if (!chatWin || chatWin.isDestroyed()) return false;
  let frames;
  try {
    frames = chatWin.webContents.mainFrame.frames;
  } catch {
    return false;
  }
  for (const frame of frames) {
    if (frame && isWidgetFrameUrl(frame.url)) {
      try {
        const rows = await frame.executeJavaScript(
          'document.querySelectorAll(".chatMsg").length',
          false,
        );
        if (Number(rows) > 0) return true;
      } catch {
        /* frame navigated away mid-probe — keep polling */
      }
    }
  }
  return false;
}

/* -------------------------------------------------------- cursor tracking */

// Gaze follows the GLOBAL cursor, but the renderer only receives native
// mousemove while the pointer is inside the window. Two paths, each used
// where it is fastest:
//  - IN-WINDOW: the renderer's own mousemove listener feeds the driver
//    directly (zero IPC, zero polling — the lowest-latency path, used the
//    overwhelming majority of the time).
//  - OUT-OF-WINDOW: this poll streams the global cursor window-relative
//    at 10 ms — close to a frame, still smooth — and stops entirely
//    (timer unref'd) while the pointer stays inside the window.
// Never polled at all while mouse tracking is off.
function startCursorTracking() {
  const POLL_MS = 10;
  let last = null;
  const tick = () => {
    if (!win || win.isDestroyed()) return;
    if (!state.trackMouse) {
      last = null; // forget the old spot so re-enabling picks up fresh moves
      return;
    }
    const bounds = win.getBounds();
    const point = screen.getCursorScreenPoint();
    const inside =
      point.x >= bounds.x &&
      point.x < bounds.x + bounds.width &&
      point.y >= bounds.y &&
      point.y < bounds.y + bounds.height;
    if (inside) {
      // Native mousemove owns it in here — skip (and forget, so leaving the
      // window resumes from a fresh spot).
      last = null;
      return;
    }
    if (last && point.x === last.x && point.y === last.y) return;
    last = point;
    try {
      win.webContents.send('overlay:cursor', {
        x: point.x - bounds.x,
        y: point.y - bounds.y,
      });
    } catch {
      /* webContents navigated/reloaded mid-send — skip this tick */
    }
  };
  const timer = setInterval(tick, POLL_MS);
  if (typeof timer.unref === 'function') timer.unref();
}

/* -------------------------------------------------------------------- ipc */

function registerIpc() {
  ipcMain.on('overlay:set-ignore', (_e, ignore) => {
    if (win && !win.isDestroyed()) win.setIgnoreMouseEvents(Boolean(ignore), { forward: true });
  });

  ipcMain.on('overlay:drag-start', (_e, grabX, grabY) => {
    dragOffset = { x: Number(grabX) || 0, y: Number(grabY) || 0 };
  });

  ipcMain.on('overlay:drag-move', (_e, screenX, screenY) => {
    if (!win || win.isDestroyed() || !dragOffset) return;
    // Clamped with the same limits as boot (and the window's LIVE size), so
    // the window can never be dragged into a spot where it (and the
    // character) vanishes off-screen.
    const [ww, wh] = win.getSize();
    const pos = clampToDisplay(
      Math.round(screenX - dragOffset.x),
      Math.round(screenY - dragOffset.y),
      ww,
      wh,
    );
    win.setPosition(pos.x, pos.y);
  });

  ipcMain.on('overlay:drag-end', () => {
    dragOffset = null;
    if (win && !win.isDestroyed()) {
      const [wx, wy] = win.getPosition();
      state.x = wx;
      state.y = wy;
      saveState();
    }
  });

  ipcMain.handle('overlay:toggle-pin', () => {
    setPinned(!state.pinned);
    return state.pinned;
  });

  ipcMain.handle('overlay:toggle-track-mouse', () => {
    setTrackMouse(!state.trackMouse);
    return state.trackMouse;
  });

  /* ------------------------------------------------------ chat panel IPC --- */

  // The character window's chat button toggles the separate panel window.
  // Returns the TRUE open state — if window creation fails, the renderer
  // must see false so the button doesn't stay lit on a dead toggle.
  ipcMain.handle('overlay:toggle-chat', () => {
    const wanted = !(chatWin && !chatWin.isDestroyed());
    try {
      setChatOpen(wanted);
    } catch (err) {
      console.error('[chat] toggle failed:', err.message);
      return false;
    }
    if (!wanted) return false;
    return Boolean(chatWin && !chatWin.isDestroyed());
  });

  ipcMain.handle('chat:toggle-pin', () => {
    chatState.pinned = !chatState.pinned;
    if (chatWin && !chatWin.isDestroyed()) {
      chatWin.setAlwaysOnTop(chatState.pinned, 'screen-saver');
    }
    saveState();
    return chatState.pinned;
  });

  ipcMain.handle('chat:toggle-transparent', () => {
    chatState.transparent = !chatState.transparent;
    saveState();
    // re-theme the embedded widget live (white <-> black text)
    injectChatWidgetStyle();
    // true = now OPAQUE (transparent off) — the renderer styles accordingly
    return !chatState.transparent;
  });

  ipcMain.handle('chat:get-state', () => ({
    pinned: chatState.pinned,
    transparent: chatState.transparent,
  }));

  // The BotRix widget URL for the panel's iframe (decrypted from SQLite).
  ipcMain.handle('chat:get-widget-url', () => getBotrixWidgetUrl());

  // Validate + save (or clear) the widget URL, encrypted at rest in SQLite.
  // Only the chat panel renderer may write it.
  ipcMain.handle('chat:set-widget-url', (e, raw) => {
    if (!chatWin || chatWin.isDestroyed() || e.sender !== chatWin.webContents) {
      return { ok: false, error: 'Widget settings can only be changed from the chat panel.' };
    }
    return updateWidgetUrl(raw);
  });

  // Panel close button — same path as toggling off from the character menu.
  ipcMain.on('chat:close', () => {
    setChatOpen(false);
  });

  ipcMain.handle('overlay:get-state', () => {
    const model = resolveModelRel();
    if (model !== state.model) {
      state.model = model;
      saveState();
    }
    return {
      pinned: state.pinned,
      trackMouse: state.trackMouse,
      model: state.model,
      modelUrl: state.model ? modelUrl(state.model) : null,
      scaleMul: state.scaleMul,
      charOffset: state.charOffset,
      editMode,
      chatOpen: Boolean(chatWin && !chatWin.isDestroyed()),
    };
  });

  // Fallback physics discovery: list the *.physics3.json files inside a
  // model's folder, relative to that folder (so the renderer can pass each
  // name straight to settings.resolveURL). Used when a model3.json has no
  // FileReferences.Physics entry. Empty on failure.
  ipcMain.handle('overlay:find-physics', (_e, rel) => {
    try {
      const folder = resolveModelSubdir(rel);
      if (!folder) return [];
      return fs
        .readdirSync(folder)
        .filter((f) => /\.physics3\.json$/i.test(f))
        .sort();
    } catch {
      return [];
    }
  });

  // Persist the character size multiplier (renderer's bigger/smaller).
  ipcMain.handle('overlay:set-scale-mul', (_e, mul) => setScaleMul(mul));

  ipcMain.handle('overlay:set-edit-mode', (_e, mode) => {
    setEditMode(mode);
    return editMode;
  });

  // Edit-mode resize/move: the renderer sends the desired window bounds in
  // SCREEN coordinates (the window moves/resizes under the pointer mid-drag,
  // so window-relative coords can't describe it). Size is floored at the
  // window minimums and the position clamped with the same limits as boot
  // and the window drag, so she can never be lost off-screen. The 'moved'/
  // 'resized' handlers persist the result.
  ipcMain.on('overlay:set-window-bounds', (_e, bounds) => {
    if (!win || win.isDestroyed() || !bounds || typeof bounds !== 'object') return;
    const w = Math.max(MIN_WIN_W, Math.round(Number(bounds.w) || MIN_WIN_W));
    const h = Math.max(MIN_WIN_H, Math.round(Number(bounds.h) || MIN_WIN_H));
    const [curX, curY] = win.getPosition();
    const rawX = Number(bounds.x);
    const rawY = Number(bounds.y);
    const pos = clampToDisplay(
      Number.isFinite(rawX) ? Math.round(rawX) : curX,
      Number.isFinite(rawY) ? Math.round(rawY) : curY,
      w,
      h,
    );
    win.setBounds({ x: pos.x, y: pos.y, width: w, height: h });
    // Persist explicitly: programmatic setBounds does not reliably emit the
    // 'moved'/'resized' events on every platform, so edit-mode window moves
    // and resizes would otherwise be lost on restart.
    state.x = pos.x;
    state.y = pos.y;
    state.w = w;
    state.h = h;
    saveState();
  });

  // The character offset arrives as fractions of the window. The renderer
  // already clamps it; this is just belt-and-braces against a malformed
  // payload corrupting the saved state. It may legitimately exceed ±1: the
  // character is allowed to hang off the window edges (a visible anchor
  // always stays in view).
  ipcMain.on('overlay:set-char-offset', (_e, charOffset) => {
    if (!charOffset || typeof charOffset !== 'object') return;
    state.charOffset = {
      // Wide range: with the scale multiplier the model can dwarf the
      // window, pushing its clamped offset well beyond one window width.
      x: clampNum(charOffset.x, -4, 4, state.charOffset.x),
      y: clampNum(charOffset.y, -4, 4, state.charOffset.y),
    };
    saveState();
  });

  /* --------------------------------------------------- Hikasha AI IPC --- */

  const requireHikasha = () => {
    if (!hikasha) throw new Error('Hikasha backend bridge is not initialized');
    return hikasha;
  };

  ipcMain.handle('overlay:toggle-hikasha', () => {
    const wanted = !hikashaOpen();
    try {
      const open = setHikashaOpen(wanted);
      return Boolean(open);
    } catch (err) {
      console.error('[hikasha-ui] toggle failed:', err && err.message ? err.message : err);
      return false;
    }
  });

  ipcMain.handle('hikasha:get-state', () => hikashaPublicState());
  ipcMain.handle('hikasha:refresh', async () => {
    const h = requireHikasha();
    await h.refresh();
    return hikashaPublicState();
  });
  ipcMain.handle('hikasha:start-call', () => requireHikasha().startCall());
  ipcMain.handle('hikasha:end-call', () => requireHikasha().endCall());
  ipcMain.handle('hikasha:interrupt', () => requireHikasha().interrupt());
  ipcMain.handle('hikasha:set-muted', (_e, muted) => requireHikasha().setMuted(muted));
  ipcMain.handle('hikasha:toggle-muted', () => requireHikasha().toggleMuted());
  ipcMain.handle('hikasha:send-text', (_e, text) => requireHikasha().sendText(text));
  ipcMain.handle('hikasha:set-voice', (_e, voiceId) => requireHikasha().setVoice(voiceId));
  ipcMain.handle('hikasha:set-barge-in', (_e, enabled) => requireHikasha().setBargeIn(enabled));
  ipcMain.handle('hikasha:set-captions', (_e, enabled) => requireHikasha().setCaptions(enabled));
  ipcMain.handle('hikasha:set-thinking', (_e, enabled) => requireHikasha().setThinking(enabled));
  ipcMain.handle('hikasha:set-mic-device', (_e, id) => requireHikasha().setMicDevice(id));
  ipcMain.handle('hikasha:set-speaker-device', (_e, id) => requireHikasha().setSpeakerDevice(id));
  ipcMain.on('hikasha:audio-devices', (e, devices) => {
    // Only the overlay renderer enumerates devices (it holds microphone rights).
    if (!win || win.isDestroyed() || e.sender !== win.webContents) return;
    audioDevices = sanitizeAudioDevices(devices);
    sendHikashaState();
  });
  ipcMain.handle('hikasha:refresh-audio-devices', () => {
    if (win && !win.isDestroyed()) sendToWC(win.webContents, 'hikasha:refresh-audio-devices');
    return { ok: true };
  });
  ipcMain.handle('hikasha:set-backend-url', async (_e, url) => requireHikasha().setBackendUrl(url));
  ipcMain.handle('hikasha:get-info', () => requireHikasha().getInfo());
  ipcMain.handle('hikasha:get-memory', (_e, recent) => requireHikasha().getMemory(recent));
  ipcMain.handle('hikasha:clear-memory', () => requireHikasha().clearMemory());
  ipcMain.handle('hikasha:reload-voices', () => requireHikasha().reloadVoices());
  ipcMain.handle('hikasha:get-models', () => requireHikasha().getModels());
  ipcMain.handle('hikasha:manage-model', (_e, action, model) => requireHikasha().manageModel(action, model));
  ipcMain.handle('hikasha:preview-voice', (_e, text, voiceId) => requireHikasha().previewVoice(text, voiceId));
  ipcMain.on('hikasha:mic-pcm', (_e, arrayBuffer) => {
    if (!hikasha) return;
    hikasha.sendMicPcm(arrayBuffer);
  });
  ipcMain.on('hikasha:mic-error', (_e, message) => {
    if (!hikasha) return;
    hikasha.reportMicError(message);
  });
  ipcMain.handle('hikasha:toggle-stream-chat', () => {
    const wanted = !(chatWin && !chatWin.isDestroyed());
    try {
      setChatOpen(wanted);
    } catch (err) {
      console.error('[chat] toggle failed:', err && err.message ? err.message : err);
      return false;
    }
    return wanted ? Boolean(chatWin && !chatWin.isDestroyed()) : false;
  });
  ipcMain.handle('hikasha:toggle-pin', () => {
    setPinned(!state.pinned);
    return state.pinned;
  });
  ipcMain.handle('hikasha:minimize', () => {
    if (hikashaWin && !hikashaWin.isDestroyed()) hikashaWin.minimize();
    return true;
  });
  ipcMain.handle('hikasha:close', () => {
    // Let the IPC reply reach the renderer before destroying its window.
    setTimeout(() => setHikashaOpen(false), 60);
    return true;
  });

  ipcMain.on('overlay:close', () => {
    app.quit();
  });
}

/* ------------------------------------------------------------------ boot */

// Serve character model files to the renderer over a privileged scheme.
protocol.registerSchemesAsPrivileged([
  {
    scheme: MODEL_SCHEME,
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      stream: true,
      corsEnabled: true,
    },
  },
]);

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  // LOUD, actionable: a silent exit-0 here looks like a crash ("app won't
  // start") when the truth is an older instance is still running (hidden
  // overlay + tray icon from a previous session, easy to leave behind
  // when a stream ends in a hurry). Tell the user exactly what to do.
  console.error(
    '[startup] another instance of the overlay is already running (check ' +
      'the system tray for the AI companion icon — right-click > Quit), or ' +
      'kill it from Task Manager (electron.exe). This window will now close.',
  );
  app.quit();
} else {
  app.on('second-instance', () => {
    if (win && !win.isDestroyed()) win.show();
    // The user re-launched the app — restore the chat panel too if they
    // had it open (or left it open last session and hid it), mirroring
    // the character window's "bring everything back" behavior.
    if (chatState.open) setChatOpen(true);
    else if (chatWin && !chatWin.isDestroyed()) chatWin.show();
    if (hikashaWin && !hikashaWin.isDestroyed()) hikashaWin.show();
    else if (hikasha && hikasha.settings.companionOpen) setHikashaOpen(true);
  });

  app.whenReady().then(() => {
    app.setAppUserModelId('ai-assistant.companion-overlay');

    // Open the local SQLite store (state + OS-encrypted secrets). If the
    // on-disk DB is corrupt/unusable, fall back to an in-memory DB so the
    // overlay still starts while the failure is logged loudly.
    const dbPath = path.join(app.getPath('userData'), 'aivtuber.db');
    try {
      db.initDatabase(dbPath, secretStorage);
    } catch (err) {
      logUnexpected('db-open', err);
      try {
        db.initDatabase(':memory:', secretStorage);
      } catch (err2) {
        logUnexpected('db-memory', err2);
      }
    }

    protocol.handle(MODEL_SCHEME, async (request) => {
      try {
        const url = new URL(request.url);
        const rel = decodeURIComponent(url.pathname).replace(/^\/+/, '');
        // The fuzzy walker can never escape MODELS_DIR (it only ever
        // descends through readdir entries), but belt-and-braces: verify
        // the resolved file is still inside the models tree.
        const target = resolveModelPath(rel);
        if (!target) {
          return new Response('Not found', { status: 404 });
        }
        if (target !== MODELS_DIR && !target.startsWith(MODELS_DIR + path.sep)) {
          return new Response('Forbidden', { status: 403 });
        }
        const res = await net.fetch(pathToFileURL(target).toString());
        // PixiJS loads textures through <img crossorigin>, so the
        // responses must carry an explicit CORS allowance.
        const headers = new Headers(res.headers);
        headers.set('Access-Control-Allow-Origin', '*');
        return new Response(res.body, {
          status: res.status,
          statusText: res.statusText,
          headers,
        });
      } catch (err) {
        console.error('[model-protocol]', err);
        return new Response('Bad request', { status: 400 });
      }
    });

    loadState();
    state.model = resolveModelRel();

    // Hikasha backend bridge: main-process WebSocket + REST (both renderers
    // stay CSP-locked and talk to it over IPC only).
    try {
      hikasha = new HikashaBackend({
        settingsStore: createHikashaSettingsStore(),
        logger: console,
      });
      wireHikasha();
    } catch (err) {
      logUnexpected('hikasha-init', err);
      hikasha = null;
    }

    installMediaPermissions();
    registerIpc();
    createWindow();
    createTray();
    startCursorTracking();
    // Restore the chat panel if the user left it open last session.
    if (chatState.open) setChatOpen(true);
    // Hikasha conversation/companion panel (default open on first run).
    if (hikasha && hikasha.settings.companionOpen !== false) {
      setHikashaOpen(true, { focus: false });
    }
    if (hikasha) hikasha.start();
  }).catch((err) => {
    logUnexpected('whenReady', err);
  });

  app.on('window-all-closed', () => {
    app.quit();
  });

  // Flush a pending (debounced) state save and shut the local backend down so
  // closing the app turns Hikasha completely off (no orphan Python / llama-server).
  app.on('before-quit', (event) => {
    isQuitting = true;
    flushState();
    if (hikasha) {
      try {
        hikasha.stop();
      } catch {
        /* best effort */
      }
    }
    if (backendShutdownDone) return;
    event.preventDefault();
    if (backendShutdownPending) return;
    backendShutdownPending = true;
    shutdownBackendForExit()
      .catch(() => {})
      .finally(() => {
        backendShutdownDone = true;
        backendShutdownPending = false;
        app.quit();
      });
  });

  // Close SQLite cleanly after every window has shut down (state flushed in
  // before-quit above).
  app.on('will-quit', () => {
    db.closeDatabase();
  });
}
