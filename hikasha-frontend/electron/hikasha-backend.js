'use strict';

/**
 * Hikasha backend bridge (Electron main process).
 *
 * Owns everything network-facing for the AI companion so that both renderer
 * windows stay CSP-locked to `'self'`:
 *   - REST probing/health/info/memory/voices/tts preview (Node fetch)
 *   - one WebSocket call session to the Python backend (ws://.../ws/chat)
 *   - call state, config (voice / barge-in / mute / captions), automatic
 *     reconnect and backend polling
 *
 * Renderer windows never talk to the network directly:
 *   overlay  <- IPC ->  main (this module)  <- WS/REST ->  Python backend
 *   companion <- IPC ->
 * Audio frames are forwarded as Buffer -> overlay's PcmPlayer; microphone PCM
 * arrives from the overlay and is forwarded as binary WebSocket frames.
 */

const { EventEmitter } = require('node:events');
const fs = require('node:fs');
const path = require('node:path');

const DEFAULT_BACKEND_URL = 'http://127.0.0.1:8765';
const SETTINGS_VERSION = 1;
const POLL_READY_MS = 5000;
const POLL_IDLE_MS = 2000;
const WS_OPEN = 1;
const MIC_MAX_BUFFERED_BYTES = 96000; // ~3 s of 16 kHz int16; drop above this

const DEFAULT_SETTINGS = Object.freeze({
  version: SETTINGS_VERSION,
  backendUrl: DEFAULT_BACKEND_URL,
  voice: '', // '' => use backend default
  bargeIn: false, // half-duplex by default (matches backend BARGE_IN=0)
  muted: false,
  captions: true,
  thinking: false, // optional "thinking mode" (separate private plan call); disabled by default
  micDeviceId: '', // '' => system default microphone
  speakerDeviceId: '', // '' => system default audio output
  companionOpen: true,
  companionBounds: null, // { x, y, w, h } persisted by the main window manager
});

function normalizeBackendUrl(input) {
  let raw = typeof input === 'string' ? input.trim() : '';
  if (!raw) raw = DEFAULT_BACKEND_URL;
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(raw)) raw = 'http://' + raw;
  let url;
  try {
    url = new URL(raw);
  } catch {
    return { ok: false, error: 'Enter a valid URL like http://127.0.0.1:8765' };
  }
  if (url.protocol === 'ws:') url.protocol = 'http:';
  if (url.protocol === 'wss:') url.protocol = 'https:';
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    return { ok: false, error: 'Backend URL must start with http:// or https://' };
  }
  if (!url.hostname) return { ok: false, error: 'Backend URL needs a host' };
  // Drop /ws/chat if someone pasted the WebSocket URL, plus any trailing slash.
  let pathname = url.pathname.replace(/\/+$/, '');
  if (pathname.endsWith('/ws/chat')) pathname = pathname.slice(0, -'/ws/chat'.length);
  pathname = pathname.replace(/\/+$/, '');
  const base = `${url.protocol}//${url.host}${pathname}`;
  const wsProto = url.protocol === 'https:' ? 'wss:' : 'ws:';
  return { ok: true, base, wsUrl: `${wsProto}//${url.host}${pathname}/ws/chat` };
}

function sanitizeBounds(b) {
  if (!b || typeof b !== 'object') return null;
  const x = Number(b.x);
  const y = Number(b.y);
  const w = Number(b.w);
  const h = Number(b.h);
  if (![x, y, w, h].every(Number.isFinite)) return null;
  return {
    x: Math.round(x),
    y: Math.round(y),
    w: Math.max(340, Math.min(560, Math.round(w))),
    h: Math.max(520, Math.min(900, Math.round(h))),
  };
}

function sanitizeSettings(raw) {
  const base = { ...DEFAULT_SETTINGS };
  if (!raw || typeof raw !== 'object') return base;
  const norm = normalizeBackendUrl(raw.backendUrl);
  base.backendUrl = norm.ok ? norm.base : DEFAULT_BACKEND_URL;
  base.voice = typeof raw.voice === 'string' ? raw.voice.trim().slice(0, 64) : '';
  // Half-duplex by default: opt-in only when explicitly saved as true.
  base.bargeIn = raw.bargeIn === true;
  base.muted = raw.muted === true;
  base.captions = raw.captions !== false;
  base.thinking = raw.thinking === true;
  base.micDeviceId = typeof raw.micDeviceId === 'string' ? raw.micDeviceId.trim().slice(0, 256) : '';
  base.speakerDeviceId = typeof raw.speakerDeviceId === 'string' ? raw.speakerDeviceId.trim().slice(0, 256) : '';
  base.companionOpen = raw.companionOpen !== false;
  base.companionBounds = sanitizeBounds(raw.companionBounds);
  return base;
}

function errorMessage(err) {
  if (!err) return 'Unknown error';
  const cause = err.cause && err.cause.message ? ` (${err.cause.message})` : '';
  return (err.message || String(err)) + cause;
}

class HikashaBackend extends EventEmitter {
  /**
   * @param {object} opts
   * @param {string} [opts.settingsPath] JSON file for persisted settings
   * @param {typeof WebSocket} [opts.WebSocketImpl]
   * @param {typeof fetch} [opts.fetchImpl]
   * @param {Console} [opts.logger]
   */
  constructor(opts = {}) {
    super();
    this.settingsPath = opts.settingsPath || null;
    this.settingsStore = opts.settingsStore || null;
    this.WebSocketImpl = opts.WebSocketImpl || globalThis.WebSocket;
    this.fetchImpl = opts.fetchImpl || globalThis.fetch;
    this.logger = opts.logger || console;
    this.now = opts.now || (() => Date.now());

    this.settings = { ...DEFAULT_SETTINGS };
    this._loadSettings();

    const norm = normalizeBackendUrl(this.settings.backendUrl);
    this.httpBase = norm.ok ? norm.base : DEFAULT_BACKEND_URL;
    this.wsUrl = norm.ok ? norm.wsUrl : 'ws://127.0.0.1:8765/ws/chat';
    this.settings.backendUrl = this.httpBase;

    this.backend = { status: 'connecting', ready: false, error: null, url: this.httpBase };
    this.info = null;
    this.voicesDetail = [];
    this.voices = [];
    this.defaultVoice = null;
    this.voice = null;
    this.readyPayload = null;

    this.ws = null;
    this._wsGeneration = 0;
    this._wsOpen = false;
    this.connected = false;
    this.sessionId = null;

    this.callActive = false;
    this.muted = Boolean(this.settings.muted);
    this.bargeIn = Boolean(this.settings.bargeIn);
    this.captions = Boolean(this.settings.captions);
    this.thinking = Boolean(this.settings.thinking);

    this.conversationState = 'idle';
    this.lastUserText = '';
    this.lastAssistantText = '';
    this.lastEmotion = null;
    this.lastError = null;
    this._localTurnSeq = 0;

    this._started = false;
    this._pollTimer = null;
    this._reconnectTimer = null;
    this._probeInFlight = null;
    this._lastInfoJson = '';
    this._infoDirty = true;
    this._pendingConfigTimer = null;
  }

  /* ----------------------------------------------------------- settings --- */

  _loadSettings() {
    if (this.settingsStore) {
      try {
        const parsed = this.settingsStore.load();
        this.settings = sanitizeSettings(parsed);
      } catch (err) {
        this.logger.warn('[hikasha] could not load settings from secure store, using defaults:', err && err.message);
        this.settings = { ...DEFAULT_SETTINGS };
      }
      return;
    }
    if (!this.settingsPath) {
      this.settings = { ...DEFAULT_SETTINGS };
      return;
    }
    try {
      if (!fs.existsSync(this.settingsPath)) {
        this.settings = { ...DEFAULT_SETTINGS };
        return;
      }
      const parsed = JSON.parse(fs.readFileSync(this.settingsPath, 'utf8'));
      this.settings = sanitizeSettings(parsed);
    } catch (err) {
      this.logger.warn('[hikasha] could not read settings, using defaults:', err && err.message);
      this.settings = { ...DEFAULT_SETTINGS };
    }
  }

  _saveSettings() {
    if (this.settingsStore) {
      try {
        this.settingsStore.save({ ...this.settings });
      } catch (err) {
        this.logger.warn('[hikasha] could not save settings to secure store:', err && err.message);
      }
      return;
    }
    if (!this.settingsPath) return;
    try {
      fs.mkdirSync(path.dirname(this.settingsPath), { recursive: true });
      const tmp = this.settingsPath + '.tmp';
      fs.writeFileSync(tmp, JSON.stringify(this.settings, null, 2), 'utf8');
      fs.renameSync(tmp, this.settingsPath);
    } catch (err) {
      this.logger.warn('[hikasha] could not save settings:', err && err.message);
    }
  }

  getSettings() {
    return { ...this.settings, backendUrl: this.settings.backendUrl };
  }

  getState() {
    return {
      backend: {
        status: this.backend.status,
        ready: Boolean(this.backend.ready),
        error: this.backend.error || null,
        url: this.httpBase,
        wsUrl: this.wsUrl,
        info: this.info,
      },
      connected: Boolean(this.connected),
      sessionId: this.sessionId,
      callActive: Boolean(this.callActive),
      muted: Boolean(this.muted),
      bargeIn: Boolean(this.bargeIn),
      captions: Boolean(this.captions),
      thinking: Boolean(this.thinking),
      micDeviceId: this.settings.micDeviceId || '',
      speakerDeviceId: this.settings.speakerDeviceId || '',
      voice: this.voice,
      voices: [...this.voices],
      voicesDetail: this.voicesDetail,
      defaultVoice: this.defaultVoice,
      voiceInfo: this.readyPayload && this.readyPayload.voice ? this.readyPayload.voice : null,
      conversationState: this.conversationState,
      lastUserText: this.lastUserText,
      lastAssistantText: this.lastAssistantText,
      lastEmotion: this.lastEmotion,
      lastError: this.lastError,
      settings: {
        backendUrl: this.settings.backendUrl,
        voice: this.settings.voice,
        bargeIn: this.settings.bargeIn,
        muted: this.settings.muted,
        captions: this.settings.captions,
        thinking: this.settings.thinking,
        micDeviceId: this.settings.micDeviceId || '',
        speakerDeviceId: this.settings.speakerDeviceId || '',
        companionOpen: this.settings.companionOpen,
        companionBounds: this.settings.companionBounds,
      },
      micActive: Boolean(this.connected && this.callActive),
    };
  }

  _emitState() {
    this.emit('state', this.getState());
  }

  /* ----------------------------------------------------------- lifecycle --- */

  start() {
    if (this._started) return;
    this._started = true;
    this._probeLoop();
  }

  stop() {
    this._started = false;
    if (this._pollTimer) clearTimeout(this._pollTimer);
    this._pollTimer = null;
    if (this._reconnectTimer) clearTimeout(this._reconnectTimer);
    this._reconnectTimer = null;
    if (this._pendingConfigTimer) clearTimeout(this._pendingConfigTimer);
    this._pendingConfigTimer = null;
    this._dropSocket('app stopping');
  }

  _probeLoop() {
    if (!this._started) return;
    if (this._pollTimer) clearTimeout(this._pollTimer);
    const delay = this.backend.ready ? POLL_READY_MS : POLL_IDLE_MS;
    this._pollTimer = setTimeout(async () => {
      await this.probeNow();
      this._probeLoop();
    }, delay);
  }

  _fetchWithTimeout(url, options = {}, timeoutMs = 2800) {
    const f = this.fetchImpl;
    if (typeof f !== 'function') return Promise.reject(new Error('fetch is unavailable'));
    const opts = { ...options };
    if (!opts.signal && typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function') {
      opts.signal = AbortSignal.timeout(timeoutMs);
    }
    return f(url, opts);
  }

  _setBackend(status, patch = {}) {
    const next = {
      status,
      ready: status === 'ready',
      error: patch.error !== undefined ? patch.error : null,
      url: this.httpBase,
    };
    const changed =
      next.status !== this.backend.status ||
      next.ready !== this.backend.ready ||
      (next.error || '') !== (this.backend.error || '') ||
      next.url !== this.backend.url;
    this.backend = next;
    if (changed) {
      this.logger.log(`[hikasha] backend -> ${status}${next.error ? ': ' + next.error : ''} (${this.httpBase})`);
      if (!next.ready) {
        // Backend died / loading: drop the socket; polling will reconnect.
        if (this.ws) this._dropSocket('backend not ready');
        this.conversationState = 'idle';
      }
      this._emitState();
    }
  }

  _updateInfo(info) {
    if (!info || typeof info !== 'object') return;
    this.info = info;
    const details = Array.isArray(info.voices) ? info.voices : [];
    this.voicesDetail = details;
    this.voices = details.filter((v) => v && v.quality !== 'error').map((v) => v.id);
    this.defaultVoice = info.default_voice || this.defaultVoice || null;
    if (!this.voice && this.connected) {
      // keep session voice; this is only a fallback cache
    }
    // If the currently selected voice vanished, fall back to the default.
    if (this.voice && this.voices.length && !this.voices.includes(this.voice)) {
      this.voice = this.defaultVoice || this.voices[0] || null;
    }
    if (!this.voice && this.defaultVoice) this.voice = this.defaultVoice;
    if (this.settings.voice && this.voices.includes(this.settings.voice)) {
      // Saved preference is valid; session application happens on ready/config.
    }
  }

  async probeNow() {
    if (this._probeInFlight) return this._probeInFlight;
    const run = (async () => {
      let health;
      try {
        health = await this._fetchWithTimeout(`${this.httpBase}/health`, { method: 'GET' }, 2500);
      } catch (err) {
        this._setBackend('offline', { error: errorMessage(err) });
        return;
      }
      if (health.status === 503) {
        // Backend is up but still loading models.
        let ready = false;
        try {
          const data = await health.json();
          ready = Boolean(data && data.detail && data.detail.ready);
        } catch {
          /* ignore */
        }
        this._setBackend(ready ? 'loading' : 'loading', { error: null });
        return;
      }
      if (!health.ok) {
        this._setBackend('error', { error: `health check returned HTTP ${health.status}` });
        return;
      }
      const data = await health.json();
      if (!data || !data.ready) {
        this._setBackend('loading', { error: null });
        return;
      }
      // Fetch /api/info only when we don't have it yet or it was invalidated
      // (startup, manual refresh, backend URL change). Healthy 5 s polls just
      // hit the tiny /health endpoint, avoiding redundant REST traffic.
      if (!this.info || this._infoDirty) {
        try {
          const infoRes = await this._fetchWithTimeout(`${this.httpBase}/api/info`, { method: 'GET' }, 2500);
          if (infoRes.ok) {
            const info = await infoRes.json();
            const json = JSON.stringify(info);
            if (json !== this._lastInfoJson) {
              this._lastInfoJson = json;
              this._updateInfo(info);
            }
            this._infoDirty = false;
          }
        } catch (err) {
          this.logger.warn('[hikasha] /api/info failed:', errorMessage(err));
        }
      }
      const cameOnline = !this.backend.ready || this.backend.status !== 'ready';
      this._setBackend('ready', { error: null });
      if (cameOnline) this._emitState();
      this._ensureConnected();
    })();
    this._probeInFlight = run;
    try {
      await run;
    } finally {
      this._probeInFlight = null;
    }
  }

  /* ----------------------------------------------------------- WebSocket --- */

  _ensureConnected() {
    if (!this._started || !this.backend.ready) return;
    if (this.ws && (this.ws.readyState === 0 || this.ws.readyState === 1)) return;
    const WS = this.WebSocketImpl;
    if (typeof WS !== 'function') {
      this.lastError = 'WebSocket is unavailable in this Electron runtime';
      this._emitState();
      return;
    }
    const gen = ++this._wsGeneration;
    let sock;
    try {
      sock = new WS(this.wsUrl);
    } catch (err) {
      this.logger.warn('[hikasha] WebSocket construction failed:', errorMessage(err));
      this._scheduleReconnect();
      return;
    }
    this.ws = sock;
    this._wsOpen = false;
    try {
      sock.binaryType = 'arraybuffer';
    } catch {
      /* older implementations */
    }
    sock.addEventListener('open', () => {
      if (gen !== this._wsGeneration) return;
      this._wsOpen = true;
      this.logger.log('[hikasha] WebSocket open', this.wsUrl);
    });
    sock.addEventListener('message', (ev) => {
      if (gen !== this._wsGeneration) return;
      const data = ev && ev.data;
      if (typeof data === 'string') {
        let obj;
        try {
          obj = JSON.parse(data);
        } catch {
          return;
        }
        this._handleWsEvent(obj);
        return;
      }
      this._handleWsBinary(data);
    });
    sock.addEventListener('close', (ev) => {
      if (gen !== this._wsGeneration) return;
      const code = ev && ev.code;
      const wasConnected = this.connected;
      this.ws = null;
      this._wsOpen = false;
      this.connected = false;
      this.sessionId = null;
      this.conversationState = 'idle';
      if (wasConnected) {
        this.logger.warn(`[hikasha] WebSocket closed (code ${code}); will reconnect`);
      }
      this.emit('flush-audio');
      this._emitState();
      if (this._started && this.backend.ready) this._scheduleReconnect();
    });
    sock.addEventListener('error', () => {
      if (gen !== this._wsGeneration) return;
      // 'close' follows and handles reconnect; avoid noisy duplicate logs.
      this.logger.warn('[hikasha] WebSocket error (will reconnect if needed)');
    });
  }

  _scheduleReconnect() {
    if (this._reconnectTimer || !this._started) return;
    this._reconnectTimer = setTimeout(() => {
      this._reconnectTimer = null;
      if (this._started && this.backend.ready && !this.connected) {
        this._ensureConnected();
        // probeNow is harmless and picks up a backend that restarted.
        this.probeNow().catch(() => {});
      }
    }, 1200);
  }

  _dropSocket(reason) {
    this._wsGeneration += 1;
    const sock = this.ws;
    this.ws = null;
    this._wsOpen = false;
    const wasConnected = this.connected;
    this.connected = false;
    this.sessionId = null;
    this.conversationState = 'idle';
    if (sock) {
      try {
        sock.close(1000, reason || 'closing');
      } catch {
        /* already closed */
      }
    }
    if (this._reconnectTimer) {
      clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
    if (wasConnected) {
      this.emit('flush-audio');
      this._emitState();
    }
  }

  _wsSendJson(obj) {
    const sock = this.ws;
    if (!sock || sock.readyState !== WS_OPEN) return false;
    try {
      sock.send(JSON.stringify(obj));
      return true;
    } catch (err) {
      this.logger.warn('[hikasha] WebSocket send failed:', errorMessage(err));
      return false;
    }
  }

  _handleWsBinary(data) {
    let buf = null;
    if (data instanceof ArrayBuffer) buf = Buffer.from(data);
    else if (ArrayBuffer.isView(data)) buf = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    else if (typeof Blob !== 'undefined' && data instanceof Blob) {
      data
        .arrayBuffer()
        .then((ab) => this.emit('audio', Buffer.from(ab)))
        .catch(() => {});
      return;
    } else if (Buffer.isBuffer(data)) buf = data;
    if (buf && buf.length) this.emit('audio', buf);
  }

  _handleWsEvent(ev) {
    const type = ev && ev.type;
    if (type === 'ready') {
      this.readyPayload = ev;
      this.sessionId = ev.session_id || null;
      this.connected = true;
      this.conversationState = 'listening';
      const available = Array.isArray(ev.voices) ? ev.voices : this.voices;
      this.voices = available;
      this.defaultVoice = ev.default_voice || this.defaultVoice;
      const savedVoice = this.settings.voice;
      const wanted = savedVoice && available.includes(savedVoice) ? savedVoice : ev.voice ? ev.voice.id : this.defaultVoice;
      this.voice = wanted || this.defaultVoice || null;
      this.lastError = null;
      // Apply saved barge-in + thinking + preferred voice to the fresh session.
      const cfg = { barge_in: this.bargeIn, thinking: Boolean(this.thinking) };
      if (this.voice) cfg.voice = this.voice;
      this._wsSendJson({ type: 'start', config: cfg });
      this.emit('event', { ...ev, _t: this.now() });
      this._emitState();
      return;
    }
    if (type === 'started') {
      if (typeof ev.barge_in === 'boolean') this.bargeIn = ev.barge_in;
      if (typeof ev.thinking === 'boolean') this.thinking = ev.thinking;
      if (ev.voice) this.voice = ev.voice;
      this.emit('event', { ...ev, _t: this.now() });
      this._emitState();
      return;
    }
    if (type === 'config_updated') {
      if (typeof ev.barge_in === 'boolean') this.bargeIn = ev.barge_in;
      if (typeof ev.thinking === 'boolean') this.thinking = ev.thinking;
      if (ev.voice) this.voice = ev.voice;
      this.emit('event', { ...ev, _t: this.now() });
      this._emitState();
      return;
    }
    if (type === 'state') {
      if (ev.state) this.conversationState = ev.state;
      this.emit('event', { ...ev, _t: this.now() });
      this._emitState();
      return;
    }
    if (type === 'transcript') {
      if (ev.final && !ev.empty && ev.text) this.lastUserText = ev.text;
      this.emit('event', { ...ev, _t: this.now() });
      return;
    }
    if (type === 'assistant_final') {
      if (ev.text) this.lastAssistantText = ev.text;
      this.lastEmotion = { emotion: ev.emotion || 'neutral', emotion_intensity: Number(ev.emotion_intensity ?? 0.25) };
      this.emit('event', { ...ev, _t: this.now() });
      this._emitState();
      return;
    }
    if (type === 'tts_cancel') {
      this.emit('flush-audio');
      this.emit('event', { ...ev, _t: this.now() });
      return;
    }
    if (type === 'turn_cancelled') {
      // Reason barge_in / interrupt etc. is forwarded; audio is flushed only if
      // TTS was active (tts_cancel covers that). user_continued has no audio.
      this.emit('event', { ...ev, _t: this.now() });
      return;
    }
    if (type === 'error') {
      this.lastError = { code: ev.code || 'error', message: ev.message || 'Backend error', turn_id: ev.turn_id || null };
      this.emit('event', { ...ev, _t: this.now() });
      this._emitState();
      return;
    }
    if (type === 'reset_done' || type === 'memory_cleared') {
      this.lastUserText = '';
      this.lastAssistantText = '';
      this.lastEmotion = null;
      this.emit('event', { ...ev, _t: this.now() });
      this._emitState();
      return;
    }
    this.emit('event', { ...ev, _t: this.now() });
  }

  /* --------------------------------------------------------------- actions --- */

  refresh() {
    // Manual refresh / reconnect: re-read backend info as well as health.
    this._infoDirty = true;
    return this.probeNow();
  }

  startCall() {
    if (!this.backend.ready) {
      return { ok: false, error: 'The Hikasha backend is not ready yet.' };
    }
    if (!this.callActive) {
      this.callActive = true;
      this._emitState();
    }
    return { ok: true };
  }

  endCall() {
    if (!this.callActive) return { ok: true };
    this.callActive = false;
    if (this.connected) this._wsSendJson({ type: 'stop' });
    this.emit('flush-audio');
    this._emitState();
    return { ok: true };
  }

  interrupt() {
    if (!this.connected) return { ok: false, error: 'Not connected' };
    // Stop local playback immediately, then tell the backend to cancel.
    this.emit('flush-audio');
    this._wsSendJson({ type: 'interrupt' });
    return { ok: true };
  }

  setMuted(muted) {
    const next = Boolean(muted);
    if (this.muted === next) return { ok: true, muted: next };
    this.muted = next;
    this.settings.muted = next;
    this._saveSettings();
    this._emitState();
    return { ok: true, muted: next };
  }

  toggleMuted() {
    return this.setMuted(!this.muted);
  }

  sendText(text) {
    const value = typeof text === 'string' ? text.trim() : '';
    if (!value) return { ok: false, error: 'Message is empty' };
    if (value.length > 2000) return { ok: false, error: 'Message is too long (2000 characters max)' };
    if (!this.connected) return { ok: false, error: 'Not connected to the Hikasha backend yet' };
    if (!this._wsSendJson({ type: 'text', text: value })) {
      return { ok: false, error: 'WebSocket is not open' };
    }
    this._localTurnSeq += 1;
    this.emit('event', {
      type: 'local_user',
      text: value,
      source: 'text',
      local_id: `local-${this._localTurnSeq}`,
      ts: Date.now() / 1000,
      _t: this.now(),
    });
    return { ok: true };
  }

  sendMicPcm(arrayBuffer) {
    // Muting is handled in the overlay: it sends silent 20 ms PCM chunks while
    // muted so the backend VAD can still close an in-progress utterance.
    if (!this.callActive || !this.connected) return false;
    const sock = this.ws;
    if (!sock || sock.readyState !== WS_OPEN) return false;
    try {
      // Backpressure guard: don't let mic audio queue grow unbounded if the
      // socket stalls. Dropping 20 ms of audio is preferable to stale speech.
      const buffered = Number(sock.bufferedAmount || 0);
      if (buffered > MIC_MAX_BUFFERED_BYTES) return false;
      sock.send(arrayBuffer);
      return true;
    } catch {
      return false;
    }
  }

  reportMicError(message) {
    const text = String(message || 'Microphone error');
    this.lastError = { code: 'mic_error', message: text };
    this.callActive = false;
    this.emit('flush-audio');
    this.emit('event', {
      type: 'local_error',
      code: 'mic_error',
      message: text,
      ts: Date.now() / 1000,
      _t: this.now(),
    });
    this._emitState();
  }

  setVoice(voiceId) {
    const id = typeof voiceId === 'string' ? voiceId.trim() : '';
    if (!id) return { ok: false, error: 'Choose a voice' };
    if (this.voices.length && !this.voices.includes(id)) {
      return { ok: false, error: `Voice "${id}" is not available on this backend` };
    }
    this.settings.voice = id;
    this._saveSettings();
    this.voice = id;
    if (this.connected) this._wsSendJson({ type: 'config', config: { voice: id } });
    this._emitState();
    return { ok: true, voice: id };
  }

  setBargeIn(enabled) {
    const next = Boolean(enabled);
    this.settings.bargeIn = next;
    this._saveSettings();
    this.bargeIn = next;
    if (this.connected) this._wsSendJson({ type: 'config', config: { barge_in: next } });
    this._emitState();
    return { ok: true, bargeIn: next };
  }

  setCaptions(enabled) {
    this.captions = Boolean(enabled);
    this.settings.captions = this.captions;
    this._saveSettings();
    this._emitState();
    return { ok: true, captions: this.captions };
  }

  // Represents the UI intent: when true, the backend makes a separate private
  // planning call and exposes its sanitized 3-line plan with each reply in the
  // Thought box. The plan is never spoken, added to prompt history, sent to
  // TTS or written to memory. Off by default (no planning call at all).
  setThinking(enabled) {
    const next = Boolean(enabled);
    this.thinking = next;
    this.settings.thinking = next;
    this._saveSettings();
    if (this.connected) this._wsSendJson({ type: 'config', config: { thinking: next } });
    this._emitState();
    return { ok: true, thinking: next };
  }

  setMicDevice(deviceId) {
    const clean = typeof deviceId === 'string' ? deviceId.trim().slice(0, 256) : '';
    if ((this.settings.micDeviceId || '') === clean) return { ok: true, micDeviceId: clean };
    this.settings.micDeviceId = clean;
    this._saveSettings();
    this._emitState();
    return { ok: true, micDeviceId: clean };
  }

  setSpeakerDevice(deviceId) {
    const clean = typeof deviceId === 'string' ? deviceId.trim().slice(0, 256) : '';
    if ((this.settings.speakerDeviceId || '') === clean) return { ok: true, speakerDeviceId: clean };
    this.settings.speakerDeviceId = clean;
    this._saveSettings();
    this._emitState();
    return { ok: true, speakerDeviceId: clean };
  }

  setCompanionOpen(open) {
    this.settings.companionOpen = Boolean(open);
    this._saveSettings();
  }

  setCompanionBounds(bounds) {
    const clean = sanitizeBounds(bounds);
    if (!clean) return null;
    this.settings.companionBounds = clean;
    this._saveSettings();
    return clean;
  }

  async setBackendUrl(rawUrl) {
    const norm = normalizeBackendUrl(rawUrl);
    if (!norm.ok) return { ok: false, error: norm.error };
    if (norm.base === this.httpBase) return { ok: true, backendUrl: norm.base, changed: false };
    this.settings.backendUrl = norm.base;
    this._saveSettings();
    this.httpBase = norm.base;
    this.wsUrl = norm.wsUrl;
    this._lastInfoJson = '';
    this._infoDirty = true;
    this.info = null;
    this.voicesDetail = [];
    this.voices = [];
    this._dropSocket('backend URL changed');
    this.backend = { status: 'connecting', ready: false, error: null, url: this.httpBase };
    this.lastError = null;
    this._emitState();
    await this.probeNow();
    return { ok: true, backendUrl: norm.base, changed: true };
  }

  /* ---------------------------------------------------------- REST helpers --- */

  async _restJson(method, urlPath, body, timeoutMs = 12000) {
    const opts = { method, headers: {} };
    if (body !== undefined) {
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(body);
    }
    const res = await this._fetchWithTimeout(`${this.httpBase}${urlPath}`, opts, timeoutMs);
    let data = null;
    const text = await res.text();
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = null;
      }
    }
    if (!res.ok) {
      const detail = data && (data.detail || data.error || data.message);
      const nested = detail && typeof detail === 'object' ? detail.message || detail.error : '';
      const msg =
        typeof detail === 'string'
          ? detail
          : nested
            ? String(nested)
            : detail
              ? JSON.stringify(detail)
              : `HTTP ${res.status}`;
      const err = new Error(msg);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  async getInfo() {
    try {
      const info = await this._restJson('GET', '/api/info', undefined, 5000);
      const json = JSON.stringify(info);
      if (json !== this._lastInfoJson) {
        this._lastInfoJson = json;
        this._updateInfo(info);
        this._emitState();
      }
      this._infoDirty = false;
      return { ok: true, info };
    } catch (err) {
      return { ok: false, error: errorMessage(err) };
    }
  }

  async getMemory(recent = 30) {
    try {
      const n = Math.max(0, Math.min(100, Number(recent) || 30));
      const data = await this._restJson('GET', `/api/memory?recent_episodes=${n}`, undefined, 5000);
      return { ok: true, memory: data };
    } catch (err) {
      return { ok: false, error: errorMessage(err) };
    }
  }

  async clearMemory() {
    try {
      // reseed=1: erase learned facts/preferences/episodes/chat, then restore
      // Hikasha/Hika core identity + Hika's few own traits (static persona).
      const data = await this._restJson('POST', '/api/memory/clear?reseed=1', {}, 10000);
      this.lastUserText = '';
      this.lastAssistantText = '';
      this.lastEmotion = null;
      await this.getInfo();
      this._emitState();
      return { ok: true, result: data };
    } catch (err) {
      return { ok: false, error: errorMessage(err) };
    }
  }

  async reloadVoices() {
    try {
      const data = await this._restJson('POST', '/api/voices/reload', {}, 30000);
      await this.getInfo();
      return { ok: true, result: data };
    } catch (err) {
      return { ok: false, error: errorMessage(err) };
    }
  }

  _modelActionBlocked(_action) {
    if (!this.backend || !this.backend.ready) return 'The backend is not ready yet.';
    // Model load/unload is a local REST admin action; the backend serializes
    // operations and rejects only active call turns with HTTP 409.  Do not
    // block here on cached call/state flags (they can be stale and made the
    // buttons look dead during/after a call).
    return '';
  }

  async getModels() {
    try {
      const data = await this._restJson('GET', '/api/models', undefined, 5000);
      return { ok: true, ...data };
    } catch (err) {
      return { ok: false, error: errorMessage(err) };
    }
  }

  async manageModel(action, model = 'all') {
    const act = String(action || '').toLowerCase();
    if (act !== 'load' && act !== 'unload') return { ok: false, error: 'Unknown model action.' };
    const blocked = this._modelActionBlocked(act);
    if (blocked) return { ok: false, error: blocked };
    const name = String(model || 'all').trim().toLowerCase() || 'all';
    try {
      const data = await this._restJson('POST', `/api/models/${act}`, { model: name }, act === 'load' ? 180000 : 60000);
      if (data && data.ok === false) {
        return { ok: false, error: data.error || `Could not ${act} ${name}.`, result: data };
      }
      await this.getInfo();
      this._emitState();
      return { ok: true, result: data };
    } catch (err) {
      if (err && err.status === 409) {
        return { ok: false, error: errorMessage(err) || 'Finish the current call turn first.' };
      }
      return { ok: false, error: errorMessage(err) };
    }
  }

  _previewBlocked() {
    if (this.callActive) return 'End the call before previewing a voice.';
    if (this.conversationState === 'thinking' || this.conversationState === 'speaking') {
      return 'Wait for Hikasha to finish speaking before previewing a voice.';
    }
    return '';
  }

  async previewVoice(text, voiceId) {
    const blocked = this._previewBlocked();
    if (blocked) return { ok: false, error: blocked };
    const clean = typeof text === 'string' && text.trim() ? text.trim() : "Hey, I'm Hikasha. It's really good to hear your voice.";
    const body = { text: clean.slice(0, 500) };
    const wanted = voiceId || this.voice || this.defaultVoice;
    if (wanted) body.voice = wanted;
    try {
      const res = await this._fetchWithTimeout(
        `${this.httpBase}/api/tts`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        },
        60000,
      );
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const data = await res.json();
          if (data && data.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
        } catch {
          /* ignore */
        }
        return { ok: false, error: detail };
      }
      const ab = await res.arrayBuffer();
      // A call / assistant turn may have started while /api/tts was generating:
      // never hand preview audio to a renderer that could now overlap call TTS.
      const blockedAfter = this._previewBlocked();
      if (blockedAfter) return { ok: false, error: blockedAfter };
      return { ok: true, audio: ab, voice: wanted || null };
    } catch (err) {
      return { ok: false, error: errorMessage(err) };
    }
  }
}

module.exports = {
  HikashaBackend,
  DEFAULT_BACKEND_URL,
  DEFAULT_SETTINGS,
  normalizeBackendUrl,
  sanitizeSettings,
  sanitizeBounds,
};
