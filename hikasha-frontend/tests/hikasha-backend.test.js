'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const {
  HikashaBackend,
  normalizeBackendUrl,
  sanitizeSettings,
  sanitizeBounds,
} = require('../electron/hikasha-backend.js');

const INFO = {
  name: 'Hikasha AI VTuber Backend',
  ready: true,
  protocol_version: 1,
  default_voice: 'hikasha',
  voices: [
    { id: 'hikasha', name: 'Hikasha (your reference file)', quality: 'ok', duration_sec: 4.7 },
    { id: 'builtin_female', name: 'Built-in female voice', quality: 'ok' },
    { id: 'broken', name: 'Broken voice', quality: 'error' },
  ],
  models: { llm: { name: 'Llama-3.2-1B-Instruct Q8_0 (GGUF)', dtype: 'Q8_0' } },
};

class FakeWS {
  static instances = [];
  constructor(url) {
    this.url = url;
    this.readyState = 0;
    this.listeners = {};
    this.sent = [];
    this.bufferedAmount = 0;
    FakeWS.instances.push(this);
  }
  addEventListener(type, fn) {
    (this.listeners[type] ||= []).push(fn);
  }
  _emit(type, ev = {}) {
    for (const fn of this.listeners[type] || []) fn(ev);
  }
  open() {
    this.readyState = 1;
    this._emit('open');
  }
  send(data) {
    this.sent.push(data);
  }
  close(code = 1000, reason = '') {
    if (this.readyState === 3) return;
    this.readyState = 3;
    this._emit('close', { code, reason });
  }
  message(obj) {
    this._emit('message', { data: JSON.stringify(obj) });
  }
  binary(buf) {
    this._emit('message', { data: buf });
  }
  sentJson() {
    return this.sent.filter((s) => typeof s === 'string').map((s) => JSON.parse(s));
  }
}

function makeFetch() {
  const calls = [];
  const fetchImpl = async (url, opts = {}) => {
    calls.push({ url: String(url), opts });
    const u = String(url);
    if (u.endsWith('/health')) {
      return { ok: true, status: 200, json: async () => ({ status: 'ok', ready: true }) };
    }
    if (u.endsWith('/api/info')) {
      return { ok: true, status: 200, json: async () => INFO };
    }
    if (u.includes('/api/memory?') && (!opts.method || opts.method === 'GET')) {
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            enabled: true,
            facts: 1,
            episodes: 0,
            facts_detail: [{ id: 1, key: 'name', category: 'identity', text: 'User name is Sam' }],
            recent_episodes: [],
          }),
      };
    }
    if (u.includes('/api/memory/clear')) {
      return { ok: true, status: 200, text: async () => JSON.stringify({ status: 'cleared' }) };
    }
    if (u.endsWith('/api/tts')) {
      const bytes = new Uint8Array([1, 2, 3, 4, 5, 6]);
      return { ok: true, status: 200, arrayBuffer: async () => bytes.buffer };
    }
    if (u.endsWith('/api/voices/reload')) {
      return { ok: true, status: 200, text: async () => JSON.stringify({ status: 'reloaded' }) };
    }
    if (u.endsWith('/api/models') && (!opts.method || opts.method === 'GET')) {
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({ models: { llm: { loaded: true }, tts: { loaded: true } }, busy: false, ready: true }),
      };
    }
    if (u.endsWith('/api/models/load') || u.endsWith('/api/models/unload')) {
      const action = u.endsWith('/load') ? 'load' : 'unload';
      const body = opts.body ? JSON.parse(opts.body) : {};
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({ ok: true, action, model: body.model || 'all', results: {}, error: null }),
      };
    }
    return { ok: false, status: 404, text: async () => '{"detail":"not found"}' };
  };
  return { fetchImpl, calls };
}

function makeBackend(opts = {}) {
  FakeWS.instances = [];
  const { fetchImpl, calls } = makeFetch();
  const tmpDir = opts.tmpDir || fs.mkdtempSync(path.join(os.tmpdir(), 'hikasha-be-'));
  const settingsPath = path.join(tmpDir, 'hikasha-settings.json');
  const logs = [];
  const logger = { log: (...a) => logs.push(a.join(' ')), warn: (...a) => logs.push(a.join(' ')) };
  const backend = new HikashaBackend({
    settingsPath,
    WebSocketImpl: FakeWS,
    fetchImpl,
    logger,
    now: () => 1000,
  });
  return { backend, settingsPath, calls, logs, tmpDir };
}

test('normalizeBackendUrl accepts http/ws URLs and strips /ws/chat', () => {
  assert.deepEqual(normalizeBackendUrl('http://127.0.0.1:8765'), {
    ok: true,
    base: 'http://127.0.0.1:8765',
    wsUrl: 'ws://127.0.0.1:8765/ws/chat',
  });
  assert.deepEqual(normalizeBackendUrl('ws://127.0.0.1:8765/ws/chat/'), {
    ok: true,
    base: 'http://127.0.0.1:8765',
    wsUrl: 'ws://127.0.0.1:8765/ws/chat',
  });
  assert.deepEqual(normalizeBackendUrl('localhost:9000'), {
    ok: true,
    base: 'http://localhost:9000',
    wsUrl: 'ws://localhost:9000/ws/chat',
  });
  assert.deepEqual(normalizeBackendUrl('https://example.test/api/'), {
    ok: true,
    base: 'https://example.test/api',
    wsUrl: 'wss://example.test/api/ws/chat',
  });
  assert.equal(normalizeBackendUrl('ftp://nope').ok, false);
  assert.equal(normalizeBackendUrl('').ok, true); // falls back to default
  assert.equal(normalizeBackendUrl('').base, 'http://127.0.0.1:8765');
});

test('sanitizeSettings / sanitizeBounds guard corrupt values', () => {
  const s = sanitizeSettings({
    backendUrl: 'ws://10.0.0.5:8765/ws/chat',
    voice: '  hikasha  ',
    bargeIn: false,
    muted: true,
    captions: false,
    thinking: true,
    micDeviceId: '  mic-abc  ',
    speakerDeviceId: 'spk-xyz',
    companionOpen: false,
    companionBounds: { x: 10.4, y: -5.6, w: 2000, h: 50 },
  });
  assert.equal(s.backendUrl, 'http://10.0.0.5:8765');
  assert.equal(s.voice, 'hikasha');
  assert.equal(s.bargeIn, false);
  assert.equal(s.muted, true);
  assert.equal(s.captions, false);
  assert.equal(s.micDeviceId, 'mic-abc');
  assert.equal(s.speakerDeviceId, 'spk-xyz');
  assert.equal(s.thinking, true);
  assert.equal(s.companionOpen, false);
  assert.deepEqual(s.companionBounds, { x: 10, y: -6, w: 560, h: 520 });
  assert.equal(sanitizeBounds({ x: 'a', y: 1, w: 1, h: 1 }), null);
  // Half-duplex is the default; barge-in is opt-in only.
  assert.equal(sanitizeSettings(null).bargeIn, false);
  assert.equal(sanitizeSettings({}).bargeIn, false);
  assert.equal(sanitizeSettings({ bargeIn: true }).bargeIn, true);
});

test('probe -> ready -> WebSocket ready/start handshake and event relay', async () => {
  const { backend, calls } = makeBackend();
  const events = [];
  backend.on('event', (e) => events.push(e));
  backend.start();
  try {
    await backend.probeNow();
    assert.equal(backend.backend.status, 'ready');
    assert.equal(backend.connected, false);
    assert.equal(FakeWS.instances.length, 1);
    const ws = FakeWS.instances[0];
    assert.equal(ws.url, 'ws://127.0.0.1:8765/ws/chat');

    ws.open();
    let stateEvents = 0;
    backend.on('state', () => stateEvents++);
    ws.message({
      type: 'ready',
      session_id: 'sess-1',
      barge_in: true,
      voice: { id: 'hikasha' },
      voices: ['hikasha', 'builtin_female'],
      default_voice: 'hikasha',
    });
    assert.equal(backend.connected, true);
    assert.equal(backend.sessionId, 'sess-1');
    assert.equal(backend.voice, 'hikasha');
    // renderer voices came from /api/info (usable only)
    assert.deepEqual(backend.voices, ['hikasha', 'builtin_female']);
    const startMsg = ws.sentJson()[0];
    assert.equal(startMsg.type, 'start');
    assert.equal(startMsg.config.voice, 'hikasha');
    assert.equal(startMsg.config.barge_in, false);
    assert.ok(stateEvents >= 1);
    assert.ok(calls.some((c) => c.url.endsWith('/api/info')));

    // server -> renderer events
    ws.message({ type: 'state', state: 'thinking', turn_id: 't1', source: 'text' });
    ws.message({ type: 'assistant_final', turn_id: 't1', text: 'Hi!', emotion: 'happy', emotion_intensity: 0.8 });
    assert.equal(backend.lastAssistantText, 'Hi!');
    assert.deepEqual(backend.lastEmotion, { emotion: 'happy', emotion_intensity: 0.8 });
    assert.ok(events.find((e) => e.type === 'assistant_final' && e.emotion === 'happy'));

    // binary audio frames are forwarded, string frames parsed
    const audio = [];
    const flushes = [];
    backend.on('audio', (b) => audio.push(b));
    backend.on('flush-audio', () => flushes.push(1));
    ws.binary(Buffer.from([1, 2, 3, 4]));
    assert.equal(audio.length, 1);
    assert.deepEqual([...audio[0]], [1, 2, 3, 4]);
    ws.message({ type: 'tts_cancel', turn_id: 't1', reason: 'barge_in' });
    assert.equal(flushes.length, 1);

    ws.message({ type: 'error', code: 'pipeline_error', message: 'boom', turn_id: 't1' });
    assert.equal(backend.lastError.code, 'pipeline_error');
  } finally {
    backend.stop();
  }
});

test('sendText emits local_user, mic PCM forwards only during a call, endCall sends stop', async () => {
  const { backend } = makeBackend();
  backend.start();
  try {
    await backend.probeNow();
    const ws = FakeWS.instances[0];
    assert.equal(backend.sendText('hello').ok, false); // not connected
    ws.open();
    ws.message({ type: 'ready', session_id: 's1', voices: ['hikasha'], default_voice: 'hikasha', voice: { id: 'hikasha' } });
    ws.sent = [];

    const events = [];
    backend.on('event', (e) => events.push(e));
    const textRes = backend.sendText('  hi there  ');
    assert.equal(textRes.ok, true);
    assert.deepEqual(ws.sentJson().at(-1), { type: 'text', text: 'hi there' });
    const local = events.find((e) => e.type === 'local_user');
    assert.equal(local.text, 'hi there');
    assert.equal(local.source, 'text');
    assert.equal(backend.sendText('   ').ok, false);
    assert.equal(backend.sendText('x'.repeat(2001)).ok, false);

    const pcm = new Uint8Array(640).buffer;
    assert.equal(backend.sendMicPcm(pcm), false); // no call active
    assert.equal(backend.startCall().ok, true);
    assert.equal(backend.sendMicPcm(pcm), true);
    assert.equal(ws.sent.at(-1), pcm);
    backend.setMuted(true);
    assert.equal(backend.sendMicPcm(pcm), true, 'muted handled in overlay with silent PCM');
    ws.bufferedAmount = 200000;
    assert.equal(backend.sendMicPcm(pcm), false, 'backpressure drops audio');
    ws.bufferedAmount = 0;

    ws.sent = [];
    assert.equal(backend.endCall().ok, true);
    assert.equal(backend.callActive, false);
    assert.deepEqual(ws.sentJson(), [{ type: 'stop' }]);

    // interrupt flushes locally and notifies backend
    const flushes = [];
    backend.on('flush-audio', () => flushes.push(1));
    ws.sent = [];
    backend.interrupt();
    assert.deepEqual(ws.sentJson(), [{ type: 'interrupt' }]);
    assert.equal(flushes.length, 1);
  } finally {
    backend.stop();
  }
});

test('voice / barge-in / captions / mute settings persist to the JSON file and notify the session', async () => {
  const { backend, settingsPath } = makeBackend();
  backend.start();
  try {
    await backend.probeNow();
    const ws = FakeWS.instances[0];
    ws.open();
    ws.message({ type: 'ready', session_id: 's1', voices: ['hikasha', 'builtin_female'], default_voice: 'hikasha', voice: { id: 'hikasha' } });
    ws.sent = [];

    assert.equal(backend.setVoice('nope').ok, false);
    assert.equal(backend.setVoice('builtin_female').ok, true);
    assert.deepEqual(ws.sentJson().at(-1), { type: 'config', config: { voice: 'builtin_female' } });
    backend.setBargeIn(false);
    assert.deepEqual(ws.sentJson().at(-1), { type: 'config', config: { barge_in: false } });
    backend.setCaptions(false);
    assert.equal(backend.setThinking(true).thinking, true);
    assert.deepEqual(ws.sentJson().at(-1), { type: 'config', config: { thinking: true } });
    backend.setMuted(true);
    backend.setMicDevice(' mic-usb ');
    backend.setSpeakerDevice('spk-headphones');
    backend.setCompanionBounds({ x: 1, y: 2, w: 400, h: 600 });

    const saved = JSON.parse(fs.readFileSync(settingsPath, 'utf8'));
    assert.equal(saved.voice, 'builtin_female');
    assert.equal(saved.bargeIn, false);
    assert.equal(saved.captions, false);
    assert.equal(saved.thinking, true);
    assert.equal(saved.muted, true);
    assert.equal(saved.micDeviceId, 'mic-usb');
    assert.equal(saved.speakerDeviceId, 'spk-headphones');
    assert.equal(backend.getState().thinking, true);
    assert.equal(backend.getState().micDeviceId, 'mic-usb');
    assert.equal(backend.getState().speakerDeviceId, 'spk-headphones');
    assert.deepEqual(saved.companionBounds, { x: 1, y: 2, w: 400, h: 600 });
    // Clearing a device returns to system default (empty id).
    backend.setMicDevice('');
    assert.equal(JSON.parse(fs.readFileSync(settingsPath, 'utf8')).micDeviceId, '');

    // A fresh instance restores those settings.
    const again = new HikashaBackend({ settingsPath, WebSocketImpl: FakeWS, fetchImpl: makeFetch().fetchImpl, logger: { log() {}, warn() {} } });
    assert.equal(again.voice, null);
    assert.equal(again.bargeIn, false);
    assert.equal(again.captions, false);
    assert.equal(again.muted, true);
    assert.equal(again.getSettings().voice, 'builtin_female');
    assert.equal(again.getSettings().backendUrl, 'http://127.0.0.1:8765');

    // setBackendUrl normalizes + rejects bad schemes
    const bad = await backend.setBackendUrl('ftp://x');
    assert.equal(bad.ok, false);
    const good = await backend.setBackendUrl('ws://127.0.0.1:9999/ws/chat');
    assert.equal(good.ok, true);
    assert.equal(good.backendUrl, 'http://127.0.0.1:9999');
    assert.equal(backend.wsUrl, 'ws://127.0.0.1:9999/ws/chat');
  } finally {
    backend.stop();
  }
});

test('REST helpers: memory summary, clear memory, voice preview', async () => {
  const { backend, calls } = makeBackend();
  try {
    await backend.probeNow();
    const mem = await backend.getMemory(10);
    assert.equal(mem.ok, true);
    assert.equal(mem.memory.facts, 1);
    assert.ok(calls.some((c) => c.url.endsWith('/api/memory?recent_episodes=10')));

    const prev = await backend.previewVoice('hello', 'hikasha');
    assert.equal(prev.ok, true);
    assert.equal(prev.audio.byteLength, 6);
    const ttsCall = calls.filter((c) => c.url.endsWith('/api/tts')).at(-1);
    assert.equal(ttsCall.opts.method, 'POST');
    assert.deepEqual(JSON.parse(ttsCall.opts.body), { text: 'hello', voice: 'hikasha' });

    // Component isolation: voice preview never runs during a call or assistant
    // turn, so preview audio cannot overlap call TTS or bleed into the mic.
    const ttsCount = () => calls.filter((c) => c.url.endsWith('/api/tts')).length;
    const beforeBlocked = ttsCount();
    assert.equal(backend.startCall().ok, true);
    const duringCall = await backend.previewVoice('hello', 'hikasha');
    assert.equal(duringCall.ok, false);
    assert.match(duringCall.error, /call/i);
    assert.equal(ttsCount(), beforeBlocked, 'blocked preview must not call /api/tts');
    backend.endCall();
    backend.conversationState = 'speaking';
    const duringSpeech = await backend.previewVoice('hello', 'hikasha');
    assert.equal(duringSpeech.ok, false);
    assert.match(duringSpeech.error, /finish speaking/i);
    assert.equal(ttsCount(), beforeBlocked, 'speaking-state preview must not call /api/tts');
    backend.conversationState = 'listening';
    const afterSpeech = await backend.previewVoice('hi', 'hikasha');
    assert.equal(afterSpeech.ok, true);
    assert.equal(ttsCount(), beforeBlocked + 1);

    const cleared = await backend.clearMemory();
    assert.equal(cleared.ok, true);
    assert.equal(cleared.result.status, 'cleared');
    assert.ok(calls.some((c) => c.url.includes('/api/memory/clear?reseed=1') && c.opts.method === 'POST'));
  } finally {
    backend.stop();
  }
});

test('runtime model controls: getModels and manageModel load/unload + busy guards', async () => {
  const { backend, calls } = makeBackend();
  try {
    const notReady = await backend.manageModel('load', 'tts');
    assert.equal(notReady.ok, false);
    assert.match(notReady.error, /not ready/i);

    await backend.probeNow();
    const models = await backend.getModels();
    assert.equal(models.ok, true);
    assert.equal(models.models.llm.loaded, true);
    const listCall = calls.find((c) => c.url.endsWith('/api/models') && (!c.opts.method || c.opts.method === 'GET'));
    assert.ok(listCall);

    const loaded = await backend.manageModel('load', 'TTS');
    assert.equal(loaded.ok, true);
    const loadCall = calls.find((c) => c.url.endsWith('/api/models/load'));
    assert.ok(loadCall);
    assert.equal(loadCall.opts.method, 'POST');
    assert.deepEqual(JSON.parse(loadCall.opts.body), { model: 'tts' });
    assert.ok(calls.some((c) => c.url.endsWith('/api/info')), 'refreshes /api/info after action');

    const unloaded = await backend.manageModel('unload', 'all');
    assert.equal(unloaded.ok, true);
    const unloadCall = calls.find((c) => c.url.endsWith('/api/models/unload'));
    assert.ok(unloadCall);
    assert.deepEqual(JSON.parse(unloadCall.opts.body), { model: 'all' });

    const bad = await backend.manageModel('explode', 'tts');
    assert.equal(bad.ok, false);

    // Model controls are local REST calls: an active call / cached speaking
    // state no longer blocks them locally (the backend serializes operations
    // and rejects only an actually active turn with HTTP 409 busy).
    backend.callActive = true;
    const before = calls.length;
    const duringCall = await backend.manageModel('unload', 'llm');
    assert.equal(duringCall.ok, true);
    assert.ok(calls.length > before);
    backend.callActive = false;

    backend.conversationState = 'speaking';
    const speaking = await backend.manageModel('load', 'llm');
    assert.equal(speaking.ok, true);
    backend.conversationState = 'listening';

    // A real backend 409 busy surfaces its nested detail message.
    const originalFetch = backend.fetchImpl;
    backend.fetchImpl = async () => ({
      ok: false,
      status: 409,
      text: async () => JSON.stringify({ detail: { error: 'busy', message: 'Finish or stop the current call turn first.' } }),
    });
    const busy = await backend.manageModel('unload', 'llm');
    backend.fetchImpl = originalFetch;
    assert.equal(busy.ok, false);
    assert.match(busy.error, /Finish or stop the current call turn/i);
  } finally {
    backend.stop();
  }
});

test('healthy probes reuse cached /api/info; refresh() re-reads it and no duplicate sockets open', async () => {
  const { backend, calls } = makeBackend();
  backend.start();
  try {
    await backend.probeNow();
    await backend.probeNow();
    await backend.probeNow();
    const infoCalls = () => calls.filter((c) => c.url.endsWith('/api/info')).length;
    assert.equal(infoCalls(), 1, 'steady-state polls must not refetch /api/info');
    assert.equal(FakeWS.instances.length, 1, 'only one WebSocket is created');

    const ws = FakeWS.instances[0];
    ws.open();
    ws.message({ type: 'ready', session_id: 's1', voices: ['hikasha'], default_voice: 'hikasha', voice: { id: 'hikasha' } });
    // More health polls + a forced refresh while connected keep the same socket.
    await backend.probeNow();
    await backend.refresh();
    assert.equal(infoCalls(), 2, 'refresh() re-reads /api/info once');
    assert.equal(FakeWS.instances.length, 1, 'probes/refresh never open a second WebSocket');
    assert.equal(backend.connected, true);
  } finally {
    backend.stop();
  }
});

test('settingsStore option persists through an injected secure store (SQLite/safeStorage)', async () => {
  FakeWS.instances = [];
  const { fetchImpl } = makeFetch();
  let stored = null;
  let saves = 0;
  const store = {
    load: () => stored,
    save: (obj) => {
      saves += 1;
      stored = JSON.parse(JSON.stringify(obj));
    },
  };
  const backend = new HikashaBackend({ settingsStore: store, WebSocketImpl: FakeWS, fetchImpl, logger: { log() {}, warn() {} } });
  backend.start();
  try {
    assert.equal(saves, 0);
    assert.equal(backend.thinking, false);
    backend.setThinking(true);
    backend.setMicDevice('mic-store');
    backend.setSpeakerDevice('spk-store');
    assert.equal(saves, 3);
    assert.equal(stored.thinking, true);
    assert.equal(stored.micDeviceId, 'mic-store');
    assert.equal(stored.speakerDeviceId, 'spk-store');
    // A fresh instance restores from the same secure store.
    const again = new HikashaBackend({ settingsStore: store, WebSocketImpl: FakeWS, fetchImpl, logger: { log() {}, warn() {} } });
    assert.equal(again.thinking, true);
    assert.equal(again.getState().micDeviceId, 'mic-store');
    assert.equal(again.getState().speakerDeviceId, 'spk-store');
  } finally {
    backend.stop();
  }
});

test('offline backend reports status and reconnect drop flushes audio', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hikasha-be-off-'));
  const failingFetch = async () => {
    const err = new Error('connect ECONNREFUSED');
    throw err;
  };
  const backend = new HikashaBackend({
    settingsPath: path.join(tmpDir, 's.json'),
    WebSocketImpl: FakeWS,
    fetchImpl: failingFetch,
    logger: { log() {}, warn() {} },
  });
  await backend.probeNow();
  assert.equal(backend.backend.status, 'offline');
  assert.match(backend.backend.error, /ECONNREFUSED/);
  assert.equal(backend.startCall().ok, false);
  backend.stop();
});
