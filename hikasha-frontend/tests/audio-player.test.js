'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

async function loadPlayer() {
  const src = fs.readFileSync(path.join(__dirname, '..', 'src', 'voice-audio.js'), 'utf8');
  const url = 'data:text/javascript;base64,' + Buffer.from(src, 'utf8').toString('base64');
  return import(url);
}

class FakeGain {
  constructor() {
    this.gain = { value: 1, setTargetAtTime() {} };
  }
  connect() {}
  disconnect() {}
}

class FakeBuffer {
  constructor(channels, length, sampleRate) {
    this.numberOfChannels = channels;
    this.length = length;
    this.sampleRate = sampleRate;
    this.duration = length / sampleRate;
    this.data = new Float32Array(length);
  }
  getChannelData() {
    return this.data;
  }
}

class FakeSource {
  constructor(ctx) {
    this.ctx = ctx;
    this.buffer = null;
    this.startAt = null;
    this.stopped = false;
    this.disconnected = false;
    this.onended = null;
  }
  connect() {}
  disconnect() {
    this.disconnected = true;
  }
  start(t) {
    if (this.ctx.state === 'closed') throw new Error('closed');
    this.startAt = t;
    this.ctx.started.push(this);
  }
  stop() {
    this.stopped = true;
  }
}

class FakeAudioContext {
  static instances = [];
  static startSuspended = false;

  constructor(opts = {}) {
    this.opts = opts;
    this.sampleRate = opts.sampleRate || 48000;
    this.state = FakeAudioContext.startSuspended ? 'suspended' : 'running';
    this.currentTime = 10;
    this.destination = {};
    this.started = [];
    this.gains = [];
    this.resumeCalls = 0;
    this.closed = false;
    this.listeners = {};
    FakeAudioContext.instances.push(this);
  }
  createGain() {
    const gain = new FakeGain();
    this.gains.push(gain);
    return gain;
  }
  createBuffer(ch, len, sr) {
    return new FakeBuffer(ch, len, sr);
  }
  createBufferSource() {
    return new FakeSource(this);
  }
  createMediaStreamSource() {
    return { connect() {}, disconnect() {} };
  }
  createScriptProcessor() {
    const proc = { connect() {}, disconnect() {}, onaudioprocess: null };
    this.processor = proc;
    return proc;
  }
  resume() {
    this.resumeCalls += 1;
    this.state = 'running';
    return Promise.resolve();
  }
  close() {
    this.closed = true;
    this.state = 'closed';
    return Promise.resolve();
  }
  addEventListener(type, fn) {
    (this.listeners[type] ||= []).push(fn);
  }
  removeEventListener(type, fn) {
    this.listeners[type] = (this.listeners[type] || []).filter((f) => f !== fn);
  }
}

function pcmWithTag(tag, samples = 1920) {
  const out = new Int16Array(samples);
  out[0] = tag;
  return out;
}

test('PcmPlayer serializes enqueue order and schedules chunks contiguously', async () => {
  FakeAudioContext.instances = [];
  FakeAudioContext.startSuspended = false;
  globalThis.window = { AudioContext: FakeAudioContext };
  const { PcmPlayer } = await loadPlayer();
  const player = new PcmPlayer({ sampleRate: 24000 });
  const p1 = player.enqueue(pcmWithTag(1000));
  const p2 = player.enqueue(pcmWithTag(2000));
  const p3 = player.enqueue(pcmWithTag(3000));
  await Promise.all([p1, p2, p3]);
  const ctx = FakeAudioContext.instances[0];
  assert.equal(ctx.started.length, 3);
  const tags = ctx.started.map((s) => Math.round(s.buffer.getChannelData(0)[0] * 32768));
  assert.deepEqual(tags, [1000, 2000, 3000]);
  assert.ok(ctx.started[1].startAt >= ctx.started[0].startAt + 0.08 - 1e-9);
  assert.ok(ctx.started[2].startAt >= ctx.started[1].startAt + 0.08 - 1e-9);
  await player.destroy();
});

test('PcmPlayer flush drops chunks enqueued before the flush (no stale/overlapping audio)', async () => {
  FakeAudioContext.instances = [];
  FakeAudioContext.startSuspended = false;
  globalThis.window = { AudioContext: FakeAudioContext };
  const { PcmPlayer } = await loadPlayer();
  const player = new PcmPlayer({ sampleRate: 24000 });
  const stale = player.enqueue(pcmWithTag(111));
  player.flush();
  await stale;
  await player.enqueue(pcmWithTag(222));
  const ctx = FakeAudioContext.instances[0];
  assert.equal(ctx.started.length, 1, 'only the post-flush chunk should be scheduled');
  assert.equal(Math.round(ctx.started[0].buffer.getChannelData(0)[0] * 32768), 222);
  await player.destroy();
});

test('PcmPlayer recovers from a stalled AudioContext clock and releases playback state', async () => {
  FakeAudioContext.instances = [];
  FakeAudioContext.startSuspended = false;
  globalThis.window = { AudioContext: FakeAudioContext };
  const { PcmPlayer } = await loadPlayer();
  const player = new PcmPlayer({ sampleRate: 24000, stallSeconds: 0.5 });
  await player.enqueue(pcmWithTag(77));
  const ctx = FakeAudioContext.instances[0];
  // Running clock: normal playback state.
  assert.equal(player.isPlaying(), true);
  ctx.currentTime += 0.02;
  assert.equal(player.isPlaying(), true);
  // Context freezes (suspended/interrupted) while chunks remain: after the
  // stall window the stale queue is dropped instead of reporting playback forever.
  ctx.state = 'suspended';
  player._progressWall = performance.now() / 1000 - 1.0;
  assert.equal(player.isPlaying(), false);
  assert.equal(player.pendingMs(), 0);
  assert.equal(player.getMouthLevel(), 0);
  assert.equal(player.chunks.length, 0);
  assert.equal(ctx.started[0].stopped, true);
  // New audio schedules cleanly on recovery.
  ctx.state = 'running';
  ctx.currentTime += 0.1;
  await player.enqueue(pcmWithTag(88));
  assert.equal(player.isPlaying(), true);
  await player.destroy();
});

test('PcmPlayer flush stops active sources and resets playback state', async () => {
  FakeAudioContext.instances = [];
  FakeAudioContext.startSuspended = false;
  globalThis.window = { AudioContext: FakeAudioContext };
  const { PcmPlayer } = await loadPlayer();
  const player = new PcmPlayer({ sampleRate: 24000 });
  await player.enqueue(pcmWithTag(55));
  const ctx = FakeAudioContext.instances[0];
  assert.equal(ctx.started.length, 1);
  assert.equal(player.isPlaying(), true);
  player.flush();
  assert.equal(ctx.started[0].stopped, true);
  assert.equal(player.isPlaying(), false);
  assert.equal(player.pendingMs(), 0);
  await player.destroy();
});


function fakeStream() {
  const track = {
    stopped: false,
    listeners: {},
    stop() { this.stopped = true; },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
  };
  return {
    getTracks: () => [track],
    getAudioTracks: () => [track],
  };
}

function fillTone(buffer, amp = 0.45, freq = 300, sr = 16000) {
  for (let i = 0; i < buffer.length; i++) {
    buffer[i] = Math.sin((2 * Math.PI * freq * i) / sr) * amp;
  }
  return buffer;
}

test('MicStreamer barge-in disabled blocks mic audio while guarded without throwing; guard off restores speech', async () => {
  FakeAudioContext.instances = [];
  FakeAudioContext.startSuspended = false;
  globalThis.window = { AudioContext: FakeAudioContext };
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    writable: true,
    value: { mediaDevices: { getUserMedia: async () => fakeStream() } },
  });
  const { MicStreamer } = await loadPlayer();
  const chunks = [];
  const errors = [];
  const origError = console.error;
  console.error = (...args) => errors.push(args.join(' '));
  try {
    const mic = new MicStreamer({ onChunk: (b) => chunks.push(b), gate: true });
    await mic.start();
    const ctx = FakeAudioContext.instances[0];
    assert.ok(ctx.gains.some((g) => g.gain.value === 0), 'mic monitoring path is zero-gain (not audible)');
    assert.ok(mic.stats && typeof mic.stats.ignored === 'number', 'MicStreamer initializes stats');
    const input = fillTone(new Float32Array(512));
    const feed = (n) => {
      for (let i = 0; i < n; i++) ctx.processor.onaudioprocess({ inputBuffer: { getChannelData: () => input } });
    };

    // Barge-in disabled while TTS is audible: fully half-duplex, no audio sent.
    mic.setPlaybackGuard(true, false);
    feed(8);
    assert.equal(chunks.length, 0);
    assert.ok(mic.stats.ignored > 0, `ignored=${mic.stats.ignored}`);
    assert.deepEqual(errors, [], 'no audio processing errors');

    // Guard released: normal speech opens the calibration gate and streams.
    mic.setPlaybackGuard(false, true);
    feed(60);
    assert.ok(chunks.length > 0, 'speech chunks stream after guard release');
    assert.equal(mic.voiceGate.open, true);

    // Barge-in enabled while guarded: a sustained loud voice still opens the barge gate.
    const before = chunks.length;
    mic.setPlaybackGuard(true, true);
    feed(40);
    assert.ok(chunks.length > before, 'loud sustained barge-in still streams');
    assert.equal(mic.bargeGate.open, true);
    mic.stop();
  } finally {
    console.error = origError;
  }
});

async function loadOverlay() {
  const audioSrc = fs.readFileSync(path.join(__dirname, '..', 'src', 'voice-audio.js'), 'utf8');
  const audioUrl = 'data:text/javascript;base64,' + Buffer.from(audioSrc, 'utf8').toString('base64');
  const overlaySrc = fs
    .readFileSync(path.join(__dirname, '..', 'src', 'hikasha-overlay.js'), 'utf8')
    .replace("from './voice-audio.js'", `from '${audioUrl}'`);
  const overlayUrl = 'data:text/javascript;base64,' + Buffer.from(overlaySrc, 'utf8').toString('base64');
  return import(overlayUrl);
}

test('overlay playback guard engages immediately, blocks echo while draining, and flushes only on confirmed speech', async () => {
  FakeAudioContext.instances = [];
  FakeAudioContext.startSuspended = false;
  globalThis.window = { AudioContext: FakeAudioContext };
  const { HikashaOverlayController } = await loadOverlay();
  const c = new HikashaOverlayController({ bridge: null, overlay: null });
  let flushes = 0;
  let playing = true;
  c.player = {
    flush() {
      flushes += 1;
      playing = false;
    },
    isPlaying() {
      return playing;
    },
  };
  c.mic = {
    playbackGuard: false,
    bargeInEnabled: true,
    setPlaybackGuard(guard, allow) {
      this.playbackGuard = guard;
      this.bargeInEnabled = allow;
    },
  };
  c.avatar = null;
  c.dom = {};
  c.state = { callActive: true, connected: true, bargeIn: true, backend: { ready: true } };

  c.handleEvent({ type: 'state', state: 'speaking' });
  assert.equal(c.mic.playbackGuard, true, 'guard engages immediately on speaking state');

  c.handleEvent({ type: 'state', state: 'user_speaking' });
  assert.equal(flushes, 0, 'provisional user_speaking must not flush playback');
  assert.equal(c.mic.playbackGuard, true, 'guard stays active while local playback drains');
  c.handleEvent({ type: 'state', state: 'thinking', source: 'voice' });
  assert.equal(flushes, 0, 'voice thinking alone must not flush playback');

  c.handleEvent({ type: 'transcript', final: true, empty: true, text: '' });
  assert.equal(flushes, 0, 'empty ASR transcript must not flush playback');

  c.handleEvent({ type: 'transcript', final: true, empty: false, text: 'hello there' });
  assert.equal(flushes, 1, 'confirmed non-empty voice transcript flushes old playback');
  assert.equal(c.mic.playbackGuard, false, 'guard releases once playback is flushed');

  playing = true;
  c.handleEvent({ type: 'state', state: 'thinking', source: 'text' });
  assert.equal(flushes, 2, 'typed turn thinking flushes old playback');
  assert.equal(c.mic.playbackGuard, false, 'typed turn guard releases immediately after flush');

  // Barge-in disabled: speaking engages the guard with barge-in disallowed.
  c.state.bargeIn = false;
  c.handleEvent({ type: 'state', state: 'speaking' });
  assert.equal(c.mic.playbackGuard, true);
  assert.equal(c.mic.bargeInEnabled, false);

  playing = true;
  c.handleEvent({ type: 'turn_cancelled', reason: 'barge_in' });
  assert.equal(flushes, 3, 'barge-in cancellation flushes playback');
  c.handleEvent({ type: 'state', state: 'user_speaking' });
  assert.equal(c.mic.playbackGuard, false, 'guard releases when playback is gone even while backend state updates');

  // update() release path: backend already returned to listening while local
  // audio was still draining, then the queue runs dry.
  c.state.bargeIn = true;
  playing = true;
  c.handleEvent({ type: 'state', state: 'speaking' });
  assert.equal(c.mic.playbackGuard, true);
  assert.equal(c.mic.bargeInEnabled, true);
  c.handleEvent({ type: 'state', state: 'listening' });
  assert.equal(c.mic.playbackGuard, true, 'guard remains while queued audio is still playing');
  playing = false;
  c.update(0.016);
  assert.equal(c.mic.playbackGuard, false, 'update() releases the guard once audio drains');
});
