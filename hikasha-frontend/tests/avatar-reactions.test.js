'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

// The renderer modules are browser ESM without imports; load their source as a
// data: URL module so node:test can exercise the pure logic directly.
async function loadEsm(relPath) {
  const src = fs.readFileSync(path.join(__dirname, '..', relPath), 'utf8');
  const url = 'data:text/javascript;base64,' + Buffer.from(src, 'utf8').toString('base64');
  return import(url);
}

test('StreamingResampler converts 48k -> 16k with continuous streaming state', async () => {
  const { StreamingResampler, INPUT_RATE } = await loadEsm('src/voice-audio.js');
  // 1 second of 48 kHz sine at ~440 Hz. A pure linear-interpolation resampler
  // decimates 3:1; block sizes should not change the total sample count.
  const sr = 48000;
  const total = sr;
  const src = new Float32Array(total);
  for (let i = 0; i < total; i++) src[i] = Math.sin((2 * Math.PI * 440 * i) / sr) * 0.5;

  const whole = new StreamingResampler(sr, INPUT_RATE);
  const outWhole = whole.process(src);
  assert.equal(outWhole.length, 16000);
  assert.ok(Math.abs(outWhole[100] - Math.sin((2 * Math.PI * 440 * 300) / sr) * 0.5) < 0.01);

  const chunked = new StreamingResampler(sr, INPUT_RATE);
  const parts = [];
  for (let off = 0; off < total; off += 1024) {
    const piece = src.subarray(off, Math.min(total, off + 1024));
    parts.push(...chunked.process(piece));
  }
  assert.ok(Math.abs(parts.length - 16000) <= 2, `chunked length ${parts.length}`);
  for (let i = 10; i < 15000; i += 37) {
    assert.ok(Math.abs(parts[i] - outWhole[i]) < 0.02, `sample ${i} differs`);
  }

  // passthrough at the same rate holds the final sample until the next block
  // (it cannot interpolate past the last known input yet) — no sample is lost.
  const same = new StreamingResampler(16000, 16000);
  const pass = same.process(new Float32Array([0, 0.5, -0.5, 1, 0]));
  assert.equal(pass.length, 4);
  assert.ok(Math.abs(pass[1] - 0.5) < 1e-6);
  const rest = same.process(new Float32Array([0]));
  assert.equal(rest.length, 1);
  assert.equal(rest[0], 0);
});

test('floatToInt16 / computeEnvelope / rmsToMouth / envelopeSegmentsFor', async () => {
  const { floatToInt16, computeEnvelope, rmsToMouth, envelopeSegmentsFor } = await loadEsm('src/voice-audio.js');
  // Coalesced backend batches (~240 ms = 5760 samples) keep ~10 ms envelope
  // resolution instead of collapsing to 8 coarse segments.
  assert.equal(envelopeSegmentsFor(1920, 24000), 8);
  assert.equal(envelopeSegmentsFor(5760, 24000), 24);
  assert.equal(envelopeSegmentsFor(11520, 24000), 48);
  assert.equal(envelopeSegmentsFor(480, 24000), 8);
  assert.equal(envelopeSegmentsFor(0, 24000), 8);
  const i16 = floatToInt16(new Float32Array([0, 1, -1, 2, -2, NaN, 0.5]));
  assert.deepEqual(Array.from(i16), [0, 32767, -32768, 32767, -32768, 0, 16384]);
  // silence -> zero envelope, speech-like tone -> positive envelope
  const silent = new Int16Array(1920);
  assert.deepEqual(computeEnvelope(silent, 8), [0, 0, 0, 0, 0, 0, 0, 0]);
  const loud = new Int16Array(1920);
  for (let i = 0; i < loud.length; i++) loud[i] = Math.round(Math.sin(i / 5) * 12000);
  const env = computeEnvelope(loud, 8);
  assert.equal(env.length, 8);
  assert.ok(env.every((v) => v > 0.15 && v < 0.4));
  assert.equal(computeEnvelope(new ArrayBuffer(0), 4).length, 4);

  assert.equal(rmsToMouth(0), 0);
  assert.equal(rmsToMouth(0.004), 0);
  assert.ok(rmsToMouth(0.05) > 0.25 && rmsToMouth(0.05) < 0.9);
  assert.ok(rmsToMouth(0.5) <= 1);
  assert.ok(rmsToMouth(0.2) > rmsToMouth(0.05));
});

test('describeMediaError gives friendly explanations', async () => {
  const { describeMediaError } = await loadEsm('src/voice-audio.js');
  assert.match(describeMediaError({ name: 'NotAllowedError' }), /denied/i);
  assert.match(describeMediaError({ name: 'NotFoundError' }), /No microphone/i);
  assert.match(describeMediaError({ name: 'NotReadableError' }), /busy/i);
  assert.match(describeMediaError({ name: 'WeirdError', message: 'custom' }), /custom/);
});

test('avatar computeTarget maps modes and emotions to layered parameters', async () => {
  const { computeTarget } = await loadEsm('src/avatar-reactions.js');
  const idle = computeTarget({ mode: 'idle' });
  assert.ok(idle.smileL > 0.1);

  const listening = computeTarget({ mode: 'listening', userEmotion: 'stressed' });
  const listeningHappy = computeTarget({ mode: 'listening', userEmotion: 'happy' });
  assert.ok(listening.browInL > 0.1, 'empathetic brows for stressed user');
  assert.ok(listening.mouthForm < listeningHappy.mouthForm, 'less smiling when user is stressed');
  assert.ok(listeningHappy.smileL > listening.smileL);

  const thinking = computeTarget({ mode: 'thinking' });
  assert.ok(thinking.glanceY > 0.1 && thinking.glanceX < 0);
  assert.ok(thinking.liveliness < 0.1);

  const happy = computeTarget({ mode: 'speaking', emotion: 'happy', intensity: 1 });
  const excited = computeTarget({ mode: 'speaking', emotion: 'excited', intensity: 1 });
  const sympathetic = computeTarget({ mode: 'speaking', emotion: 'sympathetic', intensity: 1 });
  assert.ok(excited.smileL > happy.smileL);
  assert.equal(happy.mouthFormLocked, 1);
  assert.ok(sympathetic.browInL > 0.1 && sympathetic.mouthForm < 0);
  assert.equal(computeTarget({ mode: 'speaking', emotion: 'bogus' }).mouthFormLocked, 1);
});

test('AvatarReactions drives lip sync, emotions, motion triggers and applies params before update', async () => {
  const { AvatarReactions } = await loadEsm('src/avatar-reactions.js');

  const added = [];
  const setCalls = [];
  const listeners = {};
  const core = {
    addParameterValueById: (id, v) => added.push([id, v]),
    setParameterValueById: (id, v) => {
      setCalls.push([id, v]);
      params[id] = v;
    },
    getParameterValueById: (id) => params[id] ?? 0,
  };
  const params = { ParamMouthOpenY: 0 };
  const im = {
    coreModel: core,
    on: (evt, fn) => {
      (listeners[evt] ||= []).push(fn);
    },
  };
  const model = { internalModel: im };
  let taps = 0;
  const director = { triggerTap: () => taps++ };
  const avatar = new AvatarReactions(model, director);
  assert.equal(avatar.enabled, true);
  assert.equal(listeners.beforeModelUpdate.length, 1);

  // lip sync follows the player's current mouth envelope
  let mouth = 0;
  avatar.setPlayer({ getMouthLevel: () => mouth });
  avatar.setMode('speaking');
  avatar.setEmotion('excited', 0.9);
  assert.equal(taps, 1, 'lively emotion triggers one authored reaction');
  avatar.setEmotion('excited', 0.9);
  assert.equal(taps, 1, 'same emotion does not re-trigger');
  mouth = 0.9;
  for (let i = 0; i < 40; i++) avatar.update(1 / 60);
  added.length = 0;
  setCalls.length = 0;
  listeners.beforeModelUpdate[0]();
  assert.ok(added.some(([id]) => id === 'ParamEyeLSmile' || id === 'ParamEyeRSmile'));
  assert.ok(added.some(([id]) => id === 'ParamCheek'));
  const mouthCall = setCalls.find(([id]) => id === 'ParamMouthOpenY');
  assert.ok(mouthCall && mouthCall[1] > 0.6, `mouth open expected, got ${mouthCall && mouthCall[1]}`);
  assert.equal(params.ParamMouthOpenY, mouthCall[1]);

  // stop speaking -> ParamMouthOpenY is forced to 0 (closed) so authored
  // Idle/TapBody mouth curves cannot make her mouth open while silent.
  mouth = 0;
  avatar.setMode('listening');
  for (let i = 0; i < 80; i++) avatar.update(1 / 60);
  setCalls.length = 0;
  listeners.beforeModelUpdate[0]();
  const closedCalls = setCalls.filter(([id]) => id === 'ParamMouthOpenY');
  assert.ok(closedCalls.length === 1 && closedCalls[0][1] === 0, `mouth must be forced closed, got ${JSON.stringify(closedCalls)}`);

  // user emotion influences listening pose
  avatar.setUserEmotion('sad', 0.7);
  for (let i = 0; i < 60; i++) avatar.update(1 / 60);
  added.length = 0;
  listeners.beforeModelUpdate[0]();
  assert.ok(added.some(([id, v]) => id === 'ParamBrowLAngle' && v < -0.1), 'concerned brow angle');

  // poke smiles and triggers a tap
  const before = taps;
  avatar.onPoke();
  assert.equal(taps, before + 1);
  assert.equal(avatar.getSnapshot().enabled, true);
  assert.ok(typeof avatar.getSnapshot().mouth === 'number');

  // disconnected resets to idle/neutral
  avatar.setConnected(false);
  assert.equal(avatar.mode, 'idle');
  assert.equal(avatar.emotion, 'neutral');

  // a fake core that throws must not break the render loop
  const badCore = {
    addParameterValueById: () => {
      throw new Error('nope');
    },
    setParameterValueById: () => {},
  };
  const warn = console.warn;
  let warned = 0;
  console.warn = () => warned++;
  try {
    const badModel = { internalModel: { coreModel: badCore, on: () => {} } };
    const bad = new AvatarReactions(badModel, null);
    bad.update(0.016);
    bad.apply();
    assert.equal(warned, 1);
  } finally {
    console.warn = warn;
  }
});
