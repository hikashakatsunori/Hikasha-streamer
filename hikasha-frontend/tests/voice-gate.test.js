'use strict';

/**
 * Frontend local speech gate (VoiceGate) used by MicStreamer:
 *  - no chunks are streamed while the room is quiet (mic stays logically closed)
 *  - steady room noise at any normal level is learned and gated
 *  - isolated clicks / single loud chunks do not open the gate
 *  - sustained speech onset flushes a short pre-roll so the first syllable is
 *    not clipped
 *  - trailing silence keeps flowing for the hangover window so the backend
 *    FireRedVAD can endpoint the utterance at 400 ms
 */

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

async function loadEsm(relPath) {
  const src = fs.readFileSync(path.join(__dirname, '..', relPath), 'utf8');
  const url = 'data:text/javascript;base64,' + Buffer.from(src, 'utf8').toString('base64');
  return import(url);
}

function makeChunk(tag) {
  const buf = new ArrayBuffer(640);
  new DataView(buf).setUint16(0, tag, true);
  return buf;
}
const tagOf = (buf) => new DataView(buf).getUint16(0, true);

function warmup(gate, tState, rms = 0.002, chunks = 10) {
  for (let i = 0; i < chunks; i++) {
    tState.t += 20;
    assert.deepEqual(gate.push(makeChunk(9000 + i), rms), []);
  }
}

test('VoiceGate streams nothing while quiet, then flushes pre-roll on sustained speech onset', async () => {
  const { VoiceGate } = await loadEsm('src/voice-audio.js');
  const tState = { t: 0 };
  const gate = new VoiceGate({ now: () => tState.t });
  const quietTotal = 30;
  for (let i = 0; i < quietTotal; i++) {
    tState.t += 20;
    assert.deepEqual(gate.push(makeChunk(i), 0.002), []);
  }
  assert.equal(gate.open, false);
  assert.equal(gate.stats.opens, 0);
  assert.equal(gate.stats.sent, 0);
  assert.ok(gate.stats.gated >= quietTotal);
  assert.ok(gate.stats.calibrating >= 10);

  // First loud chunk is only a candidate (isolated transient protection).
  tState.t += 20;
  assert.deepEqual(gate.push(makeChunk(100), 0.08), []);
  assert.equal(gate.open, false);
  // Second consecutive loud chunk confirms onsets; pre-roll is flushed in order.
  tState.t += 20;
  const onset = gate.push(makeChunk(101), 0.08);
  assert.equal(gate.open, true);
  assert.equal(gate.stats.opens, 1);
  assert.equal(onset.length, 18, 'full 360 ms pre-roll + onset flushed');
  assert.equal(tagOf(onset[onset.length - 1]), 101, 'onset chunk is the last flushed chunk');
  for (let i = 1; i < onset.length; i++) {
    assert.ok(tagOf(onset[i]) > tagOf(onset[i - 1]), 'pre-roll preserves chronological order');
  }

  // Continued speech: every chunk is sent.
  tState.t += 20;
  const next = gate.push(makeChunk(102), 0.09);
  assert.equal(next.length, 1);
  assert.equal(tagOf(next[0]), 102);
});

test('VoiceGate keeps streaming hangover silence for VAD endpoint then closes', async () => {
  const { VoiceGate } = await loadEsm('src/voice-audio.js');
  const tState = { t: 0 };
  const gate = new VoiceGate({ now: () => tState.t, hangoverMs: 650 });
  warmup(gate, tState);
  tState.t += 20;
  assert.deepEqual(gate.push(makeChunk(2), 0.1), []);
  tState.t += 20;
  const opened = gate.push(makeChunk(3), 0.1);
  assert.equal(gate.open, true);
  assert.equal(opened.length, 12, '10 calibration + 2 onset chunks in pre-roll');

  // 650 ms of silence in 20 ms chunks -> at least 20 chunks reach backend,
  // covering the 400 ms FireRedVAD endpoint with margin.
  let sentDuringHangover = 0;
  for (let i = 0; i < 36; i++) {
    tState.t += 20;
    sentDuringHangover += gate.push(makeChunk(200 + i), 0.001).length;
  }
  assert.ok(sentDuringHangover >= 20, `hangover sent ${sentDuringHangover} chunks (>=400ms)`);
  assert.equal(gate.open, false, 'gate closes after hangover');
  const afterClose = gate.push(makeChunk(999), 0.001);
  assert.deepEqual(afterClose, [], 'quiet chunks are gated again after hangover');
});

test('VoiceGate noise floor rises in noisy rooms and does not open on steady noise', async () => {
  const { VoiceGate } = await loadEsm('src/voice-audio.js');
  for (const noiseRms of [0.006, 0.02, 0.035, 0.05]) {
    const tState = { t: 0 };
    const gate = new VoiceGate({ now: () => tState.t });
    for (let i = 0; i < 400; i++) {
      tState.t += 20;
      assert.deepEqual(gate.push(makeChunk(i), noiseRms), [], `steady noise ${noiseRms} must not open the gate`);
    }
    assert.equal(gate.open, false, `gate closed for steady noise ${noiseRms}`);
    assert.ok(gate.threshold() > noiseRms, `threshold ${gate.threshold().toFixed(4)} > noise ${noiseRms}`);
  }

  // Real speech still opens above the adapted threshold (two consecutive loud chunks).
  const tState = { t: 0 };
  const gate = new VoiceGate({ now: () => tState.t });
  warmup(gate, tState, 0.02, 60);
  tState.t += 20;
  gate.push(makeChunk(5000), 0.09);
  tState.t += 20;
  const out = gate.push(makeChunk(5001), 0.09);
  assert.equal(gate.open, true);
  assert.ok(out.length >= 1);
});

test('VoiceGate ignores isolated clicks shorter than a syllable burst', async () => {
  const { VoiceGate } = await loadEsm('src/voice-audio.js');
  const tState = { t: 0 };
  const gate = new VoiceGate({ now: () => tState.t });
  warmup(gate, tState);

  // One loud 20 ms chunk: must NOT open the gate or send anything.
  tState.t += 20;
  assert.deepEqual(gate.push(makeChunk(7), 0.12), []);
  assert.equal(gate.open, false);
  assert.equal(gate.stats.opens, 0);

  // Followed by quiet: still closed, pre-roll just keeps quiet chunks.
  for (let i = 0; i < 12; i++) {
    tState.t += 20;
    assert.deepEqual(gate.push(makeChunk(8 + i), 0.002), []);
  }
  assert.equal(gate.open, false);

  // Two consecutive loud chunks represent a syllable burst and open the gate.
  tState.t += 20;
  assert.deepEqual(gate.push(makeChunk(50), 0.12), []);
  tState.t += 20;
  const out = gate.push(makeChunk(51), 0.12);
  assert.equal(gate.open, true);
  assert.ok(out.length >= 2);
  assert.equal(tagOf(out[out.length - 1]), 51);
});

test('VoiceGate starts cleanly in a noisy room without opening on the first noise chunks', async () => {
  const { VoiceGate } = await loadEsm('src/voice-audio.js');
  const tState = { t: 0 };
  const gate = new VoiceGate({ now: () => tState.t });
  for (let i = 0; i < 120; i++) {
    tState.t += 20;
    assert.deepEqual(gate.push(makeChunk(i), 0.03), []);
  }
  assert.equal(gate.open, false);
  assert.equal(gate.stats.opens, 0);
  // Speech above the learned noise floor still opens.
  tState.t += 20;
  gate.push(makeChunk(700), 0.10);
  tState.t += 20;
  const out = gate.push(makeChunk(701), 0.10);
  assert.equal(gate.open, true);
  assert.ok(out.length > 0);
});
