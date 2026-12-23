/**
 * Browser audio pipeline for Hikasha voice calls (used by the overlay renderer).
 *
 * MicStreamer:
 *   getUserMedia (echo cancellation on) -> ScriptProcessor -> StreamingResampler
 *   (any device rate -> 16 kHz mono) -> 20 ms Int16 chunks -> onChunk(ArrayBuffer)
 *
 * PcmPlayer:
 *   backend sends 24 kHz mono Int16 frames (80 ms = 1920 samples).  Frames are
 *   scheduled gaplessly on an AudioContext clock; each frame's RMS envelope is
 *   stored against its playback window so the Live2D mouth can lip-sync to the
 *   audio that is actually being heard (not to network arrival time).
 */

export const INPUT_RATE = 16000;
export const OUTPUT_RATE = 24000;
export const MIC_CHUNK_SAMPLES = 320; // 20 ms @ 16 kHz
export const ENVELOPE_SEGMENTS = 8; // 10 ms each

/* ------------------------------------------------------------ pure helpers --- */

export function floatToInt16(float32) {
  const out = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i++) {
    let v = float32[i];
    if (!Number.isFinite(v)) v = 0;
    if (v > 1) v = 1;
    else if (v < -1) v = -1;
    out[i] = v < 0 ? Math.round(v * 32768) : Math.round(v * 32767);
  }
  return out;
}

/**
 * Streaming linear-interpolation resampler (mono Float32).
 * Keeps the last sample/fractional position between calls so arbitrary block
 * sizes (ScriptProcessor's 1024/2048-sample callbacks) produce a continuous
 * stream with no clicks at block boundaries.
 */
export class StreamingResampler {
  constructor(srcRate, dstRate = INPUT_RATE) {
    this.srcRate = Number(srcRate) || 48000;
    this.dstRate = Number(dstRate) || INPUT_RATE;
    this.step = this.srcRate / this.dstRate;
    this.pos = 0;
    this.carry = new Float32Array(0);
  }

  reset() {
    this.pos = 0;
    this.carry = new Float32Array(0);
  }

  process(input) {
    if (!input || !input.length) return new Float32Array(0);
    const buf = new Float32Array(this.carry.length + input.length);
    buf.set(this.carry, 0);
    buf.set(input, this.carry.length);

    // Estimate output capacity to avoid array growth churn.
    const cap = Math.ceil(buf.length / this.step) + 2;
    const tmp = new Float32Array(cap);
    let n = 0;
    while (this.pos + 1 < buf.length && n < cap) {
      const i = Math.floor(this.pos);
      const frac = this.pos - i;
      tmp[n++] = buf[i] * (1 - frac) + buf[i + 1] * frac;
      this.pos += this.step;
    }
    // Keep the buffered samples from the next interpolation point onward. If
    // the next point lies past this buffer (e.g. it fell exactly on a block
    // boundary), drop the carry entirely and keep the offset into the next
    // block — this preserves the exact global resampling phase across calls.
    const keepFrom = Math.min(Math.floor(this.pos), buf.length);
    this.pos -= keepFrom;
    this.carry = buf.slice(keepFrom);
    return tmp.subarray(0, n);
  }
}

/**
 * Compute `segments` RMS values (linear, 0..~1) from Int16 PCM bytes/Buffer.
 * Works in both browser renderer and Node tests.
 */
export function computeEnvelope(bytes, segments = ENVELOPE_SEGMENTS) {
  let i16;
  if (bytes instanceof Int16Array) i16 = bytes;
  else if (ArrayBuffer.isView(bytes)) {
    i16 = new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2));
  } else if (bytes instanceof ArrayBuffer) {
    i16 = new Int16Array(bytes, 0, Math.floor(bytes.byteLength / 2));
  } else {
    return new Array(segments).fill(0);
  }
  const env = new Array(segments).fill(0);
  if (!i16.length) return env;
  const per = i16.length / segments;
  for (let s = 0; s < segments; s++) {
    const start = Math.floor(s * per);
    const end = Math.min(i16.length, Math.max(start + 1, Math.floor((s + 1) * per)));
    let sum = 0;
    let count = 0;
    for (let i = start; i < end; i++) {
      // stride long frames a little; RMS is stable and this keeps IPC cheap
      const v = i16[i] / 32768;
      sum += v * v;
      count++;
    }
    env[s] = count ? Math.sqrt(sum / count) : 0;
  }
  return env;
}

/** Map speech RMS to a natural mouth-open target (0..1). */
export function rmsToMouth(rms) {
  if (!Number.isFinite(rms) || rms <= 0.005) return 0;
  const v = Math.min(1, Math.max(0, (rms - 0.006) / 0.11));
  return Math.min(1, Math.pow(v, 0.72) * 0.95 + 0.08 * Math.min(1, v * 4));
}

/**
 * Number of RMS envelope segments for a PCM chunk. Keeps ~10 ms resolution so
 * lip sync stays smooth even when the backend coalesces several 80 ms TTS
 * frames into one binary WebSocket/IPC message (~240 ms).
 */
export function envelopeSegmentsFor(sampleCount, sampleRate = OUTPUT_RATE, minSegments = ENVELOPE_SEGMENTS) {
  const dur = Math.max(0, Number(sampleCount) || 0) / Math.max(1, Number(sampleRate) || OUTPUT_RATE);
  return Math.max(minSegments, Math.min(600, Math.round(dur * 100)));
}

/** Small helper used by both audio contexts and tests. */
export function describeMediaError(err) {
  const name = err && err.name ? err.name : '';
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return 'Microphone access was denied. Allow microphone access for the companion to start a call.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No microphone was found. Connect a microphone and try again.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'The microphone is busy in another application. Close it and try again.';
  }
  if (name === 'OverconstrainedError' || name === 'ConstraintNotSatisfiedError') {
    return 'The microphone does not support the requested audio settings.';
  }
  return (err && err.message) || 'Could not access the microphone.';
}

/**
 * Local human-speech gate: only streams microphone chunks while the user is
 * actually speaking (plus a short pre-roll at onset and a hangover of silence
 * so the backend's FireRedVAD can close the utterance at its 400 ms endpoint).
 * When the room is quiet no audio is sent at all, so mic noise cannot open a
 * turn or flow through the pipeline.
 */
export class VoiceGate {
  constructor({
    openRms = 0.01,
    minNoiseFloor = 0.0025,
    maxNoiseFloor = 0.05,
    noiseMultiplier = 2.5,
    maxThreshold = 0.065,
    calibrationChunks = 10,
    calibrationFloorCap = 0.026,
    onsetChunks = 2,
    hangoverMs = 650,
    prerollMs = 360,
    chunkMs = 20,
    now = () => performance.now(),
  } = {}) {
    this.openRms = Number(openRms) || 0.01;
    this.minNoiseFloor = Number(minNoiseFloor) || 0.0025;
    this.maxNoiseFloor = Number(maxNoiseFloor) || 0.05;
    this.noiseMultiplier = Number(noiseMultiplier) || 2.5;
    this.maxThreshold = Number(maxThreshold) || 0.065;
    this.calibrationChunks = Math.max(1, Math.round(Number(calibrationChunks) || 10));
    this.calibrationFloorCap = Number(calibrationFloorCap) || 0.026;
    this.onsetChunks = Math.max(1, Math.round(Number(onsetChunks) || 2));
    this.hangoverMs = Number(hangoverMs) || 650;
    this.prerollChunks = Math.max(1, Math.round((Number(prerollMs) || 360) / (Number(chunkMs) || 20)));
    this.now = now;
    this.reset();
  }

  reset() {
    this.noiseFloor = this.minNoiseFloor;
    this.open = false;
    this.lastLoudAt = -Infinity;
    this.preroll = [];
    this._calLevels = [];
    this._calibrated = false;
    this._loudStreak = 0;
    this.stats = { opens: 0, sent: 0, gated: 0, noiseDropped: 0, calibrating: 0, rejected: 0 };
  }

  close() {
    this.open = false;
    this.lastLoudAt = -Infinity;
    this.preroll = [];
    this._loudStreak = 0;
  }

  threshold() {
    return Math.max(
      this.openRms,
      Math.min(this.maxThreshold, Math.min(this.maxNoiseFloor, this.noiseFloor) * this.noiseMultiplier),
    );
  }

  _rememberQuietNoise(level) {
    this.noiseFloor = Math.max(
      this.minNoiseFloor,
      Math.min(this.maxNoiseFloor, this.noiseFloor * 0.97 + level * 0.03),
    );
  }

  _pushPreroll(chunk) {
    this.preroll.push(chunk);
    if (this.preroll.length > this.prerollChunks) this.preroll.shift();
  }

  /**
   * Feed one PCM chunk with its linear float RMS.
   * @param {ArrayBuffer} chunk 20 ms 16 kHz s16le chunk
   * @param {number} rms linear float RMS (0..1)
   * @returns {ArrayBuffer[]} chunks to send to the backend (empty while gated)
   */
  push(chunk, rms) {
    const level = Number.isFinite(rms) && rms > 0 ? rms : 0;
    const t = this.now();

    // Short start-up calibration: learn the room/mic noise floor from the
    // quiet baseline instead of opening on the very first noisy chunk.  Chunks
    // are kept in the pre-roll so a user who starts speaking immediately is
    // still delivered once sustained onset is confirmed.
    if (!this._calibrated) {
      this._calLevels.push(level);
      this._pushPreroll(chunk);
      if (this._calLevels.length >= this.calibrationChunks) {
        const sorted = [...this._calLevels].sort((a, b) => a - b);
        const est = sorted[Math.floor((sorted.length - 1) * 0.25)];
        this.noiseFloor = Math.max(this.minNoiseFloor, Math.min(this.calibrationFloorCap, est));
        this._calibrated = true;
        this._loudStreak = 0;
      }
      this.stats.gated += 1;
      this.stats.noiseDropped += 1;
      this.stats.calibrating += 1;
      return [];
    }

    const threshold = this.threshold();
    const loud = level >= threshold;

    if (!this.open) {
      if (!loud) {
        this._loudStreak = 0;
        this._rememberQuietNoise(level);
        this._pushPreroll(chunk);
        this.stats.gated += 1;
        this.stats.noiseDropped += 1;
        return [];
      }
      // Candidate onset: require sustained above-threshold energy (prevents
      // keyboard clicks, bumps and brief noise bursts from opening a turn).
      this._pushPreroll(chunk);
      this._loudStreak += 1;
      if (this._loudStreak < this.onsetChunks) {
        this.stats.gated += 1;
        this.stats.rejected += 1;
        return [];
      }
      // Speech onset: flush the pre-roll so the first syllable is not clipped.
      this.open = true;
      this._loudStreak = 0;
      this.lastLoudAt = t;
      this.stats.opens += 1;
      const out = this.preroll;
      this.preroll = [];
      this.stats.sent += out.length;
      return out;
    }

    if (loud) this.lastLoudAt = t;
    this.stats.sent += 1;
    const wasOpen = this.open;
    if (t - this.lastLoudAt > this.hangoverMs) {
      // Enough trailing silence was sent for the backend endpoint; close the
      // gate for subsequent chunks (this chunk is still delivered).
      this.open = false;
      this.preroll = [];
      this._loudStreak = 0;
    }
    return wasOpen ? [chunk] : [];
  }
}

/* -------------------------------------------------------------- MicStreamer --- */

export class MicStreamer {
  /**
   * @param {{ onChunk: (chunk: ArrayBuffer) => void, onLevel?: (rms: number) => void, onEnded?: () => void }} handlers
   */
  constructor({ onChunk, onLevel, onEnded, onFallback, gate = true } = {}) {
    this.onChunk = onChunk || (() => {});
    this.onLevel = onLevel || (() => {});
    this.onEnded = onEnded || (() => {});
    this.onFallback = onFallback || (() => {});
    this.gateEnabled = gate !== false;
    this.voiceGate = new VoiceGate();
    // Stricter high-confidence gate used while Hikasha's own TTS is playing
    // locally: prevents speaker echo / room noise from triggering false VAD
    // turns or cutting playback, while still allowing a loud clear barge-in.
    this.bargeGate = new VoiceGate({
      // Echo-guard gate: only a genuinely loud, sustained near-field voice
      // (>=100 ms above a high floor) may interrupt Hikasha while her TTS is
      // audible.  Speaker echo at normal output levels (~0.05-0.08 RMS at the
      // mic without AEC) stays below this and can never open a false turn or
      // cancel her reply.
      openRms: 0.075,
      minNoiseFloor: 0.02,
      maxNoiseFloor: 0.08,
      noiseMultiplier: 2.5,
      maxThreshold: 0.16,
      calibrationChunks: 6,
      calibrationFloorCap: 0.045,
      onsetChunks: 5,
      hangoverMs: 650,
      prerollMs: 360,
    });
    this.playbackGuard = false;
    this.bargeInEnabled = false;
    this.stats = { ignored: 0 };
    this.deviceId = '';
    this.activeDeviceId = '';
    this.running = false;
    this.muted = false;
    this.ctx = null;
    this.stream = null;
    this.source = null;
    this.processor = null;
    this.silentGain = null;
    this.resampler = null;
    this.pending = new Float32Array(0);
    this._generation = 0;
    this._lastLevelAt = 0;
    this.sampleRate = 0;
  }

  setDevice(deviceId) {
    this.deviceId = typeof deviceId === 'string' ? deviceId.trim() : '';
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
  }

  /** Raise the local gate while TTS audio is audible to avoid echo-triggered turns. */
  setPlaybackGuard(active, allowBargeIn = true) {
    const next = Boolean(active);
    const allow = allowBargeIn !== false;
    if (next === this.playbackGuard && allow === this.bargeInEnabled) return;
    this.playbackGuard = next;
    this.bargeInEnabled = allow;
    if (next) {
      this.bargeGate.reset();
      this.voiceGate.close();
    } else {
      this.bargeGate.close();
    }
  }

  async start() {
    if (this.running) return;
    const gen = ++this._generation;
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      throw new Error('This environment does not expose microphone capture.');
    }
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) throw new Error('Web Audio is unavailable in this environment.');
    const baseAudio = {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    };
    let stream;
    const requestedDevice = this.deviceId;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: requestedDevice ? { ...baseAudio, deviceId: { exact: requestedDevice } } : baseAudio,
        video: false,
      });
      this.activeDeviceId = requestedDevice;
    } catch (err) {
      const name = (err && err.name) || '';
      const missing = name === 'OverconstrainedError' || name === 'NotFoundError' || name === 'ConstraintNotSatisfiedError';
      if (requestedDevice && missing) {
        // The saved/browser device id vanished (unplugged or rotated). Keep
        // the call alive on the system default and surface a gentle notice.
        try {
          stream = await navigator.mediaDevices.getUserMedia({ audio: baseAudio, video: false });
          this.activeDeviceId = '';
          try {
            this.onFallback('The selected microphone is unavailable — using the system default.');
          } catch {
            /* ignore */
          }
        } catch (err2) {
          throw new Error(describeMediaError(err2), { cause: err2 });
        }
      } else {
        throw new Error(describeMediaError(err), { cause: err });
      }
    }
    if (gen !== this._generation) {
      // stop() was called while waiting for permission/device
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    let ctx;
    try {
      // Ask Chromium for a 16 kHz context so the mic stream is resampled by the
      // browser's high-quality resampler instead of our linear decimator (more
      // accurate ASR + less CPU). Fall back to the device rate if unsupported.
      ctx = new AudioCtor({ sampleRate: INPUT_RATE, latencyHint: 'interactive' });
    } catch {
      try {
        ctx = new AudioCtor({ latencyHint: 'interactive' });
      } catch {
        stream.getTracks().forEach((t) => t.stop());
        throw new Error('Could not start the audio engine.');
      }
    }
    if (ctx.state === 'suspended') {
      try {
        await ctx.resume();
      } catch {
        /* resumed by a later user gesture if needed */
      }
    }
    const source = ctx.createMediaStreamSource(stream);
    // ScriptProcessorNode is deprecated but works on file:// and sandboxed
    // Electron renderers where AudioWorklet.addModule has origin restrictions.
    // 512 frames @ 16 kHz = 32 ms (lower capture latency than 1024).
    const processor = ctx.createScriptProcessor(512, 1, 1);
    const silentGain = ctx.createGain();
    silentGain.gain.value = 0;

    this.ctx = ctx;
    this.stream = stream;
    this.source = source;
    this.processor = processor;
    this.silentGain = silentGain;
    this.resampler = new StreamingResampler(ctx.sampleRate, INPUT_RATE);
    this.pending = new Float32Array(0);
    this.sampleRate = ctx.sampleRate;
    this.running = true;
    this._generation = gen;
    this.voiceGate.reset();
    this.bargeGate.reset();

    const track = stream.getAudioTracks()[0];
    if (track) {
      track.addEventListener('ended', () => {
        if (gen === this._generation && this.running) {
          this.stop();
          this.onEnded();
        }
      });
    }

    processor.onaudioprocess = (event) => {
      if (!this.running || gen !== this._generation) return;
      try {
        const input = event.inputBuffer.getChannelData(0);
        const out = this.resampler.process(input);
        if (!out.length) return;
        const merged = new Float32Array(this.pending.length + out.length);
        merged.set(this.pending, 0);
        merged.set(out, this.pending.length);
        this.pending = merged;
        while (this.pending.length >= MIC_CHUNK_SAMPLES) {
          const slice = this.pending.subarray(0, MIC_CHUNK_SAMPLES);
          // Keep a copy of the 320 samples before slicing the remainder.
          const chunkFloat = new Float32Array(MIC_CHUNK_SAMPLES);
          chunkFloat.set(slice);
          this.pending = this.pending.slice(MIC_CHUNK_SAMPLES);
          let pcm;
          let rms = 0;
          if (this.muted) {
            // Send silence while muted so backend VAD still closes any open
            // utterance instead of hanging on to an unfinished speech state.
            pcm = new Int16Array(MIC_CHUNK_SAMPLES);
          } else {
            pcm = floatToInt16(chunkFloat);
            let sum = 0;
            for (let i = 0; i < chunkFloat.length; i++) sum += chunkFloat[i] * chunkFloat[i];
            rms = Math.sqrt(sum / chunkFloat.length);
          }
          // Human-speech gate: nothing is streamed while the room is quiet;
          // onset flushes a short pre-roll and trailing silence keeps flowing
          // through the hangover so FireRedVAD can endpoint the utterance.
          if (this.gateEnabled) {
            if (this.playbackGuard && !this.bargeInEnabled) {
              // Barge-in disabled: stay fully half-duplex while TTS is audible.
              this.stats.ignored += 1;
            } else {
              const gate = this.playbackGuard ? this.bargeGate : this.voiceGate;
              const toSend = gate.push(pcm.buffer, rms);
              for (let k = 0; k < toSend.length; k++) this.onChunk(toSend[k]);
            }
          } else {
            this.onChunk(pcm.buffer);
          }
          const now = performance.now();
          if (now - this._lastLevelAt > 66) {
            this._lastLevelAt = now;
            this.onLevel(rms);
          }
        }
      } catch (err) {
        console.error('[mic] audio processing error:', err);
      }
    };

    // ScriptProcessor only fires when connected to the destination; route it
    // through a zero-gain node so no microphone audio leaks to the speakers.
    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(ctx.destination);
    console.log('[mic] capture started (device rate -> 16000 Hz, 20 ms chunks, speech-gated)');
  }

  stop() {
    this._generation += 1;
    this.running = false;
    const proc = this.processor;
    if (proc) {
      try {
        proc.onaudioprocess = null;
      } catch {
        /* ignore */
      }
    }
    for (const node of [this.source, this.processor, this.silentGain]) {
      try {
        node?.disconnect();
      } catch {
        /* ignore */
      }
    }
    if (this.stream) {
      try {
        this.stream.getTracks().forEach((t) => t.stop());
      } catch {
        /* ignore */
      }
    }
    const ctx = this.ctx;
    this.ctx = null;
    this.stream = null;
    this.source = null;
    this.processor = null;
    this.silentGain = null;
    this.resampler = null;
    this.pending = new Float32Array(0);
    this.playbackGuard = false;
    try {
      this.voiceGate.close();
      this.bargeGate.close();
    } catch {
      /* ignore */
    }
    if (ctx) {
      try {
        ctx.close();
      } catch {
        /* ignore */
      }
    }
    try {
      this.onLevel(0);
    } catch {
      /* ignore */
    }
    console.log('[mic] capture stopped');
  }
}

/* ---------------------------------------------------------------- PcmPlayer --- */

export class PcmPlayer {
  constructor({
    sampleRate = OUTPUT_RATE,
    segments = ENVELOPE_SEGMENTS,
    leadSeconds = 0.06,
    resumeTimeoutMs = 350,
    stallSeconds = 2.5,
  } = {}) {
    this.sampleRate = sampleRate;
    this.segments = segments;
    this.leadSeconds = leadSeconds;
    this.resumeTimeoutMs = Math.max(20, Number(resumeTimeoutMs) || 350);
    this.stallSeconds = Math.max(0.5, Number(stallSeconds) || 2.5);
    this.ctx = null;
    this.gain = null;
    this.nextTime = 0;
    this.chunks = []; // { start, end, env, source }
    this.activeSources = new Set();
    this.volume = 1;
    this.sinkDeviceId = '';
    this._lastMouth = 0;
    this._lastPlaying = false;
    this._generation = 0;
    this._enqueueChain = Promise.resolve();
    this._contextPromise = null;
    this._resumePromise = null;
    this._stateListener = null;
    this._progressWall = performance.now() / 1000;
    this._progressCtx = 0;
  }

  _nowSec() {
    return performance.now() / 1000;
  }

  /**
   * Detect a frozen AudioContext clock (suspended/interrupted/closed context).
   * Playback must never stay "active" forever at a stale ctx.currentTime:
   * try to resume briefly, and if the clock still cannot advance, drop the
   * stale queue so the avatar/echo-guard recover on their own.
   */
  _noteProgress() {
    const ctx = this.ctx;
    const nowSec = this._nowSec();
    if (!ctx || !this.chunks.length) {
      this._progressWall = nowSec;
      this._progressCtx = ctx ? ctx.currentTime : 0;
      return 0;
    }
    const ct = ctx.currentTime;
    if (ct > this._progressCtx + 0.001) {
      this._progressCtx = ct;
      this._progressWall = nowSec;
      return 0;
    }
    const stalled = nowSec - this._progressWall;
    if (stalled > this.stallSeconds) {
      console.warn('[player] audio clock stalled; dropping queued playback');
      this.flush();
      return stalled;
    }
    if (
      stalled > Math.min(0.5, this.stallSeconds / 2) &&
      typeof ctx.resume === 'function' &&
      (ctx.state === 'suspended' || ctx.state === 'interrupted')
    ) {
      this.resume().catch(() => {});
    }
    return stalled;
  }

  async ensureContext() {
    if (this.ctx && this.ctx.state !== 'closed') return this.ctx;
    if (this._contextPromise) return this._contextPromise;
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) throw new Error('Web Audio is unavailable in this environment.');
    const previous = this.ctx;
    this._contextPromise = (async () => {
      if (previous) {
        try {
          if (this._stateListener && typeof previous.removeEventListener === 'function') {
            previous.removeEventListener('statechange', this._stateListener);
          }
        } catch {
          /* ignore */
        }
        try {
          await previous.close();
        } catch {
          /* ignore */
        }
      }
      this.ctx = null;
      this.gain = null;
      this._stateListener = null;
      let ctx;
      try {
        ctx = new AudioCtor({ sampleRate: this.sampleRate, latencyHint: 'interactive' });
      } catch {
        ctx = new AudioCtor({ latencyHint: 'interactive' });
      }
      const gain = ctx.createGain();
      gain.gain.value = this.volume;
      gain.connect(ctx.destination);
      if (typeof ctx.addEventListener === 'function') {
        this._stateListener = () => {
          if (this.ctx === ctx && (ctx.state === 'suspended' || ctx.state === 'interrupted') && typeof ctx.resume === 'function') {
            Promise.resolve(ctx.resume()).catch(() => {});
          }
        };
        ctx.addEventListener('statechange', this._stateListener);
      }
      this.ctx = ctx;
      this.gain = gain;
      if (this.sinkDeviceId && typeof ctx.setSinkId === 'function') {
        try {
          await ctx.setSinkId(this.sinkDeviceId);
        } catch (err) {
          console.warn('[player] could not route to selected speaker, using default:', err && err.message ? err.message : err);
          this.sinkDeviceId = '';
          try {
            await ctx.setSinkId('');
          } catch {
            /* ignore */
          }
        }
      }
      return ctx;
    })().finally(() => {
      this._contextPromise = null;
    });
    return this._contextPromise;
  }

  /** Route playback (and anything currently queued) to a speaker device id. */
  async setSinkId(deviceId) {
    const next = typeof deviceId === 'string' ? deviceId.trim() : '';
    this.sinkDeviceId = next;
    const ctx = this.ctx;
    if (!ctx) return { ok: true, pending: true };
    if (typeof ctx.setSinkId !== 'function') {
      if (next) return { ok: false, error: 'This Electron build cannot switch audio output devices.' };
      return { ok: true };
    }
    try {
      await ctx.setSinkId(next);
      return { ok: true, sinkId: ctx.sinkId || next };
    } catch (err) {
      if (next) {
        try {
          await ctx.setSinkId('');
        } catch {
          /* ignore */
        }
        this.sinkDeviceId = '';
        return { ok: false, error: (err && err.message) || 'Could not switch speaker.' };
      }
      return { ok: true };
    }
  }

  async resume() {
    const ctx = await this.ensureContext();
    if ((ctx.state === 'suspended' || ctx.state === 'interrupted') && typeof ctx.resume === 'function') {
      if (!this._resumePromise) {
        this._resumePromise = (async () => {
          try {
            await ctx.resume();
          } catch (err) {
            console.warn('[player] AudioContext resume failed:', err && err.message ? err.message : err);
            throw err;
          }
        })().finally(() => {
          this._resumePromise = null;
        });
      }
      try {
        await this._resumePromise;
      } catch {
        /* callers decide whether to drop or retry; enqueue logs and drops this chunk */
      }
    }
    return ctx;
  }

  setVolume(v) {
    this.volume = Math.min(1.5, Math.max(0, Number(v) || 0));
    if (this.gain && this.ctx) {
      try {
        this.gain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.03);
      } catch {
        this.gain.gain.value = this.volume;
      }
    }
  }

  async _enqueueNow(bytes, gen) {
    if (gen !== this._generation) return;
    let i16;
    if (bytes instanceof Int16Array) i16 = bytes;
    else if (ArrayBuffer.isView(bytes)) {
      i16 = new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2));
    } else if (bytes instanceof ArrayBuffer) {
      i16 = new Int16Array(bytes, 0, Math.floor(bytes.byteLength / 2));
    } else {
      return;
    }
    if (!i16.length) return;
    const env = computeEnvelope(i16, envelopeSegmentsFor(i16.length, this.sampleRate, this.segments));
    let ctx;
    try {
      ctx = await this.resume();
    } catch (err) {
      console.warn('[player] AudioContext unavailable:', err && err.message ? err.message : err);
      return;
    }
    if (gen !== this._generation) return;
    if (!ctx || ctx.state === 'closed') return;
    let buffer;
    try {
      buffer = ctx.createBuffer(1, i16.length, this.sampleRate);
      const ch = buffer.getChannelData(0);
      for (let i = 0; i < i16.length; i++) ch[i] = i16[i] / 32768;
    } catch (err) {
      console.warn('[player] buffer create failed:', err);
      return;
    }
    let source;
    try {
      source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(this.gain);
    } catch (err) {
      console.warn('[player] source create failed:', err);
      return;
    }
    if (gen !== this._generation || ctx.state === 'closed') {
      try {
        source.disconnect();
      } catch {
        /* ignore */
      }
      return;
    }
    const dur = buffer.duration;
    const now = ctx.currentTime;
    // If the queue ran empty (or playback was flushed), restart cleanly with a
    // small jitter buffer so the first frame doesn't pop/clip.
    if (!(this.nextTime > now + 0.005)) this.nextTime = now + this.leadSeconds;
    const start = this.nextTime;
    const end = start + dur;
    this.nextTime = end;
    const entry = { start, end, env, source };
    this.chunks.push(entry);
    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
      try {
        source.disconnect();
      } catch {
        /* ignore */
      }
    };
    try {
      source.start(start);
    } catch (err) {
      this.activeSources.delete(source);
      this.chunks = this.chunks.filter((c) => c !== entry);
      console.warn('[player] source start failed:', err);
    }
    this._prune(now);
  }

  /**
   * Serialize enqueues strictly in arrival order and tag them with the current
   * playback generation so chunks already in flight cannot be scheduled after
   * flush()/tts_cancel (which caused out-of-order/overlapping stale audio).
   */
  enqueue(bytes) {
    const gen = this._generation;
    const task = this._enqueueChain.then(() => this._enqueueNow(bytes, gen));
    this._enqueueChain = task.catch(() => {});
    return task;
  }

  _prune(now) {
    const cutoff = now - 0.4;
    if (this.chunks.length && this.chunks[0].end < cutoff) {
      this.chunks = this.chunks.filter((c) => c.end >= cutoff);
    }
  }

  /** Current mouth-open target from audio that is being heard right now. */
  getMouthLevel() {
    const ctx = this.ctx;
    if (!ctx) return 0;
    this._noteProgress();
    if (!this.chunks.length) {
      this._lastMouth = 0;
      return 0;
    }
    // Audio rendered at ctx.currentTime reaches the speakers after the output
    // latency (wired ~10-50 ms, Bluetooth often 150-300 ms). Sample the
    // envelope at the time the listener actually hears, so lips stay in sync.
    const outLatency = Number.isFinite(ctx.outputLatency) ? ctx.outputLatency : 0;
    const baseLatency = Number.isFinite(ctx.baseLatency) ? ctx.baseLatency : 0;
    const now = ctx.currentTime - Math.min(0.35, Math.max(0, outLatency || baseLatency));
    this._prune(ctx.currentTime);
    let level = 0;
    for (const chunk of this.chunks) {
      if (now >= chunk.start && now < chunk.end) {
        const dur = chunk.end - chunk.start;
        const pos = (now - chunk.start) / dur;
        // Each chunk's envelope may have a different segment count (80 ms
        // single frames vs ~240 ms coalesced batches) ? adapt per chunk.
        const seg = chunk.env.length;
        const f = Math.min(seg - 1e-6, Math.max(0, pos * seg));
        const i = Math.floor(f);
        const frac = f - i;
        const a = chunk.env[i] || 0;
        const b = chunk.env[Math.min(seg - 1, i + 1)] || 0;
        const rms = a * (1 - frac) + b * frac;
        level = Math.max(level, rmsToMouth(rms));
        break;
      }
    }
    this._lastMouth = level;
    return level;
  }

  /** True while scheduled audio is still audible or queued. */
  isPlaying() {
    const ctx = this.ctx;
    if (!ctx) return false;
    this._noteProgress();
    if (!this.chunks.length) return false;
    const now = ctx.currentTime;
    this._prune(now);
    return this.chunks.some((c) => c.end > now + 0.005);
  }

  /** Milliseconds of audio still waiting to finish playback. */
  pendingMs() {
    const ctx = this.ctx;
    if (!ctx) return 0;
    this._noteProgress();
    if (!this.chunks.length) return 0;
    const now = ctx.currentTime;
    this._prune(now);
    let last = now;
    for (const c of this.chunks) {
      if (c.end > last) last = c.end;
    }
    return Math.max(0, Math.round((last - now) * 1000));
  }

  flush() {
    this._generation += 1;
    this._enqueueChain = Promise.resolve();
    for (const source of Array.from(this.activeSources)) {
      try {
        source.onended = null;
      } catch {
        /* ignore */
      }
      try {
        source.stop();
      } catch {
        /* already stopped */
      }
      try {
        source.disconnect();
      } catch {
        /* ignore */
      }
    }
    this.activeSources.clear();
    this.chunks = [];
    this.nextTime = 0;
    this._lastMouth = 0;
  }

  /** Debug snapshot used by tests / diagnostics. */
  snapshot() {
    this._noteProgress();
    const now = this.ctx ? this.ctx.currentTime : 0;
    return {
      contextTime: now,
      contextState: this.ctx ? this.ctx.state : null,
      nextTime: this.nextTime,
      chunks: this.chunks.length,
      activeSources: this.activeSources.size,
      mouth: this.getMouthLevel(),
      pendingMs: this.pendingMs(),
      playing: this.isPlaying(),
      sampleRate: this.ctx ? this.ctx.sampleRate : null,
      outputSampleRate: this.sampleRate,
      generation: this._generation,
      sinkId: this.ctx && 'sinkId' in this.ctx ? this.ctx.sinkId : null,
      sinkDeviceId: this.sinkDeviceId,
      outputLatencyMs: this.ctx && Number.isFinite(this.ctx.outputLatency) ? Math.round(this.ctx.outputLatency * 1000) : 0,
      baseLatencyMs: this.ctx && Number.isFinite(this.ctx.baseLatency) ? Math.round(this.ctx.baseLatency * 1000) : 0,
    };
  }

  async destroy() {
    this.flush();
    const ctx = this.ctx;
    if (ctx && this._stateListener && typeof ctx.removeEventListener === 'function') {
      try {
        ctx.removeEventListener('statechange', this._stateListener);
      } catch {
        /* ignore */
      }
    }
    this._stateListener = null;
    this.ctx = null;
    this.gain = null;
    if (ctx) {
      try {
        await ctx.close();
      } catch {
        /* ignore */
      }
    }
  }
}
