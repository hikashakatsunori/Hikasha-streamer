/**
 * Live2D reaction layer for Hikasha conversations.
 *
 * MotionDirector plays Hiyori's own authored Idle / TapBody motions. This module
 * layers conversation-aware acting on top of them, right before Cubism evaluates
 * the model (the `beforeModelUpdate` event):
 *
 *   - listening / idle : soft, friendly resting face
 *   - user speaking    : attentive brows, head tilt; concerned when the user is
 *                        stressed/sad/tired, brighter when they are happy/excited
 *   - thinking         : eyes glance up/aside, slight head tilt
 *   - speaking         : audio-driven lip sync on ParamMouthOpenY (from the
 *                        PcmPlayer's playback RMS envelope) + an emotion preset
 *                        (happy, excited, playful, sympathetic, curious, sad)
 *   - emotions         : eyes-smile, cheek blush, mouth form, brows, head tilt,
 *                        body sway/nod; excited/playful replies also trigger
 *                        Hiyori's authored TapBody reaction once per turn.
 *
 * All values are additive to the motion output (except lip sync, which takes
 * over the mouth-open parameter while she is actually speaking) and smoothly
 * blended at ~6-10 Hz-equivalent exponential rates, so expressions never pop.
 */

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

const ZERO_TARGET = {
  smileL: 0,
  smileR: 0,
  cheek: 0,
  mouthForm: 0,
  browUpL: 0,
  browUpR: 0,
  browInL: 0,
  browInR: 0,
  eyeOpen: 0,
  glanceX: 0,
  glanceY: 0,
  headTilt: 0,
  headY: 0,
  bodyAngle: 0,
  bounce: 0,
  liveliness: 0,
  mouthFormLocked: 0,
};

const BASE_REST = {
  smileL: 0.24,
  smileR: 0.24,
  cheek: 0.12,
  mouthForm: 0.14,
};

const EMOTION_PRESETS = {
  neutral: {
    ...BASE_REST,
  },
  happy: {
    smileL: 0.72,
    smileR: 0.72,
    cheek: 0.42,
    mouthForm: 0.46,
    browUpL: 0.12,
    browUpR: 0.12,
    headTilt: -2.0,
    bounce: 0.7,
    liveliness: 0.85,
  },
  excited: {
    smileL: 0.9,
    smileR: 0.9,
    cheek: 0.58,
    mouthForm: 0.58,
    browUpL: 0.28,
    browUpR: 0.28,
    headTilt: -2.6,
    bounce: 1.0,
    liveliness: 1.0,
  },
  playful: {
    smileL: 0.88,
    smileR: 0.34,
    cheek: 0.4,
    mouthForm: 0.5,
    browUpL: 0.16,
    browUpR: 0.06,
    headTilt: 4.6,
    bounce: 0.65,
    liveliness: 0.8,
  },
  sympathetic: {
    smileL: 0.12,
    smileR: 0.12,
    cheek: 0.16,
    mouthForm: -0.18,
    browUpL: 0.24,
    browUpR: 0.24,
    browInL: 0.22,
    browInR: 0.22,
    headTilt: 3.4,
    bounce: 0.15,
    liveliness: 0.35,
  },
  curious: {
    smileL: 0.34,
    smileR: 0.34,
    cheek: 0.2,
    mouthForm: 0.14,
    browUpL: 0.26,
    browUpR: 0.1,
    headTilt: 4.4,
    bounce: 0.35,
    liveliness: 0.5,
  },
  sad: {
    smileL: 0.06,
    smileR: 0.06,
    cheek: 0.06,
    mouthForm: -0.34,
    browUpL: 0.26,
    browUpR: 0.26,
    browInL: 0.3,
    browInR: 0.3,
    headTilt: 2.2,
    bounce: 0,
    liveliness: 0.15,
  },
};

/**
 * Pure target calculator (exported for unit tests): returns the parameter
 * deltas that the avatar should blend toward for the current conversational
 * state.
 */
export function computeTarget({ mode = 'idle', emotion = 'neutral', intensity = 0.25, userEmotion = 'neutral', speaking = false } = {}) {
  const t = { ...ZERO_TARGET };
  const applyPreset = (preset, weight = 1) => {
    for (const key of Object.keys(ZERO_TARGET)) {
      if (typeof preset[key] === 'number') t[key] += preset[key] * weight;
    }
  };
  if (mode === 'speaking' || speaking) {
    const key = EMOTION_PRESETS[emotion] ? emotion : 'neutral';
    applyPreset(EMOTION_PRESETS[key], 0.55 + 0.45 * clamp(Number(intensity) || 0.25, 0, 1));
    t.mouthFormLocked = 1;
    return t;
  }
  if (mode === 'thinking') {
    applyPreset(EMOTION_PRESETS.curious, 0.75);
    t.glanceX = -0.14;
    t.glanceY = 0.26;
    t.headTilt = 3.2;
    t.liveliness = 0.05;
    t.bounce = 0;
    return t;
  }
  if (mode === 'user_speaking' || mode === 'listening') {
    const active = mode === 'user_speaking';
    applyPreset(BASE_REST, 1);
    t.browUpL = active ? 0.12 : 0.04;
    t.browUpR = active ? 0.12 : 0.04;
    t.headTilt = active ? 2.6 : 0.9;
    t.bounce = active ? 0.12 : 0.04;
    t.liveliness = 0.12;
    const u = String(userEmotion || 'neutral');
    if (u === 'sad' || u === 'tired' || u === 'stressed' || u === 'angry') {
      // Empathetic listening face.
      applyPreset(
        {
          smileL: -0.14,
          smileR: -0.14,
          cheek: -0.03,
          mouthForm: -0.26,
          browUpL: 0.26,
          browUpR: 0.26,
          browInL: 0.25,
          browInR: 0.25,
          headTilt: 3.4,
        },
        1,
      );
      t.mouthForm = clamp(t.mouthForm, -0.35, 0.2);
    } else if (u === 'happy' || u === 'excited') {
      applyPreset(
        {
          smileL: 0.38,
          smileR: 0.38,
          cheek: 0.26,
          mouthForm: 0.28,
          browUpL: 0.14,
          browUpR: 0.14,
          headTilt: -1.8,
        },
        1,
      );
    }
    return t;
  }
  // idle / disconnected / neutral listening
  applyPreset(BASE_REST, 1);
  t.headTilt = 0.8;
  t.liveliness = 0.06;
  return t;
}

export class AvatarReactions {
  /**
   * @param {import('pixi-live2d-display/cubism4').Live2DModel} model
   * @param {{ triggerTap?: () => void } | null} director
   */
  constructor(model, director) {
    this.model = model;
    this.director = director || null;
    this.im = model?.internalModel || null;
    this.core = this.im?.coreModel || null;
    this.enabled = Boolean(this.im && this.core);

    this.mode = 'idle';
    this.emotion = 'neutral';
    this.emotionIntensity = 0.25;
    this.userEmotion = 'neutral';
    this.userEmotionIntensity = 0.2;
    this.player = null; // PcmPlayer-like: getMouthLevel()
    this._tapTriggeredFor = null;
    this._pokeSmileUntil = 0;

    this.target = { ...ZERO_TARGET };
    this.current = { ...ZERO_TARGET };
    this.pendingTarget = { ...ZERO_TARGET };
    this.time = 0;
    this.mouth = 0;
    this.energy = 0;
    this.lastApplied = {};
    this._now = () => performance.now();
    this._lastTick = this._now();

    if (this.enabled && typeof this.im.on === 'function') {
      this.im.on('beforeModelUpdate', () => this.apply());
    }
  }

  setPlayer(player) {
    this.player = player;
  }

  setConnected(connected) {
    if (!connected) {
      this.mode = 'idle';
      this.emotion = 'neutral';
      this.energy = 0;
      this.mouth = 0;
    }
  }

  setMode(mode) {
    if (!mode) return;
    this.mode = mode;
    if (mode !== 'speaking') {
      this._tapTriggeredFor = null;
    }
  }

  setEmotion(emotion, intensity = 0.5, opts = {}) {
    const label = EMOTION_PRESETS[emotion] ? emotion : 'neutral';
    const changed = label !== this.emotion;
    this.emotion = label;
    this.emotionIntensity = clamp(Number(intensity) || 0.25, 0, 1);
    if (changed && opts.triggerMotion !== false) {
      // Lively emotions get one authored TapBody reaction at the start of the
      // reply (excited / very happy / playful); gentle emotions stay subtle.
      const lively = (label === 'excited' && this.emotionIntensity >= 0.5) ||
        (label === 'playful' && this.emotionIntensity >= 0.65) ||
        (label === 'happy' && this.emotionIntensity >= 0.85);
      if (lively && this._tapTriggeredFor !== label) {
        this._tapTriggeredFor = label;
        try {
          this.director?.triggerTap?.();
        } catch {
          /* best effort */
        }
      }
    }
  }

  setUserEmotion(label, intensity = 0.2) {
    this.userEmotion = label || 'neutral';
    this.userEmotionIntensity = clamp(Number(intensity) || 0.2, 0, 1);
  }

  onPoke() {
    this._pokeSmileUntil = this.time + 1.6;
    try {
      this.director?.triggerTap?.();
    } catch {
      /* ignore */
    }
  }

  update(dt) {
    const now = this._now();
    const delta = clamp(Number(dt) || (now - this._lastTick) / 1000, 0.001, 0.1);
    this._lastTick = now;
    this.time += delta;

    // 1) targets for the current conversation state
    const poke = this.time < this._pokeSmileUntil;
    const target = computeTarget({
      mode: this.mode,
      emotion: poke ? 'happy' : this.emotion,
      intensity: poke ? 0.75 : this.emotionIntensity,
      userEmotion: this.userEmotion,
      speaking: this.mode === 'speaking',
    });

    // 2) lip sync energy comes from the audio actually playing right now
    let energy = 0;
    if (this.mode === 'speaking' && this.player) {
      try {
        energy = this.player.getMouthLevel();
      } catch {
        energy = 0;
      }
    }
    this.energy = energy;
    // Mouth attack fast, release slower (natural syllable envelope).
    const targetMouth = this.mode === 'speaking' ? clamp(energy, 0, 1) : 0;
    const mouthRate = targetMouth > this.mouth ? 28 : 11;
    this.mouth += (targetMouth - this.mouth) * (1 - Math.exp(-delta * mouthRate));
    if (this.mouth < 0.004) this.mouth = 0;

    // 3) blend additive parameter targets smoothly
    const rate = 7.5; // ~130 ms time constant at 60 fps
    const k = 1 - Math.exp(-delta * rate);
    for (const key of Object.keys(ZERO_TARGET)) {
      const goal = target[key] || 0;
      this.current[key] += (goal - this.current[key]) * k;
    }
    this.target = target;
    this.pendingTarget = target;
  }

  apply() {
    if (!this.enabled || !this.core) return;
    const c = this.core;
    const p = this.current;
    const t = this.time;
    const live = p.liveliness || 0;
    try {
      // Facial muscles (additive on top of authored motion values)
      if (p.smileL) c.addParameterValueById('ParamEyeLSmile', p.smileL);
      if (p.smileR) c.addParameterValueById('ParamEyeRSmile', p.smileR);
      if (p.cheek) c.addParameterValueById('ParamCheek', p.cheek);
      if (p.mouthForm) c.addParameterValueById('ParamMouthForm', p.mouthForm);
      if (p.browUpL) c.addParameterValueById('ParamBrowLY', p.browUpL);
      if (p.browUpR) c.addParameterValueById('ParamBrowRY', p.browUpR);
      // Brow angle: inward-up concern (Cubism brow angle negative = worried).
      if (p.browInL) c.addParameterValueById('ParamBrowLAngle', -p.browInL);
      if (p.browInR) c.addParameterValueById('ParamBrowRAngle', -p.browInR);
      if (p.eyeOpen) {
        c.addParameterValueById('ParamEyeLOpen', p.eyeOpen);
        c.addParameterValueById('ParamEyeROpen', p.eyeOpen);
      }

      // Gaze offsets (applied after focus controller's values in the pipeline)
      if (Math.abs(p.glanceX) > 0.001) c.addParameterValueById('ParamEyeBallX', p.glanceX);
      if (Math.abs(p.glanceY) > 0.001) c.addParameterValueById('ParamEyeBallY', p.glanceY);

      // Head / body acting: steady tilt + gentle conversation sway
      const bounceWave = Math.sin(t * 2.05) * 0.65 + Math.sin(t * 3.35 + 0.7) * 0.35;
      const nodWave = Math.sin(t * 1.65 + 0.4);
      const headTilt = p.headTilt + Math.sin(t * 1.15 + 0.5) * (0.5 + live * 1.3);
      const headY = p.headY + bounceWave * (0.5 + p.bounce * 1.7);
      const bodyZ = p.bodyAngle + Math.sin(t * 0.8 + 1.3) * (0.35 + live * 1.0);
      if (Math.abs(headTilt) > 0.001) c.addParameterValueById('ParamAngleZ', headTilt);
      if (Math.abs(headY) > 0.001) c.addParameterValueById('ParamAngleY', headY);
      if (Math.abs(bodyZ) > 0.001) c.addParameterValueById('ParamBodyAngleZ', bodyZ);
      if (live > 0.05) c.addParameterValueById('ParamBodyAngleY', nodWave * (0.3 + live * 0.8));

      // Lip sync solely owns ParamMouthOpenY: while speaking it follows the
      // TTS RMS envelope; otherwise it is forced closed so authored Idle /
      // TapBody mouth-open curves can never make her mouth flap silently.
      const open = this.mode === 'speaking' || this.mouth > 0.004 ? clamp(0.04 + this.mouth * 0.96, 0, 1) : 0.0;
      c.setParameterValueById('ParamMouthOpenY', open);
      // Slight mouth-shape variation with volume so speech looks less robotic.
      try {
        c.addParameterValueById('ParamMouthForm', this.mode === 'speaking' ? 0.18 + this.mouth * 0.22 : 0);
      } catch {
        /* ignore optional param */
      }

      this.lastApplied = {
        smileL: p.smileL,
        smileR: p.smileR,
        cheek: p.cheek,
        mouthForm: p.mouthForm,
        browLift: p.browUpL,
        browAngle: p.browInL,
        glanceX: p.glanceX,
        glanceY: p.glanceY,
        headTilt,
        headY,
        bodyZ,
        mouthOpen: open,
        mouthEnergy: this.mouth,
      };
    } catch (err) {
      // Never break the render loop from an expression parameter error.
      if (!this._warnedApply) {
        this._warnedApply = true;
        console.warn('[avatar] expression apply failed:', err && err.message ? err.message : err);
      }
    }
  }

  getSnapshot() {
    let mouthParam;
    try {
      mouthParam = this.core?.getParameterValueById?.('ParamMouthOpenY') ?? null;
    } catch {
      mouthParam = null;
    }
    return {
      enabled: this.enabled,
      mode: this.mode,
      emotion: this.emotion,
      emotionIntensity: this.emotionIntensity,
      userEmotion: this.userEmotion,
      userEmotionIntensity: this.userEmotionIntensity,
      mouth: +Number(this.mouth || 0).toFixed(3),
      energy: +Number(this.energy || 0).toFixed(3),
      // Raw parameter store value (pixi restores this from the motion after
      // rendering) vs. the value our beforeModelUpdate hook actually rendered.
      mouthParam,
      mouthApplied: this.lastApplied ? +(Number(this.lastApplied.mouthOpen) || 0).toFixed(3) : null,
      applied: this.lastApplied,
      current: Object.fromEntries(Object.entries(this.current).map(([k, v]) => [k, +Number(v).toFixed(3)])),
    };
  }
}

export { EMOTION_PRESETS, ZERO_TARGET, BASE_REST };
