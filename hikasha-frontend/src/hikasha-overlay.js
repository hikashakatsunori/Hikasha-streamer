/**
 * Overlay-side Hikasha voice controller.
 *
 * Connects the always-on-top Live2D character to the main-process Hikasha
 * backend bridge:
 *   - renders the small call dock + speech captions inside the overlay
 *   - streams 16 kHz microphone PCM while a call is active (MicStreamer)
 *   - plays 24 kHz TTS PCM frames gaplessly (PcmPlayer)
 *   - drives AvatarReactions (lip sync, emotions, attentive/thinking poses)
 *
 * State machine notes:
 *   The backend emits state:listening after TTS *generation* finishes, which can
 *   be several seconds before queued audio finishes playing.  The overlay keeps
 *   the avatar in "speaking" mode while PcmPlayer.isPlaying() is true and only
 *   relaxes to listening once playback actually drains.
 */

import { MicStreamer, PcmPlayer, OUTPUT_RATE } from './voice-audio.js';

const CAPTION_HIDE_MS = 3600;

function safeText(el, text) {
  if (el) el.textContent = text == null ? '' : String(text);
}

export class HikashaOverlayController {
  constructor({ bridge = window.hikashaOverlay, overlay = window.overlay } = {}) {
    this.bridge = bridge || null;
    this.overlay = overlay || null;
    this.dom = {};
    this.state = null;
    this.backendState = 'idle';
    this.appliedAvatarMode = 'idle';
    this.avatar = null;
    this.player = new PcmPlayer({ sampleRate: OUTPUT_RATE });
    this.mic = new MicStreamer({
      onChunk: (buf) => {
        try {
          this.bridge?.sendMicPcm?.(buf);
        } catch {
          /* ignore transient IPC errors */
        }
      },
      onLevel: (rms) => {
        this._micLevel = rms;
      },
      onEnded: () => {
        // Device unplugged / track ended unexpectedly.
        if (this.state && this.state.callActive) {
          this.bridge?.reportMicError?.('The microphone stopped unexpectedly. Check your device and start the call again.');
        }
      },
      onFallback: (message) => {
        this._showErrorCaption(message);
        this.refreshAudioDevices(false).catch(() => {});
      },
    });
    this._micStarting = false;
    this._micDeviceApplied = null;
    this._speakerDeviceApplied = null;
    this._lastDevices = { inputs: [], outputs: [] };
    this._deviceChangeTimer = null;
    this._captionHideTimer = null;
    this._caption = { speaker: '', text: '', kind: '' };
    this._captionTurnId = null;
    this._captionShownAt = 0;
    this._lastAssistantTurnId = null;
    this._lastAssistantText = '';
    this._streamedReply = '';
    this._lastDockKey = '';
    this._vadProb = 0;
    this._unsubs = [];
    this._debugEvents = [];
    this._started = false;
    this._lastModeChecked = '';
  }

  init() {
    if (this._started) return;
    this._started = true;
    this.dom = {
      dock: document.getElementById('ai-dock'),
      talkBtn: document.getElementById('btn-talk'),
      talkLabel: document.getElementById('talk-label'),
      muteBtn: document.getElementById('btn-talk-mute'),
      panelBtn: document.getElementById('btn-talk-panel'),
      caption: document.getElementById('ai-caption'),
      captionSpeaker: document.getElementById('ai-caption-speaker'),
      captionText: document.getElementById('ai-caption-text'),
    };

    this._bindDom();
    if (!this.bridge) {
      console.warn('[hikasha-overlay] preload bridge missing');
      this._renderDock();
      return;
    }
    this._unsubs.push(this.bridge.onState((state) => this.applyState(state)));
    this._unsubs.push(this.bridge.onEvent((ev) => this.handleEvent(ev)));
    this._unsubs.push(
      this.bridge.onAudio((arrayBuffer) => {
        this.player
          .enqueue(arrayBuffer)
          .then(() => this._syncPlaybackGuard())
          .catch((err) => {
            console.warn('[hikasha-overlay] enqueue failed:', err);
          });
      }),
    );
    this._unsubs.push(
      this.bridge.onFlushAudio(() => {
        const hadAssistantCaption = this._caption.kind === 'assistant';
        this._flushPlayback();
        if (hadAssistantCaption) this._hideCaptionNow();
      }),
    );
    if (typeof this.bridge.onRefreshAudioDevices === 'function') {
      this._unsubs.push(this.bridge.onRefreshAudioDevices(() => this.refreshAudioDevices(true)));
    }
    if (navigator.mediaDevices && typeof navigator.mediaDevices.addEventListener === 'function') {
      this._onDeviceChange = () => {
        if (this._deviceChangeTimer) clearTimeout(this._deviceChangeTimer);
        this._deviceChangeTimer = setTimeout(() => {
          this._deviceChangeTimer = null;
          this.refreshAudioDevices(false).catch(() => {});
        }, 350);
      };
      navigator.mediaDevices.addEventListener('devicechange', this._onDeviceChange);
    }
    // Initial snapshot (the state event subscription is already attached).
    this.bridge
      .getState()
      .then((s) => this.applyState(s))
      .catch((err) => console.warn('[hikasha-overlay] getState failed:', err));
    // Enumerate audio hardware early; labels become available after the first
    // mic permission grant (call start / explicit refresh).
    this.refreshAudioDevices(false).catch(() => {});
    this._renderDock();
  }

  _normalizeDeviceList(list) {
    const pick = (kind, prefix) => {
      const raw = (Array.isArray(list) ? list : []).filter((d) => d && d.kind === kind);
      // Chromium lists pseudo entries "default"/"communications" that duplicate
      // real hardware; the UI offers its own "System default" entry instead.
      const real = raw.filter((d) => d.deviceId && d.deviceId !== 'default' && d.deviceId !== 'communications');
      const seen = new Set();
      const out = [];
      for (const d of real) {
        if (seen.has(d.deviceId)) continue;
        seen.add(d.deviceId);
        const label = String(d.label || '').trim() || `${prefix} ${out.length + 1}`;
        out.push({ id: d.deviceId, label: label.slice(0, 160) });
      }
      out.sort((a, b) => a.label.localeCompare(b.label));
      return out;
    };
    return { inputs: pick('audioinput', 'Microphone'), outputs: pick('audiooutput', 'Speaker') };
  }

  async refreshAudioDevices(forceLabels = false) {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.enumerateDevices !== 'function') return;
    try {
      let list = await navigator.mediaDevices.enumerateDevices();
      const audio = list.filter((d) => d && (d.kind === 'audioinput' || d.kind === 'audiooutput'));
      const unlabeled = audio.length === 0 || audio.some((d) => !d.label);
      if (forceLabels && unlabeled && !this.mic.running && !this._micStarting) {
        // Device names are hidden until mic permission is granted at least once.
        // A brief permission probe (track stopped immediately) unlocks labels
        // when the user explicitly refreshes from the call panel.
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
          try {
            list = await navigator.mediaDevices.enumerateDevices();
          } finally {
            stream.getTracks().forEach((t) => t.stop());
          }
        } catch (err) {
          console.warn('[devices] permission probe failed:', err && err.message ? err.message : err);
        }
      }
      const norm = this._normalizeDeviceList(list);
      this._lastDevices = norm;
      try {
        this.bridge?.reportAudioDevices?.(norm);
      } catch {
        /* ignore */
      }
    } catch (err) {
      console.warn('[devices] enumerate failed:', err && err.message ? err.message : err);
    }
  }

  _syncDevices(prev, next) {
    // Speaker routing (TTS + streams played by PcmPlayer's AudioContext).
    const speakerId = String(next.speakerDeviceId ?? next.settings?.speakerDeviceId ?? '').trim();
    if (speakerId !== this._speakerDeviceApplied) {
      this._speakerDeviceApplied = speakerId;
      this.player
        .setSinkId(speakerId)
        .then((res) => {
          if (res && res.ok === false && speakerId) {
            this._showErrorCaption('Could not switch speaker — using the system default output.');
          }
        })
        .catch(() => {});
    }
    // Microphone selection. Changing it while a call is active restarts
    // capture on the newly selected device (handled below by _syncAudioAndMic).
    const micId = String(next.micDeviceId ?? next.settings?.micDeviceId ?? '').trim();
    if (micId !== this._micDeviceApplied) {
      this._micDeviceApplied = micId;
      this.mic.setDevice(micId);
      if (this.mic.running) {
        this.mic.stop();
        this._vadProb = 0;
        this._micStarting = false;
      }
    }
  }

  _bindDom() {
    const { talkBtn, muteBtn, panelBtn } = this.dom;
    talkBtn?.addEventListener('click', async (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (!this.bridge) return;
      if (!this.state || !this.state.backend || !this.state.backend.ready) {
        // Not ready: open the companion panel so the user can see the status.
        try {
          await this.overlay?.toggleHikasha?.();
        } catch {
          /* ignore */
        }
        return;
      }
      if (this.state.callActive) {
        await this.bridge.endCall();
      } else {
        // Unlock audio playback in the same user gesture that starts the call.
        try {
          await this.player.resume();
        } catch {
          /* ignore */
        }
        const res = await this.bridge.startCall();
        if (res && res.ok === false) this._showErrorCaption(res.error || 'Could not start the call');
      }
    });
    muteBtn?.addEventListener('click', async (e) => {
      e.preventDefault();
      e.stopPropagation();
      await this.bridge?.toggleMuted?.();
    });
    panelBtn?.addEventListener('click', async (e) => {
      e.preventDefault();
      e.stopPropagation();
      await this.overlay?.toggleHikasha?.();
    });
    for (const btn of [talkBtn, muteBtn, panelBtn]) {
      if (!btn) continue;
      btn.addEventListener('pointerdown', (e) => e.stopPropagation());
      btn.addEventListener('contextmenu', (e) => e.stopPropagation());
    }
  }

  setAvatar(avatar) {
    this.avatar = avatar || null;
    if (this.avatar) {
      this.avatar.setPlayer(this.player);
      if (this.state) this.avatar.setConnected(Boolean(this.state.connected));
      if (this.backendState) this.avatar.setMode(this._desiredAvatarMode());
    }
  }

  onPoke() {
    if (this.avatar) this.avatar.onPoke();
  }

  applyState(next) {
    if (!next || typeof next !== 'object') return;
    const prev = this.state;
    this.state = next;
    this._syncDevices(prev, next);
    this._renderDock();
    this._syncAudioAndMic();
    if (this.avatar) {
      this.avatar.setConnected(Boolean(next.connected));
      if (prev && prev.connected && !next.connected) {
        // Socket dropped: stop lip sync and clear stale caption state.
        this.player.flush();
        this.backendState = 'idle';
      }
    }
    if (prev && prev.captions !== next.captions && next.captions === false) {
      this._hideCaptionNow();
    }
    this._syncPlaybackGuard();
  }

  _syncAudioAndMic() {
    const st = this.state;
    if (!st) return;
    const shouldRun = Boolean(st.connected && st.callActive);
    this.mic.setMuted(Boolean(st.muted));
    if (shouldRun) {
      this.player.resume().catch(() => {});
      if (!this.mic.running && !this._micStarting) {
        this._micStarting = true;
        this.mic
          .start()
          .then(() => {
            this._micStarting = false;
            // Call may have ended while permission/device was pending.
            const cur = this.state;
            if (!cur || !cur.connected || !cur.callActive) {
              this.mic.stop();
            } else {
              // Permission is now granted: refresh labels/device list for the UI.
              this._syncPlaybackGuard();
              this.refreshAudioDevices(false).catch(() => {});
            }
          })
          .catch((err) => {
            this._micStarting = false;
            const msg = err && err.message ? err.message : 'Could not access the microphone.';
            this._showErrorCaption(msg);
            this.bridge?.reportMicError?.(msg);
          });
      }
    } else if (this.mic.running) {
      this.mic.stop();
      this._vadProb = 0;
    }
    this._syncPlaybackGuard();
  }

  _isPlaying() {
    try {
      return this.player.isPlaying();
    } catch {
      return false;
    }
  }

  _desiredAvatarMode() {
    const st = this.state;
    const backend = this.backendState;
    const playing = this._isPlaying();
    if (!st || !st.backend || !st.backend.ready) return 'idle';
    if (!st.connected) return 'idle';
    if (backend === 'speaking') return 'speaking';
    if (backend === 'thinking') return 'thinking';
    if (backend === 'user_speaking') return 'user_speaking';
    if (backend === 'listening') {
      if (playing) return 'speaking';
      return st.callActive ? 'listening' : 'idle';
    }
    if (playing) return 'speaking';
    return st.callActive ? 'listening' : 'idle';
  }

  /**
   * Echo guard: while Hikasha is generating/speaking or local TTS playback
   * is still audible, feed the mic through a stricter high-confidence gate
   * so speaker echo/room noise cannot trigger false VAD turns or cut audio.
   * Called on events/audio enqueue as well as each frame so there is no
   * window where playback is audible while the mic stays unguarded.
   */
  _syncPlaybackGuard() {
    try {
      const guard = this.backendState === 'speaking' || this._isPlaying();
      const allowBargeIn = Boolean(this.state && this.state.bargeIn === true);
      if (this.mic.playbackGuard !== guard || this.mic.bargeInEnabled !== allowBargeIn) {
        this.mic.setPlaybackGuard(guard, allowBargeIn);
      }
    } catch {
      /* ignore */
    }
  }

  update(dt) {
    this._syncPlaybackGuard();
    // Keep the avatar in "speaking" while TTS audio is still audible even if the
    // backend already finished generation and emitted state:listening.
    if (this.avatar) {
      const mode = this._desiredAvatarMode();
      if (mode !== this.appliedAvatarMode) {
        this.appliedAvatarMode = mode;
        this.avatar.setMode(mode);
        this._renderDock();
      }
      this.avatar.update(dt);
    } else if (this._lastModeChecked !== this._desiredAvatarMode()) {
      this._lastModeChecked = this._desiredAvatarMode();
      this._renderDock();
    }
    // Caption auto-hide once assistant playback is over.
    if (this._captionHideTimer === null && this._caption.text && this._caption.kind !== 'error') {
      const playing = this._isPlaying();
      const now = performance.now();
      const elapsed = now - this._captionShownAt;
      const holdMs = this._caption.kind === 'assistant' ? CAPTION_HIDE_MS + 800 : CAPTION_HIDE_MS;
      if (!playing && this.backendState !== 'thinking' && elapsed > holdMs) {
        this._hideCaptionNow();
      }
    }
  }

  /* -------------------------------------------------------------- events --- */

  handleEvent(ev) {
    if (!ev || !ev.type) return;
    this._debugEvents.push({ type: ev.type, t: Date.now(), state: ev.state || null });
    if (this._debugEvents.length > 80) this._debugEvents.shift();

    switch (ev.type) {
      case 'state': {
        const nextState = ev.state || 'listening';
        this.backendState = nextState;
        this._syncPlaybackGuard();
        if (nextState === 'user_speaking') {
          // Provisional VAD start. Do NOT cut local TTS playback here: brief
          // noise/echo can cause a VAD start that ends with an empty ASR
          // transcript. Playback stops only when a real new turn is confirmed
          // (tts_cancel / turn_cancelled / non-empty transcript / typed turn).
          if (this.avatar) {
            this.avatar.setUserEmotion('neutral', 0.2);
            this.avatar.setMode(this._desiredAvatarMode());
          }
        }
        if (nextState === 'thinking') {
          // Typed turns begin thinking immediately -> stop any old local TTS.
          // Voice turns only reach thinking after ASR confirmed real speech
          // (backend defers this state until non-empty ASR), so the transcript
          // handler already/flushes old playback; never cut audio on noise.
          const source = ev.source || '';
          if (source === 'text' && this._isPlaying()) {
            this._flushPlayback();
            if (this._caption.kind === 'assistant') this._hideCaptionNow();
          }
          // Keep the user's transcript caption visible while Hikasha thinks.
          if (this._caption.kind !== 'user') this._scheduleCaptionHide(900);
        }
        if (nextState === 'speaking' && this._lastAssistantText && this._caption.kind !== 'assistant') {
          this._showCaption('assistant', this._lastAssistantText, this._lastAssistantTurnId);
        }
        if (nextState === 'listening') {
          this._scheduleCaptionHide(CAPTION_HIDE_MS);
        }
        this._renderDock();
        break;
      }
      case 'local_user': {
        if (typeof ev.text === 'string' && ev.text.trim()) {
          this._showCaption('user', ev.text.trim());
        }
        break;
      }
      case 'transcript': {
        if (ev.source && ev.source !== 'voice') break;
        if (ev.final && !ev.empty && ev.text) {
          // Ignore late/duplicate transcript events for the turn already on
          // screen; only a fresh user turn takes the floor from old TTS.
          if (ev.turn_id && ev.turn_id === this._captionTurnId) break;
          // Confirmed real user speech: if Hikasha's old reply is still
          // draining locally, take the floor now.
          if (this._isPlaying()) {
            this._flushPlayback();
            if (this._caption.kind === 'assistant') this._hideCaptionNow();
          }
          this._showCaption('user', ev.text);
          if (this.avatar) {
            this.avatar.setUserEmotion(ev.user_emotion || 'neutral', Number(ev.user_emotion_intensity ?? 0.2));
          }
        }
        break;
      }
      case 'assistant_start': {
        this._captionTurnId = ev.turn_id || null;
        this._streamedReply = '';
        break;
      }
      case 'assistant_delta': {
        // Streaming reply: sentences arrive as the model completes them, TTS
        // begins immediately, and captions grow with the streamed text.
        if (ev.delta && (!ev.turn_id || this._captionTurnId === ev.turn_id || !this._captionTurnId)) {
          this._captionTurnId = ev.turn_id || this._captionTurnId;
          this._streamedReply = (this._streamedReply || '') + ev.delta;
          const text = this._streamedReply.trim();
          if (text) this._showCaption('assistant', text, ev.turn_id || null);
        }
        break;
      }
      case 'assistant_final': {
        const text = (ev.text || '').trim();
        this._streamedReply = text;
        this._lastAssistantText = text;
        this._lastAssistantTurnId = ev.turn_id || null;
        this._captionTurnId = ev.turn_id || null;
        if (this.avatar) {
          this.avatar.setEmotion(ev.emotion || 'neutral', Number(ev.emotion_intensity ?? 0.3));
        }
        if (text) this._showCaption('assistant', text, ev.turn_id);
        this._renderDock();
        break;
      }
      case 'tts_start': {
        this.player.resume().catch(() => {});
        this.backendState = 'speaking';
        this._renderDock();
        break;
      }
      case 'tts_end': {
        // Generation finished; queued audio may still be playing. Caption will
        // hide automatically after playback drains (update()).
        this._scheduleCaptionHide(CAPTION_HIDE_MS);
        break;
      }
      case 'tts_cancel': {
        this._flushPlayback();
        break;
      }
      case 'turn_cancelled': {
        const cancelledId = ev.turn_id || null;
        if (ev.reason === 'barge_in' || ev.reason === 'user_interrupt' || ev.reason === 'call_stopped' ||
            ev.reason === 'reset' || ev.reason === 'memory_clear' || ev.reason === 'commit') {
          this._flushPlayback();
          if (this.avatar) {
            this.avatar.setEmotion('neutral', 0.25, { triggerMotion: false });
            this.avatar.setMode(this._desiredAvatarMode());
          }
          if (this._caption.kind === 'assistant' && (!cancelledId || cancelledId === this._captionTurnId)) {
            this._hideCaptionNow();
          }
        }
        if (ev.reason === 'user_continued' || ev.reason === 'new_text') {
          // Provisional user transcript was replaced by a merged/new utterance.
          if (this._caption.kind === 'user') {
            const age = performance.now() - this._captionShownAt;
            if (ev.reason === 'user_continued') this._scheduleCaptionHide(1400);
            else if (age > 400) this._scheduleCaptionHide(900);
          }
        }
        if (ev.reason === 'call_stopped' || ev.reason === 'reset' || ev.reason === 'memory_clear') {
          this._lastAssistantText = '';
          this._streamedReply = '';
          this._lastAssistantTurnId = null;
        }
        break;
      }
      case 'reset_done':
      case 'memory_cleared': {
        this._flushPlayback();
        this._hideCaptionNow();
        this._lastAssistantText = '';
        this._streamedReply = '';
        this._lastAssistantTurnId = null;
        this.backendState = 'listening';
        this._renderDock();
        if (this.avatar) {
          this.avatar.setEmotion('neutral', 0.25, { triggerMotion: false });
          this.avatar.setMode(this._desiredAvatarMode());
        }
        break;
      }
      case 'vad': {
        const p = Number(ev.prob);
        if (Number.isFinite(p)) this._vadProb = Math.max(0, Math.min(1, p));
        break;
      }
      case 'error':
      case 'local_error': {
        const msg = ev.message || 'Something went wrong.';
        this._showErrorCaption(ev.code === 'mic_error' ? msg : msg);
        this._flushPlayback();
        break;
      }
      case 'ready':
      case 'started':
      case 'stopped':
      case 'interrupted':
      case 'metrics':
      case 'config_updated':
      case 'assistant_started':
      case 'commit_ack':
      case 'pong':
      default:
        break;
    }
  }

  _flushPlayback() {
    try {
      this.player.flush();
    } catch {
      /* ignore */
    }
    this._vadProb = 0;
    this._syncPlaybackGuard();
    if (this.avatar) this.avatar.setMode(this._desiredAvatarMode());
  }

  /* -------------------------------------------------------------- caption --- */

  _showCaption(kind, text, turnId = null) {
    const st = this.state;
    if (st && st.captions === false) return;
    const { caption, captionSpeaker, captionText } = this.dom;
    if (!caption) return;
    const speaker = kind === 'user' ? 'You' : kind === 'assistant' ? 'Hika' : 'Hika';
    if (turnId) this._captionTurnId = turnId;
    this._caption = { speaker, text, kind };
    this._captionShownAt = performance.now();
    if (this._captionHideTimer) {
      clearTimeout(this._captionHideTimer);
      this._captionHideTimer = null;
    }
    caption.classList.remove('hidden', 'user', 'assistant', 'error');
    caption.classList.add(kind === 'user' ? 'user' : kind === 'error' ? 'error' : 'assistant');
    safeText(captionSpeaker, speaker);
    safeText(captionText, text);
    caption.classList.add('visible');
  }

  _showErrorCaption(message) {
    const { caption, captionSpeaker, captionText } = this.dom;
    if (!caption) return;
    this._caption = { speaker: 'Hika', text: String(message), kind: 'error' };
    this._captionShownAt = performance.now();
    if (this._captionHideTimer) clearTimeout(this._captionHideTimer);
    this._captionHideTimer = setTimeout(() => this._hideCaptionNow(), 6500);
    caption.classList.remove('hidden', 'user', 'assistant');
    caption.classList.add('error', 'visible');
    safeText(captionSpeaker, 'Hika');
    safeText(captionText, String(message));
  }

  _scheduleCaptionHide(ms) {
    if (!this._caption.text || this._caption.kind === 'error') return;
    if (this._captionHideTimer) clearTimeout(this._captionHideTimer);
    this._captionHideTimer = setTimeout(() => {
      this._captionHideTimer = null;
      const playing = this._isPlaying();
      if (playing || this.backendState === 'speaking' || this.backendState === 'thinking') {
        // Defer while the assistant is still speaking or thinking.
        this._captionHideTimer = setTimeout(() => {
          this._captionHideTimer = null;
          this._hideCaptionNow();
        }, 700);
        return;
      }
      this._hideCaptionNow();
    }, Math.max(0, ms));
  }

  _hideCaptionNow() {
    if (this._captionHideTimer) {
      clearTimeout(this._captionHideTimer);
      this._captionHideTimer = null;
    }
    const { caption } = this.dom;
    if (caption) caption.classList.remove('visible');
    this._caption = { speaker: '', text: '', kind: '' };
  }

  /* ----------------------------------------------------------------- dock --- */

  _talkLabel() {
    const st = this.state;
    if (!st) return 'Connecting…';
    const b = st.backend || {};
    if (b.status === 'loading') return 'Backend loading…';
    if (b.status === 'offline' || b.status === 'error') return 'Backend offline';
    if (!b.ready) return 'Connecting…';
    if (!st.connected) return 'Connecting…';
    if (!st.callActive) return 'Call Hika';
    const mode = this._desiredAvatarMode();
    if (st.muted) return mode === 'speaking' ? 'Speaking… (muted)' : 'Muted';
    if (mode === 'speaking') return 'Hika is speaking…';
    if (mode === 'thinking') return 'Hika is thinking…';
    if (mode === 'user_speaking') return 'Hearing you…';
    if (mode === 'listening') return 'Listening…';
    return 'Connecting…';
  }

  _renderDock() {
    const { dock, talkBtn, talkLabel, muteBtn } = this.dom;
    if (!dock) return;
    const st = this.state;
    const b = st && st.backend ? st.backend : { status: 'connecting', ready: false };
    const mode = st ? this._desiredAvatarMode() : 'idle';
    const inCall = Boolean(st && st.callActive);
    const ready = Boolean(b.ready && st && st.connected);
    const muted = Boolean(st && st.muted);
    const captions = !st || st.captions !== false;
    const key = [b.status, ready, inCall, mode, muted, captions].join('|');
    if (key === this._lastDockKey) return;
    this._lastDockKey = key;

    dock.classList.toggle('backend-offline', b.status === 'offline' || b.status === 'error');
    dock.classList.toggle('backend-loading', b.status === 'loading' || b.status === 'connecting' || (b.ready && st && !st.connected));
    dock.classList.toggle('backend-ready', ready);
    dock.classList.toggle('in-call', inCall);
    dock.classList.toggle('is-muted', muted);
    dock.classList.toggle('captions-off', !captions);
    dock.classList.remove('state-listening', 'state-user_speaking', 'state-thinking', 'state-speaking', 'state-idle');
    dock.classList.add(`state-${ready ? mode : 'idle'}`);

    const label = this._talkLabel();
    safeText(talkLabel, label);
    if (talkBtn) {
      talkBtn.setAttribute('aria-label', inCall ? 'End Hika call' : 'Start call with Hika');
      talkBtn.setAttribute('title', ready ? (inCall ? 'End call' : 'Start voice call') : label);
      talkBtn.classList.toggle('active', Boolean(inCall));
      talkBtn.disabled = false;
    }
    if (muteBtn) {
      muteBtn.classList.toggle('hidden', !inCall);
      muteBtn.classList.toggle('muted', muted);
      muteBtn.setAttribute('aria-label', muted ? 'Unmute microphone' : 'Mute microphone');
      muteBtn.setAttribute('title', muted ? 'Unmute microphone' : 'Mute microphone');
    }
  }

  /* ---------------------------------------------------------------- debug --- */

  getDebug() {
    let playerSnap;
    try {
      playerSnap = this.player.snapshot();
    } catch {
      playerSnap = null;
    }
    return {
      state: this.state,
      backendState: this.backendState,
      avatarMode: this._desiredAvatarMode(),
      caption: { ...this._caption, visible: Boolean(this.dom.caption?.classList.contains('visible')) },
      dockLabel: this.dom.talkLabel ? this.dom.talkLabel.textContent : null,
      dockClasses: this.dom.dock ? Array.from(this.dom.dock.classList) : [],
      micRunning: Boolean(this.mic.running),
      micMuted: Boolean(this.mic.muted),
      micSampleRate: this.mic.sampleRate || null,
      micDeviceId: this.mic.deviceId || '',
      activeMicDeviceId: this.mic.activeDeviceId || '',
      micGate: {
        enabled: this.mic.gateEnabled !== false,
        open: Boolean(this.mic.voiceGate?.open),
        threshold: this.mic.voiceGate ? Number(this.mic.voiceGate.threshold().toFixed(4)) : null,
        noiseFloor: this.mic.voiceGate ? Number(this.mic.voiceGate.noiseFloor.toFixed(4)) : null,
        playbackGuard: Boolean(this.mic.playbackGuard),
        bargeOpen: Boolean(this.mic.bargeGate?.open),
        bargeThreshold: this.mic.bargeGate ? Number(this.mic.bargeGate.threshold().toFixed(4)) : null,
        bargeStats: this.mic.bargeGate ? { ...this.mic.bargeGate.stats } : null,
        ...(this.mic.voiceGate?.stats || {}),
      },
      speakerDeviceId: this.player.sinkDeviceId || '',
      audioDevices: this._lastDevices,
      player: playerSnap,
      avatar: this.avatar ? this.avatar.getSnapshot() : null,
      recentEvents: this._debugEvents.slice(-20),
      vadProb: this._vadProb,
    };
  }

  destroy() {
    for (const un of this._unsubs) {
      try {
        un && un();
      } catch {
        /* ignore */
      }
    }
    this._unsubs = [];
    try {
      this.mic.stop();
    } catch {
      /* ignore */
    }
    try {
      this.player.destroy();
    } catch {
      /* ignore */
    }
    this._started = false;
  }
}
