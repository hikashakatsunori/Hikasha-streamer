import './companion.css';
import {
  createIcons,
  Heart,
  RefreshCw,
  MessagesSquare,
  Settings2,
  Pin,
  Minus,
  X,
  PhoneCall,
  PhoneOff,
  Mic,
  MicOff,
  CircleStop,
  SendHorizontal,
  MessageCircleHeart,
  Sparkles,
  Volume2,
  Play,
  AudioLines,
  Wifi,
  Brain,
  Trash2,
  Info,
  Cpu,
} from 'lucide';

createIcons({
  icons: {
    Heart,
    RefreshCw,
    MessagesSquare,
    Settings2,
    Pin,
    Minus,
    X,
    PhoneCall,
    PhoneOff,
    Mic,
    MicOff,
    CircleStop,
    SendHorizontal,
    MessageCircleHeart,
    Sparkles,
    Volume2,
    Play,
    AudioLines,
    Wifi,
    Brain,
    Trash2,
    Info,
    Cpu,
  },
});

const api = window.hikasha || null;

/* ------------------------------------------------------------------ state --- */

const el = {};
const turns = new Map();
let currentState = null;
let currentConvState = 'listening';
let activeTurnId = null;
let pendingLocalKey = null;
let localTurnSeq = 0;
let noticeTimer = null;
let sheetOpen = false;
let memoryData = null;
let memoryLoading = false;
let memoryError = null;
let clearArmed = false;
let clearArmTimer = null;
let previewPlayer = null; // { ctx, source }
let previewBusy = false;
let previewToken = 0;
let voiceOptionsSig = '';
let deviceOptionsSig = '';
let modelsInfoSig = '';
let modelControlsSig = '';
let modelBusy = null; // { action, model } while a load/unload request is running
let backendUrlDirty = false;
let systemNoteEl = null;
let systemNoteTimer = null;
// Streaming TTS generates faster than realtime, so the backend reports
// state:listening while seconds of audio are still queued in the overlay's
// player. The companion estimates the playback window (first frame + audio
// duration from tts_end/metrics) so the card keeps showing "speaking".
let ttsEstimateUntil = 0;
let ttsEstimateTimer = null;
let ttsStartedAt = 0;

function $(id) {
  return document.getElementById(id);
}

function formatTime(sec) {
  const ms = Number.isFinite(sec) && sec > 0 ? sec * 1000 : Date.now();
  const d = new Date(ms);
  const h = String(d.getHours()).padStart(2, '0');
  const m = String(d.getMinutes()).padStart(2, '0');
  return `${h}:${m}`;
}

/* --------------------------------------------------------------- notices --- */

function showNotice(message, kind = 'error', ms = 7000) {
  if (!el.notice) return;
  el.notice.textContent = String(message || '');
  el.notice.className = 'notice' + (kind && kind !== 'error' ? ` ${kind}` : '');
  el.notice.hidden = false;
  if (noticeTimer) clearTimeout(noticeTimer);
  if (ms > 0) {
    noticeTimer = setTimeout(() => {
      noticeTimer = null;
      el.notice.hidden = true;
    }, ms);
  }
}

function hideNotice() {
  if (!el.notice) return;
  el.notice.hidden = true;
  if (noticeTimer) {
    clearTimeout(noticeTimer);
    noticeTimer = null;
  }
}

/* ------------------------------------------------------------ transcript --- */

function updateEmptyState() {
  if (!el.emptyState) return;
  const hasTurns = turns.size > 0 || Boolean(systemNoteEl);
  el.emptyState.classList.toggle('hidden', hasTurns);
}

function scrollToBottom(force = false) {
  if (!el.wrap) return;
  const nearBottom = force || el.wrap.scrollHeight - el.wrap.scrollTop - el.wrap.clientHeight < 110;
  if (nearBottom) {
    el.transcript.scrollTop = el.transcript.scrollHeight;
  }
}

function addSystemNote(text) {
  if (systemNoteTimer) {
    clearTimeout(systemNoteTimer);
    systemNoteTimer = null;
  }
  if (systemNoteEl) {
    systemNoteEl.remove();
    systemNoteEl = null;
  }
  const note = document.createElement('div');
  note.className = 'system-note';
  note.textContent = String(text || '');
  el.transcript.appendChild(note);
  systemNoteEl = note;
  updateEmptyState();
  scrollToBottom(true);
  systemNoteTimer = setTimeout(() => {
    systemNoteTimer = null;
    if (systemNoteEl === note) {
      note.remove();
      systemNoteEl = null;
      updateEmptyState();
    }
  }, 6500);
}

function newTurn(key) {
  const root = document.createElement('div');
  root.className = 'turn';
  root.dataset.key = key;

  // --- user message
  const userMsg = document.createElement('div');
  userMsg.className = 'msg user hidden';
  const userBubble = document.createElement('div');
  userBubble.className = 'bubble';
  const userText = document.createElement('div');
  userText.className = 'msg-text';
  userBubble.appendChild(userText);
  const userMeta = document.createElement('div');
  userMeta.className = 'msg-meta';
  const userMood = document.createElement('span');
  userMood.className = 'meta-chip mood';
  const userTime = document.createElement('span');
  userTime.className = 'meta-chip';
  userMeta.append(userMood, userTime);
  userMsg.append(userBubble, userMeta);

  // --- assistant message
  const asstMsg = document.createElement('div');
  asstMsg.className = 'msg assistant hidden';
  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.textContent = '\u2665';
  avatar.setAttribute('aria-hidden', 'true');
  const body = document.createElement('div');
  body.className = 'msg-body';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  const asstText = document.createElement('div');
  asstText.className = 'msg-text';
  const typing = document.createElement('span');
  typing.className = 'typing hidden';
  typing.setAttribute('aria-label', 'Sara is thinking');
  for (let i = 0; i < 3; i++) typing.appendChild(document.createElement('i'));
  bubble.append(asstText, typing);
  const thoughtBox = document.createElement('details');
  thoughtBox.className = 'thought-box hidden';
  const thoughtSummary = document.createElement('summary');
  thoughtSummary.textContent = 'Thought';
  const thoughtText = document.createElement('div');
  thoughtText.className = 'thought-text';
  thoughtBox.append(thoughtSummary, thoughtText);
  const asstMeta = document.createElement('div');
  asstMeta.className = 'msg-meta';
  const emotionChip = document.createElement('span');
  emotionChip.className = 'meta-chip mood';
  const sourceChip = document.createElement('span');
  sourceChip.className = 'meta-chip';
  const cancelledChip = document.createElement('span');
  cancelledChip.className = 'meta-chip cancelled';
  const timeChip = document.createElement('span');
  timeChip.className = 'meta-chip';
  asstMeta.append(emotionChip, cancelledChip, sourceChip, timeChip);
  body.append(bubble, thoughtBox, asstMeta);
  asstMsg.append(avatar, body);

  const errorEl = document.createElement('div');
  errorEl.className = 'msg-error hidden';

  root.append(userMsg, asstMsg, errorEl);
  el.transcript.appendChild(root);

  const turn = {
    key,
    userText: '',
    userFinal: false,
    source: '',
    userEmotion: null,
    assistantText: '',
    assistantStarted: false,
    assistantFinal: false,
    thinking: false,
    cancelled: null,
    emotion: null,
    thought: '',
    error: null,
    metrics: null,
    ts: Date.now() / 1000,
    els: {
      root,
      userMsg,
      userBubble,
      userText,
      userMood,
      userTime,
      asstMsg,
      bubble,
      asstText,
      typing,
      thoughtBox,
      thoughtText,
      emotionChip,
      sourceChip,
      cancelledChip,
      timeChip,
      errorEl,
    },
  };
  turns.set(key, turn);
  updateEmptyState();
  return turn;
}

function createTurn(key) {
  const existing = turns.get(key);
  if (existing) return existing;
  return newTurn(key);
}

const CANCEL_REASON_LABEL = {
  barge_in: 'interrupted',
  user_interrupt: 'stopped',
  new_text: 'cut off',
  call_stopped: 'call ended',
};

function renderTurn(turn) {
  if (!turn) return;
  const e = turn.els;
  // user bubble
  const showUser = Boolean(turn.userText);
  e.userMsg.classList.toggle('hidden', !showUser);
  e.userMsg.classList.toggle('provisional', showUser && !turn.userFinal);
  e.userText.textContent = turn.userText || '';
  const moodLabel =
    turn.userFinal && turn.userEmotion && turn.userEmotion !== 'neutral' ? `sounds ${turn.userEmotion}` : '';
  e.userMood.textContent = moodLabel;
  e.userTime.textContent = formatTime(turn.ts);

  // assistant bubble
  const hasAssistantText = Boolean(turn.assistantText);
  const thinkingDots =
    !turn.cancelled &&
    !hasAssistantText &&
    (turn.thinking || (turn.assistantStarted && !turn.assistantFinal));
  const showAssistant = hasAssistantText || thinkingDots;
  e.asstMsg.classList.toggle('hidden', !showAssistant);
  e.asstMsg.classList.toggle('cancelled', Boolean(turn.cancelled && hasAssistantText));
  e.asstText.textContent = turn.assistantText || '';
  e.typing.classList.toggle('hidden', !thinkingDots);
  const thought = (turn.thought || '').trim();
  e.thoughtBox.classList.toggle('hidden', !thought);
  if (thought) e.thoughtBox.open = true;
  e.thoughtText.textContent = thought;
  e.emotionChip.textContent =
    turn.emotion && turn.emotion !== 'neutral' && hasAssistantText ? turn.emotion : '';
  e.cancelledChip.textContent = turn.cancelled
    ? CANCEL_REASON_LABEL[turn.cancelled] || 'cancelled'
    : '';
  let sourceLabel = '';
  if (hasAssistantText) {
    if (turn.source === 'voice') sourceLabel = 'voice';
    else if (turn.source === 'text') sourceLabel = 'typed';
    // Display the perceived reply latency (from message/endpoint to first
    // audio) with a clear label so it is not mistaken for TTS speed; the raw
    // LLM generation time is kept in the tooltip.
    if (turn.metrics) {
      const firstAudio = Number(turn.metrics.pipeline_first_audio_ms);
      const llmMs = Number(turn.metrics.llm_ms);
      const audioMs = Number(turn.metrics.tts_audio_ms);
      if (Number.isFinite(firstAudio) && firstAudio > 0) {
        sourceLabel += ` · reply ${(firstAudio / 1000).toFixed(1)}s`;
        if (Number.isFinite(audioMs) && audioMs > 0) {
          sourceLabel += ` · audio ${(audioMs / 1000).toFixed(1)}s`;
        }
      } else if (Number.isFinite(llmMs) && llmMs > 0) {
        sourceLabel += ` · reply ${(llmMs / 1000).toFixed(1)}s`;
      }
      e.sourceChip.title = [
        Number.isFinite(llmMs) ? `model ${(llmMs / 1000).toFixed(2)}s` : '',
        turn.metrics.tts_first_frame_ms != null ? `TTS first frame ${Math.round(Number(turn.metrics.tts_first_frame_ms))} ms` : '',
        Number.isFinite(audioMs) ? `audio ${(audioMs / 1000).toFixed(2)}s` : '',
        turn.metrics.streaming_tts ? 'sentence-streamed to TTS' : '',
      ]
        .filter(Boolean)
        .join(' · ');
    } else {
      e.sourceChip.title = '';
    }
  } else {
    e.sourceChip.title = '';
  }
  e.sourceChip.textContent = sourceLabel;
  e.timeChip.textContent = hasAssistantText ? formatTime(turn.ts) : '';

  // error
  if (turn.error) {
    e.errorEl.textContent = turn.error;
    e.errorEl.classList.remove('hidden');
  } else {
    e.errorEl.classList.add('hidden');
  }
}

function deleteTurn(turn) {
  if (!turn) return;
  const key = turn.key;
  if (turns.get(key) === turn) turns.delete(key);
  if (pendingLocalKey === key) pendingLocalKey = null;
  if (activeTurnId === key) activeTurnId = null;
  try {
    turn.els.root.remove();
  } catch {
    /* already detached */
  }
  updateEmptyState();
}

function clearAllTurns() {
  for (const turn of Array.from(turns.values())) {
    try {
      turn.els.root.remove();
    } catch {
      /* ignore */
    }
  }
  turns.clear();
  pendingLocalKey = null;
  activeTurnId = null;
  if (systemNoteEl) {
    systemNoteEl.remove();
    systemNoteEl = null;
  }
  updateEmptyState();
}

/* ------------------------------------------------------------ call card --- */

function voiceDisplayName(st, id) {
  const list = (st && (st.voicesDetail || st.backend?.info?.voices)) || [];
  const found = list.find((v) => v && v.id === id);
  if (!found) return id || '';
  return (found.name || found.id || '').replace(/\s*\(your reference file\)\s*/i, '');
}

function isSpeakingEstimate() {
  return ttsEstimateUntil > Date.now();
}

function clearSpeakingEstimate() {
  ttsEstimateUntil = 0;
  ttsStartedAt = 0;
  if (ttsEstimateTimer) {
    clearTimeout(ttsEstimateTimer);
    ttsEstimateTimer = null;
  }
}

function setSpeakingEstimate(untilEpochMs) {
  if (ttsEstimateTimer) {
    clearTimeout(ttsEstimateTimer);
    ttsEstimateTimer = null;
  }
  const until = Number(untilEpochMs) || 0;
  if (until <= Date.now()) {
    ttsEstimateUntil = 0;
    updateCallUi();
    return;
  }
  ttsEstimateUntil = until;
  ttsEstimateTimer = setTimeout(() => {
    ttsEstimateTimer = null;
    ttsEstimateUntil = 0;
    updateCallUi();
  }, until - Date.now());
}

function deriveUiMode(st) {
  const b = (st && st.backend) || {};
  if (b.status === 'offline' || b.status === 'error') return 'offline';
  if (!b.ready || !st.connected) return 'loading';
  const speakingEst = isSpeakingEstimate();
  const speaking =
    currentConvState === 'speaking' ||
    (speakingEst && currentConvState !== 'thinking' && currentConvState !== 'user_speaking');
  if (st.callActive) {
    if (st.muted && currentConvState === 'listening' && !speaking) return 'muted';
    if (currentConvState === 'user_speaking') return 'user_speaking';
    if (currentConvState === 'thinking') return 'thinking';
    if (speaking) return 'speaking';
    return 'listening';
  }
  if (currentConvState === 'thinking') return 'thinking';
  if (speaking) return 'speaking';
  return 'idle';
}

function updateCallUi() {
  const st = currentState;
  if (!el.shell) return;
  if (!st) {
    el.callTitle.textContent = 'Connecting…';
    el.callSubtitle.textContent = 'Looking for the Sara backend.';
    return;
  }
  const b = st.backend || {};
  const mode = deriveUiMode(st);
  const inCall = Boolean(st.callActive);
  const ready = Boolean(b.ready);
  const offline = b.status === 'offline' || b.status === 'error';
  const loading = !ready && !offline;
  const speakingNow =
    currentConvState === 'speaking' ||
    (isSpeakingEstimate() && currentConvState !== 'thinking' && currentConvState !== 'user_speaking');

  // connection line
  let connText;
  let connCls;
  if (offline) {
    connText = 'Backend offline';
    connCls = 'offline';
  } else if (b.status === 'loading') {
    connText = 'Waking up…';
    connCls = 'loading';
  } else if (!b.ready) {
    connText = 'Connecting…';
    connCls = 'loading';
  } else if (!st.connected) {
    connText = 'Reconnecting…';
    connCls = 'loading';
  } else {
    const v = voiceDisplayName(st, st.voice);
    connText = v ? `Connected · ${v}` : 'Connected';
    connCls = 'ready';
  }
  el.connText.textContent = connText;
  el.connLine.className = connCls;
  el.connLine.title = b.error || b.url || '';

  // call card state
  el.callCard.classList.toggle('in-call', inCall);
  el.callCard.classList.toggle('is-muted', Boolean(st.muted));
  el.orb.dataset.mode = mode;

  let title = 'Ready when you are';
  let subtitle = 'Start a call and just talk — or type below.';
  if (offline) {
    title = 'Backend offline';
    subtitle = 'Start the Python backend (run.ps1 or scripts/start_backend.ps1), then press refresh.';
  } else if (loading) {
    title = b.status === 'loading' ? 'Waking Sara up…' : 'Connecting…';
    subtitle = 'Loading her brain, voice and ears — about a minute after a backend restart.';
  } else if (!st.connected) {
    title = 'Connecting…';
    subtitle = 'Reaching the conversation service — hang tight.';
  } else if (inCall) {
    if (currentConvState === 'user_speaking') {
      title = 'Listening to you…';
      subtitle = "Go ahead — I'm listening.";
    } else if (currentConvState === 'thinking') {
      title = 'Thinking…';
      subtitle = 'Give her a second to put a thought together.';
    } else if (speakingNow) {
      title = st.muted ? 'Sara is speaking… (muted)' : 'Sara is speaking…';
      subtitle = st.bargeIn
        ? 'Talk anytime to interrupt her, or press the stop button.'
        : 'Interruptions are off — press the stop button to cut in.';
    } else if (st.muted) {
      title = 'Microphone muted';
      subtitle = 'Unmute when you want to talk — she can still hear nothing from you.';
    } else {
      title = 'On call — listening…';
      subtitle = st.bargeIn
        ? "Speak naturally — she'll answer out loud when you pause."
        : "Speak naturally — she'll answer out loud when you pause.";
    }
  } else if (currentConvState === 'thinking') {
    title = 'Sara is thinking…';
    subtitle = 'Putting a thought together.';
  } else if (speakingNow) {
    title = 'Sara is replying…';
    subtitle = 'Her voice is on its way.';
  }
  el.callTitle.textContent = title;
  el.callSubtitle.textContent = subtitle;

  // emotion badge
  const emo = st.lastEmotion;
  if (emo && emo.emotion && emo.emotion !== 'neutral') {
    el.emotionBadge.hidden = false;
    el.emotionBadge.dataset.emotion = emo.emotion;
    el.emotionLabel.textContent = emo.emotion;
    const pct = Math.round(Math.max(0, Math.min(1, Number(emo.emotion_intensity) || 0.3)) * 100);
    el.emotionBadge.title = `Sara's mood: ${emo.emotion} (${pct}%)`;
  } else {
    el.emotionBadge.hidden = true;
    delete el.emotionBadge.dataset.emotion;
  }

  // buttons
  const callLabel = !ready ? (offline ? 'Offline' : 'Loading…') : inCall ? 'End call' : 'Start call';
  el.callLabel.textContent = callLabel;
  el.callBtn.disabled = !ready;
  el.callBtn.className = 'call-btn primary' + (inCall ? ' active' : '');
  el.callBtn.title = !ready
    ? offline
      ? 'The backend is offline'
      : 'The backend is still loading'
    : inCall
      ? 'End the voice call'
      : 'Start a voice call';

  el.muteBtn.disabled = !(inCall && st.connected);
  el.muteBtn.classList.toggle('active-muted', Boolean(st.muted));
  el.muteBtn.title = st.muted ? 'Unmute microphone' : 'Mute microphone';
  el.muteBtn.setAttribute('aria-label', st.muted ? 'Unmute microphone' : 'Mute microphone');
  el.muteBtn.setAttribute('aria-pressed', st.muted ? 'true' : 'false');

  el.interruptBtn.disabled = !(inCall && st.connected && (activeTurnId || speakingNow));

  // composer
  const canSend = Boolean(st.connected && el.input && el.input.value.trim());
  el.sendBtn.disabled = !canSend;
  el.input.placeholder = st.connected
    ? 'Message Sara…'
    : offline
      ? 'Backend offline — start it, then refresh'
      : loading || !st.connected
        ? 'Connecting to Sara…'
        : 'Message Sara…';

  // titlebar switches
  el.pinBtn.classList.toggle('active', Boolean(st.pinned));
  el.streamBtn.classList.toggle('active', Boolean(st.streamChatOpen));
  syncSettingsUi(st);
}

/* ------------------------------------------------------------- settings --- */

function syncSettingsUi(st) {
  if (!st) return;
  // voice select
  const details = Array.isArray(st.voicesDetail) && st.voicesDetail.length
    ? st.voicesDetail
    : Array.isArray(st.backend?.info?.voices)
      ? st.backend.info.voices
      : [];
  const selected = st.voice || st.defaultVoice || st.settings?.voice || '';
  const usable = details.filter((v) => v && v.quality !== 'error');
  const sig = JSON.stringify(usable.map((v) => [v.id, v.name || '', v.quality || ''])) + `|${selected}`;
  if (sig !== voiceOptionsSig) {
    voiceOptionsSig = sig;
    el.voiceSelect.textContent = '';
    if (!usable.length) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No voices available';
      el.voiceSelect.appendChild(opt);
    } else {
      for (const v of usable) {
        const opt = document.createElement('option');
        opt.value = v.id;
        opt.textContent = v.name || v.id;
        if (v.id === selected) opt.selected = true;
        el.voiceSelect.appendChild(opt);
      }
    }
    el.voiceSelect.disabled = !usable.length || !st.connected;
  } else {
    el.voiceSelect.disabled = !usable.length || !st.connected;
    if (selected && el.voiceSelect.value !== selected) el.voiceSelect.value = selected;
  }
  const chosen = usable.find((v) => v.id === selected) || usable[0] || null;
  if (chosen) {
    const bits = [];
    if (chosen.description) bits.push(chosen.description);
    if (chosen.duration_sec) bits.push(`${Number(chosen.duration_sec).toFixed(1)} s reference`);
    if (chosen.quality && chosen.quality !== 'ok') bits.push(`quality: ${chosen.quality}`);
    if (chosen.warning) bits.push(chosen.warning);
    el.voiceDesc.textContent = bits.join(' · ');
  } else {
    el.voiceDesc.textContent = 'No usable voice references were found on the backend.';
  }
  el.previewBtn.disabled = previewBlocked() || !usable.length || previewBusy;
  el.reloadVoicesBtn.disabled = !st.connected;

  // audio devices (quick pickers in call card + full card in settings)
  syncDeviceSelects(st);

  // toggles
  el.bargeToggle.checked = st.bargeIn === true;
  el.captionsToggle.checked = st.captions !== false;
  el.thinkingToggle.checked = st.thinking === true;

  // backend URL + info
  const url = st.settings?.backendUrl || st.backend?.url || '';
  if (!backendUrlDirty && document.activeElement !== el.backendUrl && el.backendUrl.value !== url) {
    el.backendUrl.value = url;
  }
  const b = st.backend || {};
  const statusText = b.ready
    ? st.connected
      ? `ready · session ${st.sessionId || '—'}`
      : 'ready · reconnecting socket…'
    : b.error
      ? `${b.status} · ${b.error}`
      : b.status || 'connecting';
  el.backendInfo.textContent = `${statusText} · ${b.url || url || ''}`;
  el.backendInfo.title = b.error || '';

  // models & precision
  renderModelControls(st);
  renderModelsInfo(b.info);
}

const MODEL_ROWS = [
  { id: 'llm', label: 'Brain', detail: 'Qwen3.5-4B base · Q4_K_M · GPU' },
  { id: 'tts', label: 'Voice', detail: 'VoXtream3 · int8 8-bit weights · GPU' },
  { id: 'asr', label: 'Speech recognition', detail: 'Audio8-ASR-0.1B · int8 weights · GPU' },
  { id: 'embeddings', label: 'Memory embeddings', detail: 'hs-embed-1 · CPU · idle auto-unload' },
];

function modelControlsBlocked(st) {
  // Only block while the backend is still loading or a model request is in
  // flight.  Model controls are local REST calls; the backend rejects active
  // turns with 409 and reports the reason in the notice.
  if (!st || !st.backend?.ready) return true;
  return Boolean(modelBusy);
}

function modelBlockedReason(st) {
  if (!st || !st.backend?.ready) return 'Backend is still loading';
  if (modelBusy) return 'Model operation in progress';
  return '';
}

function renderModelControls(st) {
  if (!el.modelControls) return;
  const info = st?.backend?.info;
  const models = info?.models || null;
  const blocked = modelControlsBlocked(st);
  const key = JSON.stringify([
    models
      ? MODEL_ROWS.map((r) => {
          const m = models[r.id] || {};
          return [r.id, Boolean(m.loaded), Boolean(m.idle_unloaded), Boolean(m.controllable), m.load_error || ''];
        })
      : null,
    blocked,
    modelBusy ? `${modelBusy.action}:${modelBusy.model}` : '',
  ]);
  if (key === modelControlsSig) return;
  modelControlsSig = key;
  el.modelControls.textContent = '';
  if (!models) {
    const line = document.createElement('div');
    line.className = 'hint';
    line.textContent = 'Waiting for backend info…';
    el.modelControls.appendChild(line);
    return;
  }
  for (const row of MODEL_ROWS) {
    const m = models[row.id] || {};
    const loaded = Boolean(m.loaded);
    const controls = m.controllable !== false;
    const wrap = document.createElement('div');
    wrap.className = 'model-row';

    const meta = document.createElement('div');
    meta.className = 'model-meta';
    const name = document.createElement('div');
    name.className = 'model-name';
    name.textContent = row.label;
    const status = document.createElement('div');
    let stateText = loaded
      ? 'Loaded'
      : row.id === 'embeddings' && m.idle_unloaded
        ? 'Idle — reloads on demand'
        : 'Unloaded';
    if (row.id === 'embeddings' && loaded && m.model_resident === false) stateText = 'Loaded — idle, model sleeping';
    if (modelBusy && modelBusy.model === row.id) {
      stateText = modelBusy.action === 'load' ? 'Loading…' : 'Unloading…';
    } else if (modelBusy && modelBusy.model === 'all') {
      stateText = `${loaded ? 'Loaded' : 'Unloaded'} — ${modelBusy.action === 'load' ? 'loading all…' : 'unloading all…'}`;
    }
    status.className = `model-status ${loaded ? 'loaded' : 'unloaded'}`;
    status.textContent = `${stateText} · ${row.detail}`;
    if (m.load_error) status.textContent += ` · ${m.load_error}`;
    meta.appendChild(name);
    meta.appendChild(status);
    wrap.appendChild(meta);

    if (controls) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `ghost-btn small ${loaded ? 'unload' : 'load'}`;
      btn.dataset.model = row.id;
      btn.dataset.action = loaded ? 'unload' : 'load';
      btn.disabled = blocked;
      btn.title = blocked ? modelBlockedReason(st) : loaded ? `Unload ${row.label} to free memory` : `Load ${row.label}`;
      btn.textContent = modelBusy && modelBusy.model === row.id ? 'Working…' : loaded ? 'Unload' : 'Load';
      wrap.appendChild(btn);
    }
    el.modelControls.appendChild(wrap);
  }
  // Bulk row
  const bulk = document.createElement('div');
  bulk.className = 'row';
  const unloadAll = document.createElement('button');
  unloadAll.type = 'button';
  unloadAll.className = 'ghost-btn small unload';
  unloadAll.dataset.model = 'all';
  unloadAll.dataset.action = 'unload';
  unloadAll.disabled = blocked || MODEL_ROWS.every((r) => !(models[r.id] && models[r.id].loaded));
  unloadAll.title = modelControlsBlocked(st) ? modelBlockedReason(st) : 'Unload all controllable models to free VRAM/RAM';
  unloadAll.textContent = 'Unload all';
  const loadAll = document.createElement('button');
  loadAll.type = 'button';
  loadAll.className = 'ghost-btn small load';
  loadAll.dataset.model = 'all';
  loadAll.dataset.action = 'load';
  loadAll.disabled = blocked || MODEL_ROWS.every((r) => Boolean(models[r.id] && models[r.id].loaded));
  loadAll.title = modelControlsBlocked(st) ? modelBlockedReason(st) : 'Load all controllable models';
  loadAll.textContent = 'Load all';
  bulk.appendChild(unloadAll);
  bulk.appendChild(loadAll);
  el.modelControls.appendChild(bulk);
}

function deviceOptions(devices, savedId, fallbackPrefix) {
  const list = Array.isArray(devices) ? devices : [];
  const seen = new Set();
  const opts = [{ id: '', label: 'System default' }];
  for (const d of list) {
    if (!d || !d.id || seen.has(d.id)) continue;
    seen.add(d.id);
    opts.push({ id: d.id, label: d.label || `${fallbackPrefix} ${opts.length}` });
  }
  if (savedId && !seen.has(savedId)) {
    opts.push({ id: savedId, label: 'Unavailable device (using default)' });
  }
  return opts;
}

function fillDeviceSelect(select, options, selectedId) {
  if (!select) return;
  select.textContent = '';
  for (const o of options) {
    const opt = document.createElement('option');
    opt.value = o.id;
    opt.textContent = o.label;
    if (o.id === selectedId) opt.selected = true;
    select.appendChild(opt);
  }
  select.value = options.some((o) => o.id === selectedId) ? selectedId : '';
}

function syncDeviceSelects(st) {
  const devs = st.audioDevices && typeof st.audioDevices === 'object' ? st.audioDevices : { inputs: [], outputs: [] };
  const inputs = Array.isArray(devs.inputs) ? devs.inputs : [];
  const outputs = Array.isArray(devs.outputs) ? devs.outputs : [];
  const micSaved = String(st.micDeviceId ?? st.settings?.micDeviceId ?? '');
  const speakerSaved = String(st.speakerDeviceId ?? st.settings?.speakerDeviceId ?? '');
  const sig = JSON.stringify([inputs, outputs, micSaved, speakerSaved]);
  if (sig === deviceOptionsSig) return;
  deviceOptionsSig = sig;
  const micOpts = deviceOptions(micSaved ? inputs.filter((d) => d.id) : inputs, micSaved, 'Microphone');
  const speakerOpts = deviceOptions(outputs, speakerSaved, 'Speaker');
  fillDeviceSelect(el.callMicSelect, micOpts, micSaved);
  fillDeviceSelect(el.settingsMicSelect, micOpts, micSaved);
  fillDeviceSelect(el.callSpeakerSelect, speakerOpts, speakerSaved);
  fillDeviceSelect(el.settingsSpeakerSelect, speakerOpts, speakerSaved);
  if (el.callMicSelect) {
    el.callMicSelect.title = inputs.length
      ? `${inputs.length} microphone${inputs.length === 1 ? '' : 's'} detected`
      : 'Using the system default microphone';
  }
  if (el.callSpeakerSelect) {
    el.callSpeakerSelect.title = outputs.length
      ? `${outputs.length} speaker${outputs.length === 1 ? '' : 's'} detected`
      : 'Using the system default speaker';
  }
}

function deviceLabelFor(st, kind, id) {
  if (!id) return kind === 'input' ? 'system default microphone' : 'system default speaker';
  const list = (st && st.audioDevices && (kind === 'input' ? st.audioDevices.inputs : st.audioDevices.outputs)) || [];
  const found = list.find((d) => d && d.id === id);
  return found && found.label ? found.label : 'selected device';
}

function addInfoLine(parent, label, value) {
  const line = document.createElement('div');
  const strong = document.createElement('b');
  strong.textContent = `${label}: `;
  line.appendChild(strong);
  line.appendChild(document.createTextNode(String(value || '—')));
  parent.appendChild(line);
}

function renderModelsInfo(info) {
  if (!info || !info.models) {
    if (modelsInfoSig !== 'none') {
      modelsInfoSig = 'none';
      el.modelsInfo.textContent = 'Waiting for backend info…';
    }
    return;
  }
  const key = JSON.stringify([info.models, info.protocol_version]);
  if (key === modelsInfoSig) return;
  modelsInfoSig = key;
  el.modelsInfo.textContent = '';
  const m = info.models;
  if (m.llm) addInfoLine(el.modelsInfo, 'Brain', `${m.llm.name} — ${m.llm.dtype || 'Q4_K_M'}`);
  if (m.asr) {
    addInfoLine(
      el.modelsInfo,
      'ASR',
      `${m.asr.name} — ${m.asr.dtype || 'int8 weight-only'}${
        m.asr.weight_bits ? ` (${m.asr.weight_bits}-bit weights)` : ''
      }${m.asr.device ? ` on ${m.asr.device}` : ''}`,
    );
  }
  if (m.tts) {
    addInfoLine(
      el.modelsInfo,
      'TTS',
      `${m.tts.name} — ${m.tts.dtype || 'bfloat16'}, ${m.tts.precision || '16-bit'}${
        m.tts.quantized === false ? ', not quantized' : ''
      }`,
    );
  }
  if (m.vad) {
    addInfoLine(
      el.modelsInfo,
      'VAD',
      `${m.vad.name} — ${String(m.vad.device || 'cpu').toUpperCase()}-only, loaded once at startup and shared across sessions`,
    );
  }
  addInfoLine(el.modelsInfo, 'Audio', 'mic 16 kHz mono s16le → voice 24 kHz mono s16le');
}

/* --------------------------------------------------------------- memory --- */

async function loadMemory(force = false) {
  if (!api || memoryLoading) return;
  if (!currentState || !currentState.backend?.ready) {
    memoryData = null;
    memoryError = 'The backend is not ready yet.';
    renderMemory();
    return;
  }
  if (memoryData && !force && sheetOpen) {
    // Already loaded; keep showing cache but refresh quietly in background.
  }
  memoryLoading = true;
  memoryError = null;
  renderMemory();
  try {
    const res = await api.getMemory(25);
    if (res && res.ok) {
      memoryData = res.memory;
      memoryError = null;
    } else {
      memoryError = (res && res.error) || 'Could not load memory.';
    }
  } catch (err) {
    memoryError = (err && err.message) || 'Could not load memory.';
  } finally {
    memoryLoading = false;
    renderMemory();
  }
}

function renderMemory() {
  if (!el.memorySummary) return;
  if (memoryLoading && !memoryData) {
    el.memorySummary.textContent = 'Reading her memories…';
  } else if (memoryError) {
    el.memorySummary.textContent = memoryError;
  } else if (!memoryData) {
    el.memorySummary.textContent = 'Open this panel when the backend is connected to inspect memory.';
  } else if (memoryData.enabled === false) {
    el.memorySummary.textContent = 'Persistent memory is disabled on the backend.';
  } else {
    const facts = Number(memoryData.facts || 0);
    const eps = Number(memoryData.episodes || 0);
    const emb = memoryData.embedding && typeof memoryData.embedding === 'object' ? memoryData.embedding : null;
    const svc = emb && emb.service && typeof emb.service === 'object' ? emb.service : null;
    let semanticNote = '';
    if (emb && svc) {
      if (svc.loaded) {
        const active = Number(emb.facts_active || 0);
        const current = Number(emb.facts_embedded_current || 0);
        semanticNote = ` · Semantic memory: ${svc.model_id || 'hs-embed-1'} (${String(
          svc.execution_provider || 'CPU',
        ).replace('ExecutionProvider', '')}, ${emb.dimension || svc.dimension || 384}-dim) · ${current}/${active} facts indexed`;
      } else {
        semanticNote = ' · Semantic memory unavailable — using keyword recall fallback';
      }
    }
    el.memorySummary.textContent = `${facts} fact${facts === 1 ? '' : 's'} saved on this PC · ${eps} recent conversation${
      eps === 1 ? '' : 's'
    } kept in memory only (transcripts are never written to disk; cleared on backend restart)${semanticNote}`;
  }

  // facts
  el.memoryFacts.textContent = '';
  const facts = (memoryData && Array.isArray(memoryData.facts_detail) && memoryData.facts_detail) || [];
  if (!facts.length) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = memoryData ? "Nothing yet — she'll remember details as you talk." : 'No facts to show.';
    el.memoryFacts.appendChild(li);
  } else {
    for (const f of facts) {
      const li = document.createElement('li');
      const head = document.createElement('div');
      head.className = 'fact-head';
      const embTag = f.has_embedding ? ' · semantic' : '';
      const catLabel = f.category === 'topic' ? 'conversation topic' : f.category || f.key || 'fact';
      head.textContent = `${catLabel}${embTag}`;
      const body = document.createElement('div');
      body.textContent = f.text || `${f.key}: ${f.value}`;
      li.append(head, body);
      if (f.updated_at) li.title = `Updated ${new Date(f.updated_at * 1000).toLocaleString()}`;
      el.memoryFacts.appendChild(li);
    }
  }

  // episodes
  el.memoryEpisodes.textContent = '';
  const eps = (memoryData && Array.isArray(memoryData.recent_episodes) && memoryData.recent_episodes) || [];
  if (!eps.length) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = memoryData ? 'No past conversations saved yet.' : 'No conversations to show.';
    el.memoryEpisodes.appendChild(li);
  } else {
    for (const ep of eps) {
      const li = document.createElement('li');
      li.title = `Session ${ep.session_id || ''} · ${formatTime(ep.ts)}`;
      const q = document.createElement('div');
      q.className = 'ep-q';
      q.textContent = `You: ${ep.user_text || ''}`;
      const a = document.createElement('div');
      a.className = 'ep-a';
      a.textContent = `Sara: ${ep.assistant_text || ''}`;
      li.append(q, a);
      el.memoryEpisodes.appendChild(li);
    }
  }

  const ready = Boolean(currentState && currentState.backend?.ready);
  el.clearMemoryBtn.disabled = !ready || memoryLoading;
  el.memoryRefreshBtn.disabled = !ready || memoryLoading;
}

function disarmClear() {
  clearArmed = false;
  if (clearArmTimer) {
    clearTimeout(clearArmTimer);
    clearArmTimer = null;
  }
  if (el.clearMemoryBtn) {
    el.clearMemoryBtn.classList.remove('armed');
    el.clearMemoryLabel.textContent = 'Forget everything & clear chat';
  }
}

async function onClearMemoryClick() {
  if (!api || !currentState?.backend?.ready) return;
  if (!clearArmed) {
    clearArmed = true;
    el.clearMemoryBtn.classList.add('armed');
    el.clearMemoryLabel.textContent = 'Click again to confirm — erase all memories';
    clearArmTimer = setTimeout(() => disarmClear(), 4000);
    return;
  }
  disarmClear();
  el.clearMemoryBtn.disabled = true;
  const res = await api.clearMemory();
  el.clearMemoryBtn.disabled = false;
  if (!res || !res.ok) {
    showNotice((res && res.error) || 'Could not clear memory.');
    return;
  }
  clearAllTurns();
  addSystemNote('Memory cleared - learned facts and chat history were erased.');
  await loadMemory(true);
  // Core identity/self facts are re-seeded asynchronously right after the
  // wipe; refresh once more so embedding coverage shows the indexed count.
  setTimeout(() => {
    loadMemory(true);
  }, 1500);
  showNotice('All memories and chat history were cleared.', 'ok', 4000);
}

/* ---------------------------------------------------------------- sheet --- */

function openSheet() {
  if (!el.sheet) return;
  sheetOpen = true;
  el.sheet.hidden = false;
  if (api) api.getInfo().catch(() => {});
  loadMemory(true);
}

function closeSheet() {
  if (!el.sheet) return;
  sheetOpen = false;
  el.sheet.hidden = true;
  disarmClear();
  el.input?.focus();
}

/* ------------------------------------------------------------- preview --- */

// Preview audio is its own component: it must never overlap call audio or bleed
// into the microphone. It is disabled during calls / assistant turns and is
// cancelled immediately when a call or TTS turn takes the floor.
function previewBlocked() {
  const st = currentState;
  if (!st || !st.connected || st.callActive === true) return true;
  if (currentConvState === 'thinking' || currentConvState === 'speaking') return true;
  if (isSpeakingEstimate()) return true;
  return false;
}

function resetPreviewUi() {
  if (el.previewLabel) el.previewLabel.textContent = 'Preview voice';
  if (el.previewStatus) el.previewStatus.textContent = '';
  if (el.previewBtn) el.previewBtn.disabled = previewBlocked();
}

function stopPreview() {
  previewToken += 1;
  if (!previewPlayer) return;
  const player = previewPlayer;
  previewPlayer = null;
  try {
    player.source.onended = null;
    player.source.stop();
  } catch {
    /* not started */
  }
  try {
    player.ctx.close();
  } catch {
    /* ignore */
  }
}

/** Stop playing preview audio and discard any in-flight preview request. */
function cancelPreview() {
  const hadPreview = Boolean(previewPlayer || previewBusy);
  stopPreview();
  previewBusy = false;
  if (hadPreview) resetPreviewUi();
}

async function onPreviewClick() {
  if (!api || previewBusy) return;
  if (previewPlayer) {
    cancelPreview();
    return;
  }
  if (previewBlocked()) return;
  const token = ++previewToken;
  previewBusy = true;
  el.previewBtn.disabled = true;
  el.previewLabel.textContent = 'Generating...';
  el.previewStatus.textContent = '';
  const voiceId = el.voiceSelect.value || currentState?.voice || '';
  try {
    const res = await api.previewVoice("Hey, I'm Sara. It's really good to hear your voice.", voiceId);
    if (token !== previewToken || previewBlocked()) return;
    if (!res || !res.ok) {
      showNotice((res && res.error) || 'Voice preview failed.');
      return;
    }
    const bytes = res.audio;
    if (!bytes || !bytes.byteLength) {
      showNotice('Voice preview returned no audio.');
      return;
    }
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtor();
    const wantedSink = String(currentState?.speakerDeviceId ?? currentState?.settings?.speakerDeviceId ?? '');
    if (wantedSink && typeof ctx.setSinkId === 'function') {
      try {
        await ctx.setSinkId(wantedSink);
      } catch (err) {
        console.warn('[companion] preview setSinkId failed, using default:', err && err.message ? err.message : err);
        try {
          await ctx.setSinkId('');
        } catch {
          /* ignore */
        }
      }
    }
    if (token !== previewToken || previewBlocked()) {
      try {
        await ctx.close();
      } catch {
        /* ignore */
      }
      return;
    }
    const buffer = await ctx.decodeAudioData(bytes.slice(0));
    if (token !== previewToken || previewBlocked()) {
      try {
        await ctx.close();
      } catch {
        /* ignore */
      }
      return;
    }
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    previewPlayer = { ctx, source };
    el.previewLabel.textContent = 'Stop preview';
    el.previewStatus.textContent = `Playing ${voiceDisplayName(currentState, voiceId) || 'voice'}\u2026`;
    source.onended = () => {
      if (previewPlayer && previewPlayer.source === source) {
        stopPreview();
        previewBusy = false;
        resetPreviewUi();
      }
    };
    source.start();
    return;
  } catch (err) {
    if (token === previewToken) showNotice((err && err.message) || 'Voice preview failed.');
  } finally {
    if (token === previewToken) {
      previewBusy = false;
      if (!previewPlayer) resetPreviewUi();
    }
  }
}

/* ------------------------------------------------------------ WS events --- */

function handleStateEvent(ev) {
  if (!ev || !ev.state) return;
  const prev = currentConvState;
  currentConvState = ev.state;
  if (ev.state === 'thinking' || ev.state === 'speaking') cancelPreview();
  if (ev.state === 'user_speaking' || ev.state === 'thinking') {
    // A new user turn takes the floor — any remaining local playback estimate
    // is over (the overlay flushes its queue on the same transition).
    if (prev !== ev.state) clearSpeakingEstimate();
  }
  if (ev.state === 'thinking' && ev.turn_id) {
    let turn = null;
    if (ev.source === 'text' && pendingLocalKey) {
      const local = turns.get(pendingLocalKey);
      pendingLocalKey = null;
      if (local) {
        turns.delete(local.key);
        local.key = ev.turn_id;
        local.source = 'text';
        local.userFinal = true;
        local.els.root.dataset.key = ev.turn_id;
        turns.set(ev.turn_id, local);
        turn = local;
      }
    }
    if (!turn) turn = turns.get(ev.turn_id) || createTurn(ev.turn_id);
    if (!turn.source) turn.source = ev.source || 'voice';
    turn.thinking = true;
    activeTurnId = ev.turn_id;
    renderTurn(turn);
    scrollToBottom();
  } else if (ev.state === 'speaking' && ev.turn_id) {
    const turn = turns.get(ev.turn_id) || createTurn(ev.turn_id);
    turn.thinking = false;
    if (!turn.source) turn.source = 'voice';
    activeTurnId = ev.turn_id;
    renderTurn(turn);
  } else if (ev.state === 'listening' || ev.state === 'user_speaking') {
    // Nothing is being generated anymore. Any turn still flagged as thinking
    // must be stale (ASR returned nothing, or an error path reset the state).
    if (prev === 'thinking' || prev === 'speaking' || activeTurnId) {
      for (const turn of Array.from(turns.values())) {
        if (turn.thinking) {
          turn.thinking = false;
          if (!turn.userText && !turn.assistantText) deleteTurn(turn);
          else renderTurn(turn);
        }
      }
    }
    if (ev.state === 'listening') activeTurnId = null;
  }
  updateCallUi();
}

function handleEvent(ev) {
  if (!ev || !ev.type) return;
  switch (ev.type) {
    case 'ready':
      currentConvState = 'listening';
      updateCallUi();
      break;
    case 'state':
      handleStateEvent(ev);
      break;
    case 'started':
    case 'config_updated':
      break;
    case 'local_user': {
      const key = ev.local_id || `local-${++localTurnSeq}`;
      const turn = createTurn(key);
      turn.userText = ev.text || '';
      turn.userFinal = true;
      turn.source = 'text';
      turn.ts = ev.ts || Date.now() / 1000;
      pendingLocalKey = key;
      renderTurn(turn);
      scrollToBottom(true);
      updateCallUi();
      break;
    }
    case 'transcript': {
      const id = ev.turn_id || `voice-${Date.now()}`;
      const turn = createTurn(id);
      if (ev.final) {
        if (ev.empty) {
          deleteTurn(turn);
          if (currentState && currentState.callActive) {
            addSystemNote("Didn't catch that — try saying it again.");
          }
          break;
        }
        turn.userText = ev.text || '';
        turn.userFinal = true;
        turn.source = ev.source || 'voice';
        turn.userEmotion = ev.user_emotion || null;
        turn.ts = Date.now() / 1000;
        renderTurn(turn);
        scrollToBottom();
      } else {
        turn.userText = ev.text || '';
        turn.userFinal = false;
        turn.source = ev.source || 'voice';
        turn.userEmotion = null;
        renderTurn(turn);
        scrollToBottom();
      }
      break;
    }
    case 'assistant_start': {
      const turn = createTurn(ev.turn_id);
      turn.assistantStarted = true;
      turn.thinking = false;
      renderTurn(turn);
      scrollToBottom();
      break;
    }
    case 'assistant_delta': {
      const turn = createTurn(ev.turn_id);
      turn.thinking = false;
      turn.assistantStarted = true;
      if (!turn.assistantFinal && ev.delta) turn.assistantText += ev.delta;
      renderTurn(turn);
      scrollToBottom();
      break;
    }
    case 'assistant_final': {
      const turn = createTurn(ev.turn_id);
      turn.thinking = false;
      turn.assistantStarted = true;
      turn.assistantFinal = true;
      turn.assistantText = ev.text || turn.assistantText;
      turn.emotion = ev.emotion || 'neutral';
      turn.thought = typeof ev.thought === 'string' ? ev.thought : '';
      renderTurn(turn);
      scrollToBottom(true);
      break;
    }
    case 'tts_start':
      cancelPreview();
      clearSpeakingEstimate();
      ttsStartedAt = Date.now();
      if (ev.turn_id) activeTurnId = ev.turn_id;
      updateCallUi();
      break;
    case 'tts_end': {
      const audioMs = Number(ev.audio_ms) || 0;
      if (audioMs > 0 && ttsStartedAt) {
        setSpeakingEstimate(ttsStartedAt + audioMs + 260);
      }
      updateCallUi();
      break;
    }
    case 'tts_cancel':
      clearSpeakingEstimate();
      updateCallUi();
      break;
    case 'metrics': {
      const turn = turns.get(ev.turn_id);
      if (turn) {
        turn.metrics = ev;
        renderTurn(turn);
      }
      if (ttsStartedAt && Number(ev.tts_audio_ms) > 0) {
        const first = Number(ev.tts_first_frame_ms) || 0;
        const until = Math.max(Date.now() + 120, ttsStartedAt + first + Number(ev.tts_audio_ms) + 180);
        setSpeakingEstimate(until);
      }
      break;
    }
    case 'turn_cancelled': {
      const id = ev.turn_id || null;
      const reason = ev.reason || '';
      const turn = id ? turns.get(id) : null;
      if (activeTurnId === id) activeTurnId = null;
      clearSpeakingEstimate();
      if (reason === 'reset' || reason === 'memory_clear') {
        if (turn) deleteTurn(turn);
        updateCallUi();
        break;
      }
      if (!turn) {
        updateCallUi();
        break;
      }
      if (reason === 'user_continued' || reason === 'commit' || reason === 'new_utterance') {
        // Provisional utterance was merged into a continuation; the complete
        // utterance arrives under a fresh turn_id.
        deleteTurn(turn);
        updateCallUi();
        break;
      }
      if (!turn.userText && !turn.assistantText && !turn.assistantFinal) {
        deleteTurn(turn);
        updateCallUi();
        break;
      }
      turn.thinking = false;
      turn.cancelled = reason || 'cancelled';
      renderTurn(turn);
      updateCallUi();
      break;
    }
    case 'reset_done':
      clearAllTurns();
      clearSpeakingEstimate();
      currentConvState = 'listening';
      activeTurnId = null;
      addSystemNote('Conversation cleared. Long-term memories were kept.');
      updateCallUi();
      break;
    case 'memory_cleared':
      clearAllTurns();
      clearSpeakingEstimate();
      currentConvState = 'listening';
      activeTurnId = null;
      addSystemNote('Memory cleared - learned facts and chat history were erased.');
      if (sheetOpen) loadMemory(true);
      updateCallUi();
      break;
    case 'stopped':
      clearSpeakingEstimate();
      activeTurnId = null;
      updateCallUi();
      break;
    case 'error':
      if (ev.turn_id) {
        const turn = turns.get(ev.turn_id);
        if (turn) {
          turn.thinking = false;
          turn.error = ev.message || ev.code || 'Something went wrong.';
          if (!turn.userText && !turn.assistantText && !turn.assistantFinal) turn.cancelled = 'error';
          renderTurn(turn);
        }
        if (activeTurnId === ev.turn_id) activeTurnId = null;
      }
      showNotice(ev.message || ev.code || 'Backend error.');
      updateCallUi();
      break;
    case 'local_error':
      showNotice(ev.message || 'Something went wrong.');
      updateCallUi();
      break;
    case 'interrupted':
      break;
    default:
      break;
  }
}

/* -------------------------------------------------------------- main state --- */

function applyState(next) {
  if (!next || typeof next !== 'object') return;
  const prev = currentState;
  currentState = next;
  if (next.conversationState && next.conversationState !== currentConvState) {
    // Keep our state machine in sync when we missed an event (e.g. initial sync).
    const hasActiveTurn = Boolean(activeTurnId);
    if (next.conversationState === 'listening' || next.conversationState === 'user_speaking') {
      if (currentConvState === 'thinking' || currentConvState === 'speaking') {
        currentConvState = next.conversationState;
        activeTurnId = null;
      } else {
        currentConvState = next.conversationState;
      }
    } else if (!hasActiveTurn || next.conversationState === 'thinking' || next.conversationState === 'speaking') {
      currentConvState = next.conversationState;
    }
  }
  // If the call just ended, stop the playback estimate right away (the
  // overlay flushes its audio queue when a call ends).
  if (prev && prev.callActive && !next.callActive) {
    clearSpeakingEstimate();
    activeTurnId = null;
  }
  if (next.callActive && !(prev && prev.callActive)) cancelPreview();
  // If the backend went away while a turn was thinking, stop the spinner.
  if (prev && prev.connected && !next.connected) {
    activeTurnId = null;
    clearSpeakingEstimate();
    for (const turn of Array.from(turns.values())) {
      if (turn.thinking) {
        turn.thinking = false;
        if (!turn.userText && !turn.assistantText) deleteTurn(turn);
        else renderTurn(turn);
      }
    }
    currentConvState = 'listening';
    cancelPreview();
  }
  updateCallUi();
  if (sheetOpen && (!prev || !prev.backend?.ready) && next.backend?.ready) {
    loadMemory(true);
  }
}

/* ------------------------------------------------------------- bind UI --- */

function autoGrowInput() {
  if (!el.input) return;
  el.input.style.height = 'auto';
  const next = Math.min(96, Math.max(22, el.input.scrollHeight));
  el.input.style.height = `${next}px`;
}

async function sendInputText(text) {
  const value = String(text || '').trim();
  if (!value) return;
  if (!api) {
    showNotice('The companion bridge is unavailable.');
    return;
  }
  hideNotice();
  const res = await api.sendText(value);
  if (!res || !res.ok) {
    showNotice((res && res.error) || 'Could not send the message.');
    return;
  }
  if (el.input && el.input.value.trim() === value) {
    el.input.value = '';
    autoGrowInput();
    updateCallUi();
  }
  el.input?.focus();
}

function bindUi() {
  el.shell = $('shell');
  el.connLine = $('conn-line');
  el.connText = $('conn-text');
  el.connDot = $('conn-dot');
  el.refreshBtn = $('btn-refresh');
  el.streamBtn = $('btn-stream-chat');
  el.settingsBtn = $('btn-settings');
  el.pinBtn = $('btn-pin');
  el.minBtn = $('btn-minimize');
  el.closeBtn = $('btn-close');
  el.callCard = $('call-card');
  el.orb = $('call-orb');
  el.callTitle = $('call-title');
  el.callSubtitle = $('call-subtitle');
  el.emotionBadge = $('emotion-badge');
  el.emotionLabel = $('emotion-label');
  el.callBtn = $('btn-call');
  el.callLabel = $('call-btn-label');
  el.muteBtn = $('btn-mute');
  el.interruptBtn = $('btn-interrupt');
  el.callMicSelect = $('call-mic-select');
  el.callSpeakerSelect = $('call-speaker-select');
  el.settingsMicSelect = $('settings-mic-select');
  el.settingsSpeakerSelect = $('settings-speaker-select');
  el.refreshDevicesBtn = $('btn-refresh-devices');
  el.notice = $('notice');
  el.wrap = $('transcript-wrap');
  el.transcript = $('transcript');
  el.emptyState = $('empty-state');
  el.suggestions = $('suggestions');
  el.composer = $('composer');
  el.input = $('input');
  el.sendBtn = $('btn-send');
  el.sheet = $('settings-sheet');
  el.sheetClose = $('btn-sheet-close');
  el.voiceSelect = $('voice-select');
  el.reloadVoicesBtn = $('btn-reload-voices');
  el.previewBtn = $('btn-preview');
  el.previewLabel = $('preview-label');
  el.previewStatus = $('preview-status');
  el.voiceDesc = $('voice-desc');
  el.bargeToggle = $('toggle-barge-in');
  el.captionsToggle = $('toggle-captions');
  el.thinkingToggle = $('toggle-thinking');
  el.backendUrl = $('backend-url');
  el.backendSaveBtn = $('btn-backend-save');
  el.backendInfo = $('backend-info');
  el.memorySummary = $('memory-summary');
  el.memoryFacts = $('memory-facts');
  el.memoryEpisodes = $('memory-episodes');
  el.memoryRefreshBtn = $('btn-memory-refresh');
  el.clearMemoryBtn = $('btn-clear-memory');
  el.clearMemoryLabel = $('btn-clear-memory-label');
  el.modelsInfo = $('models-info');
  el.modelControls = $('model-controls');
  el.modelsRefreshBtn = $('btn-models-refresh');

  // titlebar
  el.refreshBtn?.addEventListener('click', async () => {
    if (!api) return;
    el.refreshBtn.classList.add('spinning');
    try {
      await api.refresh();
      showNotice('Checked the backend connection.', 'info', 2200);
    } catch (err) {
      showNotice((err && err.message) || 'Refresh failed.');
    } finally {
      setTimeout(() => el.refreshBtn.classList.remove('spinning'), 500);
    }
  });
  el.streamBtn?.addEventListener('click', async () => {
    if (!api) return;
    const open = await api.toggleStreamChat();
    el.streamBtn.classList.toggle('active', Boolean(open));
  });
  el.settingsBtn?.addEventListener('click', () => {
    if (sheetOpen) closeSheet();
    else openSheet();
  });
  el.sheetClose?.addEventListener('click', closeSheet);
  el.pinBtn?.addEventListener('click', async () => {
    if (!api) return;
    const pinned = await api.togglePin();
    el.pinBtn.classList.toggle('active', Boolean(pinned));
  });
  el.minBtn?.addEventListener('click', () => api?.minimize());
  el.closeBtn?.addEventListener('click', () => api?.close());

  // call controls
  el.callBtn?.addEventListener('click', async () => {
    if (!api || !currentState) return;
    hideNotice();
    try {
      if (currentState.callActive) {
        const res = await api.endCall();
        if (res && res.ok === false) showNotice(res.error || 'Could not end the call.');
      } else {
        const res = await api.startCall();
        if (res && res.ok === false) showNotice(res.error || 'Could not start the call.');
      }
    } catch (err) {
      showNotice((err && err.message) || 'Call control failed.');
    }
  });
  el.muteBtn?.addEventListener('click', async () => {
    if (!api) return;
    await api.toggleMuted();
  });
  el.interruptBtn?.addEventListener('click', async () => {
    if (!api) return;
    const res = await api.interrupt();
    if (res && res.ok === false) {
      showNotice(res.error || 'Nothing to interrupt.');
    } else {
      clearSpeakingEstimate();
      updateCallUi();
    }
  });

  // composer
  el.input?.addEventListener('input', () => {
    autoGrowInput();
    if (currentState) el.sendBtn.disabled = !(currentState.connected && el.input.value.trim());
  });
  el.input?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendInputText(el.input.value);
    }
  });
  el.composer?.addEventListener('submit', (e) => {
    e.preventDefault();
    sendInputText(el.input.value);
  });
  el.suggestions?.addEventListener('click', (e) => {
    const chip = e.target instanceof Element ? e.target.closest('.chip') : null;
    if (!chip) return;
    const text = chip.getAttribute('data-text') || chip.textContent || '';
    sendInputText(text);
  });

  // settings — runtime model load / unload
  const refreshModels = async () => {
    if (!api) return;
    el.modelsRefreshBtn?.classList.add('spinning');
    try {
      await api.getInfo();
      if (typeof api.getModels === 'function') await api.getModels();
      if (currentState) syncSettingsUi(currentState);
    } catch (err) {
      showNotice((err && err.message) || 'Could not refresh model status.');
    } finally {
      setTimeout(() => el.modelsRefreshBtn?.classList.remove('spinning'), 450);
    }
  };
  el.modelsRefreshBtn?.addEventListener('click', refreshModels);
  el.modelControls?.addEventListener('click', async (e) => {
    const btn = e.target instanceof Element ? e.target.closest('button[data-model]') : null;
    if (!btn || btn.disabled || !api) return;
    const model = btn.dataset.model || 'all';
    const action = btn.dataset.action === 'unload' ? 'unload' : 'load';
    modelBusy = { action, model };
    if (currentState) syncSettingsUi(currentState);
    try {
      const res = await api.manageModel(action, model);
      if (res && res.ok) {
        const label = model === 'all' ? 'All models' : (MODEL_ROWS.find((r) => r.id === model)?.label || model);
        showNotice(`${label} ${action === 'load' ? 'loaded' : 'unloaded'}.`, 'ok', 2400);
      } else {
        showNotice((res && res.error) || `Could not ${action} ${model}.`);
      }
    } catch (err) {
      showNotice((err && err.message) || `Could not ${action} ${model}.`);
    } finally {
      modelBusy = null;
      modelControlsSig = '';
      if (api && typeof api.getInfo === 'function') api.getInfo().catch(() => {});
      if (currentState) syncSettingsUi(currentState);
    }
  });

  // settings — voice
  el.voiceSelect?.addEventListener('change', async () => {
    if (!api) return;
    const res = await api.setVoice(el.voiceSelect.value);
    if (res && res.ok === false) {
      showNotice(res.error || 'Could not change voice.');
      voiceOptionsSig = ''; // force resync to actual selection
      if (currentState) syncSettingsUi(currentState);
    } else {
      showNotice('Voice updated.', 'ok', 2000);
    }
  });
  el.previewBtn?.addEventListener('click', onPreviewClick);
  el.reloadVoicesBtn?.addEventListener('click', async () => {
    if (!api) return;
    el.reloadVoicesBtn.disabled = true;
    try {
      const res = await api.reloadVoices();
      if (res && res.ok) {
        voiceOptionsSig = '';
        showNotice('Voice references reloaded.', 'ok', 2400);
        if (currentState) syncSettingsUi(currentState);
      } else {
        showNotice((res && res.error) || 'Could not reload voices.');
      }
    } finally {
      if (currentState) el.reloadVoicesBtn.disabled = !currentState.connected;
    }
  });

  // settings — audio devices (mirrored pickers in call card + settings sheet)
  const onMicSelectChange = async (select) => {
    if (!api || !select) return;
    const value = select.value || '';
    const res = await api.setMicDevice(value);
    if (res && res.ok === false) {
      showNotice(res.error || 'Could not switch microphone.');
      deviceOptionsSig = '';
      if (currentState) syncDeviceSelects(currentState);
      return;
    }
    if (value) showNotice(`Microphone switched to ${deviceLabelFor(currentState, 'input', value)}.`, 'ok', 2400);
    else showNotice('Using the system default microphone.', 'ok', 2000);
  };
  const onSpeakerSelectChange = async (select) => {
    if (!api || !select) return;
    const value = select.value || '';
    const res = await api.setSpeakerDevice(value);
    if (res && res.ok === false) {
      showNotice(res.error || 'Could not switch speaker.');
      deviceOptionsSig = '';
      if (currentState) syncDeviceSelects(currentState);
      return;
    }
    if (value) showNotice(`Speaker switched to ${deviceLabelFor(currentState, 'output', value)}.`, 'ok', 2400);
    else showNotice('Using the system default speaker.', 'ok', 2000);
  };
  for (const sel of [el.callMicSelect, el.settingsMicSelect]) {
    sel?.addEventListener('change', () => onMicSelectChange(sel));
  }
  for (const sel of [el.callSpeakerSelect, el.settingsSpeakerSelect]) {
    sel?.addEventListener('change', () => onSpeakerSelectChange(sel));
  }
  el.refreshDevicesBtn?.addEventListener('click', async () => {
    if (!api) return;
    el.refreshDevicesBtn.classList.add('spinning');
    try {
      const res = await api.refreshAudioDevices();
      if (res && res.ok === false) showNotice(res.error || 'Could not refresh audio devices.');
      else showNotice('Scanning audio devices…', 'info', 1800);
    } catch (err) {
      showNotice((err && err.message) || 'Could not refresh audio devices.');
    } finally {
      setTimeout(() => el.refreshDevicesBtn.classList.remove('spinning'), 1400);
    }
  });

  // settings — toggles
  el.bargeToggle?.addEventListener('change', async () => {
    if (!api) return;
    const res = await api.setBargeIn(el.bargeToggle.checked);
    if (res && res.ok === false) showNotice(res.error || 'Could not update barge-in.');
  });
  el.captionsToggle?.addEventListener('change', async () => {
    if (!api) return;
    const res = await api.setCaptions(el.captionsToggle.checked);
    if (res && res.ok === false) showNotice(res.error || 'Could not update captions.');
  });
  el.thinkingToggle?.addEventListener('change', async () => {
    if (!api) return;
    const res = await api.setThinking(el.thinkingToggle.checked);
    if (res && res.ok === false) {
      showNotice(res.error || 'Could not update thinking mode.');
      return;
    }
    if (res && res.ok !== false) {
      showNotice(
        el.thinkingToggle.checked
          ? "Thinking mode enabled - Sara will show a separate private 3-line plan above each reply (never spoken)."
          : "Thinking mode disabled - no private plan is generated or shown.",
        'ok',
        2600,
      );
    }
  });

  // settings — backend URL
  el.backendUrl?.addEventListener('input', () => {
    backendUrlDirty = true;
  });
  const saveBackendUrl = async () => {
    if (!api) return;
    const value = el.backendUrl.value.trim();
    if (!value) {
      showNotice('Enter a backend URL like http://127.0.0.1:8765');
      return;
    }
    el.backendSaveBtn.disabled = true;
    try {
      const res = await api.setBackendUrl(value);
      if (res && res.ok) {
        backendUrlDirty = false;
        showNotice(`Connecting to ${res.backendUrl}…`, 'info', 3000);
        if (currentState) syncSettingsUi(currentState);
      } else {
        showNotice((res && res.error) || 'That backend URL is not valid.');
      }
    } catch (err) {
      showNotice((err && err.message) || 'Could not change the backend URL.');
    } finally {
      el.backendSaveBtn.disabled = false;
    }
  };
  el.backendSaveBtn?.addEventListener('click', saveBackendUrl);
  el.backendUrl?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      saveBackendUrl();
    }
  });

  // settings — memory
  el.memoryRefreshBtn?.addEventListener('click', () => loadMemory(true));
  el.clearMemoryBtn?.addEventListener('click', onClearMemoryClick);

  // sheet click-away on backdrop not applicable (sheet covers whole shell);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && sheetOpen) {
      e.preventDefault();
      closeSheet();
    }
  });
}

/* ------------------------------------------------------------------ boot --- */

function init() {
  bindUi();
  updateEmptyState();
  updateCallUi();
  if (!api) {
    el.connText.textContent = 'Bridge unavailable';
    el.connLine.className = 'offline';
    el.callSubtitle.textContent = 'The companion preload script did not load. Restart the app.';
    return;
  }
  api.onState((st) => applyState(st));
  api.onEvent((ev) => handleEvent(ev));
  api.onOpenSettings?.(() => openSheet());
  api.onInitialSync?.(({ state: st }) => {
    if (st) applyState(st);
  });
  api
    .getState()
    .then((st) => applyState(st))
    .catch((err) => console.warn('[companion] getState failed:', err));
  el.input?.focus();
}

window.__hikashaDebug = () => ({
  state: currentState,
  convState: currentConvState,
  activeTurnId,
  sheetOpen,
  notice: el.notice && !el.notice.hidden ? el.notice.textContent : null,
  turns: Array.from(turns.values()).map((t) => ({
    key: t.key,
    userText: t.userText,
    userFinal: t.userFinal,
    source: t.source,
    assistantText: t.assistantText,
    assistantFinal: t.assistantFinal,
    thinking: t.thinking,
    cancelled: t.cancelled,
    emotion: t.emotion,
    thought: t.thought || '',
    error: t.error,
    metrics: t.metrics || null,
  })),
  memory: memoryData,
  memoryError,
  callTitle: el.callTitle?.textContent || null,
  callSubtitle: el.callSubtitle?.textContent || null,
  orbMode: el.orb?.dataset.mode || null,
  connText: el.connText?.textContent || null,
  audioDevices: currentState?.audioDevices || null,
  micOptions: el.callMicSelect ? [...el.callMicSelect.options].map((o) => ({ id: o.value, label: o.textContent })) : [],
  speakerOptions: el.callSpeakerSelect ? [...el.callSpeakerSelect.options].map((o) => ({ id: o.value, label: o.textContent })) : [],
  selectedMic: el.callMicSelect?.value ?? null,
  selectedSpeaker: el.callSpeakerSelect?.value ?? null,
  thinking: currentState?.thinking === true,
});

init();
