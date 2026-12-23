const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('overlay', {
  /** Toggle click-through for the whole window. */
  setIgnoreMouse: (ignore) => ipcRenderer.send('overlay:set-ignore', ignore),

  /** Dragging: grab offset is window-relative; moves use screen coords. */
  dragStart: (grabX, grabY) => ipcRenderer.send('overlay:drag-start', grabX, grabY),
  dragMove: (screenX, screenY) => ipcRenderer.send('overlay:drag-move', screenX, screenY),
  dragEnd: () => ipcRenderer.send('overlay:drag-end'),

  togglePin: () => ipcRenderer.invoke('overlay:toggle-pin'),
  toggleTrackMouse: () => ipcRenderer.invoke('overlay:toggle-track-mouse'),
  /** Multistream chat panel (separate window) show/hide. */
  toggleChat: () => ipcRenderer.invoke('overlay:toggle-chat'),
  /** Hikasha AI conversation/call panel (separate window) show/hide. */
  toggleHikasha: () => ipcRenderer.invoke('overlay:toggle-hikasha'),
  getState: () => ipcRenderer.invoke('overlay:get-state'),
  /** Fallback physics discovery: list *.physics3.json files in a model's
   * folder, relative to that folder, so the renderer can resolve them via
   * settings.resolveURL when a model3.json lacks a Physics entry. Empty
   * array when none. */
  findPhysics: (rel) => ipcRenderer.invoke('overlay:find-physics', rel),
  /** Persist the character size multiplier (bigger/smaller buttons) so it
   * survives app restarts. Returns the clamped value. */
  setScaleMul: (mul) => ipcRenderer.invoke('overlay:set-scale-mul', mul),

  /** Container edit modes: 'off' | 'container' | 'character'. */
  setEditMode: (mode) => ipcRenderer.invoke('overlay:set-edit-mode', mode),
  /** Resize/move the overlay window itself (bounds in screen coords) — the
   * window is the container the character is fitted into. */
  setWindowBounds: (bounds) => ipcRenderer.send('overlay:set-window-bounds', bounds),
  /** Persist the character offset (fractions of the window). */
  setCharOffset: (charOffset) => ipcRenderer.send('overlay:set-char-offset', charOffset),

  close: () => ipcRenderer.send('overlay:close'),

  onStateChanged: (cb) => {
    const listener = (_e, payload) => cb(payload);
    ipcRenderer.on('overlay:state-changed', listener);
    return () => ipcRenderer.removeListener('overlay:state-changed', listener);
  },

  /** Global cursor position (window-relative), streamed while the pointer
   * is OUTSIDE the window (in-window moves reach the renderer's own
   * mousemove listener — no IPC hop). */
  onCursor: (cb) => {
    const listener = (_e, payload) => cb(payload);
    ipcRenderer.on('overlay:cursor', listener);
    return () => ipcRenderer.removeListener('overlay:cursor', listener);
  },
});

/* ---------------------------------------------------------------------------
 * Hikasha AI voice bridge (overlay renderer).
 * The main process owns the WebSocket/REST connection to the Python backend.
 * This API gives the overlay the live state, conversation events, TTS PCM
 * frames (24 kHz mono int16), and a path to send 16 kHz mono int16 mic PCM.
 * ------------------------------------------------------------------------- */

function _toArrayBuffer(data) {
  try {
    if (data instanceof ArrayBuffer) return data;
    if (ArrayBuffer.isView(data)) {
      return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
    }
    if (Array.isArray(data)) return new Uint8Array(data).buffer;
    if (typeof data === 'string') {
      const out = new Uint8Array(data.length);
      for (let i = 0; i < data.length; i++) out[i] = data.charCodeAt(i) & 0xff;
      return out.buffer;
    }
  } catch {
    /* fall through */
  }
  return new ArrayBuffer(0);
}

contextBridge.exposeInMainWorld('hikashaOverlay', {
  getState: () => ipcRenderer.invoke('hikasha:get-state'),
  startCall: () => ipcRenderer.invoke('hikasha:start-call'),
  endCall: () => ipcRenderer.invoke('hikasha:end-call'),
  interrupt: () => ipcRenderer.invoke('hikasha:interrupt'),
  toggleMuted: () => ipcRenderer.invoke('hikasha:toggle-muted'),
  setMuted: (muted) => ipcRenderer.invoke('hikasha:set-muted', Boolean(muted)),
  sendMicPcm: (arrayBuffer) => ipcRenderer.send('hikasha:mic-pcm', arrayBuffer),
  reportMicError: (message) => ipcRenderer.send('hikasha:mic-error', String(message || 'Microphone error')),
  reportAudioDevices: (devices) => ipcRenderer.send('hikasha:audio-devices', devices),
  onRefreshAudioDevices: (cb) => {
    const listener = () => cb();
    ipcRenderer.on('hikasha:refresh-audio-devices', listener);
    return () => ipcRenderer.removeListener('hikasha:refresh-audio-devices', listener);
  },

  onState: (cb) => {
    const listener = (_e, payload) => cb(payload);
    ipcRenderer.on('hikasha:state', listener);
    return () => ipcRenderer.removeListener('hikasha:state', listener);
  },
  onEvent: (cb) => {
    const listener = (_e, payload) => cb(payload);
    ipcRenderer.on('hikasha:event', listener);
    return () => ipcRenderer.removeListener('hikasha:event', listener);
  },
  onAudio: (cb) => {
    const listener = (_e, data) => cb(_toArrayBuffer(data));
    ipcRenderer.on('hikasha:tts-audio', listener);
    return () => ipcRenderer.removeListener('hikasha:tts-audio', listener);
  },
  onFlushAudio: (cb) => {
    const listener = () => cb();
    ipcRenderer.on('hikasha:flush-audio', listener);
    return () => ipcRenderer.removeListener('hikasha:flush-audio', listener);
  },
});
