'use strict';

/**
 * Preload for the Hikasha conversation / call panel (companion.html).
 * Everything goes through Electron IPC to the main-process HikashaBackend —
 * the renderer never talks to the network directly (strict CSP).
 */

const { contextBridge, ipcRenderer } = require('electron');

function _toArrayBuffer(data) {
  try {
    if (data instanceof ArrayBuffer) return data;
    if (ArrayBuffer.isView(data)) {
      return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
    }
    if (Array.isArray(data)) return new Uint8Array(data).buffer;
  } catch {
    /* ignore */
  }
  return new ArrayBuffer(0);
}

function _listen(channel, cb) {
  const listener = (_e, payload) => cb(payload);
  ipcRenderer.on(channel, listener);
  return () => ipcRenderer.removeListener(channel, listener);
}

contextBridge.exposeInMainWorld('hikasha', {
  // ---- state / sync ----
  getState: () => ipcRenderer.invoke('hikasha:get-state'),
  refresh: () => ipcRenderer.invoke('hikasha:refresh'),
  onState: (cb) => _listen('hikasha:state', cb),
  onEvent: (cb) => _listen('hikasha:event', cb),
  onInitialSync: (cb) => _listen('hikasha:initial-sync', cb),
  onOpenSettings: (cb) => _listen('hikasha:open-settings', () => cb()),

  // ---- call + conversation controls ----
  startCall: () => ipcRenderer.invoke('hikasha:start-call'),
  endCall: () => ipcRenderer.invoke('hikasha:end-call'),
  interrupt: () => ipcRenderer.invoke('hikasha:interrupt'),
  toggleMuted: () => ipcRenderer.invoke('hikasha:toggle-muted'),
  setMuted: (muted) => ipcRenderer.invoke('hikasha:set-muted', Boolean(muted)),
  sendText: (text) => ipcRenderer.invoke('hikasha:send-text', String(text || '')),

  // ---- settings ----
  setVoice: (voiceId) => ipcRenderer.invoke('hikasha:set-voice', String(voiceId || '')),
  setBargeIn: (enabled) => ipcRenderer.invoke('hikasha:set-barge-in', Boolean(enabled)),
  setCaptions: (enabled) => ipcRenderer.invoke('hikasha:set-captions', Boolean(enabled)),
  setThinking: (enabled) => ipcRenderer.invoke('hikasha:set-thinking', Boolean(enabled)),
  setMicDevice: (deviceId) => ipcRenderer.invoke('hikasha:set-mic-device', String(deviceId || '')),
  setSpeakerDevice: (deviceId) => ipcRenderer.invoke('hikasha:set-speaker-device', String(deviceId || '')),
  refreshAudioDevices: () => ipcRenderer.invoke('hikasha:refresh-audio-devices'),
  setBackendUrl: (url) => ipcRenderer.invoke('hikasha:set-backend-url', String(url || '')),

  // ---- REST helpers (via main) ----
  getInfo: () => ipcRenderer.invoke('hikasha:get-info'),
  getMemory: (recent) => ipcRenderer.invoke('hikasha:get-memory', recent),
  clearMemory: () => ipcRenderer.invoke('hikasha:clear-memory'),
  reloadVoices: () => ipcRenderer.invoke('hikasha:reload-voices'),
  getModels: () => ipcRenderer.invoke('hikasha:get-models'),
  manageModel: (action, model) =>
    ipcRenderer.invoke('hikasha:manage-model', String(action || ''), String(model || 'all')),
  previewVoice: async (text, voiceId) => {
    const res = await ipcRenderer.invoke('hikasha:preview-voice', String(text || ''), voiceId ? String(voiceId) : '');
    if (res && res.ok && res.audio) return { ...res, audio: _toArrayBuffer(res.audio) };
    return res;
  },

  // ---- window chrome ----
  toggleStreamChat: () => ipcRenderer.invoke('hikasha:toggle-stream-chat'),
  togglePin: () => ipcRenderer.invoke('hikasha:toggle-pin'),
  minimize: () => ipcRenderer.invoke('hikasha:minimize'),
  close: () => ipcRenderer.invoke('hikasha:close'),
});
