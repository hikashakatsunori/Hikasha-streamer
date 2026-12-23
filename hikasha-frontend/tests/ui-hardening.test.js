'use strict';

/**
 * Static regression checks for the UX / privacy hardening requested by the user:
 *  - overlay character container has captions only (no call/mic/chat controls)
 *  - no duplicate chat icon on the overlay toolbar
 *  - call panel: real interrupt icon, BotRix chat button, thinking toggle + thought box
 *  - companion window resize limits, encrypted SQLite settings store, graceful backend shutdown
 *  - tray has no chat entry (chat/BotRix only opens from the call panel)
 *  - audio: device routing (setSinkId), 16 kHz mic capture, latency-aware lip sync
 */

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.join(__dirname, '..');
const read = (rel) => fs.readFileSync(path.join(ROOT, rel), 'utf8');

test('overlay character container keeps only the subtitle bar (no call/mute/chat controls)', () => {
  const html = read('index.html');
  const dockStart = html.indexOf('id="ai-dock"');
  assert.ok(dockStart > 0, 'ai-dock container exists');
  const dockEnd = html.indexOf('</div>', html.indexOf('ai-caption-text'));
  const dock = html.slice(dockStart, dockEnd + 6);
  assert.match(dock, /id="ai-caption"/);
  assert.match(dock, /id="ai-caption-text"/);
  for (const banned of ['talk-pill', 'btn-talk', 'btn-talk-mute', 'btn-talk-panel', 'chat']) {
    assert.equal(dock.includes(banned), false, `overlay dock must not contain ${banned}`);
  }
});

test('overlay toolbar has no chat button and still exposes the call-panel button', () => {
  const html = read('index.html');
  const controlsStart = html.indexOf('id="controls"');
  const controls = html.slice(controlsStart, html.indexOf('</div>', html.indexOf('btn-close')) + 6);
  assert.equal(controls.includes('btn-chat'), false);
  assert.equal(controls.includes('btn-hikasha'), true);
  assert.equal(controls.includes('btn-close'), true);
});

test('call panel has a real interrupt icon (CircleStop) and a BotRix chat icon', () => {
  const html = read('companion.html');
  const interrupt = html.slice(html.indexOf('id="btn-interrupt"'), html.indexOf('id="btn-interrupt"') + 320);
  assert.match(interrupt, /data-lucide="circle-stop"/, 'interrupt button uses the CircleStop icon (not a placeholder)');
  assert.match(interrupt, /<span class="icon">/);
  assert.match(html, /id="btn-stream-chat"[\s\S]{0,260}messages-square/);
});

test('call settings include a thinking toggle (unchecked by default) and companion renders the thought box', () => {
  const html = read('companion.html');
  assert.match(html, /<input id="toggle-thinking" type="checkbox" class="switch" \/>/);
  const js = read('src/companion.js');
  assert.match(js, /thought-box hidden/);
  assert.match(js, /thoughtBox\.classList\.toggle\('hidden', !thought\)/);
  assert.match(js, /thoughtBox\.open = true/);
  assert.match(js, /api\.setThinking\(el\.thinkingToggle\.checked\)/);
  assert.match(js, /turn\.thought = typeof ev\.thought === 'string' \? ev\.thought : ''/);
  assert.match(js, /__hikashaDebug/);
});

test('companion window has bounded resize limits (340-560 x 520-900)', () => {
  const main = read('electron/main.js');
  assert.match(main, /minWidth:\s*340/);
  assert.match(main, /minHeight:\s*520/);
  assert.match(main, /maxWidth:\s*560/);
  assert.match(main, /maxHeight:\s*900/);
});

test('tray menu has no chat item; chat/BotRix lives in the call panel only', () => {
  const main = read('electron/main.js');
  const start = main.indexOf('function buildTrayMenu()');
  const end = main.indexOf('function createTray()');
  const tray = main.slice(start, end);
  assert.equal(/\blabel:\s*['"][^'"]*chat/i.test(tray), false, 'tray menu must not offer chat');
  assert.equal(/openChat/i.test(main), false);
  const chatHtmlIndex = read('index.html').indexOf('chat.html');
  assert.equal(chatHtmlIndex, -1);
});

test('Hikasha settings use the encrypted SQLite secret store; legacy JSON is migrated then removed', () => {
  const main = read('electron/main.js');
  assert.match(main, /settingsStore:\s*createHikashaSettingsStore\(\)/);
  assert.match(main, /db\.getSecret\(secretKey\)/);
  assert.match(main, /db\.setSecret\(secretKey, JSON\.stringify\(legacy\)\)/);
  assert.match(main, /fs\.unlinkSync\(legacyPath\)/);
  const backend = read('electron/hikasha-backend.js');
  assert.match(backend, /setThinking\(enabled\)/);
  assert.match(backend, /type: 'config', config: \{ thinking: next \}/);
});

test('closing the app shuts the backend down (before-quit -> /api/shutdown with script fallback)', () => {
  const main = read('electron/main.js');
  assert.match(main, /app\.on\('before-quit'/);
  assert.match(main, /shutdownBackendForExit\(\)/);
  assert.match(main, /\/api\/shutdown/);
  assert.match(main, /stop_backend\.ps1/);
  assert.match(main, /event\.preventDefault\(\)/);
});

test('audio pipeline keeps 16 kHz mic capture, output device routing and latency-aware lip sync', () => {
  const audio = read('src/voice-audio.js');
  assert.match(audio, /setSinkId/);
  assert.match(audio, /16000/);
  assert.match(audio, /outputLatency/);
  assert.match(audio, /getMouthLevel/);
  const reactions = read('src/avatar-reactions.js');
  assert.match(reactions, /ParamMouthOpenY/);
});

test('mic is speech-gated locally: VoiceGate is wired into MicStreamer and exposed in debug', () => {
  const audio = read('src/voice-audio.js');
  assert.match(audio, /export class VoiceGate/);
  assert.match(audio, /const gate = this\.playbackGuard \? this\.bargeGate : this\.voiceGate/);
  assert.match(audio, /gate\.push\(pcm\.buffer, rms\)/);
  assert.match(audio, /setPlaybackGuard\(active, allowBargeIn = true\)/);
  assert.match(audio, /this\.gateEnabled = gate !== false/);
  assert.match(audio, /hangoverMs = 650/);
  const overlay = read('src/hikasha-overlay.js');
  assert.match(overlay, /micGate:\s*\{/);
  assert.match(overlay, /this\.mic\.voiceGate\?\.stats/);
});

test('components stay isolated: preview cannot overlap call audio, mic is zero-gain, guard syncs on events', () => {
  const companion = read('src/companion.js');
  assert.match(companion, /function previewBlocked\(\)/);
  assert.match(companion, /function cancelPreview\(\)/);
  assert.match(companion, /st\.callActive === true/);
  assert.match(companion, /if \(ev\.state === 'thinking' \|\| ev\.state === 'speaking'\) cancelPreview\(\)/);
  assert.match(companion, /case 'tts_start':\s+cancelPreview\(\)/);
  assert.match(companion, /if \(next\.callActive && !\(prev && prev\.callActive\)\) cancelPreview\(\)/);
  const backend = read('electron/hikasha-backend.js');
  assert.match(backend, /_previewBlocked\(\)/);
  assert.match(backend, /End the call before previewing a voice/);
  const overlay = read('src/hikasha-overlay.js');
  assert.match(overlay, /_syncPlaybackGuard\(\)/);
  assert.match(overlay, /\.then\(\(\) => this\._syncPlaybackGuard\(\)\)/);
  assert.match(overlay, /this\.backendState = nextState;\s+this\._syncPlaybackGuard\(\);/);
  const audio = read('src/voice-audio.js');
  assert.match(audio, /silentGain\.gain\.value = 0/);
  assert.match(audio, /if \(this\.playbackGuard && !this\.bargeInEnabled\)/);
});

test('streamed replies update the overlay caption and the call-panel chip labels reply latency clearly', () => {
  const overlay = read('src/hikasha-overlay.js');
  assert.match(overlay, /this\._streamedReply = \(this\._streamedReply \|\| ''\) \+ ev\.delta/);
  assert.match(overlay, /this\._showCaption\('assistant', text, ev\.turn_id/);
  const companion = read('src/companion.js');
  assert.match(companion, /pipeline_first_audio_ms/);
  assert.match(companion, /· reply \$\{\(firstAudio \/ 1000\)\.toFixed\(1\)\}s/);
  assert.match(companion, /sentence-streamed to TTS/);
});

test('overlay voice transcript handler ignores non-voice/duplicate turns and unused audience UI is gone', () => {
  const overlay = read('src/hikasha-overlay.js');
  assert.match(overlay, /if \(ev\.source && ev\.source !== 'voice'\) break;/);
  assert.match(overlay, /if \(ev\.turn_id && ev\.turn_id === this\._captionTurnId\) break;/);
  assert.match(overlay, /this\._showCaption\('user', ev\.text\);/);
  const companion = read('src/companion.js');
  assert.equal(/turn\.source === 'audience'|ev\.source === 'audience'|live chat/.test(companion), false);
});

test('assistant UI uses Hika (not Hikasha) and shows the 8-bit voice model card', () => {
  const html = read('companion.html');
  assert.match(html, /class="brand-name">Hika</);
  assert.match(html, /Hey, it's Hika\./);
  assert.equal(/Message Hikasha|it's Hikasha|Stop \/ interrupt Hikasha/.test(html), false);
  assert.match(read('index.html'), /id="ai-caption-speaker">Hika</);
  const js = read('src/companion.js');
  assert.match(js, /VoXtream3/);
  assert.match(js, /int8 8-bit weights/);
  assert.match(js, /Hey, I'm Hika/);
  const overlay = read('src/hikasha-overlay.js');
  assert.match(overlay, /kind === 'assistant' \? 'Hika'/);
});

test('barge-in defaults off; floating BotRix chat remains; YouTube/Just Chatting streaming code is removed', () => {
  const html = read('companion.html');
  assert.equal(/id="stream-card"|btn-just-chatting|btn-go-live|rtmp-url|stream-key/.test(html), false);
  const bargeToggle = html.slice(html.indexOf('id="toggle-barge-in"') - 240, html.indexOf('id="toggle-barge-in"') + 60);
  assert.equal(/\bchecked\b/.test(bargeToggle), false, 'barge-in toggle defaults off');
  const companion = read('src/companion.js');
  assert.match(companion, /st\.bargeIn === true/);
  assert.equal(/syncStreamUi|startJustChatting|startGoLive|setStreamConfig/.test(companion), false);
  const main = read('electron/main.js');
  assert.equal(/youtube_stream_key|streamJustChatting|GoLiveService|stream-rtmp|stream-scene|stream:go-live/.test(main), false);
  const backend = read('electron/hikasha-backend.js');
  assert.equal(/justChatting|rtmpUrl|sendAudienceMessage/.test(backend), false);
  // The floating BotRix chat panel still exists (separate window + preload + page).
  assert.ok(fs.existsSync(path.join(ROOT, 'chat.html')));
  assert.ok(fs.existsSync(path.join(ROOT, 'src', 'chat.js')));
  assert.ok(fs.existsSync(path.join(ROOT, 'electron', 'chat-preload.js')));
  assert.ok(read('electron/main.js').includes('createChatWindow'));
  assert.ok(read('companion.html').includes('id="btn-stream-chat"'));
  // Removed feature modules/files are gone.
  for (const rel of ['electron/stream-rtmp.js', 'electron/streaming.js', 'electron/chat-extract.js', 'src/stream-scene.js', 'stream.html']) {
    assert.equal(fs.existsSync(path.join(ROOT, rel)), false, `${rel} should be removed`);
  }
});
