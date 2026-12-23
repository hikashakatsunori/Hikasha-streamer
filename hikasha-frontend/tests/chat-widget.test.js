'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');

const {
  CHAT_ICON_PATHS,
  isWidgetFrameUrl,
  buildChatWidgetCss,
  buildChatWidgetObserverJs,
} = require('../electron/chat-widget.js');

test('chat-widget: widget frame origin matching', () => {
  const widget = 'https://botrix.live/widget/chat?bid=abc';
  assert.equal(isWidgetFrameUrl('https://botrix.live/widget/chat?bid=abc', widget), true);
  assert.equal(isWidgetFrameUrl('https://botrix.live/other', widget), true);
  assert.equal(isWidgetFrameUrl('https://evil.example/widget', widget), false);
  assert.equal(isWidgetFrameUrl('not a url', widget), false);
  assert.equal(isWidgetFrameUrl('https://botrix.live/x', null), false);
});

test('chat-widget: panel theme css switches glass/solid text colors and embeds icons', () => {
  const glass = buildChatWidgetCss({ transparent: true });
  assert.match(glass, /color: #ffffff !important/);
  assert.match(glass, /\.chatMsg\.hik-pl-youtube::before/);
  assert.match(glass, /\.chatMsg\.hik-pl-twitch::before/);
  assert.match(glass, /\.chatMsg\.hik-pl-kick::before/);
  const solid = buildChatWidgetCss({ transparent: false });
  assert.match(solid, /color: #000000 !important/);
  assert.notEqual(glass, solid);
  assert.ok(CHAT_ICON_PATHS.youtube && CHAT_ICON_PATHS.twitch && CHAT_ICON_PATHS.kick);
});

test('chat-widget: observer script normalizes rows and tags platform classes', () => {
  const js = buildChatWidgetObserverJs();
  for (const needle of [
    "querySelectorAll('.chatMsg')",
    'hik-name',
    'hik-sep',
    'hik-msg',
    'hik-pl-',
    '.donation-container',
    'MutationObserver',
    '__hikObs',
    'nameClone',
  ]) {
    assert.ok(js.includes(needle), `observer script includes ${needle}`);
  }
});
