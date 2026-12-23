'use strict';

/**
 * BotRix multistream chat panel helpers: URL/frame matching, injected panel
 * theme CSS and the in-frame row normalizer. Pure string/URL functions so they
 * can be unit-tested under Node without Electron or a live iframe.
 */

const { widgetOrigin } = require('./widget-url.js');

const CHAT_ICON_PATHS = {
  youtube:
    'M23 7.3c-.3-1-1-1.8-2-2C19.2 4.8 12 4.8 12 4.8s-7.2 0-9 .5c-1 .2-1.7 1-2 2C.5 9 .5 12 .5 12s0 3 .5 4.7c.3 1 1 1.8 2 2 1.8.5 9 .5 9 .5s7.2 0 9-.5c1-.2 1.7-1 2-2 .5-1.7.5-4.7.5-4.7s0-3-.5-4.7zM9.8 15.5v-7l6.2 3.5-6.2 3.5z',
  twitch:
    'M4.3 3 3 6.2v13.2h4.6L10.3 22h2.4l2.7-2.6h4.2L22 15V3H4.3zm15.4 11.2-2.6 2.5h-4.2l-2.7 2.6v-2.6H7V4.8h12.7v9.4zM11 8.4h1.8v5H11V8.4zm4.7 0h1.8v5h-1.8v-5z',
  kick: 'M5 3h4v4h2V5h2V3h6v4h-2v2h2v4h-2v2h2v6h-6v-2h-2v-2H9v2H5V3z',
};

function isWidgetFrameUrl(frameUrl, widgetUrl) {
  const want = widgetOrigin(widgetUrl);
  if (!want || !frameUrl) return false;
  try {
    return new URL(frameUrl).origin === want;
  } catch {
    return false;
  }
}

/** Panel-theme CSS injected into the embedded BotRix frame: compact Segoe UI
 * pills with bold names, library platform icons, white text in glass mode and
 * black text in solid mode. */
function buildChatWidgetCss({ transparent = true } = {}) {
  const light = transparent;
  const fg = light ? '#ffffff' : '#000000';
  const pill = light ? 'rgba(255,255,255,0.10)' : 'rgba(0,0,0,0.045)';
  const zebra = light ? 'rgba(255,255,255,0.16)' : 'rgba(0,0,0,0.07)';
  const shadow = light ? '0 1px 3px rgba(0,0,0,0.7)' : 'none';
  const thumb = light ? 'rgba(255,255,255,0.25)' : 'rgba(0,0,0,0.18)';
  const svg = (d) =>
    `url("data:image/svg+xml,${encodeURIComponent(
      `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='${fg}'><path d='${d}'/></svg>`,
    )}")`;
  const iconRow = (cls, platform) => `
    .chatMsg.hik-pl-${cls}::before {
      content: ${svg(CHAT_ICON_PATHS[platform])} !important;
      display: inline-block !important;
      width: 16px !important; height: 16px !important;
      margin-right: 3px !important; vertical-align: -3px !important;
      background-repeat: no-repeat !important; background-size: contain !important;
    }`;
  return `
    *, *::before, *::after { color: ${fg} !important; text-shadow: ${shadow} !important; }
    img, video { filter: grayscale(1) !important; }
    img.badge { display: none !important; }
    #chatlist {
      display: flex !important;
      flex-direction: column !important;
      justify-content: flex-start !important;
      height: 100% !important;
      overflow-y: auto !important;
      padding: 4px 10px 10px 12px !important;
      box-sizing: border-box !important;
    }
    .chatMsg {
      font-family: "Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif !important;
      font-size: 12.5px !important;
      line-height: 1.45 !important;
      background-color: ${pill} !important;
      border-radius: 10px !important;
      padding: 4px 10px !important;
      margin: 0 0 2px 0 !important;
      width: fit-content !important;
      max-width: 100% !important;
      min-width: 0 !important;
      box-sizing: border-box !important;
      flex: 0 0 auto !important;
      text-align: left !important;
      word-wrap: break-word !important; overflow-wrap: anywhere !important;
    }
    .chatMsg:nth-child(even) { background-color: ${zebra} !important; }
    .chatMsg, .chatMsg * {
      font-size: 12.5px !important;
      line-height: 1.45 !important;
    }
    .chatMsg .hik-name {
      font-weight: 700 !important;
      color: ${fg} !important;
      font-size: 12.5px !important;
      margin: 0 !important;
    }
    .chatMsg .hik-sep,
    .chatMsg .hik-msg,
    .chatMsg .hik-msg *,
    .chatMsg .hik-msg b,
    .chatMsg .hik-msg strong {
      font-weight: 400 !important;
    }
    #chatlist::-webkit-scrollbar { width: 0 !important; display: none !important; }
    #chatlist { scrollbar-width: none !important; -ms-overflow-style: none !important; }
    .chatMsg .name {
      font-weight: 700 !important;
      color: ${fg} !important;
      font-size: 12.5px !important;
      margin-left: 0 !important;
    }
    .chatMsg .user, .chatMsg .link { color: ${fg} !important; font-weight: 400 !important; }
    ${iconRow('youtube', 'youtube')}
    ${iconRow('twitch', 'twitch')}
    ${iconRow('kick', 'kick')}
    ::-webkit-scrollbar-thumb { background: ${thumb} !important; border-radius: 8px; }
    ::-webkit-scrollbar { width: 8px; }
  `;
}

/** Script run inside the widget frame: normalizes `.chatMsg` rows into
 * `<name>: message` (.hik-name/.hik-sep/.hik-msg) and tags platform classes. */
function buildChatWidgetObserverJs() {
  return `(() => {
    const PLATFORMS = {
      youtube: /youtube|ytimg|gstatic/,
      twitch: /twitch|jtvnw/,
      kick: /kick/,
    };
    const normalize = (row) => {
      if (!row || !row.classList) return;
      if (row.querySelector('.donation-container, .redemption-container, [class*="gift"]')) return;
      const nameEl = row.querySelector('.name');
      const msgEl = row.querySelector('.message');
      if (!nameEl || !msgEl) return;
      const badge = row.querySelector('img.badge');
      const src = badge ? (badge.src || '') : '';
      const cls = row.className || '';
      let platform = '';
      for (const [pl, re] of Object.entries(PLATFORMS)) {
        if (re.test(src) || cls.includes(pl)) { row.classList.add('hik-pl-' + pl); platform = pl; break; }
      }
      if (!platform) platform = (cls.match(/hik-pl-(\\w+)/) || [])[1] || '';
      const nameClone = nameEl.cloneNode(true);
      nameClone.querySelectorAll('.message, .badges, img, span[class*="name"]').forEach((n) => n.remove());
      let nameText = (nameClone.textContent || '').trim();
      const msgText = (msgEl.textContent || '').trim();
      if (msgText && nameText.endsWith(msgText)) {
        nameText = nameText.slice(0, nameText.length - msgText.length).trim();
      }
      if (!nameText) nameText = (nameEl.textContent || '').trim().replace(msgText, '').trim();
      if (!nameText || !msgText) return;
      const msgKids = [...msgEl.childNodes];
      row.textContent = '';
      const name = document.createElement('span');
      name.className = 'hik-name';
      name.textContent = nameText;
      const sep = document.createElement('span');
      sep.className = 'hik-sep';
      sep.textContent = ': ';
      const msg = document.createElement('span');
      msg.className = 'hik-msg';
      msg.append(...msgKids);
      row.append(name, sep, msg);
    };
    const scan = () => document.querySelectorAll('.chatMsg').forEach(normalize);
    scan();
    if (!window.__hikObs) {
      window.__hikObs = new MutationObserver(() => scan());
      window.__hikObs.observe(document.body, { childList: true, subtree: true });
    }
  })()`;
}

module.exports = {
  CHAT_ICON_PATHS,
  isWidgetFrameUrl,
  buildChatWidgetCss,
  buildChatWidgetObserverJs,
};
