'use strict';

/**
 * Live2D model discovery, fuzzy path resolution and `vtuber-model://` URL
 * building (main process). Kept separate from window/tray/IPC code so model
 * handling can be unit-tested and reasoned about independently.
 */

const fs = require('node:fs');
const path = require('node:path');

const PREFERRED_MODEL = 'Hiyori/Hiyori.model3.json';

function digitSkeleton(name) {
  return (name.match(/\d+/g) || []).join(',');
}

function asciiTail(name) {
  const m = name.match(/(\.[a-z][a-z]*\d*)\.json$/i);
  if (m) return m[1].toLowerCase();
  return path.extname(name).toLowerCase();
}

function createModelFiles({ modelsDir, scheme = 'vtuber-model', logger = console } = {}) {
  if (!modelsDir) throw new Error('modelsDir is required');
  const root = path.resolve(modelsDir);
  const fuzzyCache = new Map();

  function scanModels() {
    const found = [];
    const walk = (dir) => {
      let entries;
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const entry of entries) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          walk(full);
        } else if (entry.name.toLowerCase().endsWith('.model3.json')) {
          found.push({
            name: entry.name.replace(/\.model3\.json$/i, ''),
            rel: path.relative(root, full).split(path.sep).join('/'),
          });
        }
      }
    };
    walk(root);
    found.sort((a, b) => a.name.localeCompare(b.name));
    return found;
  }

  function modelUrl(rel) {
    return `${scheme}://local/${rel.split('/').map(encodeURIComponent).join('/')}`;
  }

  function resolveModelRel() {
    const models = scanModels();
    if (models.some((m) => m.rel === PREFERRED_MODEL)) return PREFERRED_MODEL;
    return models.length ? models[0].rel : null;
  }

  function resolveModelSubdir(rel) {
    if (typeof rel !== 'string' || !rel) return null;
    const parts = rel.split('/');
    if (
      !parts.length ||
      parts.some((s) => !s || s === '.' || s === '..' || s.includes('\\') || s.includes('\0'))
    ) {
      return null;
    }
    const folder = path.resolve(root, ...parts.slice(0, -1));
    if (folder !== root && !folder.startsWith(root + path.sep)) return null;
    try {
      if (!fs.statSync(folder).isDirectory()) return null;
    } catch {
      return null;
    }
    return folder;
  }

  /**
   * Resolve a requested model asset inside `modelsDir`. Exact path first, then
   * a fuzzy segment-by-segment match for mojibake-corrupted archives (digit
   * skeleton + ASCII tail). Never leaves the models directory.
   */
  function resolveModelPath(rel) {
    if (fuzzyCache.has(rel)) return fuzzyCache.get(rel);
    let resolved = null;
    const segs = rel.split('/');
    let dir = root;
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      const isLast = i === segs.length - 1;
      let entries;
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        dir = null;
        break;
      }
      const exact = entries.find((e) =>
        isLast ? e.isFile() && e.name === seg : e.isDirectory() && e.name === seg,
      );
      if (exact) {
        dir = path.join(dir, exact.name);
        continue;
      }
      const ext = path.extname(seg).toLowerCase();
      let candidates = isLast
        ? entries.filter((e) => e.isFile() && path.extname(e.name).toLowerCase() === ext)
        : entries.filter((e) => e.isDirectory());
      if (!candidates.length) {
        dir = null;
        break;
      }
      const page = seg.match(/(texture_\d+)\.png$/i);
      if (page) {
        candidates = candidates.filter((e) => new RegExp(page[1] + '\\.png$', 'i').test(e.name));
      }
      const want = digitSkeleton(seg);
      let matches = candidates.filter((e) => digitSkeleton(e.name) === want);
      if (matches.length !== 1) {
        const tail = asciiTail(seg);
        const wantBase = digitSkeleton(seg.slice(0, seg.length - tail.length));
        matches = candidates.filter(
          (e) =>
            asciiTail(e.name) === tail &&
            digitSkeleton(e.name.slice(0, e.name.length - asciiTail(e.name).length)) === wantBase,
        );
      }
      if (matches.length !== 1) matches = candidates;
      if (matches.length === 1) {
        dir = path.join(dir, matches[0].name);
        continue;
      }
      dir = null;
      break;
    }
    if (dir && fs.existsSync(dir) && fs.statSync(dir).isFile()) {
      resolved = dir;
      if (resolved !== path.join(root, rel)) {
        logger.log(`[model-protocol] fuzzy: ${rel} -> ${path.relative(root, resolved)}`);
      }
    }
    fuzzyCache.set(rel, resolved);
    return resolved;
  }

  return {
    modelsDir: root,
    scanModels,
    modelUrl,
    resolveModelRel,
    resolveModelSubdir,
    resolveModelPath,
    digitSkeleton,
    asciiTail,
  };
}

module.exports = { createModelFiles, PREFERRED_MODEL, digitSkeleton, asciiTail };
