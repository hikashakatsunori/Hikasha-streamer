'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { createModelFiles, digitSkeleton, asciiTail } = require('../electron/model-files.js');

test('model-files: digitSkeleton / asciiTail helpers', () => {
  assert.equal(digitSkeleton('tex_04.png'), '04');
  assert.equal(digitSkeleton('no-digits'), '');
  assert.equal(asciiTail('animation.physics3.json'), '.physics3');
  assert.equal(asciiTail('model.moc3'), '.moc3');
});

test('model-files: scans models, prefers Hiyori, builds urls and resolves fuzzy mojibake assets', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hikasha-models-'));
  try {
    const hiyori = path.join(dir, 'Hiyori');
    fs.mkdirSync(hiyori, { recursive: true });
    fs.writeFileSync(path.join(hiyori, 'Hiyori.model3.json'), '{}');
    fs.writeFileSync(path.join(hiyori, 'Hiyori.moc3'), 'x');
    // Mojibake-style sibling with matching digits/tail, referenced by clean name.
    fs.writeFileSync(path.join(hiyori, '1208ó+¡.physics3.json'), '{}');
    const other = path.join(dir, 'Other');
    fs.mkdirSync(other);
    fs.writeFileSync(path.join(other, 'Other.model3.json'), '{}');

    const mf = createModelFiles({ modelsDir: dir, logger: { log() {} } });
    const models = mf.scanModels();
    assert.deepEqual(models.map((m) => m.rel), ['Hiyori/Hiyori.model3.json', 'Other/Other.model3.json']);
    assert.equal(mf.resolveModelRel(), 'Hiyori/Hiyori.model3.json');
    assert.equal(mf.modelUrl('Hiyori/ Hiyori.png'), 'vtuber-model://local/Hiyori/%20Hiyori.png');
    assert.equal(mf.resolveModelPath('Hiyori/Hiyori.moc3'), path.join(hiyori, 'Hiyori.moc3'));
    assert.equal(mf.resolveModelPath('Hiyori/1208动画.physics3.json'), path.join(hiyori, '1208ó+¡.physics3.json'));
    assert.equal(mf.resolveModelPath('Hiyori/../Other/Other.model3.json'), null);
    assert.equal(mf.resolveModelSubdir('Hiyori/Hiyori.model3.json'), hiyori);
    assert.equal(mf.resolveModelSubdir('../outside'), null);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
