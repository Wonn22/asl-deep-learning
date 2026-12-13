
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { LandmarkMLP, landmarkFeatures } from '../js/features.js';
import { ProbabilitySmoother, labelWithRunnerUp } from '../js/smoothing.js';

const read = (name) => JSON.parse(readFileSync(fileURLToPath(new URL(`../model/${name}`, import.meta.url)), 'utf8'));
const model = new LandmarkMLP(read('landmark_mlp.json'));
const parity = read('parity.json');
const asPoints = (rows) => rows.map(([x, y, z]) => ({ x, y, z }));

test('class names match the Python checkpoint', () => {
  assert.deepEqual(model.classNames, parity.class_names);
});

test('features match Python for left and right hands', () => {
  assert.ok(parity.cases.some((c) => c.left) && parity.cases.some((c) => !c.left));
  for (const c of parity.cases) {
    const features = landmarkFeatures(asPoints(c.landmarks), c.left, c.aspect, model.withDistances);
    assert.equal(features.length, c.features.length);
    features.forEach((v, i) => assert.ok(Math.abs(v - c.features[i]) < 2e-5, `feature ${i}: ${v} vs ${c.features[i]}`));
  }
});

test('MLP probabilities match Python (BatchNorm folded)', () => {
  for (const c of parity.cases) {
    const probabilities = model.predict(asPoints(c.landmarks), c.left, c.aspect);
    probabilities.forEach((v, i) => assert.ok(Math.abs(v - c.probabilities[i]) < 2e-3, `class ${i}: ${v} vs ${c.probabilities[i]}`));
    const top = (arr) => arr.indexOf(Math.max(...arr));
    assert.equal(top(probabilities), top(c.probabilities));
  }
});

test('smoother averages the window and reports visibility', () => {
  const smoother = new ProbabilitySmoother(2, 0.6);
  smoother.update([1, 0, 0]);
  const out = smoother.update([0.4, 0.6, 0]);
  assert.deepEqual(out.probabilities.map((v) => Number(v.toFixed(2))), [0.7, 0.3, 0]);
  assert.equal(out.index, 0);
  assert.equal(out.visible, true);
  assert.equal(smoother.update([0, 1, 0]).index, 1);
  smoother.reset();
  assert.equal(smoother.update([0.5, 0.5, 0]).visible, false);
});

test('runner-up label appears only when the margin is small', () => {
  const names = ['A', 'B', 'C'];
  assert.equal(labelWithRunnerUp([0.5, 0.4, 0.1], names, 0), 'A / B');
  assert.equal(labelWithRunnerUp([0.8, 0.15, 0.05], names, 0), 'A');
});
