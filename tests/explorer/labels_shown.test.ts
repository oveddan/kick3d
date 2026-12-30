// When the labels inside the picture are drawn, and how the page's address says so.
import assert from 'node:assert/strict';
import test from 'node:test';
import { areLabelsShown } from '../../app/explorer/src/show/labels_shown.js';
import { DEFAULTS_OF_COMPARISON } from '../../app/explorer/src/show/comparison_panel.js';
import {
  DEFAULTS, addressWith, isOn, keptForNextClip, withOwnDefaults,
} from '../../app/explorer/src/show/settings.js';

const labelsIn = (address: string) => new URLSearchParams(address).get('labels');

test('the 3D has labels only where they are switched on', () => {
  assert.equal(areLabelsShown({ isOnVideo: false, showsLabels: false }), false);
  assert.equal(areLabelsShown({ isOnVideo: false, showsLabels: true }), true);
});

test('a video keeps its labels either way', () => {
  assert.equal(areLabelsShown({ isOnVideo: true, showsLabels: false }), true);
  assert.equal(areLabelsShown({ isOnVideo: true, showsLabels: true }), true);
});

test('an address that says nothing about labels has them off', () => {
  assert.equal(isOn('labels'), false);
});

test('the choice is in the address, and goes along to the next clip', () => {
  assert.equal(labelsIn(addressWith({ labels: 'on' })), 'on');
  for (const labels of ['on', 'off']) {
    const kept = new Map(keptForNextClip({ ...DEFAULTS, labels }, {}));
    assert.equal(kept.get('labels'), labels);
  }
});

test('a comparison opens with its labels and names, unless the address says otherwise', () => {
  const openedWith = (address: string) => {
    const asked = new URLSearchParams(address);
    const given = { ...DEFAULTS, ...Object.fromEntries(asked) };
    return withOwnDefaults(given, DEFAULTS_OF_COMPARISON, asked);
  };
  assert.equal(openedWith('').labels, 'on');
  assert.equal(openedWith('').names, 'on');
  assert.equal(openedWith('labels=off').labels, 'off');
});

test('the labels of a comparison stay behind when another clip is opened', () => {
  const kept = new Map(keptForNextClip({ ...DEFAULTS, ...DEFAULTS_OF_COMPARISON }, DEFAULTS_OF_COMPARISON));
  assert.equal(kept.get('labels'), 'off');
});
