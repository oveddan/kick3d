// When the labels inside the picture are drawn, and how the page's address says so.
import assert from 'node:assert/strict';
import test from 'node:test';
import { areLabelsShown } from '../../app/explorer/src/show/labels_shown.js';
import { addressOfOther, addressWith, isOn } from '../../app/explorer/src/show/settings.js';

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
  assert.equal(labelsIn(addressOfOther({ scene: 'another-scene' })), 'off');
});
