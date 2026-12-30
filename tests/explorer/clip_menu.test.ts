// What the menu at the top offers.
import assert from 'node:assert/strict';
import test from 'node:test';
import { EXAMPLES, clipChoices } from '../../app/explorer/src/show/clip_menu.js';

const examples = [
  { scene: 'first-scene', title: 'First: bicycle kick' },
  { scene: 'second-scene', title: 'Second: long pass' },
];
const FIRST = { value: 'scene=first-scene', title: 'First: bicycle kick' };
const SECOND = { value: 'scene=second-scene', title: 'Second: long pass' };

test('the examples are offered in the order of the list, whatever else the server has', () => {
  const onServer = ['another-scene', 'second-scene', 'first-scene'];
  assert.deepEqual(clipChoices(examples, onServer, FIRST), [FIRST, SECOND]);
});

test('an example whose file the server does not have is left out', () => {
  assert.deepEqual(clipChoices(examples, ['second-scene'], SECOND), [SECOND]);
});

test('a scene that is not in the list can be chosen while it is on the page', () => {
  const onPage = { value: 'scene=another-scene', title: 'another-scene' };
  assert.deepEqual(clipChoices(examples, ['first-scene', 'another-scene'], onPage), [FIRST, onPage]);
});

test('so can a stored run', () => {
  const onPage = { value: 'run=some-run', title: 'De Bruyne' };
  assert.deepEqual(clipChoices(examples, ['first-scene'], onPage), [FIRST, onPage]);
});

test('no example is listed twice', () => {
  assert.equal(new Set(EXAMPLES.map(({ scene }) => scene)).size, EXAMPLES.length);
  assert.equal(new Set(EXAMPLES.map(({ title }) => title)).size, EXAMPLES.length);
});
