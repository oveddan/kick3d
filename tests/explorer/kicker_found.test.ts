// When the joints of a picture count as the kicker's, and what the page says of a shot in which they do not.
import assert from 'node:assert/strict';
import test from 'node:test';
import type { RunEvent } from '../../app/explorer/src/live/run_model.js';
import { stepFacts } from '../../app/explorer/src/live/facts.js';
import { isKickerFound, KICKER_NOT_FOUND, LEAST_CONFIDENCE_OF_KICKER, SUREST_JOINTS } from '../../app/explorer/src/live/kicker_found.js';
import { applyEvent } from '../../app/explorer/src/live/run_events.js';
import { countOf } from '../../app/explorer/src/live/run_facts.js';
import { freshRun } from '../../app/explorer/src/live/run_model.js';
import { trackOf } from '../../app/explorer/src/live/shot_track.js';
import { shotsWith } from '../../app/explorer/src/live/stage_choice.js';

const CONTACT_FRAME = 40;
const seventeen = <Value>(value: Value) => Array.from({ length: 17 }, () => value);

// A run of two shots with a camera each: the joints of the first are sure, those of the second are not.
function runWithOneKicker(unsureJoints: object) {
  const ofShot = (shot: number, joints: object) => [
    { step: 'pick', shot, picked: true },
    { step: 'contact', shot, frame: CONTACT_FRAME },
    { step: 'camera', shot, frame: CONTACT_FRAME, accepted: true, camera: null },
    { step: 'joints', shot, frame: CONTACT_FRAME, xy: seventeen([100, 100]), ...joints },
  ];
  const events = [
    { step: 'cuts', shots: [[0, 100], [100, 200]] },
    ...ofShot(0, { conf: seventeen(0.8) }), ...ofShot(1, unsureJoints),
  ] as unknown as RunEvent[];
  return events.reduce((run, event) => applyEvent(run, event, 0), freshRun());
}

// the same numbers as in tests/test_workflow_order.py
test('the fifth surest joint decides', () => {
  assert.deepEqual([LEAST_CONFIDENCE_OF_KICKER, SUREST_JOINTS], [0.3, 5]);
  assert.equal(isKickerFound({ conf: seventeen(LEAST_CONFIDENCE_OF_KICKER) }), true);
  assert.equal(isKickerFound({ conf: seventeen(LEAST_CONFIDENCE_OF_KICKER - 0.01) }), false);
  // cut off by the edge of the picture: only his legs are sure
  assert.equal(isKickerFound({ conf: [...Array.from({ length: 11 }, () => 0.1), 0.75, 0.8, 0.85, 0.85, 0.89, 0.8] }), true);
  assert.equal(isKickerFound({ conf: [...Array.from({ length: 13 }, () => 0.1), 0.9, 0.9, 0.9, 0.9] }), false);
});

test('joints without a confidence are taken as they are', () => {
  assert.equal(isKickerFound({}), true);
  assert.equal(isKickerFound({ conf: null }), true);
  assert.equal(isKickerFound({ conf: [] }), true);
});

for (const [name, joints] of [
  ['a stored run, which still has the joints', { conf: seventeen(0.04) }],
  ['a run whose pipeline left them out', { conf: seventeen(0.04), xy: null, why: KICKER_NOT_FOUND }],
] as const) {
  test(`${name}: the shot is not counted, not drawn, and says why`, () => {
    const run = runWithOneKicker(joints);
    assert.deepEqual(countOf(run, 'joints'), { good: 1, answered: 2, of: 2 });
    assert.deepEqual(shotsWith(run, 'joints'), [0]);
    assert.deepEqual(run.joints.get(1), {});
    assert.equal(trackOf(run, 1).steps.find(({ look }) => look === 'stopped')?.words, KICKER_NOT_FOUND);
    assert.equal(JSON.stringify(stepFacts(run, 'joints', '')).includes('Kicker not found'), true);
  });
}
