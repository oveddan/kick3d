// The curve of the ball's speed on the chart: over the whole move, and broken where the ball was not seen.
import assert from 'node:assert/strict';
import test from 'node:test';
import { joinsOf } from '../../app/explorer/src/show/curve_joins.js';
import { sceneNumbers } from '../../app/explorer/src/show/kick_numbers.js';
import type { Player, SceneEvent, SceneModel } from '../../app/explorer/src/show/scene_model.js';
import { runnersOf } from '../../app/explorer/src/show/speeds.js';
import { Stories } from '../../app/explorer/src/show/story.js';
import type { StoryCurve } from '../../app/explorer/src/show/story.js';
import { present } from '../../app/explorer/src/show/type_helpers.js';

const SPEED = 10; // m/s, of a ball that rolls straight on
const FRAMES_PER_SECOND = 50;
const JOINT_COUNT = 19;
const eventAt = (name: string, time: number): SceneEvent => ({ name, time, player: null });

// Returns the times of every picture from one to another.
const timesFrom = (start: number, end: number): number[] => Array.from(
  { length: Math.round((end - start) * FRAMES_PER_SECOND) + 1 },
  (_, index) => start + index / FRAMES_PER_SECOND,
);

const TIMES = timesFrom(-3, 2);
const playerOf = (role: string): Player => ({
  id: role, role, name: null, kickingFoot: null, times: TIMES,
  joints: TIMES.map(() => Array.from({ length: JOINT_COUNT }, () => [0, 0, 1] as const)),
  support: null, verdict: 'good', why: [],
});

// Returns the ball's curve in the story of a whole move whose ball was measured at these times, but for those
// at which it was worked out.
function ballCurveOf(ballTimes: readonly number[], fittedTimes: readonly number[] = []): StoryCurve {
  const model: SceneModel = {
    name: 'made-up', title: 'Made up', made: { how: '', date: '', byHand: [] },
    video: { address: '/none.mp4', framesPerSecond: FRAMES_PER_SECOND },
    players: [playerOf('scorer'), playerOf('keeper')],
    events: [eventAt('pass', -1), eventAt('shot', 0), eventAt('net', 1)],
    ball: {
      points: ballTimes.map((time) => ({ time, position: [SPEED * time, 0, 0], ...(fittedTimes.includes(time) && { kind: 'fitted' as const }) })),
      speedOffFoot: { value: SPEED, trust: 'good', reason: '', details: [] }, placeTrust: 'good', why: [],
    },
    angles: [], soundShot: 0, remarks: [], gaps: [],
  };
  const story = new Stories(model, sceneNumbers(model), runnersOf(model)).of('');
  return present(story?.curves.find(({ name }) => name === 'Ball along its path'));
}

// Returns the times at which a curve has a speed.
const knownTimes = ({ times, values }: StoryCurve) => times.filter((_, index) => values[index] !== null);

test('the ball has its curve from its first place to its last, before the delivery and after the goal', () => {
  const curve = ballCurveOf(timesFrom(-2.5, 1.5));
  assert.equal(curve.times[0], -2.5);
  assert.equal(curve.times.at(-1), 1.5);
  const known = knownTimes(curve);
  assert.equal(known[0] < -2.4, true);
  assert.equal(present(known.at(-1)) > 1.4, true);
});

test('where the ball was not seen its curve breaks, and no line goes across', () => {
  const curve = ballCurveOf([...timesFrom(-2.5, -2), ...timesFrom(-1.9, 1.5)]);
  const nullTimes = curve.times.filter((_, index) => curve.values[index] === null);
  assert.equal(nullTimes.some((time) => Math.abs(time + 2) < 0.03), true);
  assert.equal(nullTimes.some((time) => Math.abs(time + 1.9) < 0.03), true);
  const isAcrossHole = joinsOf(curve).some(([from, to]) => from.time < -1.95 && to.time > -1.95);
  assert.equal(isAcrossHole, false);
});

test('a faint line still joins the curve across a touch', () => {
  const joins = joinsOf(ballCurveOf(timesFrom(-2.5, 1.5)));
  assert.equal(joins.filter(([from, to]) => from.time < 0 && to.time > 0).length, 1);
});

test('where the ball was worked out and not measured its speed is in doubt, so it is never the highest', () => {
  const ballTimes = timesFrom(-2.5, 1.5);
  const fittedTimes = ballTimes.slice(20, 22);
  const { times, doubts } = ballCurveOf(ballTimes, fittedTimes);
  assert.deepEqual(times.filter((_, index) => doubts[index]), fittedTimes);
});
