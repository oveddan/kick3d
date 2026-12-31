// The curve of the ball's speed on the chart: over the whole move, and broken where the ball was not seen.
import assert from 'node:assert/strict';
import test from 'node:test';
import { joinsOf } from '../../app/explorer/src/show/curve_joins.js';
import { sceneNumbers } from '../../app/explorer/src/show/kick_numbers.js';
import { withoutLooseEnds } from '../../app/explorer/src/show/move_end.js';
import { modelOfSceneFile } from '../../app/explorer/src/show/scene_file.js';
import { drawnBallPoints, nearestBallPoint } from '../../app/explorer/src/show/scene_model.js';
import type { Player, SceneEvent, SceneModel } from '../../app/explorer/src/show/scene_model.js';
import { ballSpeedOf, highestOf, runnersOf } from '../../app/explorer/src/show/speeds.js';
import { Stories } from '../../app/explorer/src/show/story.js';
import type { StoryCurve } from '../../app/explorer/src/show/story.js';
import { present } from '../../app/explorer/src/show/type_helpers.js';

const SPEED = 10; // m/s, of a ball that rolls straight on
const FAR_OFF = 0.25; // metres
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

// Returns a whole move whose ball was measured at these times. Where its places are filled in they are far off.
function moveOf(ballTimes: readonly number[], filledTimes: readonly number[] = []): SceneModel {
  return {
    name: 'made-up', title: 'Made up', made: { how: '', date: '', byHand: [] },
    video: { address: '/none.mp4', framesPerSecond: FRAMES_PER_SECOND },
    players: [playerOf('scorer'), playerOf('keeper')],
    events: [eventAt('pass', -1), eventAt('shot', 0), eventAt('net', 1)],
    ball: {
      points: ballTimes.map((time) => ({ time, position: [SPEED * time, 0, 0] })),
      filled: filledTimes.map((time) => ({ time, position: [SPEED * time + FAR_OFF, 0, 0], kind: 'fitted' })),
      speedOffFoot: { value: SPEED, trust: 'good', reason: '', details: [] }, placeTrust: 'good', why: [],
    },
    angles: [], soundShot: 0, remarks: [], gaps: [],
  };
}

// Returns the ball's curve in the story of a move.
function ballCurveOf(ballTimes: readonly number[], filledTimes: readonly number[] = []): StoryCurve {
  const model = moveOf(ballTimes, filledTimes);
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

// Beside the shot, on the delivery and in the flight: every place where a number is read.
const isFilled = (time: number) => [-0.94, -0.5, 0.06, 0.08, 0.5].some((hole) => Math.abs(hole - time) < 0.001);
const [FILLED_TIMES, SEEN_TIMES] = [true, false].map((isWanted) => (
  timesFrom(-2.5, 1.5).filter((time) => isFilled(time) === isWanted)
));

test('filled places change no peak and no other number', () => {
  const [plain, filled] = [moveOf(SEEN_TIMES), moveOf(SEEN_TIMES, FILLED_TIMES)];
  assert.deepEqual(ballSpeedOf(filled), ballSpeedOf(plain));
  assert.deepEqual(highestOf(ballSpeedOf(filled)), highestOf(ballSpeedOf(plain)));
  assert.deepEqual(sceneNumbers(filled), sceneNumbers(plain));
  assert.deepEqual(nearestBallPoint(filled, 0.06), nearestBallPoint(plain, 0.06));
});

test('filled places are drawn, and doubt no other point', () => {
  const drawn = drawnBallPoints(moveOf(SEEN_TIMES, FILLED_TIMES));
  assert.deepEqual(drawn.map(({ time }) => time), timesFrom(-2.5, 1.5));
  assert.deepEqual(drawn.filter(({ kind }) => kind === 'fitted').map(({ time }) => time), FILLED_TIMES);
  assert.equal(drawn.some(({ isDoubtful }) => isDoubtful), false);
});

test('a faint line goes across a hole that is filled', () => {
  const seenTimes = [...timesFrom(-2.5, -2), ...timesFrom(-1.92, 1.5)]; // 0.08 s, as one instant of a run
  const joinsAcross = (filledTimes: readonly number[]) => joinsOf(ballCurveOf(seenTimes, filledTimes))
    .filter(([from, to]) => from.time < -1.95 && to.time > -1.95).length;
  assert.equal(joinsAcross([]), 0);
  assert.equal(joinsAcross([-1.98, -1.96, -1.94]), 1);
});

test('a filled place beside a doubtful point, on either side, is as doubtful, and no line leads across it', () => {
  const doubtfulTime = -2;
  const asDrawn = (filledTime: number) => {
    const seenTimes = timesFrom(-2.5, 1.5).filter((time) => Math.abs(time - filledTime) > 0.001);
    const model = moveOf(seenTimes, [filledTime]);
    const ball = present(model.ball);
    const points = ball.points.map((point) => (
      Math.abs(point.time - doubtfulTime) < 0.001 ? { ...point, position: [SPEED * point.time, 4, 0] as const } : point
    ));
    return { ...model, ball: { ...ball, points } };
  };
  for (const [filledTime, isDoubtful] of [[-2.02, true], [-1.98, true], [-1.9, false]] as const) {
    const model = asDrawn(filledTime);
    const drawn = drawnBallPoints(model).filter(({ kind }) => kind === 'fitted');
    assert.deepEqual(drawn.map((point) => point.isDoubtful), [isDoubtful]);
    const story = new Stories(model, sceneNumbers(model), runnersOf(model)).of('');
    const curve = present(story?.curves.find(({ breaksAtHoles }) => breaksAtHoles));
    assert.deepEqual(curve.filledTimes, isDoubtful ? [] : [filledTime]);
  }
});

// Whether a line joins the two parts of a curve, with a place every 0.04 s, that has no speed for so many
// steps between them. At some of those steps, counted from the first part, the place is filled or missing.
function isJoinedOver(steps: number, { filled = [], missing = [] }: { filled?: number[]; missing?: number[] } = {}): boolean {
  const STEP = 0.04;
  const instants = Array.from({ length: steps + 41 }, (_, index) => index - 20)
    .filter((instant) => ![...filled, ...missing].includes(instant));
  const joins = joinsOf({
    times: instants.map((instant) => instant * STEP),
    values: instants.map((instant) => (instant > 0 && instant < steps ? null : SPEED)),
    doubts: instants.map(() => false),
    breaksAtHoles: true,
    filledTimes: filled.map((instant) => instant * STEP),
  });
  return joins.length === 1;
}

test('a faint line is at most 0.25 s long, and 0.45 s where a filled place is under it', () => {
  assert.equal(isJoinedOver(6), true);
  assert.equal(isJoinedOver(7), false);
  assert.equal(isJoinedOver(11, { filled: [5] }), true);
  assert.equal(isJoinedOver(12, { filled: [5] }), false);
});

test('a filled place does not carry the faint line over another hole that is not filled', () => {
  assert.equal(isJoinedOver(9, { filled: [3], missing: [6] }), false);
  assert.equal(isJoinedOver(9, { filled: [3, 6] }), true);
});

test('filled places end with the move', () => {
  const lateTime = 2.5; // the players' 3D ends at 2
  const { ball } = withoutLooseEnds(moveOf([...SEEN_TIMES, 2.48, 2.52], [...FILLED_TIMES, lateTime]));
  assert.deepEqual(ball?.filled?.map(({ time }) => time), FILLED_TIMES);
});

test('the filled places of a scene file are read apart from the points, and not as measured', () => {
  const JOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow',
    'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee',
    'left_ankle', 'right_ankle',
  ];
  const file = {
    format: 'kick3d-scene', version: 1, name: 'made-up', title: 'Made up', joint_names: JOINT_NAMES,
    made: { how: 'live run', date: '2026-12-28', source: 'test', by_hand: [] },
    video: { path: 'video/none.mp4', fps: 50, width: 1920, height: 1080, frames: 100 },
    players: [], events: [], sound_shot: 0, quality: {},
    views: [{
      shot: 0, title: 'Angle 1', first_frame: 0, last_frame: 99, contact_frame: 50, speed: 1, used: true, why: [],
      times: [0], frames: [50], cameras: [[0, -50, 2, 1, 0, 0, 0, 0, -1, 0, 1, 0, 2000, 0.5]], fit_px: {},
    }],
    ball: {
      points: [0, 0.08].map((seconds) => ({ t: seconds, xyz: [1, 0, 0.1], kind: 'measured' })),
      filled: [{ t: 0.04, xyz: [1, 0, 0.1] }],
      speed_off_foot: { metres_per_second: null, verdict: null, show: false, why: [] },
    },
  };
  const { ball } = modelOfSceneFile(file);
  assert.deepEqual(ball?.points.map(({ time }) => time), [0, 0.08]);
  assert.deepEqual(ball?.filled, [{ time: 0.04, position: [1, 0, 0.1], kind: 'fitted' }]);
});
