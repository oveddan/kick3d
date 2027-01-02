// The view through a player's eyes: where it is, which way it looks, and what it does where the head was
// not measured.
import assert from 'node:assert/strict';
import test from 'node:test';
import { cross, cutPiece, rowsOf, toPicture } from '../../app/explorer/src/show/camera_math.js';
import { eyeViewAt, placeOfEyes, rowsOfHead } from '../../app/explorer/src/show/eye_view.js';
import { degreesBetween } from '../../app/explorer/src/show/head.js';
import { sceneNumbers } from '../../app/explorer/src/show/kick_numbers.js';
import { HEAD, JOINT } from '../../app/explorer/src/show/scene_model.js';
import type { Body, Joint, Player, SceneModel } from '../../app/explorer/src/show/scene_model.js';
import { SceneWorld, withoutHeadOf } from '../../app/explorer/src/show/scene_world.js';
import type { Camera, Place } from '../../app/explorer/src/show/space.js';
import { averageTurn, degreesApart, rowsOfTurn, turnBetween, turnOfRows } from '../../app/explorer/src/show/turning.js';
import { present } from '../../app/explorer/src/show/type_helpers.js';

const STEP = 1 / 60;
const TIMES = Array.from({ length: 121 }, (_, instant) => instant * STEP);
const radians = (degrees: number) => (degrees * Math.PI) / 180;

// Which way a head looks, in degrees: `yaw` to the left of the trunk, which faces along x, `pitch` up.
interface Look { readonly yaw: number; readonly pitch: number }
const AHEAD: Look = { yaw: 0, pitch: 0 };

const directionOf = ({ yaw, pitch }: Look): Place => [
  Math.cos(radians(pitch)) * Math.cos(radians(yaw)), Math.cos(radians(pitch)) * Math.sin(radians(yaw)), Math.sin(radians(pitch)),
];

// Returns a body that stands at the middle of the goal line and looks that way.
function bodyLooking(look: Look): Joint[] {
  const forward = directionOf(look);
  const right: Place = [Math.sin(radians(look.yaw)), -Math.cos(radians(look.yaw)), 0];
  const up = cross(right, forward);
  const inHead = (ahead: number, aside: number, above: number): Place => [
    forward[0] * ahead + right[0] * aside + up[0] * above,
    forward[1] * ahead + right[1] * aside + up[1] * above,
    1.7 + forward[2] * ahead + right[2] * aside + up[2] * above,
  ];
  const body: Joint[] = Array.from({ length: 19 }, () => null);
  body[JOINT.nose] = inHead(0.1, 0, -0.03);
  body[JOINT.leftEye] = inHead(0.08, -0.03, 0.03);
  body[JOINT.rightEye] = inHead(0.08, 0.03, 0.03);
  body[JOINT.leftEar] = inHead(0, -0.08, 0);
  body[JOINT.rightEar] = inHead(0, 0.08, 0);
  body[JOINT.leftShoulder] = [0, 0.2, 1.45];
  body[JOINT.rightShoulder] = [0, -0.2, 1.45];
  body[JOINT.leftHip] = [0, 0.1, 0.95];
  body[JOINT.rightHip] = [0, -0.1, 0.95];
  return body;
}
const without = (body: Body, ...joints: number[]): Joint[] => (
  body.map((joint, index) => (joints.includes(index) ? null : joint))
);
const FACE = [JOINT.nose, JOINT.leftEye, JOINT.rightEye, JOINT.leftEar, JOINT.rightEar];

function sceneOf(bodyAt: (time: number) => Body, times: readonly number[] = TIMES): SceneModel {
  const player: Player = {
    id: 'scorer', role: 'scorer', name: null, kickingFoot: null, times, joints: times.map(bodyAt),
    support: null, verdict: 'good', why: [],
  };
  return {
    name: 'made-up', title: 'Made up', made: { how: '', date: '', byHand: [] },
    video: { address: '/none.mp4', framesPerSecond: 60 }, players: [player, { ...player, id: 'keeper', role: 'keeper', times: [], joints: [] }],
    events: [], ball: null, angles: [], soundShot: 0, remarks: [], gaps: [],
  };
}
const cameraAt = (scene: SceneModel, time: number): Camera => present(eyeViewAt(scene, 'scorer', time)).camera;
const lookAt = (scene: SceneModel, time: number): Place => rowsOf(cameraAt(scene, time))[2];
const isNear = (value: number, expected: number, within: number, what = '') => (
  assert.equal(Math.abs(value - expected) <= within, true, `${what} ${value}, not ${expected}`)
);

test('the view looks where the head looks: ahead, down, to either side and back', () => {
  const looks: Look[] = [AHEAD, { yaw: 0, pitch: -60 }, { yaw: 70, pitch: 0 }, { yaw: -70, pitch: -20 }, { yaw: 100, pitch: 10 }];
  for (const look of looks) {
    isNear(degreesBetween(lookAt(sceneOf(() => bodyLooking(look)), 1), directionOf(look)), 0, 1, `yaw ${look.yaw} pitch ${look.pitch}`);
  }
});

test('what is to his left is on the left of the picture, and what is high is at the top', () => {
  const [across, down] = present(toPicture(cameraAt(sceneOf(() => bodyLooking(AHEAD)), 1), [10, 3, 4]));
  assert.equal(across < 960, true);
  assert.equal(down < 540, true);
});

test('the picture is 120 degrees wide', () => {
  const camera = cameraAt(sceneOf(() => bodyLooking(AHEAD)), 1);
  const [right, , forward] = rowsOf(camera);
  const wide = Math.sqrt(3); // of 60 degrees to either side
  const edge: Place = [camera[0] + forward[0] + wide * right[0], camera[1] + forward[1] + wide * right[1], camera[2] + forward[2] + wide * right[2]];
  isNear(present(toPicture(camera, edge))[0], 1920, 0.001);
});

test('the eyes are between the eyes, else at the nose, between the ears, or above the shoulders', () => {
  const body = bodyLooking(AHEAD);
  const { nose, leftEye, leftEar } = JOINT;
  isNear(present(placeOfEyes(body))[0], 0.08, 1e-9);
  isNear(present(placeOfEyes(without(body, leftEye)))[0], 0.1, 1e-9);
  isNear(present(placeOfEyes(without(body, leftEye, nose)))[0], 0, 1e-9);
  isNear(present(placeOfEyes(without(body, leftEye, nose, leftEar)))[2], 1.7, 1e-9);
  assert.equal(placeOfEyes(without(body, leftEye, nose, leftEar, JOINT.leftShoulder)), null);
});

test('with one ear missing the line of the eyes says which way is right', () => {
  const look = { yaw: 30, pitch: 0 };
  const rows = present(rowsOfHead(without(bodyLooking(look), JOINT.rightEar)));
  isNear(degreesBetween(rows[2], directionOf(look)), 0, 2);
});

test('a head whose points are nearly on one line says nothing', () => {
  const body = bodyLooking(AHEAD);
  const flat = body.map((joint, index): Joint => (
    joint && [JOINT.nose, JOINT.leftEye, JOINT.rightEye].includes(index) ? [0.01, joint[1], 1.7] : joint
  ));
  assert.equal(rowsOfHead(flat), null);
  assert.equal(rowsOfHead(without(body, ...FACE)), null);
});

test('a short hole keeps the direction there was', () => {
  const look = { yaw: 60, pitch: -30 };
  const scene = sceneOf((time) => (time > 0.8 && time < 1.2 ? without(bodyLooking(look), ...FACE) : bodyLooking(look)));
  isNear(degreesBetween(lookAt(scene, 1), directionOf(look)), 0, 1);
});

test('after a long hole the view turns to where the shoulders face', () => {
  const look = { yaw: 60, pitch: -30 };
  const scene = sceneOf((time) => (time > 0.5 ? without(bodyLooking(look), ...FACE) : bodyLooking(look)));
  isNear(degreesBetween(lookAt(scene, 0.4), directionOf(look)), 0, 1);
  isNear(degreesBetween(lookAt(scene, 1.8), directionOf(AHEAD)), 0, 1);
});

test('a head that is back to front for a moment does not turn the view', () => {
  const scene = sceneOf((time) => bodyLooking(Math.abs(time - 1) < 0.06 ? { yaw: 180, pitch: 0 } : AHEAD));
  for (const time of [0.9, 1, 1.1]) isNear(degreesBetween(lookAt(scene, time), directionOf(AHEAD)), 0, 1);
});

test('a nose measured behind the ears does not turn the view', () => {
  const scene = sceneOf((time) => {
    const body = bodyLooking(AHEAD);
    if (Math.abs(time - 1) > 0.06) return body;
    return body.map((joint, index): Joint => (joint && index < JOINT.leftEar ? [-joint[0], joint[1], joint[2]] : joint));
  });
  isNear(degreesBetween(lookAt(scene, 1), directionOf(AHEAD)), 0, 1);
});

test('jitter is taken out, and a real turn of the head stays', () => {
  const jitter = (time: number) => (Math.round(time / STEP) % 2 ? 4 : -4);
  const shaking = sceneOf((time) => bodyLooking({ yaw: jitter(time), pitch: 0 }));
  isNear(degreesBetween(lookAt(shaking, 1), lookAt(shaking, 1 + STEP)), 0, 0.3);
  // from 0 to 80 degrees in 0.4 s, and it stays there
  const turning = sceneOf((time) => bodyLooking({ yaw: 80 * Math.min(1, Math.max(0, (time - 0.8) / 0.4)), pitch: 0 }));
  isNear(degreesBetween(lookAt(turning, 1), directionOf({ yaw: 40, pitch: 0 })), 0, 1);
  isNear(degreesBetween(lookAt(turning, 1.4), directionOf({ yaw: 80, pitch: 0 })), 0, 1);
});

test('the view crosses a gap in the measured times without a jump', () => {
  const times = TIMES.filter((time) => time < 0.8 || time > 1.1);
  const scene = sceneOf((time) => bodyLooking({ yaw: 40 * time, pitch: 0 }), times);
  for (let time = 0.6; time < 1.3; time += 0.01) {
    isNear(degreesBetween(lookAt(scene, time), lookAt(scene, time + 0.01)), 0.4, 0.3, `at ${time}`);
  }
});

test('before and after he was measured the nearest view is held, and says so', () => {
  const scene = sceneOf(() => bodyLooking(AHEAD));
  assert.equal(present(eyeViewAt(scene, 'scorer', 1)).isMeasured, true);
  for (const time of [-3, 9]) {
    const view = present(eyeViewAt(scene, 'scorer', time));
    assert.equal(view.isMeasured, false);
    isNear(degreesBetween(rowsOf(view.camera)[2], directionOf(AHEAD)), 0, 1);
  }
});

test('a player without 3D, or one who is not there, has no eyes to look through', () => {
  const scene = sceneOf(() => bodyLooking(AHEAD));
  assert.equal(eyeViewAt(scene, 'keeper', 1), null);
  assert.equal(eyeViewAt(scene, 'nobody', 1), null);
});

test('he does not see his own head, but the rest of himself', () => {
  const scene = sceneOf(() => bodyLooking(AHEAD));
  const things = new SceneWorld(scene, sceneNumbers(scene)).at(1);
  const [himself] = withoutHeadOf(things, 'scorer').players;
  assert.equal(himself.joints[HEAD.centre], null);
  assert.equal(himself.joints[HEAD.pointer], null);
  assert.equal(himself.joints[JOINT.leftHip] !== null, true);
  const [other] = withoutHeadOf(things, 'keeper').players;
  assert.equal(other.joints[HEAD.centre] !== null, true);
});

test('his eyes are one of the places to look from in a whole move, and only where he has 3D', () => {
  const viewpointsOf = (scene: SceneModel) => new SceneWorld(scene, sceneNumbers(scene)).viewpoints();
  const scene = { ...sceneOf(() => bodyLooking(AHEAD)), name: 'k3d-made-up-all' };
  const move: SceneModel = { ...scene, players: [...scene.players.slice(0, 1), { ...scene.players[0], id: 'passer', role: 'passer' }] };
  assert.deepEqual(viewpointsOf(move).filter(({ eyesOf }) => eyesOf).map(({ key, eyesOf }) => [key, eyesOf]), [['eyes', 'scorer']]);
  const without3d: SceneModel = { ...move, players: move.players.map((player) => ({ ...player, times: [], joints: [] })) };
  assert.equal(viewpointsOf(without3d).some(({ eyesOf }) => eyesOf), false);
});

test('a turn goes to a quaternion and back, and half the way between two is half the angle', () => {
  const turns = [AHEAD, { yaw: 120, pitch: 20 }, { yaw: 180, pitch: -50 }, { yaw: -90, pitch: 70 }]
    .map((look) => present(rowsOfHead(bodyLooking(look))));
  for (const rows of turns) {
    rowsOfTurn(turnOfRows(rows)).flat().forEach((value, index) => isNear(value, rows.flat()[index], 1e-9));
  }
  const [first, second] = turns.map(turnOfRows);
  isNear(degreesApart(first, turnBetween(first, second, 0.5)), degreesApart(first, second) / 2, 1e-6);
  const opposite = second.map((value) => -value) as unknown as typeof second;
  isNear(degreesApart(second, averageTurn([{ turn: second, weight: 1 }, { turn: opposite, weight: 2 }])), 0, 1e-4);
});

test('a limb that reaches behind the camera is cut there, not left out', () => {
  const camera = cameraAt(sceneOf(() => bodyLooking(AHEAD)), 1);
  const piece = present(cutPiece(camera, [2.08, 0, 1.7], [-1.92, 0, 1.7], 0.3));
  assert.equal(piece.startShare, 0);
  isNear(piece.end[0], camera[0] + 0.3, 0.01);
  assert.equal(cutPiece(camera, [-1, 0, 1.7], [-2, 0, 1.7], 0.3), null);
});
