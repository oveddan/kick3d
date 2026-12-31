// A foot that the ball placed: drawn faint, never as measured, and no speed of it is named as the peak.
import assert from 'node:assert/strict';
import test from 'node:test';
import { drawPerson } from '../../app/explorer/src/live_react/draw_person_3d.js';
import { drawMoveOn } from '../../app/explorer/src/live_react/draw_move_3d.js';
import { drawSource } from '../../app/explorer/src/live_react/draw_source.js';
import type { PageKit } from '../../app/explorer/src/live_react/page_kit.js';
import { moveMarks } from '../../app/explorer/src/live_react/source_marks.js';
import { COCO_BONES } from '../../app/explorer/src/live/run_model.js';
import { played, playerFrom, poseOf, toStoredScene } from '../../app/explorer/src/live/scene_play.js';
import type { FormatPlayer } from '../../app/explorer/src/live/stored_scene.js';
import { sureJoints } from '../../app/explorer/src/show/confidence.js';
import { displayTrack } from '../../app/explorer/src/show/display_track.js';
import { sceneNumbers } from '../../app/explorer/src/show/kick_numbers.js';
import { drawPlayersOfMove } from '../../app/explorer/src/show/person_drawing.js';
import { isPlacedFromBall, jointsPlacedFromBall, WEAK_OPACITY } from '../../app/explorer/src/show/placed_from_ball.js';
import { modelOfSceneFile } from '../../app/explorer/src/show/scene_file.js';
import { JOINT, isKickingLeg } from '../../app/explorer/src/show/scene_model.js';
import type { Camera, Place } from '../../app/explorer/src/show/space.js';
import type { Body, Player, SceneEvent, SceneModel } from '../../app/explorer/src/show/scene_model.js';
import { SceneWorld } from '../../app/explorer/src/show/scene_world.js';
import { passingFootOf, runnersOf } from '../../app/explorer/src/show/speeds.js';
import { Stories } from '../../app/explorer/src/show/story.js';
import { present } from '../../app/explorer/src/show/type_helpers.js';
import { WholeMove3d } from '../../app/explorer/src/story/whole_move.js';

const PASS = -1;
const FRAMES_PER_SECOND = 50;
const TIMES = Array.from({ length: 151 }, (_, index) => (index - 125) / FRAMES_PER_SECOND);
const PLACED = { start: PASS - 0.06, end: PASS + 0.06 };
const eventAt = (name: string, time: number): SceneEvent => ({ name, time, player: null });

// Returns where a joint is: the right foot swings through the ball, the left one a little faster.
function placeOf(joint: number, time: number): Place {
  const isRight = [JOINT.rightHip, JOINT.rightKnee, JOINT.rightAnkle].includes(joint);
  const speed = { [JOINT.rightAnkle]: 8, [JOINT.leftAnkle]: 9 }[joint] ?? 0;
  const height = { [JOINT.leftAnkle]: 0.1, [JOINT.rightAnkle]: 0.1, [JOINT.leftKnee]: 0.5, [JOINT.rightKnee]: 0.5 }[joint] ?? 1;
  return [0.2 * Math.sin(speed * 5 * (time - PASS)), isRight ? 0.2 : 0, height];
}

function playerOf(role: string, isPlaced: boolean): Player {
  const isPlacedAt = (time: number, joint: number) => (
    isPlaced && joint === JOINT.rightAnkle && time >= PLACED.start && time <= PLACED.end
  );
  return {
    id: role, role, name: null, kickingFoot: isPlaced ? 'right' : null, times: TIMES,
    joints: TIMES.map((time) => Array.from({ length: 19 }, (_, joint) => placeOf(joint, time))),
    support: TIMES.map((time) => Array.from({ length: 19 }, (_, joint) => (isPlacedAt(time, joint) ? 0 : 3))),
    placedFromBall: isPlaced ? [{ joint: JOINT.rightAnkle, ...PLACED }] : [],
    verdict: 'rough', why: [],
  };
}

function modelWith(passer: Player): SceneModel {
  return {
    name: 'made-up', title: 'Made up', made: { how: '', date: '', byHand: [] },
    video: { address: '/none.mp4', framesPerSecond: FRAMES_PER_SECOND },
    players: [playerOf('scorer', false), passer], events: [eventAt('pass', PASS), eventAt('shot', 0)],
    ball: null, angles: [], soundShot: 0, remarks: [], gaps: [],
  };
}

const worldOf = (model: SceneModel) => new SceneWorld(model, sceneNumbers(model));

test('a joint that the ball placed is drawn faint, where the ball has it, and is not among the measured', () => {
  const { players, weakPlayers } = worldOf(modelWith(playerOf('passer', true))).at(PASS);
  assert.equal(present(players.find(({ id }) => id === 'passer')).joints[JOINT.rightAnkle], null);
  const [faint, ...others] = weakPlayers;
  assert.equal(others.length, 0);
  assert.equal(faint.id, 'passer');
  assert.equal(Math.abs(present(faint.joints[JOINT.rightAnkle])[0]) < 0.02, true);
  // the rest of him is not drawn a second time
  assert.equal(present(faint.sureJoints)[JOINT.rightAnkle], null);
  assert.deepEqual(present(faint.sureJoints)[JOINT.leftAnkle], faint.joints[JOINT.leftAnkle]);
});

test('away from the touch, and without a placed joint, nothing is drawn faint', () => {
  assert.equal(worldOf(modelWith(playerOf('passer', true))).at(PASS - 0.5).weakPlayers.length, 0);
  assert.equal(worldOf(modelWith(playerOf('passer', false))).at(PASS).weakPlayers.length, 0);
});

test('a short hole before the touch leads to where the ball has the foot, not to where it is afterwards', () => {
  const passer = playerOf('passer', true);
  const isInHole = (time: number) => time > PLACED.start - 0.05 && time < PLACED.start - 0.001;
  const support = TIMES.map((time) => Array.from({ length: 19 }, (_, joint) => (
    joint === JOINT.rightAnkle && isInHole(time) ? 0 : 3
  )));
  const ankleAt = (time: number): Place => [time > PLACED.end + 0.001 ? 0.25 : 0, 0.2, 0.1];
  const joints = passer.joints.map((body, instant): Body => body.map((joint, index) => (
    index === JOINT.rightAnkle ? ankleAt(TIMES[instant]) : joint
  )));
  const track = displayTrack({ ...passer, support, joints }, { isSmooth: false, isRepaired: true });
  const drawn = present(track.joints[TIMES.findLastIndex(isInHole)][JOINT.rightAnkle]);
  assert.equal(Math.abs(drawn[0]) < 0.01, true, `${drawn[0]} m aside`);
});

test('a placed joint counts as not measured even where the file counts views for it', () => {
  const placed = { ...playerOf('passer', true), support: null };
  assert.equal(sureJoints(placed, TIMES.indexOf(PASS))[JOINT.rightAnkle], null);
});

test('the speed of a placed foot is in doubt and has no peak, and the other foot does not take its place', () => {
  const foot = present(passingFootOf(playerOf('passer', true), PASS));
  assert.equal(foot.peak, null);
  foot.times.forEach((time, index) => {
    const restsOnPlaced = time > PLACED.start - 0.03 && time < PLACED.end + 0.03;
    if (foot.values[index] !== null) assert.equal(foot.doubts[index], restsOnPlaced);
  });
  assert.equal(foot.values.some((value, index) => value !== null && foot.doubts[index]), true);
});

test('the chart names a peak for a measured passing foot only', () => {
  const calloutsOf = (isPlaced: boolean) => {
    const model = modelWith(playerOf('passer', isPlaced));
    const story = present(new Stories(model, sceneNumbers(model), runnersOf(model)).of('passer'));
    assert.equal(story.curves.some(({ name }) => name === 'Passing foot'), true);
    return story.callouts.filter(({ text }) => text.startsWith('foot'));
  };
  assert.equal(calloutsOf(false).length, 1);
  assert.equal(calloutsOf(true).length, 0);
});

test('the foot of the pass is not the leg of the kick', () => {
  assert.equal(isKickingLeg(playerOf('passer', true), 0, JOINT.rightAnkle), false);
});

test('between two instants a joint is placed if it is at either of them', () => {
  const player = { times: [0, 0.02, 0.04, 0.06, 0.08], placedFromBall: [{ joint: JOINT.rightAnkle, start: 0.04, end: 0.04 }] };
  const isPlacedAt = (time: number) => isPlacedFromBall(player, time, JOINT.rightAnkle);
  assert.deepEqual([0.01, 0.03, 0.04, 0.05, 0.07].map(isPlacedAt), [false, true, true, true, false]);
});

test('between two stretches of a placed joint it is measured', () => {
  const spanAt = (time: number) => ({ joint: JOINT.rightAnkle, start: time, end: time });
  const player = { times: [0, 0.02, 0.04, 0.06, 0.08], placedFromBall: [spanAt(0), spanAt(0.08)] };
  assert.deepEqual([0, 0.04, 0.08].map((time) => jointsPlacedFromBall(player, time).size), [1, 0, 1]);
});

// A canvas that only writes down how strongly and in what color each line is drawn.
function canvasThatNotes(): { readonly canvas: CanvasRenderingContext2D; readonly lines: { opacity: number; colour: string }[] } {
  const lines: { opacity: number; colour: string }[] = [];
  const nothing = () => undefined;
  const canvas = {
    globalAlpha: 1, strokeStyle: '', fillStyle: '', lineWidth: 1, setLineDash: nothing, beginPath: nothing,
    moveTo: nothing, lineTo: nothing, arc: nothing, fill: nothing, drawImage: nothing,
    stroke() { lines.push({ opacity: this.globalAlpha, colour: this.strokeStyle }); },
  };
  return { canvas: canvas as unknown as CanvasRenderingContext2D, lines };
}

const FILE_PLAYER: FormatPlayer = {
  role: 'passer', times: [0, 0.02, 0.04], joints: Array.from({ length: 3 }, () => (
    Array.from({ length: 17 }, (_, joint) => placeOf(joint, PASS))
  )),
  placed_from_ball: [{ joint: JOINT.rightAnkle, from: 0.02, to: 0.04 }],
};

const KIT = { colours: { pitch: '#123456', trail: '#654321' } } as unknown as PageKit;
const fileScene = () => played(toStoredScene({ players: [FILE_PLAYER], ball: { points: [] }, events: [] }));

test('the live page draws the limb to a placed joint as faint as the page of the scenes, and the others solid', () => {
  const passer = playerFrom(FILE_PLAYER);
  const strengthsAt = (time: number) => {
    const { canvas, lines } = canvasThatNotes();
    drawPerson(canvas, (place) => [place[0], place[2], 5], 100, {
      joints: present(poseOf(passer, time, 0.05)), sure: new Set(COCO_BONES), faint: jointsPlacedFromBall(passer, time), colour: '#123456',
    }, 1);
    assert.equal(canvas.globalAlpha, 1);
    return lines.map(({ opacity }) => opacity);
  };
  assert.equal(strengthsAt(0).every((opacity) => opacity === 1), true);
  const strengths = strengthsAt(0.02);
  assert.equal(strengths.filter((opacity) => opacity === WEAK_OPACITY).length, 1);
  assert.equal(strengths.filter((opacity) => opacity === 1).length, strengths.length - 1);
});

test('the page of the scenes reads the placed joints of a file, by the names of its joints', () => {
  // in another order than the page's own: the right ankle first
  const names = [
    'right_ankle', 'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow',
    'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle',
  ];
  const body = names.map((_, joint): Place => [joint, 0, 1]);
  const { players } = modelOfSceneFile({
    format: 'kick3d-scene', version: 1, joint_names: names, video: { path: 'video/clip.mp4', fps: FRAMES_PER_SECOND },
    players: [{
      id: 'passer', role: 'passer', times: [0, 0.02], joints: [body, body], support: [names.map(() => 3), names.map((_, joint) => (joint ? 3 : 0))],
      placed_from_ball: [{ joint: 0, from: 0.02, to: 0.02 }], verdict: 'rough', why: [],
    }],
    made: { how: 'live run', date: '2026-12-28', source: 'test', by_hand: [] }, ball: null, events: [], sound_shot: 0, quality: {},
    views: [{
      shot: 0, title: 'Angle 1', first_frame: 0, last_frame: 99, contact_frame: 50, speed: 1, used: true, why: [],
      times: [0], frames: [50], cameras: [[0, -50, 2, 1, 0, 0, 0, 0, -1, 0, 1, 0, 2000, 0.5]], fit_px: {},
    }],
  });
  assert.deepEqual(present(players[0]).placedFromBall, [{ joint: JOINT.rightAnkle, start: 0.02, end: 0.02 }]);
});

test('the live page has the placed joints of a finished scene', () => {
  const scene = toStoredScene({ players: [FILE_PLAYER], ball: { points: [] }, events: [] });
  assert.deepEqual(scene.players[0].placedFromBall, [{ joint: JOINT.rightAnkle, start: 0.02, end: 0.04 }]);
});

test('the whole move on the live page draws the passer\'s placed leg faint', () => {
  const scene = fileScene();
  const { canvas, lines } = canvasThatNotes();
  drawMoveOn(canvas, { toCanvas: (place) => [place[0], place[2], 5], focal: 100, tilt: 0, thickness: 1 }, scene, 0.02, KIT);
  assert.equal(lines.filter(({ opacity }) => opacity === WEAK_OPACITY).length, 1);
});

test('the page without React draws the passer\'s placed leg faint too', () => {
  const player = playerFrom(FILE_PLAYER);
  const faintLimbsAt = (time: number) => {
    const { canvas, lines } = canvasThatNotes();
    drawPlayersOfMove(canvas, (place) => [place[0], place[2], 5], 100, [{ player, joints: poseOf(player, time, 0.05), colour: '#123456' }], time, 1);
    assert.equal(canvas.globalAlpha, 1);
    assert.equal(lines.some(({ opacity }) => opacity === 1), true);
    return lines.filter(({ opacity }) => opacity === WEAK_OPACITY).length;
  };
  assert.deepEqual([0, 0.02].map(faintLimbsAt), [0, 1]);
});

test('on the source pictures the placed leg is faint, and the rest of him solid', () => {
  const camera: Camera = [0, -50, 2, 1, 0, 0, 0, 0, -1, 0, 1, 0, 2000, 0];
  const view = { shot: 0, why: null, times: [0, 0.02], frames: [1, 2], cameras: [camera, camera] };
  const bonesDrawnAt = (instant: number) => {
    const { canvas, lines } = canvasThatNotes();
    const marks = moveMarks(fileScene(), KIT).marksAt(view, instant, 0);
    const picture = { picture: {} as CanvasImageSource, pictureWidth: 1920 };
    drawSource({ drawing: canvas, width: 1920, height: 1080 }, picture, { centre: [960, 540], width: 1920, height: 1080 }, marks, false);
    assert.equal(canvas.globalAlpha, 1);
    return [1, WEAK_OPACITY].map((strength) => lines.filter(({ opacity }) => opacity === strength).length / 2); // each has a dark edge
  };
  const [bones] = bonesDrawnAt(0);
  assert.deepEqual(bonesDrawnAt(0), [bones, 0]);
  assert.deepEqual(bonesDrawnAt(1), [present(bones) - 1, 1]);
});

test('the build-up in 3D draws the placed leg pale', () => {
  const move = new WholeMove3d(fileScene(), false);
  const palePartsAt = (time: number) => {
    move.show(time, 1, 0.001);
    let count = 0;
    move.children[0]?.traverse((part) => {
      if (part.visible && 'material' in part && (part.material as { readonly opacity: number }).opacity < 1) count += 1;
    });
    return count;
  };
  assert.equal(palePartsAt(0), 1); // his shadow
  assert.equal(palePartsAt(0.02), 3); // and the shin with the ankle
});
