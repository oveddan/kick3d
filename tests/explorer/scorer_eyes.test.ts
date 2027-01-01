// The live page's view of the whole move through the scorer's eyes: when its button is there, what it changes, and what is drawn.
import assert from 'node:assert/strict';
import test from 'node:test';
import { freshState, reduce } from '../../app/explorer/src/live/page_state.js';
import type { PageAction, PageState } from '../../app/explorer/src/live/page_state.js';
import type { RunEvent } from '../../app/explorer/src/live/run_model.js';
import { played } from '../../app/explorer/src/live/scene_play.js';
import { scorerEyes } from '../../app/explorer/src/live/scorer_eyes.js';
import { screenOf } from '../../app/explorer/src/live/screen.js';
import { NOTHING_SELECTED } from '../../app/explorer/src/live/selection_url.js';
import type { ScenePlayer, StoredScene } from '../../app/explorer/src/live/stored_scene.js';
import type { Place } from '../../app/explorer/src/show/space.js';
import { present } from '../../app/explorer/src/show/type_helpers.js';
import { drawMoveThroughEyes } from '../../app/explorer/src/live_react/draw_move_3d.js';
import type { PageKit } from '../../app/explorer/src/live_react/page_kit.js';

const TIMES = Array.from({ length: 61 }, (_, instant) => (instant - 30) / 30);
const SIZE = { width: 1600, height: 900 };
// A body that stands at a place and looks towards the goal line, `down` being how far its nose and eyes are below its ears.
const bodyAt = ([forward, sideways]: Place, down = 0): (Place | null)[] => [
  [forward - 0.1, sideways, 1.67 - down], [forward - 0.08, sideways - 0.03, 1.73 - down], [forward - 0.08, sideways + 0.03, 1.73 - down],
  [forward, sideways - 0.08, 1.7], [forward, sideways + 0.08, 1.7],
  [forward, sideways - 0.2, 1.45], [forward, sideways + 0.2, 1.45], [forward, sideways - 0.3, 1.2], [forward, sideways + 0.3, 1.2],
  [forward, sideways - 0.3, 0.95], [forward, sideways + 0.3, 0.95], [forward, sideways - 0.1, 0.95], [forward, sideways + 0.1, 0.95],
  [forward, sideways - 0.1, 0.5], [forward, sideways + 0.1, 0.5], [forward, sideways - 0.1, 0.1], [forward, sideways + 0.1, 0.1],
];
const playerAt = (role: string, place: Place, downAt: (time: number) => number = () => 0): ScenePlayer => (
  { role, times: TIMES, joints: TIMES.map((time) => bodyAt(place, downAt(time))), track: TIMES.map(() => [place[0], place[1]] as const) }
);
const SCORER_STANDS: Place = [12, 0, 0];
const sceneWith = (...players: ScenePlayer[]): StoredScene => ({ players, ball: TIMES.map((t) => ({ t, xyz: [8, 0, 1], kind: 'measured' })), events: [] });
const SCENE = sceneWith(playerAt('scorer', SCORER_STANDS), playerAt('keeper', [1, 0, 0]), playerAt('passer', [20, 0, 0]));

// The page with a finished run whose whole move is this scene.
function pageWith(scene: StoredScene): PageState {
  const address = '/scene.json';
  const events = [{ step: 'whole_start' }, { step: 'whole_scene', address }, { step: 'whole_done' }] as unknown as RunEvent[];
  const opened = reduce(freshState(NOTHING_SELECTED, null, false), { type: 'stored events', events, now: 0 });
  const run = { ...opened.run, whole: { ...present(opened.run.whole), address, scene } };
  return { ...opened, run, selection: { step: 'whole', shot: null } };
}
const after = (state: PageState, ...actions: PageAction[]) => actions.reduce(reduce, state);

test('the button is there with the whole move, is off as it opens, and goes on and off', () => {
  const page = pageWith(SCENE);
  assert.equal(screenOf(page).stage.kind, 'whole move in 3D');
  assert.equal(screenOf(page).isThroughEyes, false);
  const through = after(page, { type: 'through the eyes', isThrough: true });
  assert.equal(screenOf(through).isThroughEyes, true);
  assert.equal(page.isThroughEyes, false); // the state that was given is as it was
  assert.equal(screenOf(after(through, { type: 'through the eyes', isThrough: false })).isThroughEyes, false);
});

test('there is no button without a scorer, or beside another stage', () => {
  assert.equal(screenOf(pageWith(sceneWith(playerAt('keeper', [1, 0, 0])))).isThroughEyes, null);
  assert.equal(screenOf({ ...pageWith(SCENE), selection: { step: 'cuts', shot: null } }).isThroughEyes, null);
});

test('another step ends the view, as it does the other switches', () => {
  const through = after(pageWith(SCENE), { type: 'through the eyes', isThrough: true });
  assert.equal(after(through, { type: 'step clicked', step: 'cuts' }).isThroughEyes, false);
});

test('a new run opens in the usual view', () => {
  const through = after(pageWith(SCENE), { type: 'through the eyes', isThrough: true });
  assert.equal(after(through, { type: 'new run', wantedMode: null }).isThroughEyes, false);
});

test('without any head the shoulders say where he looks; without those either there is no view, also where it was on', () => {
  const scorerWithout = (hiddenJoints: number) => { // the first ones: the head, then the shoulders
    const scorer = playerAt('scorer', SCORER_STANDS);
    return sceneWith({ ...scorer, joints: scorer.joints.map((body) => body.map((joint, index) => (index < hiddenJoints ? null : joint))) });
  };
  assert.equal(screenOf(pageWith(scorerWithout(5))).isThroughEyes, false);
  const on = after(pageWith(scorerWithout(7)), { type: 'through the eyes', isThrough: true });
  assert.equal(screenOf(on).isThroughEyes, null);
  assert.equal(scorerEyes(played(scorerWithout(7)), 0, SIZE), null);
});

test('in a move that is not finished, with ten bodies a second, he counts as measured between two of them', () => {
  const sparse = playerAt('scorer', SCORER_STANDS);
  const isKept = (_: unknown, index: number) => index % 3 === 0;
  const scene = sceneWith({ ...sparse, times: sparse.times.filter(isKept), joints: sparse.joints.filter(isKept), track: sparse.track.filter(isKept) });
  assert.equal(present(scorerEyes(played(scene, 0.15), 0.05, SIZE)).isMeasured, true);
});

test('the view stands at his eyes, looks where his head looks, and goes down with it', () => {
  const nodding = played(sceneWith(playerAt('scorer', SCORER_STANDS, (time) => (time > 0 ? 0.1 : 0))));
  const level = present(scorerEyes(nodding, -0.7, SIZE));
  assert.equal(Math.hypot(level.camera[0] - 11.92, level.camera[1], level.camera[2] - 1.73) < 0.01, true);
  assert.equal(Math.abs(level.tilt) < 0.02, true);
  const [across] = present(level.toCanvas([0, 0, 1.7]));
  assert.equal(Math.abs(across - SIZE.width / 2) < 2, true);
  assert.equal(level.toCanvas([20, 0, 1]), null); // behind him
  assert.equal(present(scorerEyes(nodding, 0.7, SIZE)).tilt > 0.6, true);
});

test('before he was measured his nearest view is held, and it says so', () => {
  const shown = played(SCENE);
  assert.equal(present(scorerEyes(shown, 0, SIZE)).isMeasured, true);
  assert.equal(present(scorerEyes(shown, -5, SIZE)).isMeasured, false);
});

test('a line that goes behind him is cut, and no line joins two pieces across what is behind him', () => {
  const { pathToCanvas } = present(scorerEyes(played(SCENE), 0, SIZE));
  const drawn = pathToCanvas([[5, 1, 0], [30, 1, 0], [30, -1, 0], [5, -1, 0]]);
  assert.equal(drawn.filter((point) => point !== null).length, 4);
  assert.equal(Math.abs(present(drawn[2])[2] - 0.3) < 1e-6, true);
  assert.equal(drawn[3], null);
});

test('the drawing has the others\u2019 heads and not his own', () => {
  const discs: string[] = [];
  const drawing = new Proxy({ globalAlpha: 1, fillStyle: '', arc() {}, fill(this: { fillStyle: string }) { discs.push(this.fillStyle); } } as Record<string, unknown>, {
    get: (target, name: string) => (Reflect.has(target, name) ? target[name] : () => undefined),
  }) as unknown as CanvasRenderingContext2D;
  const colours = { pitch: '#aa0001', joints: '', track: '#aa0002', body: '#aa0003', trail: '#aa0004', leftOut: '' };
  const kit = { pitch: [], projectBones: [], colours, isCalm: true, config: {} } as unknown as PageKit;
  const shown = played(SCENE);
  drawMoveThroughEyes({ drawing, ...SIZE }, shown, 0, present(scorerEyes(shown, 0, SIZE)), kit);
  assert.equal(discs.includes(colours.track), true); // the keeper before him
  assert.equal(discs.includes(colours.body), false); // himself
});
