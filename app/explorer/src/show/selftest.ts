// The self-test, show.html?selftest=1: loads every stored scene and the best run of every clip, draws
// each the way the three views draw it, off screen, and shows what happened in one table.
import { cameraOfRig } from './camera_math.js';
import { CameraStands } from './camera_stands.js';
import { CLIPS } from './clips.js';
import { NO_ZOOM } from './close_up.js';
import { hiddenShares } from './confidence.js';
import { repairCounts } from './display_track.js';
import { sceneNumbers } from './kick_numbers.js';
import type { SceneNumbers } from './kick_numbers.js';
import { byId, drawingOn, element } from './page_parts.js';
import { hasMotion, measuredSpan } from './scene_model.js';
import type { Angle, SceneModel } from './scene_model.js';
import { fetchStored, loadRun, loadScene } from './scene_source.js';
import { SceneWorld } from './scene_world.js';
import { nearestDefenderOf, runnersOf } from './speeds.js';
import type { Runner } from './speeds.js';
import { areUnseenFaint, unseenShare } from './sighting.js';
import { FREE_LENS } from './stage_view.js';
import { Stories } from './story.js';
import { messageOf, present } from './type_helpers.js';
import { drawAction, drawGround, drawPicture, drawStands } from './world_drawing.js';

const PICTURE = { width: 640, height: 360 }; // of the canvas that is drawn on
const TIMES_IN_3D = 5; // moments spread over the scene that are drawn from every viewpoint
const COLUMNS = [
  'Scene', 'Result', 'Players with 3D', 'Views with a camera', 'One video', 'All angles', '3D', 'Chart',
  'Hidden by the limits', 'Unseen, drawn faint', 'Repaired for display', 'Missing',
];

// Returns a canvas that is laid out but not seen.
function hiddenCanvas(): HTMLCanvasElement {
  const canvas = element('canvas', { className: 'selftest-canvas' });
  canvas.style.width = `${PICTURE.width}px`;
  canvas.style.height = `${PICTURE.height}px`;
  document.body.append(canvas);
  return canvas;
}

// Whether anything was drawn on a canvas.
function hasInk(context: CanvasRenderingContext2D): boolean {
  const { width, height } = context.canvas;
  return context.getImageData(0, 0, width, height).data.some((value) => value > 0);
}

// Draws the pose on the middle picture of every angle given. Returns how many of them show it.
function drawAngles(
  context: CanvasRenderingContext2D, angles: readonly Angle[], world: SceneWorld,
): string {
  const posed = angles.filter((angle) => angle.isInMotion);
  const look = { showsPose: true, showsLines: false };
  const drawn = posed.filter((angle) => {
    const moment = angle.moments[Math.floor(angle.moments.length / 2)];
    drawPicture(context, { angle, moment, world, look, zoom: NO_ZOOM });
    return hasInk(context);
  });
  return `pose on ${drawn.length} of ${posed.length}`;
}

// Draws the 3D from every viewpoint at several moments. Returns how many players were in it at most.
function drawFreeView(
  context: CanvasRenderingContext2D, model: SceneModel, world: SceneWorld,
): string {
  const span = measuredSpan(model) ?? { start: 0, end: 0 };
  const stands = new CameraStands(model.angles);
  let mostPlayers = 0;
  for (let step = 0; step < TIMES_IN_3D; step += 1) {
    const time = span.start + ((span.end - span.start) * step) / (TIMES_IN_3D - 1);
    const things = world.at(time);
    mostPlayers = Math.max(mostPlayers, things.players.length);
    for (const viewpoint of world.viewpoints()) {
      const camera = cameraOfRig({ ...viewpoint, ...FREE_LENS });
      drawGround(context, camera, { solidity: 1, showsLines: true });
      drawStands(context, camera, stands.at(time, model.angles), { showsNames: true });
      drawAction(context, camera, things, { solidity: 1, smallestBall: 1 });
    }
  }
  if (!hasInk(context)) throw new Error('nothing was drawn in the 3D');
  return `drawn, players at once: ${mostPlayers}`;
}

// Works out the chart of the whole scene and of every player. Returns what is named on the first one.
function chartText(
  model: SceneModel, numbers: SceneNumbers, runners: readonly Runner[],
): string {
  const stories = new Stories(model, numbers, runners);
  model.players.forEach(({ id }) => stories.of(id));
  return stories.of('')?.callouts.map(({ text }) => text).join(', ') || 'no speeds';
}

// Returns how much of a scene the rule of confidence.ts hides.
function hiddenText(model: SceneModel): string {
  const { pictures, joints } = hiddenShares(model);
  const perCent = (share: number) => `${(100 * share).toFixed(1)}%`;
  return `${perCent(pictures)} of player-pictures, ${perCent(joints)} of joints`;
}

// Returns how much of what is drawn on the videos is faint, or would be: players a view does not see.
function unseenText(model: SceneModel): string {
  const share = unseenShare(model);
  if (share === null) return 'not known';
  const text = `${(100 * share).toFixed(1)}% of player-pictures`;
  return areUnseenFaint() ? text : `none (${text} with unseen=faint)`;
}

// Returns how much of a scene the repair of body_repair.ts changes.
function repairText(model: SceneModel): string {
  const { instants, moved, filled, notDrawn } = repairCounts(model);
  return `${instants} instants: ${moved} joints moved, ${notDrawn} not drawn; ${filled} holes filled`;
}

// Loads and draws one scene. Returns the cells of its row, after its name.
async function testScene(
  load: () => Promise<SceneModel>, canvas: HTMLCanvasElement,
): Promise<string[]> {
  try {
    const model = await load();
    const numbers = sceneNumbers(model);
    const runners = runnersOf(model);
    const world = new SceneWorld(model, numbers);
    world.nearest = nearestDefenderOf(runners, world.kicker);
    const context = drawingOn(canvas, { willReadFrequently: true });
    const withCamera = model.angles.filter((angle) => angle.moments.length);
    const usable = model.angles.filter((angle) => angle.isUsable);
    return [
      'loaded',
      `${model.players.filter(hasMotion).length} of ${model.players.length}`,
      `${withCamera.length} of ${model.angles.length}`,
      drawAngles(context, model.angles, world),
      `${usable.length} tiles, ${drawAngles(context, usable, world)}`,
      drawFreeView(context, model, world),
      chartText(model, numbers, runners),
      hiddenText(model),
      unseenText(model),
      repairText(model),
      model.gaps.join(', ') || 'nothing',
    ];
  } catch (problem) {
    return [`ERROR: ${messageOf(problem)}`, ...Array(COLUMNS.length - 2).fill('')];
  }
}

// Returns a row of the table.
function rowOf(cells: readonly string[], tag: 'td' | 'th' = 'td'): HTMLElement {
  const row = element('tr', {}, ...cells.map((text) => element(tag, { textContent: text })));
  row.classList.toggle('failed', cells[1].startsWith('ERROR'));
  return row;
}

// Runs the test and fills the page with its table.
export async function runSelfTest(): Promise<void> {
  document.body.classList.add('selftest');
  const { runs, scenes } = await fetchStored();
  const tests = [
    ...Object.keys(scenes).sort().map((name) => ({ name, load: () => loadScene(name, scenes) })),
    ...CLIPS.map(({ bestRun: name }) => ({ name: `run ${name}`, load: () => loadRun(name, runs) })),
  ];
  const table = element('table', {}, rowOf(COLUMNS, 'th'));
  const summary = element('p', { textContent: 'Testing' });
  present(document.querySelector('main')).replaceWith(element('section', { id: 'selftest' }, summary, table));
  byId('title').textContent = 'Self-test';
  const canvas = hiddenCanvas();
  for (const { name, load } of tests) {
    table.append(rowOf([name, ...await testScene(load, canvas)]));
  }
  canvas.remove();
  const failed = table.querySelectorAll('.failed').length;
  summary.textContent = `Finished: ${tests.length - failed} loaded and drawn, ${failed} failed`;
}
