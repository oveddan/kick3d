// Draws the whole move in 3D at one moment: the pitch, the ball's points, the players.
import { line } from '../geometry.js';
import type { MoveMoments } from '../live/move_facts.js';
import { moveEye, orbitAt } from '../live/move_framing.js';
import type { Orbit, ToCanvas } from '../live/pitch_3d.js';
import { between, canvasPlacer, range } from '../live/pitch_3d.js';
import { COCO_BONES } from '../live/run_model.js';
import type { PlayedScene } from '../live/scene_play.js';
import { LONGEST_STEP, poseOf, sceneBallAt, SCENE_LOOKS } from '../live/scene_play.js';
import type { ScenePlayer } from '../live/stored_scene.js';
import { kindBetween } from '../show/ball_kind.js';
import { jointsPlacedFromBall } from '../show/placed_from_ball.js';
import type { Place } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import type { Sheet } from './canvas_tools.js';
import { focalOn, placedDisc } from './canvas_tools.js';
import { BALL_COLOUR, drawBall3d } from './draw_ball_3d.js';
import type { Lens } from './draw_kick_3d.js';
import { drawGround, drawPerson } from './draw_person_3d.js';
import type { PageKit } from './page_kit.js';
import { LINE_COLOUR } from './page_kit.js';

export const GRASS_END = 70; // metres from the goal line to where the drawn grass stops
const FAR_PITCH: readonly (readonly Place[])[] = [
  range(-34, 34).map((sideways): Place => [52.5, between(-33.94, sideways, 33.94), 0]),
  range(0, 72).map((part): Place => [52.5 + 9.09 * Math.cos(part * Math.PI / 36), 9.09 * Math.sin(part * Math.PI / 36), 0]),
  ...[33.94, -33.94].map((sideways) => [52.5, ...range(53, GRASS_END)].map((forward): Place => [forward, sideways, 0])),
];
const SPOTS: readonly Place[] = [[11, 0, 0], [52.5, 0, 0]];
const JUST_TRAVELLED = 0.5; // seconds
const DEFENDER_COLOURS = ['#ffd699', '#ff9f1c', '#e8560a'];

// Returns a player's colour: one family of shades a team.
export function roleColour(role: string, { colours }: PageKit): string {
  const defender = /^defender (\d+)$/.exec(role)?.[1];
  if (defender) return present(DEFENDER_COLOURS[(Number(defender) - 1) % DEFENDER_COLOURS.length]);
  const ofRole: Partial<Record<string, string>> = { passer: colours.pitch, scorer: colours.body, keeper: colours.track };
  return ofRole[role] ?? '#b8c0cc';
}
export interface MoveShown { readonly shown: PlayedScene; readonly moments: MoveMoments }
export function openingOrbitOf(shown: PlayedScene): Orbit {
  const [turn, tilt] = SCENE_LOOKS.whole.open(shown);
  return { turn, tilt, distance: 1 };
}

export function drawMove(sheet: Sheet, { shown, moments }: MoveShown, time: number, turned: Orbit, kit: PageKit): void {
  const { drawing } = sheet;
  const orbit = orbitAt(turned, moments, time);
  const focal = focalOn(sheet);
  const eye = moveEye(shown, moments, time, sheet, focal, orbit);
  const toCanvas = canvasPlacer(eye);
  const thickness = between(0.65, focal / eye.metresOff / 115, 4);
  drawGround(drawing, eye, toCanvas, GRASS_END);
  drawPitch(drawing, toCanvas, focal, kit);
  drawMoveOn(drawing, { toCanvas, focal, tilt: orbit.tilt, thickness }, shown, time, kit);
}
export function drawPitch(drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, focal: number, kit: PageKit): void {
  for (const pitchLine of [...kit.pitch, ...FAR_PITCH]) line(drawing, pitchLine.map(toCanvas), LINE_COLOUR, 2);
  const disc = placedDisc(drawing, toCanvas, focal);
  for (const spot of SPOTS) disc(spot, 0.11, LINE_COLOUR, 1);
}
// Draws the players and the ball at a time, whatever the eye is.
export function drawMoveOn(drawing: CanvasRenderingContext2D, { toCanvas, focal, tilt, thickness }: Lens, shown: PlayedScene, time: number, kit: PageKit): void {
  const passer = shown.players.find((player) => player.role === 'passer');
  if (passer) drawPasserPath(drawing, toCanvas, passer, time, roleColour('passer', kit));
  drawBallPath(drawing, toCanvas, shown, time, kit.colours.trail);
  const drawnPlayers = shown.players.map((player) => ({ joints: poseOf(player, time, shown.longestStep), colour: roleColour(player.role, kit), strength: strengthAt(player, time, shown), faint: jointsPlacedFromBall(player, time) }));
  for (const { joints, colour, strength, faint } of drawnPlayers) {
    if (!joints) continue;
    drawing.globalAlpha = strength;
    drawPerson(drawing, toCanvas, focal, { joints, sure: new Set(COCO_BONES), faint, colour }, thickness);
    drawing.globalAlpha = 1;
  }
  const ballNow = sceneBallAt(shown, time);
  if (ballNow) drawBall3d(drawing, toCanvas, focal, ballNow.xyz, { colour: BALL_COLOUR, finderColour: kit.colours.trail, tilt, isFitted: ballNow.kind === 'fitted' });
}
const FADES = 0.3; // seconds
// Returns how clearly a player is drawn: he fades at the ends of the stretch he was measured in, so that he does not pop in or out.
function strengthAt({ times }: ScenePlayer, time: number, { from, to }: PlayedScene): number {
  const first = present(times[0]);
  const last = present(times.at(-1));
  const since = first - from < FADES ? 1 : (time - first) / FADES;
  const left = to - last < FADES ? 1 : (last - time) / FADES;
  return between(0.05, Math.min(since, left), 1);
}

// Draws the passer's path on the ground, broken where he was not measured.
function drawPasserPath(drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, passer: ScenePlayer, time: number, colour: string): void {
  const pathUntil = (count: number) => passer.track.slice(0, count).flatMap(([forward, sideways], index) => {
    const point = toCanvas([forward, sideways, 0]);
    return index && present(passer.times[index]) - present(passer.times[index - 1]) > LONGEST_STEP ? [null, point] : [point];
  });
  line(drawing, pathUntil(passer.track.length), `${colour}90`, 3);
  line(drawing, pathUntil(passer.times.findLastIndex((stored) => stored <= time) + 1), colour, 4);
}
// Draws the ball's way: faint where it is still to go, and the stretch it has just come along the brightest. It is joined only
// where points follow one another, and dashed where a point was not measured but fitted.
function drawBallPath(drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, { ball }: PlayedScene, time: number, freshColour: string): void {
  ball.forEach((point, index) => {
    const before = ball[index - 1];
    if (!before || point.t - before.t > LONGEST_STEP) return;
    const isAhead = point.t > time;
    const isFresh = !isAhead && time - point.t < JUST_TRAVELLED;
    drawing.setLineDash(kindBetween(before.kind, point.kind) === 'measured' ? [] : [3, 4]);
    line(drawing, [toCanvas(before.xyz), toCanvas(point.xyz)], isFresh ? freshColour : `${BALL_COLOUR}${isAhead ? '58' : 'c0'}`, isFresh ? 4 : 2.5);
  });
  drawing.setLineDash([]);
}
