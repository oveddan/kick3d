// Draws every solved camera where it stood round the whole pitch: a pyramid that opens towards what it saw.
import { line } from '../geometry.js';
import type { PlacedCamera } from '../live/cameras_placed.js';
import { eyeOnAll } from '../live/fit_eye.js';
import type { CanvasPoint, Orbit, ToCanvas } from '../live/pitch_3d.js';
import { between, canvasPlacer, mix, onGrass } from '../live/pitch_3d.js';
import type { Place } from '../show/space.js';
import type { Sheet } from './canvas_tools.js';
import { drawDisc, focalOn, thickLine } from './canvas_tools.js';
import { drawGround } from './draw_person_3d.js';
import type { PageKit } from './page_kit.js';
import { DARK, LINE_COLOUR, nowSeconds } from './page_kit.js';

export const CAMERAS_ORBIT: Orbit = { turn: 0.2, tilt: 0.5, distance: 1 };
export const CAMERA_COLOUR = '#39c2f2';
const QUIET_COLOUR = '#8b93a8'; // the others, while one is lit
const PITCH_LENGTH = 105; // metres
const GROWS_IN = 0.7; // seconds
const WIDE = 0.45; // of the focal length of the other views: near cameras stand out against far ones
const roomIn = ({ width, height }: Sheet) => ({ left: 0.06 * width, right: 0.06 * width, top: Math.min(60, 0.12 * height), bottom: Math.min(40, 0.1 * height) }); // for the names

export interface CamerasShown { readonly cameras: readonly PlacedCamera[]; readonly action: Place | null; readonly lit: number | null } // lit: the shot of the selected one
// Draws them all, and returns what puts a place on the canvas.
export function drawCameras3d(sheet: Sheet, { cameras, action, lit }: CamerasShown, orbit: Orbit, kit: PageKit): ToCanvas {
  const { drawing } = sheet;
  const eye = eyeOnAll([...cameras.map(({ position }) => position), ...cameras.map(({ position }) => onGrass(position)), [0, -20, 0], [0, 20, 0], [40, 20, 0]], sheet, WIDE * focalOn(sheet), orbit, roomIn(sheet));
  const toCanvas = canvasPlacer(eye);
  drawGround(drawing, eye, toCanvas, PITCH_LENGTH + 4);
  for (const pitchLine of kit.pitch) {
    line(drawing, pitchLine.map(toCanvas), LINE_COLOUR, 2);
    line(drawing, pitchLine.map(([forward, sideways, up]) => toCanvas([PITCH_LENGTH - forward, sideways, up])), LINE_COLOUR, 2);
  }
  for (const camera of [...cameras].sort((first, second) => Number(first.shot === lit) - Number(second.shot === lit))) {
    drawPyramid(drawing, toCanvas, camera, lit === null || camera.shot === lit ? CAMERA_COLOUR : QUIET_COLOUR, kit.isCalm);
  }
  const spot = action && toCanvas(action);
  if (spot) { drawDisc(drawing, spot, 8, DARK); drawDisc(drawing, spot, 6, kit.colours.trail); }
  return toCanvas;
}
function drawPyramid(drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, { position, corners, lookedAt, cameAt }: PlacedCamera, colour: string, isCalm: boolean): void {
  const grown = isCalm ? 1 : between(0.02, (nowSeconds() - cameAt) / GROWS_IN, 1);
  const tip = toCanvas(position);
  const ends = corners.map((corner) => toCanvas(mix(position, corner, grown)));
  line(drawing, [tip, toCanvas(onGrass(position))], `${colour}99`, 2);
  if (lookedAt) { drawing.setLineDash([5, 7]); line(drawing, [tip, toCanvas(lookedAt)], `${colour}b0`, 2); drawing.setLineDash([]); }
  if (!tip || !ends.every((end) => end !== null)) return;
  ends.forEach((end, index) => fillShape(drawing, [tip, end, ends[(index + 1) % ends.length] ?? end], `${colour}30`));
  for (const end of ends) line(drawing, [tip, end], colour, thickLine(3));
  line(drawing, [...ends, ends[0] ?? null], colour, thickLine(3));
  drawDisc(drawing, tip, 6, colour);
}
function fillShape(drawing: CanvasRenderingContext2D, points: readonly CanvasPoint[], colour: string): void {
  drawing.beginPath();
  for (const [across, down] of points) drawing.lineTo(across, down);
  drawing.closePath();
  drawing.fillStyle = colour;
  drawing.fill();
}
