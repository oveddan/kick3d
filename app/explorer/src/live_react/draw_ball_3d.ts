// Draws the ball at its true size, 22 cm across, however small that is on the canvas. What helps to find it from afar is
// never its size: a line down to its shadow, and a thin ring round it that goes away as the view comes close.
import { line } from '../geometry.js';
import type { ToCanvas } from '../live/pitch_3d.js';
import { between, onGrass } from '../live/pitch_3d.js';
import type { Pixel, Place } from '../show/space.js';
import { drawDisc } from './canvas_tools.js';
import { DARK } from './page_kit.js';

export const BALL_RADIUS = 0.11; // metres
export const BALL_COLOUR = '#ffffff';
const FINDER_RADIUS = 10; // CSS pixels, of the ring
const CLEAR_BY_ITSELF = 9; // CSS pixels: a ball of this radius needs no ring

export interface BallLook { readonly colour: string; readonly finderColour: string; readonly tilt: number; readonly isFitted?: boolean } // fitted: not measured, and hollow

// Draws the ball at a place, with its shadow on the grass below.
export function drawBall3d(drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, focal: number, place: Place, { colour, finderColour, tilt, isFitted = false }: BallLook): void {
  const point = toCanvas(place);
  const below = toCanvas(onGrass(place));
  if (!point) return;
  if (below) {
    const shadowRadius = BALL_RADIUS * focal / below[2];
    drawing.beginPath();
    drawing.ellipse(below[0], below[1], shadowRadius, shadowRadius * Math.max(0.15, Math.sin(tilt)), 0, 0, 7);
    drawing.fillStyle = `${DARK}b0`;
    drawing.fill();
    if (Math.hypot(below[0] - point[0], below[1] - point[1]) > 2 * FINDER_RADIUS) {
      drawing.setLineDash([3, 5]);
      line(drawing, [below, point], `${colour}90`, 1.5);
      drawing.setLineDash([]);
    }
  }
  const radius = BALL_RADIUS * focal / point[2];
  if (isFitted) drawHollow(drawing, [point[0], point[1]], radius, colour);
  else drawDisc(drawing, point, radius, colour);
  drawing.setLineDash(isFitted ? FITTED_DASH : []);
  drawFinder(drawing, [point[0], point[1]], radius, finderColour);
  drawing.setLineDash([]);
}
const FITTED_DASH = [5, 5]; // CSS pixels
// Draws the outline of a ball, inside its true size.
function drawHollow(drawing: CanvasRenderingContext2D, centre: Pixel, radius: number, colour: string): void {
  const width = Math.max(1.5, radius * 0.25);
  drawing.beginPath();
  drawing.arc(centre[0], centre[1], Math.max(1.5, radius - width / 2), 0, 7);
  drawing.strokeStyle = colour;
  drawing.lineWidth = width;
  drawing.stroke();
}

// Draws the thin ring that shows where a small ball is; the smaller the ball, the clearer the ring.
export function drawFinder(drawing: CanvasRenderingContext2D, centre: Pixel, ballRadius: number, colour: string): void {
  const strength = between(0, (CLEAR_BY_ITSELF - ballRadius) / 4, 1);
  if (!strength) return;
  drawing.save();
  drawing.globalAlpha = strength;
  for (const [ringColour, ringWidth] of [[DARK, 4], [colour, 2]] as const) {
    drawing.beginPath();
    drawing.arc(centre[0], centre[1], ballRadius + FINDER_RADIUS, 0, 7);
    drawing.strokeStyle = ringColour;
    drawing.lineWidth = ringWidth;
    drawing.stroke();
  }
  drawing.restore();
}
