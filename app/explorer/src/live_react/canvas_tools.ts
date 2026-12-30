// What every canvas of the page shares: its size, and the marks that are drawn in more than one place.
import type { Bone } from '../geometry.js';
import type { PictureJoints } from '../live/live_events.js';
import type { CanvasPoint, ToCanvas } from '../live/pitch_3d.js';
import { COCO_BONES, FACE_JOINTS } from '../live/run_model.js';
import { drawingOn } from '../show/page_parts.js';
import type { Pixel, Place } from '../show/space.js';
import type { PageKit } from './page_kit.js';
import { DARK } from './page_kit.js';

export interface Sheet { readonly drawing: CanvasRenderingContext2D; readonly width: number; readonly height: number } // in CSS pixels
// Makes a canvas as sharp as the screen and empties it; null while it is not on show.
export function clearedSheet(canvas: HTMLCanvasElement | null): Sheet | null {
  if (!canvas) return null;
  const { clientWidth: width, clientHeight: height } = canvas;
  if (!width || !height) return null;
  const ratio = devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
  if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
  const drawing = drawingOn(canvas);
  drawing.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawing.clearRect(0, 0, width, height);
  drawing.lineCap = drawing.lineJoin = 'round';
  return { drawing, width, height };
}
// Returns the focal length that a 3D view of this size is drawn with, in CSS pixels.
export const focalOn = ({ width, height }: Pick<Sheet, 'width' | 'height'>) => Math.min(height * 2.7, width * 3.4);
// Lines that say something stay at least this wide: the page is watched over a video call, small and compressed.
export const thickLine = (width: number) => Math.max(3, width);
export const rootFontSize = () => parseFloat(getComputedStyle(document.documentElement).fontSize);
// Writes what an enlarged part of the picture is, at its top left corner.
export function nameInset(drawing: CanvasRenderingContext2D, words: string, left: number, top: number): void {
  const size = 1.2 * rootFontSize();
  drawing.font = `600 ${size}px system-ui, sans-serif`;
  drawing.textAlign = 'left';
  drawing.textBaseline = 'middle';
  drawing.fillStyle = `${DARK}d9`;
  drawing.fillRect(left, top, drawing.measureText(words).width + size, 1.5 * size);
  drawing.fillStyle = '#fff';
  drawing.fillText(words, left + size / 2, top + 0.78 * size);
}
// Returns a canvas that is not on the page, to keep a picture in.
export function pictureOf(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(width);
  canvas.height = Math.round(height);
  return canvas;
}

export function drawDisc(drawing: CanvasRenderingContext2D, centre: Pixel | CanvasPoint, radius: number, fill: string): void {
  drawing.beginPath();
  drawing.arc(centre[0], centre[1], radius, 0, 7);
  drawing.fillStyle = fill;
  drawing.fill();
}
// Returns what draws a disc of so many metres at a place in the 3D view.
export const placedDisc = (drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, focal: number) => (place: Place, metres: number, colour: string, leastRadius = 0): void => {
  const point = toCanvas(place);
  if (point) drawDisc(drawing, point, Math.max(metres * focal / point[2], leastRadius), colour);
};
// Draws a ring round something of this radius: just outside it, so that what is in it stays to be seen.
export function drawRing(drawing: CanvasRenderingContext2D, centre: Pixel | null, innerRadius: number, width: number): void {
  if (!centre) return;
  const radius = innerRadius + width / 2 + 1.5;
  for (const [ringColour, ringWidth] of [[`${DARK}b0`, width + 3], ['#fff', width]] as const) {
    drawing.beginPath();
    drawing.arc(centre[0], centre[1], radius, 0, 7);
    drawing.strokeStyle = ringColour;
    drawing.lineWidth = ringWidth;
    drawing.stroke();
  }
}
// Draws the outline, or the box, that a finder gave: white on dark.
export function drawOutline(drawing: CanvasRenderingContext2D, points: readonly (Pixel | null)[], width: number): void {
  drawing.beginPath();
  for (const point of points) if (point) drawing.lineTo(point[0], point[1]);
  drawing.closePath();
  for (const [colour, lineWidth] of [[`${DARK}b0`, width + 3], ['#fff', width]] as const) {
    drawing.strokeStyle = colour;
    drawing.lineWidth = lineWidth;
    drawing.stroke();
  }
}
// Draws a joint that the solver's body put there: hollow.
export function drawPlacedJoint(drawing: CanvasRenderingContext2D, centre: Pixel | CanvasPoint | null, radius: number, colour: string): void {
  if (!centre) return;
  drawDisc(drawing, centre, radius, DARK);
  drawing.strokeStyle = colour;
  drawing.lineWidth = radius * 0.45;
  drawing.stroke();
}
// Returns the bones between these joints: how many there are says which list they come in.
export function bonesFor(joints: PictureJoints, { projectBones }: PageKit): readonly Bone[] {
  if (joints.length >= 17) return COCO_BONES;
  if (joints.length === 12) return COCO_BONES.map(([from, to]): Bone => [from - FACE_JOINTS, to - FACE_JOINTS]);
  return projectBones;
}
export const withoutFace = <Point>(joints: readonly (Point | null)[]) => joints.map((joint, index) => (index < FACE_JOINTS ? null : joint));
