// Draws one picture of a source clip with its marks.
import { skeleton } from '../geometry.js';
import type { Crop } from '../live/clip_at_time.js';
import type { PictureJoints } from '../live/live_events.js';
import { between, spanOf } from '../live/pitch_3d.js';
import { COCO_BONES } from '../live/run_model.js';
import { WEAK_OPACITY } from '../show/placed_from_ball.js';
import type { Pixel } from '../show/space.js';
import type { Sheet } from './canvas_tools.js';
import { drawOutline, drawRing, withoutFace } from './canvas_tools.js';
import type { MarkedBody, Marks } from './source_marks.js';
import { HD } from './page_kit.js';

// Returns how thick a body is drawn: thinner where he is small, so that he does not become a blot.
function limbWidth(joints: PictureJoints, scale: number): number {
  const down = joints.flatMap((joint) => (joint ? [joint[1]] : []));
  return down.length ? between(1.4, spanOf(down) * scale / 45, 3) : 3;
}
// Draws a body at its places on the sheet: the limbs to joints that the ball placed faint, and the others over them.
function drawBody(drawing: CanvasRenderingContext2D, { colour, faint = new Set() }: MarkedBody, places: readonly (Pixel | null)[], width: number): void {
  const faintBones = COCO_BONES.filter((bone) => bone.some((joint) => faint.has(joint)));
  if (faintBones.length) {
    const ends = new Set(faintBones.flat());
    drawing.globalAlpha = WEAK_OPACITY;
    skeleton(drawing, places.map((point, joint) => (ends.has(joint) ? point : null)), faintBones, colour, width);
    drawing.globalAlpha = 1;
  }
  skeleton(drawing, places.map((point, joint) => (faint.has(joint) ? null : point)), COCO_BONES, colour, width);
}
export interface PictureShown { readonly picture: CanvasImageSource; readonly pictureWidth: number } // in its own pixels
const GREYED = 'grayscale(1) brightness(.6)';
// Draws the picture so that the crop fills the sheet. A greyed one keeps the colours of its marks.
export function drawSource({ drawing, width, height }: Sheet, { picture, pictureWidth }: PictureShown, crop: Crop, { bodies, ball, outline }: Marks, isGreyed: boolean): void {
  const scale = Math.max(Math.min(width / crop.width, height / crop.height), width / HD[0], height / HD[1]); // CSS pixels in one of the picture
  const [across, down] = [width / scale, height / scale];
  const [left, top] = [between(0, crop.centre[0] - across / 2, HD[0] - across), between(0, crop.centre[1] - down / 2, HD[1] - down)];
  const perPixel = pictureWidth / HD[0];
  drawing.imageSmoothingQuality = 'high';
  drawing.filter = isGreyed ? GREYED : 'none';
  drawing.drawImage(picture, left * perPixel, top * perPixel, across * perPixel, down * perPixel, 0, 0, width, height);
  drawing.filter = 'none';
  const place = (point: Pixel | null): Pixel | null => point && [(point[0] + 0.5 - left) * scale, (point[1] + 0.5 - top) * scale];
  for (const body of bodies) drawBody(drawing, body, withoutFace(body.joints).map(place), limbWidth(body.joints, scale));
  if (outline) drawOutline(drawing, outline.map(([across, down]) => place([across - 0.5, down - 0.5])), 3);
  else if (ball) drawRing(drawing, place(ball.centre), Math.max(4, ball.radius * scale), 3.5);
}
