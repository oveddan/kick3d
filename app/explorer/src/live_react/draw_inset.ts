// Draws a part of the video's picture enlarged in a corner of the stage, and returns what puts a pixel onto it.
import type { Box } from '../live/live_events.js';
import type { Pixel } from '../show/space.js';
import type { Sheet } from './canvas_tools.js';

const INSET_HEIGHT = 0.62; // of the stage
export interface Inset { readonly scale: number; readonly toInset: (point: Pixel) => Pixel }
// `box` and the points are in pixels of a picture of `size`.
export function drawInset(sheet: Sheet, video: HTMLVideoElement, box: Box, size: readonly [number, number]): Inset {
  const { drawing, width, height } = sheet;
  const [left, top, right, bottom] = box;
  const edge = height * INSET_HEIGHT;
  const scale = edge / Math.max(right - left, bottom - top);
  const [insetWidth, insetHeight] = [(right - left) * scale, (bottom - top) * scale];
  const insetLeft = (left + right) / 2 > size[0] / 2 ? width * 0.012 : width * 0.988 - insetWidth;
  const insetTop = height * 0.98 - insetHeight;
  const perPixel = video.videoWidth / size[0];
  drawing.imageSmoothingQuality = 'high';
  drawing.drawImage(video, left * perPixel, top * perPixel, (right - left) * perPixel, (bottom - top) * perPixel, insetLeft, insetTop, insetWidth, insetHeight);
  drawing.strokeStyle = '#fff';
  drawing.lineWidth = 2.5;
  drawing.strokeRect(insetLeft, insetTop, insetWidth, insetHeight);
  drawing.strokeRect(left * width / size[0], top * height / size[1], (right - left) * width / size[0], (bottom - top) * height / size[1]);
  return { scale, toInset: ([across, down]) => [insetLeft + (across + 0.5 - left) * scale, insetTop + (down + 0.5 - top) * scale] };
}
// Returns a square of this side round some points, kept inside the picture.
export function squareRound(points: readonly Pixel[], leastSide: number, [width, height]: readonly [number, number]): Box {
  const across = points.map((point) => point[0]);
  const down = points.map((point) => point[1]);
  const side = Math.min(height, Math.max(leastSide, 1.5 * (Math.max(...across) - Math.min(...across)), 1.5 * (Math.max(...down) - Math.min(...down))));
  const startOf = (values: readonly number[], limit: number) => Math.max(0, Math.min(limit - side, (Math.min(...values) + Math.max(...values)) / 2 - side / 2));
  const [left, top] = [startOf(across, width), startOf(down, height)];
  return [left, top, left + side, top + side];
}
