// The whole move through the scorer's eyes: a full camera, which goes where his head goes (show/eye_view.ts). Pure.
import { depthOf, projectIn } from '../geometry.js';
import { cutPiece, focalOf, PICTURE_HEIGHT, PICTURE_WIDTH, rowsOf } from '../show/camera_math.js';
import { eyeViewOf } from '../show/eye_view.js';
import type { Camera, Pixel, Place } from '../show/space.js';
import type { ViewSize } from './fit_eye.js';
import type { CanvasPoint, ToCanvas } from './pitch_3d.js';
import type { PlayedScene } from './scene_play.js';

const HD: readonly [number, number] = [PICTURE_WIDTH, PICTURE_HEIGHT];
export const NEAREST_TO_EYES = 0.3; // metres: what is nearer is cut off
export interface ScorerEyes {
  readonly camera: Camera;
  readonly isMeasured: boolean; // false: he was not measured now, and his nearest view is held
  readonly toCanvas: ToCanvas;
  readonly pathToCanvas: (places: readonly Place[]) => (CanvasPoint | null)[]; // a line, cut where it goes behind him
  readonly focal: number; // CSS pixels
  readonly tilt: number; // of the view, down from level
}
export const hasScorerEyes = ({ scorer, from }: PlayedScene): boolean => scorer !== null && eyeViewOf(scorer, from) !== null;
// Returns what the scorer sees at a time, on a canvas of this size; null where nothing says where he looks. The canvas has the
// whole picture of 120 by 89 degrees in it, and more at the sides where it is wider.
export function scorerEyes({ scorer }: PlayedScene, time: number, { width, height }: ViewSize): ScorerEyes | null {
  const view = scorer && eyeViewOf(scorer, time);
  if (!view) return null;
  const { camera, isMeasured } = view;
  const scale = Math.min(width / PICTURE_WIDTH, height / PICTURE_HEIGHT);
  const onStage = ([across, down]: Pixel): Pixel => [width / 2 + (across - PICTURE_WIDTH / 2) * scale, height / 2 + (down - PICTURE_HEIGHT / 2) * scale];
  const toCanvas: ToCanvas = (place) => {
    const depth = depthOf(camera, place);
    const pixel = depth < NEAREST_TO_EYES - 1e-6 ? null : projectIn(camera, place, HD); // the ends of a cut piece are just that near
    return pixel && [...onStage(pixel), depth];
  };
  const pathToCanvas = (places: readonly Place[]) => places.flatMap((place, index) => {
    const before = places[index - 1];
    if (!before) return [];
    const piece = cutPiece(camera, before, place, NEAREST_TO_EYES);
    return piece ? [null, toCanvas(piece.start), toCanvas(piece.end)] : [null];
  });
  return { camera, isMeasured, toCanvas, pathToCanvas, focal: focalOf(camera) * scale, tilt: Math.asin(-rowsOf(camera)[2][2]) };
}
