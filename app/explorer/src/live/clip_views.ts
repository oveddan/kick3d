// A shot in a 3D step: which stretch of its footage plays, through which camera, and which part of its picture is shown.
import { projectIn } from '../geometry.js';
import { PICTURE_HEIGHT, PICTURE_WIDTH } from '../show/camera_math.js';
import type { Pixel, Place } from '../show/space.js';
import type { ViewSize } from './fit_eye.js';
import type { MotionEvent } from './live_events.js';
import { between, middleOf, spanOf } from './pitch_3d.js';
import type { Run } from './run_model.js';
import type { SourceView } from './source_views.js';
import { moveViewOf, sourcesOfBody, sourcesOfMotion } from './source_views.js';

export type ClipOf = 'body' | 'motion' | 'whole';
// Returns the view of a shot for a 3D result; null where the shot has no camera, or the result never looked at it.
export function clipViewOf(run: Run, motion: MotionEvent | null, shot: number, of: ClipOf): SourceView | null {
  const ofShot = (views: readonly SourceView[]) => views.find((view) => view.shot === shot && view.cameras.some((camera) => camera !== null)) ?? null;
  switch (of) {
    case 'whole': return moveViewOf(run, shot);
    case 'motion': return motion?.joints ? ofShot(sourcesOfMotion(run, motion)) : null;
    case 'body': return run.body?.joints ? ofShot(sourcesOfBody(run, run.body)) : null;
  }
}

// The part of the picture that is wanted on the stage, in its pixels: one for the whole clip, so that the picture stands still.
export interface Bounds { readonly across: readonly [number, number]; readonly down: readonly [number, number] }
const WHOLE_PICTURE: Bounds = { across: [0, PICTURE_WIDTH], down: [0, PICTURE_HEIGHT] };
const EVERY = 3; // instants
// Returns what holds these places through the clip, as far as they are in the picture.
export function boundsThrough({ cameras, times }: SourceView, placesAt: (time: number) => readonly (Place | null)[]): Bounds {
  const pixels = cameras.flatMap((camera, index) => {
    if (!camera || index % EVERY) return [];
    return placesAt(times[index] ?? 0).map((place) => place && projectIn(camera, place, [PICTURE_WIDTH, PICTURE_HEIGHT])).filter((pixel) => pixel !== null && isInside(pixel));
  }).filter((pixel) => pixel !== null);
  if (!pixels.length) return WHOLE_PICTURE;
  const across = pixels.map((pixel) => pixel[0]);
  const down = pixels.map((pixel) => pixel[1]);
  return { across: [Math.min(...across), Math.max(...across)], down: [Math.min(...down), Math.max(...down)] };
}
const isInside = ([across, down]: Pixel) => across >= 0 && across <= PICTURE_WIDTH && down >= 0 && down <= PICTURE_HEIGHT;

// How the picture lies on the stage: CSS pixels for one of its own, and how far its middle is from the stage's.
export interface PictureFit { readonly scale: number; readonly shift: Pixel }
const ROOM = { across: 1.6, down: 1.75 }; // times what has to be seen
const LARGEST_SCALE = 1.3; // the footage gets too coarse beyond that
export function fitPicture({ across, down }: Bounds, { width, height }: ViewSize): PictureFit {
  const contained = Math.min(width / PICTURE_WIDTH, height / PICTURE_HEIGHT);
  const wanted = Math.min(width / (ROOM.across * Math.max(1, spanOf(across))), height / (ROOM.down * Math.max(1, spanOf(down))));
  const scale = between(contained, wanted, LARGEST_SCALE);
  const shiftOn = (middle: number, whole: number, room: number) => {
    const spare = Math.max(0, (whole * scale - room) / 2); // the picture goes on to the stage's edge wherever it is large enough
    return between(-spare, (whole / 2 - middle) * scale, spare);
  };
  return { scale, shift: [shiftOn(middleOf(across), PICTURE_WIDTH, width), shiftOn(middleOf(down), PICTURE_HEIGHT, height)] };
}
