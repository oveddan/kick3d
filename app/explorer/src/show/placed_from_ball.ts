// The joints that are where they are because the ball was there: no view measured them
// (pipeline/body_solver/ball_touch.py). Every page draws them faint, and this says which and how faint.
import { placeIn } from './interpolation.js';
import type { Motion, PlacedJoint } from './scene_model.js';

export const WEAK_OPACITY = 0.3; // of what the ball placed, and of what fails the rule of confidence.ts where that is asked for

export interface FilePlacedJoint { readonly joint: number; readonly from: number; readonly to: number }
interface PlacedMotion extends Pick<Motion, 'times'> {
  readonly placedFromBall?: readonly PlacedJoint[];
}

// Whether a joint is where it is because of the ball at a time: at an instant on either side of it.
export function isPlacedFromBall(player: PlacedMotion, time: number, joint: number): boolean {
  const spans = player.placedFromBall?.filter((placed) => placed.joint === joint) ?? [];
  if (!spans.length) return false;
  const place = placeIn(player.times, time);
  const near = place ? [player.times[place.before], player.times[place.after]] : [time];
  return near.some((instant) => spans.some(({ start, end }) => (
    instant >= start - SAME_TIME && instant <= end + SAME_TIME
  )));
}
const SAME_TIME = 1e-3; // seconds: a file rounds its times

// Returns the joints of a player that the ball placed at a time.
export function jointsPlacedFromBall(player: PlacedMotion, time: number): ReadonlySet<number> {
  const joints = new Set(player.placedFromBall?.map(({ joint }) => joint));
  return new Set([...joints].filter((joint) => isPlacedFromBall(player, time, joint)));
}

// Returns the spans of a file or an event whose joints are numbered as the page numbers them.
export const placedJointsIn = (placed: readonly FilePlacedJoint[] | null | undefined): PlacedJoint[] => (
  (placed ?? []).map(({ joint, from, to }) => ({ joint, start: from, end: to }))
);
