// The views that a 3D result was made from, each on the result's own clock: which picture of the video shows an instant, and
// through which camera. Those that the 3D left out come last, with the reason, and only at contact: nothing more is known of them.
import { INTO_FRAME } from '../show/constants.js';
import type { Camera, NumberList } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import { viewsOff } from './ball_path.js';
import type { Excerpt } from './footage.js';
import { isLimitOff, playedPart } from './footage.js';
import type { BallView, BodyEvent, MotionEvent } from './live_events.js';
import { between } from './pitch_3d.js';
import { framesPerSecond, viewsUsed } from './run_facts.js';
import type { Run } from './run_model.js';

export interface SourceView {
  readonly shot: number;
  readonly why: string | null; // the 3D does without it
  readonly times: NumberList; // seconds from contact
  readonly frames: readonly (number | null)[]; // one for each time, as the cameras
  readonly cameras: readonly (Camera | null)[];
}
const LONGEST_GAP = 0.1; // seconds between two pictures that still follow one another

export const sourcesOfMotion = (run: Run, motion: MotionEvent): SourceView[] => [
  ...motion.views.filter(({ used }) => used).map(({ shot, frames, cameras }) => ({ shot, why: null, times: motion.times, frames, cameras })),
  ...viewsLeftOut(run, motion),
];
export const sourcesOfBody = (run: Run, body: BodyEvent): SourceView[] => [
  ...(body.views ?? []).flatMap(({ shot, used, frame }) => (used && frame != null ? atOneInstant(run, shot, frame, null) : [])),
  ...viewsLeftOut(run, body),
];
// The views that looked for the ball: those that found it at contact play along its flight.
export function sourcesOfBall(run: Run): SourceView[] {
  if (!run.ball) return [];
  const off = viewsOff(run.ball).map(({ shot }) => shot);
  const views = run.ball.views.flatMap((view) => {
    if (view.frame === null) return [];
    if (!view.at_contact) return atOneInstant(run, view.shot, view.frame, view.flight.length ? 'ball not found at contact' : 'ball not found');
    return [{ ...alongFlight(run, view, view.frame), why: off.includes(view.shot) ? 'disagrees with the others' : null }];
  });
  return views.sort((first, second) => Number(first.why !== null) - Number(second.why !== null) || first.shot - second.shot);
}
// The flight ends inside the motion, whose cameras follow the broadcast's. A view that the motion does not use has only the camera at contact.
function alongFlight(run: Run, { shot, flight }: BallView, contactFrame: number): Omit<SourceView, 'why'> {
  const ofMotion = run.motion?.joints ? run.motion.views.find((view) => view.shot === shot && view.used) : undefined;
  if (ofMotion && run.motion) return { shot, times: run.motion.times, frames: ofMotion.frames, cameras: ofMotion.cameras };
  const camera = run.cameras.get(shot)?.numbers ?? null;
  const frames = [contactFrame, ...flight.map(({ frame }) => frame).filter((frame) => frame > contactFrame)];
  return { shot, times: frames.map((frame) => (frame - contactFrame) / framesPerSecond(run)), frames, cameras: frames.map(() => camera) };
}
// The finished scene has a camera for every picture of its views, but no more of a shot is played than footage.ts allows: the
// stretch round the shot. With three views or more the last one plays the start of the move instead, so that some clip shows it.
export interface StretchOfMove { readonly stretch: SourceView; readonly whole: SourceView }
export function stretchesOfMove(run: Run): StretchOfMove[] {
  const views = (run.whole?.scene?.views ?? []).filter(({ used }) => used);
  return views.map(({ shot, times, frames, cameras }, index) => {
    const [first, last] = [times[0] ?? 0, times.at(-1) ?? 0];
    const showsStart = views.length > 2 && index === views.length - 1;
    const whole: SourceView = { shot, why: null, times, frames, cameras };
    if (isLimitOff(run)) return { whole, stretch: whole };
    const { from, to } = showsStart ? { from: first, to: first + run.longestFootage } : playedPart([first, last], run);
    const share = Math.min(1, 1 / footageRate(whole, framesPerSecond(run))); // a slow replay has more pictures in the same time
    return { whole, stretch: showsStart ? partOf(whole, from, from + (to - from) * share) : partOf(whole, from * share, to * share) };
  });
}
// Returns the stretch round the shot as one view of the finished scene has it; null: the scene has no such view.
export function moveViewOf(run: Run, shot: number): SourceView | null {
  const view = run.whole?.scene?.views?.find((other) => other.used && other.shot === shot);
  if (!view) return null;
  const whole: SourceView = { shot, why: null, times: view.times, frames: view.frames, cameras: view.cameras };
  if (isLimitOff(run)) return whole;
  const share = Math.min(1, 1 / footageRate(whole, framesPerSecond(run)));
  const { from, to } = playedPart([view.times[0] ?? 0, view.times.at(-1) ?? 0], run);
  return partOf(whole, from * share, to * share);
}
function partOf({ times, frames, cameras, ...view }: SourceView, from: number, to: number): SourceView {
  const only = <Entry>(entries: readonly Entry[]) => entries.filter((_, index) => { const time = present(times[index]); return time >= from && time <= to; });
  return { ...view, times: only(times), frames: only(frames), cameras: only(cameras) };
}
function viewsLeftOut(run: Run, result: MotionEvent | BodyEvent): SourceView[] {
  return (viewsUsed(run, result)?.leftOut ?? []).flatMap(({ shot, why }) => {
    const frame = run.cameras.get(shot)?.event.frame;
    return frame == null ? [] : atOneInstant(run, shot, frame, why);
  });
}
function atOneInstant(run: Run, shot: number, frame: number, why: string | null): SourceView[] {
  const camera = run.cameras.get(shot)?.numbers;
  return camera ? [{ shot, why, times: [0], frames: [frame], cameras: [camera] }] : [];
}

export const isStill = ({ times }: SourceView) => times.length < 2;
// Returns the stretch of the clock that a view has pictures of.
export function coveredBy({ times, frames }: SourceView): Excerpt {
  const seen = times.filter((_, index) => frames[index] !== null);
  return { from: seen[0] ?? 0, to: seen.at(-1) ?? 0 };
}
// Returns how many seconds of the video go by in one of the clock: more than 1 in a slow replay.
export function footageRate(view: SourceView, fps: number): number {
  const { from, to } = coveredBy(view);
  const frames = view.frames.filter((frame) => frame !== null);
  return to > from ? ((frames.at(-1) ?? 0) - (frames[0] ?? 0)) / fps / (to - from) : 1;
}
// Returns the second of the video that shows an instant, or the nearest one that the view has; null in a gap.
export function videoSecondAt(view: SourceView, time: number, fps: number): number | null {
  const { from, to } = coveredBy(view);
  const spot = neighbours(view, between(from, time, to));
  return spot && (spot.earlier + (spot.later - spot.earlier) * spot.share + INTO_FRAME) / fps;
}
function neighbours({ times, frames }: SourceView, time: number): { readonly earlier: number; readonly later: number; readonly share: number } | null {
  const before = times.findLastIndex((stored, index) => stored <= time && frames[index] !== null);
  const after = times.findIndex((stored, index) => stored >= time && frames[index] !== null);
  const [earlier, later, start, end] = [frames[before], frames[after], times[before], times[after]];
  if (earlier == null || later == null || start === undefined || end === undefined || end - start > LONGEST_GAP) return null;
  return { earlier, later, share: end > start ? (time - start) / (end - start) : 0 };
}
const FARTHEST = 3; // frames from an instant's own that are still drawn with it
// Returns which of its instants a picture of the video belongs to: the nearest one.
export function instantOfFrame({ frames }: SourceView, frame: number): number | null {
  let nearest: number | null = null;
  let distance = FARTHEST + 1;
  frames.forEach((other, index) => {
    if (other === null || Math.abs(other - frame) >= distance) return;
    nearest = index;
    distance = Math.abs(other - frame);
  });
  return nearest;
}
