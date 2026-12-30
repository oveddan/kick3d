// Where the eye stands in the whole move: along with the ball while the pass is on its way, then still, with the scorer, the
// goal and the keeper in the view, and one slow move between the two.
import type { Place } from '../show/space.js';
import type { Room, ViewSize } from './fit_eye.js';
import { eyeOnAll } from './fit_eye.js';
import type { MoveMoments } from './move_facts.js';
import { crossesLineAt } from './move_facts.js';
import type { Eye, Orbit } from './pitch_3d.js';
import { between, mix } from './pitch_3d.js';
import type { PlayedScene } from './scene_play.js';
import { aimAlong, poseOf } from './scene_play.js';

const PASS_HIGH = 5.5; // metres that the view is high at least, along with the ball
const ABOVE_BALL = 4.5; // metres
const FINISH_ROOM: Room = { left: 60, right: 60, top: 104, bottom: 16 }; // pixels, for the names, and for the figures in the corner over the kick
const LEAVES_BEFORE_TOUCH = 0.2; // seconds: once the ball comes down to the scorer, so that it never leaves the view
const THERE_AFTER_SHOT = 0.1;
const GOAL: readonly Place[] = [[0, -3.66, 0], [0, 3.66, 0], [0, -3.66, 2.44], [0, 3.66, 2.44]];
const smooth = (share: number) => share * share * (3 - 2 * share);

// Returns how far the eye is on its way from the ball to its place for the finish: 0 along with the ball, 1 there.
function finishShare({ touch }: MoveMoments, time: number): number {
  const leaves = Math.min(touch ?? 0, -0.4) - LEAVES_BEFORE_TOUCH;
  return smooth(between(0, (time - leaves) / (THERE_AFTER_SHOT - leaves), 1));
}
const HIGHER_AT_PASS = 0.2; // radians: from low down, the passer's path and the ball's lie on the grass as one flat shape
const STEEPEST = 1.5;
// Returns the orbit as the free view of the move has it at a time: seen more from above while the pass is on its way.
export const orbitAt = (orbit: Orbit, moments: MoveMoments, time: number): Orbit => (
  { ...orbit, tilt: Math.max(orbit.tilt, Math.min(STEEPEST, orbit.tilt + HIGHER_AT_PASS * (1 - finishShare(moments, time)))) });
export function moveEye(shown: PlayedScene, moments: MoveMoments, time: number, size: ViewSize, focal: number, orbit: Orbit): Eye {
  const finish = eyeOnAll(finishPlaces(shown, moments.touch), size, focal, orbit, FINISH_ROOM);
  const share = finishShare(moments, time);
  if (share === 1) return finish;
  const [forward, sideways, height] = aimAlong(shown.leadTimes, shown.leadPlaces, time);
  const along: Eye = { ...orbit, focal, middle: [forward, sideways, Math.max(1.3, height / 2 - 0.6)], metresOff: Math.max(PASS_HIGH, height + ABOVE_BALL) * focal / size.height * orbit.distance, centre: [size.width / 2, size.height / 2] };
  return { ...finish, middle: mix(along.middle, finish.middle, share), metresOff: along.metresOff + (finish.metresOff - along.metresOff) * share, centre: mix(along.centre, finish.centre, share) };
}
const knownPlaces = new WeakMap<PlayedScene, readonly Place[]>(); // a cache: each is worked out once
// Returns what has to be in the last view: the goal, the ball until it is in, and the scorer and the keeper on the way there.
function finishPlaces(shown: PlayedScene, touch: number | null): readonly Place[] {
  const known = knownPlaces.get(shown);
  if (known) return known;
  const start = touch ?? 0;
  const end = Math.min(shown.to, (crossesLineAt(shown) ?? 1) + 0.1);
  const moments = [start, 0, end / 2, end];
  const bodies = shown.players.filter(({ role }) => role !== 'passer').flatMap((player) => moments.flatMap((time) => (poseOf(player, time, shown.longestStep) ?? []).filter((joint) => joint !== null)));
  const places = [...GOAL, ...shown.ball.filter(({ t }) => t >= start && t <= end).map(({ xyz }) => xyz), ...bodies];
  knownPlaces.set(shown, places);
  return places;
}

const SLOW_FROM = -0.3; // seconds round the shot that are played slower
const SLOW_UNTIL = 0.5;
export const SLOWER_AT_SHOT = 3;
export const isSlowAt = (time: number) => time >= SLOW_FROM && time < SLOW_UNTIL;
