// A scene of several players and the ball on one clock, ready to be played: who is where at a moment.
// Nothing is worked out here, and where nothing was measured there is nothing.
import type { BallKind } from '../show/ball_kind.js';
import { kindBetween } from '../show/ball_kind.js';
import { placedJointsIn } from '../show/placed_from_ball.js';
import type { GroundPlace, NumberList, Place } from '../show/space.js';
import { eachAxis } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import type { BodyJoints } from './live_events.js';
import { CLOCK_ROUNDING, meanPlace, middleOf, mix, range, spanOf } from './pitch_3d.js';
import type { Run } from './run_model.js';
import type { FormatPlayer, FormatScene, ScenePlayer, StoredScene } from './stored_scene.js';

export const LONGEST_STEP = 0.05; // seconds: points further apart are a gap, and nothing is drawn in it
export type LookName = 'whole' | 'ball' | 'kick';
export interface PlayedScene extends StoredScene {
  readonly longestStep: number; // between two of a player's bodies, in seconds
  readonly scorer: ScenePlayer | null;
  readonly ballTimes: NumberList;
  readonly leadTimes: NumberList; // of what the eye goes along with: the ball, or the scorer where there is no path of it
  readonly leadPlaces: readonly Place[];
  readonly heading: number; // of the ball from its first point to its last; without it, from the scorer to the goal
  readonly from: number;
  readonly to: number;
  readonly middle: Place;
  readonly width: number;
}
export interface SpotBetween { readonly before: number; readonly after: number; readonly share: number }
// Returns the two neighbouring instants round a time, or null where there is no data at it.
export function spotBetween(times: NumberList, time: number, longestStep = LONGEST_STEP): SpotBetween | null {
  const before = times.findLastIndex((stored) => stored <= time);
  const earlier = times[before];
  const later = times[before + 1];
  if (earlier !== undefined && later !== undefined && later - earlier <= longestStep) {
    return { before, after: before + 1, share: (time - earlier) / (later - earlier) };
  }
  if (earlier !== undefined && time - earlier <= CLOCK_ROUNDING) return { before, after: before, share: 0 };
  return later !== undefined && later - time <= CLOCK_ROUNDING ? { before: before + 1, after: before + 1, share: 0 } : null;
}
export function poseOf(player: ScenePlayer, time: number, longestStep: number): BodyJoints | null {
  const spot = spotBetween(player.times, time, longestStep);
  if (!spot) return null;
  const after = present(player.joints[spot.after]);
  return present(player.joints[spot.before]).map((joint, index) => {
    const next = after[index];
    return joint && next ? mix(joint, next, spot.share) : null;
  });
}
export function sceneBallAt(shown: PlayedScene, time: number): { readonly xyz: Place; readonly kind: BallKind } | null {
  const spot = spotBetween(shown.ballTimes, time);
  if (!spot) return null;
  const before = present(shown.ball[spot.before]);
  const after = present(shown.ball[spot.after]);
  return { xyz: mix(before.xyz, after.xyz, spot.share), kind: kindBetween(before.kind, after.kind) };
}
// Returns where the eye looks: along the points, smoothed and carried over the gaps. Only the eye: nothing is drawn from this.
export function aimAlong<Point extends NumberList>(times: NumberList, points: readonly Point[], time: number): Point {
  const pointAt = (moment: number): Point => {
    const index = times.findLastIndex((stored) => stored <= moment);
    if (index < 0) return present(points[0]);
    if (index >= times.length - 1) return present(points[times.length - 1]);
    const start = present(times[index]);
    return mix(present(points[index]), present(points[index + 1]), (moment - start) / (present(times[index + 1]) - start));
  };
  const around = range(-5, 5).map((step) => pointAt(time + step * 0.02));
  return eachAxis(present(points[0]), (_, axis) => around.reduce((sum, point) => sum + present(point[axis]), 0) / around.length);
}
export const headingFrom = (from: Place, to: Place) => Math.atan2(to[1] - from[1], to[0] - from[0]);
export const ballHeading = (ball: StoredScene['ball']) => headingFrom(present(ball[0]).xyz, present(ball.at(-1)).xyz);

// The eye: turn and tilt to start with, what it looks at, how many metres off (whole: far enough to have it all in).
export interface SceneLook {
  readonly name: string;
  readonly open: (shown: PlayedScene) => readonly [turn: number, tilt: number];
  readonly middle: (shown: PlayedScene, time: number) => Place;
  readonly metresOff: (shown: PlayedScene, focal: number, width: number) => number;
}
export const SCENE_LOOKS: Readonly<Record<LookName, SceneLook>> = {
  whole: {
    name: 'Whole scene', open: (shown) => [shown.heading, 0.2],
    middle: (shown) => shown.middle, metresOff: (shown, focal, width) => 1.2 * shown.width * focal / width,
  },
  ball: {
    name: 'Follow the ball', open: (shown) => [shown.heading + 0.45, 0.14],
    middle: (shown, time) => aimAlong(shown.leadTimes, shown.leadPlaces, time), metresOff: () => 26,
  },
  kick: {
    name: "The scorer's kick", open: (shown) => [shown.ball.some((point) => point.t >= 0) ? ballHeading(shown.ball.filter((point) => point.t >= 0)) : shown.heading, 0.18],
    middle: (shown, time) => {
      const scorer = present(shown.scorer);
      const [forward, sideways] = aimAlong(scorer.times, scorer.track, time);
      return [forward, sideways, 0.9];
    },
    metresOff: () => 11,
  },
};
// Returns a player with his path on the ground: the middle of his hips.
export function playerFrom({ role, times, joints, placed_from_ball: placed }: FormatPlayer): ScenePlayer {
  const bodies = times.flatMap((time, index) => {
    const body = joints[index];
    const found = body?.filter((joint) => joint !== null) ?? [];
    if (!body || !found.length) return [];
    const hips = body.slice(11, 13).filter((joint) => joint !== null);
    const [forward, sideways] = meanPlace(hips.length ? hips : found);
    return [{ time, body, place: [forward, sideways] as const }];
  });
  return {
    role, times: bodies.map(({ time }) => time), joints: bodies.map(({ body }) => body), track: bodies.map(({ place }): GroundPlace => [...place]),
    placedFromBall: placedJointsIn(placed),
  };
}
// Returns a scene in either format as the page plays it.
export function toStoredScene(scene: StoredScene | FormatScene): StoredScene {
  if (!('points' in scene.ball)) return scene as StoredScene;
  const { players, ball, events, quality, views } = scene as FormatScene;
  return {
    players: players.map(playerFrom).filter(({ times }) => times.length), ball: ball.points,
    events: events.flatMap(({ name, t }) => (t === null ? [] : [{ name, t }])), ...(views && { views }), ...(quality?.note && { quality: { note: quality.note } }),
  };
}
const AT_GOAL: Place = [0, 0, 0];
const HIP_HIGH = 0.9; // metres
function leadOf(ball: StoredScene['ball'], player: ScenePlayer | undefined): Pick<PlayedScene, 'leadTimes' | 'leadPlaces'> {
  if (ball.length || !player) return { leadTimes: ball.map(({ t }) => t), leadPlaces: ball.map(({ xyz }) => xyz) };
  return { leadTimes: player.times, leadPlaces: player.track.map(([forward, sideways]): Place => [forward, sideways, HIP_HIGH]) };
}
// Returns a scene ready to play from its start.
export function played(loaded: StoredScene, longestStep = LONGEST_STEP): PlayedScene {
  const { players, ball } = loaded;
  const ballTimes = ball.map((point) => point.t);
  const times = [...players.flatMap((player) => player.times), ...ballTimes];
  const spots: GroundPlace[] = [
    ...players.flatMap((player) => player.track), ...ball.map((point): GroundPlace => [point.xyz[0], point.xyz[1]]), [0, -3.72], [0, 3.72],
  ];
  const scorer = players.find((player) => player.role === 'scorer') ?? null;
  const lead = leadOf(ball, scorer ?? players[0]);
  const direction = ball.length ? ballHeading(ball) : headingFrom(lead.leadPlaces[0] ?? AT_GOAL, AT_GOAL);
  const from = Math.min(...times);
  return {
    ...loaded, ballTimes, ...lead, heading: direction, from, to: Math.max(...times), longestStep,
    scorer,
    middle: [middleOf(spots.map((spot) => spot[0])), middleOf(spots.map((spot) => spot[1])), 2],
    width: spanOf(spots.map(([forward, sideways]) => forward * Math.cos(direction) + sideways * Math.sin(direction))),
  };
}
const LONGEST_STEP_SO_FAR = 0.15; // the bodies of a move that is not finished come about 10 a second
// Returns the whole move as it can be played: the finished scene, or before that the pieces that are there on one
// clock: the ball's points, the bodies, and until his own body is there the scorer's from the kick.
export function wholeMoveOf({ whole, motion }: Run): PlayedScene | null {
  if (whole?.scene) return played(whole.scene);
  if (!whole || whole.ball.size < 2) return null;
  const players = [...whole.bodies.values()].map(({ role = '', times = [], joints = [], placed_from_ball }) => playerFrom({ role, times, joints, placed_from_ball }));
  if (motion?.joints && !whole.bodies.has('scorer')) players.push(playerFrom({ role: 'scorer', times: motion.times, joints: motion.joints }));
  const ball = [...whole.ball].sort(([first], [second]) => first - second).map(([t, xyz]) => ({ t, xyz, kind: 'measured' as const }));
  return played({ players, ball, events: [] }, LONGEST_STEP_SO_FAR);
}
// Returns the stretches with data.
export function stretchesOf(times: NumberList): [start: number, end: number][] {
  const stretches: [number, number][] = [];
  times.forEach((time, index) => {
    const current = stretches.at(-1);
    if (current && time - present(times[index - 1]) <= LONGEST_STEP) current[1] = time;
    else stretches.push([time, time]);
  });
  return stretches;
}
