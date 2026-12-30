// What the run's own 3D measures, in metres and miles an hour. Pure: every number comes from places the run found, and
// each says whether the run calls them rough. One that the run holds unfit to show is null here.
import type { PlayedScene } from '../live/scene_play.js';
import { LONGEST_STEP } from '../live/scene_play.js';
import { momentOfContact } from '../live/run_facts.js';
import type { Place } from '../show/space.js';
import { PITCH } from '../show/pitch.js';
import type { SolverSide } from './director.js';
import type { Stand, StoryData } from './story_model.js';

export interface Measure { readonly value: number; readonly isRough: boolean }
export const MPH = 2.236936; // in a metre a second
const HOLE = LONGEST_STEP + 1e-6; // seconds: over a longer one nobody knows how far the ball went
export const distanceBetween = (first: Place, second: Place) => Math.hypot(first[0] - second[0], first[1] - second[1], first[2] - second[2]);
// Returns a length in words: 'about 12.3 m'.
export const metreWords = ({ value, isRough }: Measure, digits = 1) => `${isRough ? 'about ' : ''}${value.toFixed(digits)} m`;
// The same in feet, for the lengths that stand beside miles an hour.
const FEET_IN_A_METER = 3.28084;
export const inFeet = ({ value, isRough }: Measure): Measure => ({ value: value * FEET_IN_A_METER, isRough });
export const feetWords = (length: Measure) => `${length.isRough ? 'about ' : ''}${inFeet(length).value.toFixed(1)} ft`;
const isNotGood = (verdict: string | null | undefined) => verdict !== 'good';

// ---- the kicking leg

export type LegJoint = 'Hip' | 'Knee' | 'Ankle' | 'Toe';
const LEG: readonly (readonly [name: LegJoint, left: number])[] = [['Hip', 11], ['Knee', 13], ['Ankle', 15], ['Toe', 17]]; // the right one is one on
const CHART_FROM = -0.3; // seconds from the contact: the swing, without the stride before it
const CHART_TO = 0.2;
export interface SpeedCurve {
  readonly name: LegJoint;
  readonly speeds: readonly (number | null)[]; // mph, for each of the chart's times
  readonly isFilledIn: readonly boolean[]; // the joint was not measured there: the solved body puts it there
  readonly peak: { readonly time: number; readonly speed: number } | null;
}
export interface LegSpeeds { readonly times: readonly number[]; readonly curves: readonly SpeedCurve[]; readonly isRough: boolean; readonly missing: readonly LegJoint[] }

export const motionOn = ({ motion, motionBefore }: StoryData, side: SolverSide) => (side === 'before' && motionBefore ? motionBefore : motion);
// Returns how fast each joint of the kicking leg goes: the way since the moment before, over the time it took. That is how
// the run itself works out the speed of the foot, and nothing is smoothed.
export function legSpeeds(data: StoryData, side: SolverSide): LegSpeeds | null {
  const motion = motionOn(data, side);
  if (!motion?.joints || data.kickingAnkle === null) return null;
  const { times, joints } = motion;
  const moments = times.flatMap((time, moment) => (moment > 0 && time >= CHART_FROM - 0.01 && time <= CHART_TO + 0.01 ? [moment] : []));
  const isRight = data.kickingAnkle % 2 === 0;
  const curves = LEG.map(([name, left]): SpeedCurve => {
    const joint = left + (isRight ? 1 : 0);
    const speeds = moments.map((moment) => {
      const [before, now] = [joints[moment - 1]?.[joint], joints[moment]?.[joint]];
      return before && now ? distanceBetween(before, now) / ((times[moment] ?? 0) - (times[moment - 1] ?? 0)) * MPH : null;
    });
    const isFilledIn = moments.map((moment) => side === 'after' && (wasFilledIn(data, moment, joint) || wasFilledIn(data, moment - 1, joint)));
    let best = -1;
    speeds.forEach((speed, index) => { if (speed !== null && speed > (speeds[best] ?? -1)) best = index; });
    const [speed, moment] = [speeds[best], moments[best]];
    return { name, speeds, isFilledIn, peak: speed != null && moment !== undefined ? { speed, time: times[moment] ?? 0 } : null };
  });
  return { curves, times: moments.map((moment) => times[moment] ?? 0), isRough: isNotGood(motion.verdict), missing: curves.filter(({ peak }) => !peak).map(({ name }) => name) };
}
// Whether the solved body put a joint where the views had none.
function wasFilledIn({ run, motionBefore }: StoryData, moment: number, joint: number): boolean {
  if (!motionBefore) return false;
  return !motionBefore.joints?.[moment]?.[joint] || (run.solved?.placed_by_body[moment]?.[joint] ?? false);
}
// Returns the speed of a curve at a time, between its two neighbours; null where one of them is missing.
export function speedAt({ times }: LegSpeeds, { speeds }: SpeedCurve, time: number): number | null {
  const last = times.length - 1;
  const after = times.findIndex((stored) => stored >= time - 1e-6);
  if (after < 0 || time < (times[0] ?? 0) - 1e-6) return Math.abs(time - (times[last] ?? Infinity)) < 0.03 ? speeds[last] ?? null : null;
  const [later, earlier] = [speeds[after], speeds[Math.max(0, after - 1)]];
  const [end, start] = [times[after] ?? 0, times[Math.max(0, after - 1)] ?? 0];
  if (later == null || earlier == null || end === start) return later ?? null;
  return earlier + (later - earlier) * (time - start) / (end - start);
}

// ---- the kick, at contact

export interface KickMeasures {
  readonly ankle: Place | null; // the kicking one, at contact
  readonly footHeight: Measure | null;
  readonly footSpeed: Measure | null; // mph, at its fastest
  readonly ballSpeed: Measure | null; // mph
  readonly ball: Place | null;
  readonly toGoalLine: Measure | null;
}
export function kickMeasures(data: StoryData, side: SolverSide): KickMeasures {
  const motion = motionOn(data, side);
  const { body, kickingAnkle } = data;
  // where the motion was refused there is still the body at contact
  const joints = motion ? motion.joints?.[momentOfContact(motion)] : body?.verdict === 'refused' ? null : body?.joints;
  const ankle = kickingAnkle === null ? null : joints?.[kickingAnkle] ?? null;
  const verdict = motion ? motion.verdict : body?.verdict;
  const speeds = legSpeeds(data, side);
  const fastest = speeds?.curves.find(({ name }) => name === 'Ankle')?.peak;
  const { ball } = data;
  const place = ball?.contact?.position ?? null;
  return {
    ankle, ball: place,
    footHeight: ankle && { value: ankle[2], isRough: isNotGood(verdict) },
    footSpeed: fastest ? { value: fastest.speed, isRough: isNotGood(motion?.verdict) } : null,
    ballSpeed: ball?.launch?.use ? { value: ball.launch.speed_ms * MPH, isRough: isNotGood(ball.verdict) } : null,
    toGoalLine: place && place[0] > 0 ? { value: place[0], isRough: isNotGood(ball?.verdict) } : null,
  };
}

// ---- the cameras

export interface CameraDistance { readonly stand: Stand; readonly distance: number; readonly from: Place; readonly isToGoal: boolean }
// Returns the nearest and the farthest camera with their distances from the ball, or from the kicker where there is no ball.
// While neither has a place yet they are those from the middle of the goal: that is known as soon as a camera is.
export function cameraDistances({ stands, ball, kickPlace, isPlaceKnown }: StoryData): CameraDistance[] {
  const from: Place = isPlaceKnown ? ball?.contact?.position ?? kickPlace : [0, 0, 0];
  const sorted = stands.map((stand) => ({ stand, from, isToGoal: !isPlaceKnown, distance: distanceBetween(stand.place, from) })).sort((first, second) => first.distance - second.distance);
  return sorted.length > 2 ? [...sorted.slice(0, 1), ...sorted.slice(-1)] : sorted;
}

// ---- the whole move

// A stretch of the ball's way, or of a player's. `lengthUntil` is how much of it is done at a time.
export interface Stretch { readonly from: number; readonly to: number; readonly total: Measure; readonly lengthUntil: (time: number) => number }
export interface WholeMeasures { readonly pass: Stretch | null; readonly shot: Stretch | null; readonly keeper: (Stretch & { readonly start: Place; readonly placeAt: (time: number) => Place }) | null }

function placeAlong(times: readonly number[], places: readonly Place[], time: number): Place {
  const after = times.findIndex((stored) => stored >= time);
  const [start, end] = [places[after - 1], places[after]];
  if (!start || !end) return end ?? places.at(after < 0 ? -1 : 0) ?? [0, 0, 0];
  const [before, later] = [times[after - 1] ?? 0, times[after] ?? 0];
  const share = (time - before) / (later - before);
  return [start[0] + (end[0] - start[0]) * share, start[1] + (end[1] - start[1]) * share, start[2] + (end[2] - start[2]) * share];
}
// Returns the ball's way between two times; null where part of it is not known.
function ballStretch({ ball, ballTimes }: PlayedScene, from: number, to: number, isRough: boolean): Stretch | null {
  const known = [...ballTimes.filter((time) => time >= from - HOLE && time <= to + HOLE)];
  const hasHole = known.some((time, index) => index > 0 && time - (known[index - 1] ?? 0) > HOLE);
  if (known.length < 2 || hasHole || (known[0] ?? Infinity) > from + 1e-6 || (known.at(-1) ?? -Infinity) < to - 1e-6) return null;
  const places = ball.map(({ xyz }) => xyz);
  const lengthUntil = (time: number) => {
    const until = Math.min(time, to);
    const way = [placeAlong(ballTimes, places, from), ...ball.flatMap(({ t, xyz }) => (t > from && t < until ? [xyz] : [])), placeAlong(ballTimes, places, until)];
    return until <= from ? 0 : way.reduce((sum, place, index) => sum + (index ? distanceBetween(place, way[index - 1] ?? place) : 0), 0);
  };
  return { from, to, lengthUntil, total: { value: lengthUntil(to), isRough } };
}
// Returns when the ball goes over the goal line between the posts and under the bar; null where it does not.
export function goalTime({ ball }: PlayedScene): number | null {
  const [post, bar] = [Math.max(...PITCH.goalFrame.flat().map(([, across]) => across)), Math.max(...PITCH.goalFrame.flat().map(([, , up]) => up))];
  for (let index = 1; index < ball.length; index++) {
    const [before, after] = [ball[index - 1], ball[index]];
    if (!before || !after || after.t <= 0 || before.xyz[0] <= 0 || after.xyz[0] > 0) continue;
    const share = before.xyz[0] / (before.xyz[0] - after.xyz[0]);
    const [across, up] = [before.xyz[1] + (after.xyz[1] - before.xyz[1]) * share, before.xyz[2] + (after.xyz[2] - before.xyz[2]) * share];
    return Math.abs(across) < post && up < bar ? before.t + (after.t - before.t) * share : null;
  }
  return null;
}
// Returns when the pass was struck and when the next one touched it: as the scene names them, or before that the run.
function passTimes({ run, whole }: StoryData): readonly [from: number, to: number] | null {
  const struck = whole?.events.find(({ name }) => name === 'pass')?.t;
  const next = struck === undefined ? undefined : whole?.events.find(({ t }) => t > struck)?.t;
  if (struck !== undefined && next !== undefined) return [struck, next];
  const { passer } = run.whole ?? {};
  return passer?.verdict === 'found' && passer.time != null ? [passer.time, passer.scorer_touches?.[0]?.time ?? 0] : null;
}
export function wholeMeasures(data: StoryData): WholeMeasures {
  const { whole, run } = data;
  if (!whole) return { pass: null, shot: null, keeper: null };
  const isBallRough = isNotGood(run.whole?.end?.parts?.['ball']?.verdict); // also while the run is still at it
  const pass = passTimes(data);
  const goal = goalTime(whole);
  return {
    pass: pass && ballStretch(whole, pass[0], pass[1], isBallRough), shot: goal === null ? null : ballStretch(whole, 0, goal, isBallRough),
    keeper: keeperStretch(whole, goal, isNotGood(run.whole?.keeper?.verdict)),
  };
}
// Returns how far the goalkeeper gets from where he is first seen to where he is as the ball goes in: straight, over the grass.
function keeperStretch({ players }: PlayedScene, goal: number | null, isRough: boolean): WholeMeasures['keeper'] {
  const keeper = players.find(({ role }) => role === 'keeper');
  const seen = keeper?.times.flatMap((time, index) => {
    const [left, right] = keeper.joints[index]?.slice(11, 13) ?? [];
    return left && right ? [{ time, place: [(left[0] + right[0]) / 2, (left[1] + right[1]) / 2, 0] as const }] : [];
  }) ?? [];
  const [first, last] = [seen[0], seen.at(-1)];
  if (!first || !last || goal === null || last.time < goal || first.time > 0) return null;
  const [times, places] = [seen.map(({ time }) => time), seen.map(({ place }): Place => place)];
  const placeAt = (time: number) => placeAlong(times, places, Math.min(goal, time));
  const lengthUntil = (time: number) => (time <= first.time ? 0 : distanceBetween(first.place, placeAt(time)));
  return { from: first.time, to: goal, start: first.place, placeAt, lengthUntil, total: { value: lengthUntil(goal), isRough } };
}
