// How fast the players and the ball are over the whole clip, and how far apart the players run. All of
// it comes from the measured positions, never from the poses as they are smoothed and repaired for
// display, and without the joints that fail the rule of confidence.ts.
import { sureJoints } from './confidence.js';
import { valueAt } from './interpolation.js';
import { lengthOf, middleOf, minus, speedOfJoint, swingRound } from './kick_numbers.js';
import type { Speeds } from './kick_numbers.js';
import { isPlacedFromBall } from './placed_from_ball.js';
import { JOINT, hasMotion, middleValue, withDoubtfulBalls } from './scene_model.js';
import type { Player, SceneModel, Span } from './scene_model.js';
import { eachAxis } from './space.js';
import type { GroundPlace, NumberList } from './space.js';
import { present } from './type_helpers.js';
import { TRUST } from './verdict_words.js';

// Something over time: one value and one doubt for each time.
export interface Curve {
  readonly times: readonly number[];
  readonly values: Speeds; // in m/s (or m), null where nothing can be said
  readonly doubts: readonly boolean[]; // true where the value is more than a body or a ball can do
}

// The highest point of a curve.
export interface Peak {
  readonly time: number;
  readonly value: number;
}

// A player with 3D: his run, his top speed and the metres he ran.
export interface Runner {
  readonly player: Player;
  readonly run: Curve;
  readonly top: Peak | null;
  readonly metres: number;
}

// The defender who gets closest to the scorer just before the shot, and when.
export interface NearestDefender {
  readonly player: Player;
  readonly time: number;
  readonly metres: number;
}

// The swing of the foot that plays a pass. It has no peak where the ball placed the foot.
export interface PassingFoot extends Curve {
  readonly peak: Peak | null;
}

// The start of the ball's flight that is left out of its curve: until when, in seconds, and the highest
// speed that was read there.
export interface LeftOut {
  readonly until: number;
  readonly highest: number;
}
export interface BallCurve extends Curve {
  readonly leftOut: LeftOut | null;
}

type Path = readonly (NumberList | null)[]; // a position for each time

// A speed is the slope of a straight line fitted to the positions inside this many seconds.
export const RUN_WINDOW = 0.2; // of a running player, and of the ball
export const HAND_WINDOW = 0.1; // a hand is too quick for the longer one
const SHORTEST_SIDE = 1 / 4; // of the window that has to be measured on either side of an instant
const FEWEST_POINTS = 3;
const LONGEST_HOLE = 0.06; // seconds between two positions a line may go across,
const LONGEST_HOLE_STEPS = 1.5; // or this many usual steps where those are longer

// What is faster than these, in m/s, is a fault in the data.
const FASTEST = { run: 10.5, hand: 20, foot: 30, ball: 45 };
// And so is a change of speed no body can make: more m/s per second than this, over so many seconds.
const HARDEST_CHANGE = {
  run: { rate: 25, seconds: 0.1 }, // two and a half times gravity
  hand: { rate: 120, seconds: 0.05 },
};
const BALL_GAIN = 2; // m/s a ball may seem to gain in free flight, where it can only lose speed
// The path may read this many m/s more than the speed off the foot, or that speed's own plus or minus
// where it is larger. Above it the two contradict each other.
const LEAST_GIVE = 1;

const FOOT_REACH = { before: 0.6, after: 0.35 }; // seconds round a pass that show the foot
const PEAK_REACH = { before: 0.1, after: 0.02 }; // and in which its peak is looked for

// ---- slopes

// Returns the longest time between two positions that is no hole.
export function longestStepOf(times: readonly number[]): number {
  const steps = times.slice(1).map((time, index) => time - times[index]);
  return Math.max(LONGEST_HOLE, (middleValue(steps) ?? 0) * LONGEST_HOLE_STEPS);
}

// Returns the indices of the positions inside the window round an instant, without crossing a hole.
function windowRound(
  times: readonly number[], positions: Path, instant: number, seconds: number,
): number[] {
  const longest = longestStepOf(times);
  const found = [instant];
  for (const direction of [-1, 1]) {
    let last = instant;
    for (let index = instant + direction; index >= 0 && index < times.length; index += direction) {
      if (Math.abs(times[index] - times[instant]) > seconds / 2 + 1e-6) break;
      if (!positions[index]) continue;
      if (Math.abs(times[index] - times[last]) > longest) break;
      found.push(index);
      last = index;
    }
  }
  return found;
}

// Returns the speed at an instant from a line fitted to the positions round it, or null.
function slopeAt(
  times: readonly number[], positions: Path, instant: number, seconds: number,
): number | null {
  const position = positions[instant];
  if (!position) return null;
  const near = windowRound(times, positions, instant, seconds);
  const nearTimes = near.map((index) => times[index]);
  const shortest = seconds * SHORTEST_SIDE - 1e-6;
  const isOneSided = times[instant] - Math.min(...nearTimes) < shortest
    || Math.max(...nearTimes) - times[instant] < shortest;
  if (near.length < FEWEST_POINTS || isOneSided) return null;
  const middle = nearTimes.reduce((sum, time) => sum + time, 0) / near.length;
  const spread = nearTimes.reduce((sum, time) => sum + (time - middle) ** 2, 0);
  const slope = eachAxis(position, (_, axis) => (
    near.reduce((sum, index) => (
      sum + (times[index] - middle) * present(positions[index])[axis]
    ), 0) / spread
  ));
  return lengthOf(slope);
}

// Returns the speeds along a path.
const speedsAlong = (times: readonly number[], positions: Path, seconds: number) => (
  times.map((_, instant) => slopeAt(times, positions, instant, seconds))
);

// ---- what cannot be

// Returns for every value whether it is too fast, or part of a change no body can make.
function doubtsOf(
  times: readonly number[], values: Speeds, part: keyof typeof HARDEST_CHANGE,
): boolean[] {
  const { rate, seconds } = HARDEST_CHANGE[part];
  const doubts = values.map((value) => value !== null && value > FASTEST[part]);
  times.forEach((time, instant) => {
    const later = times.findIndex((other) => other >= time + seconds - 1e-6);
    if (later < 0) return;
    const [now, then] = [values[instant], values[later]];
    if (now === null || then === null) return;
    const change = Math.abs(then - now) / (times[later] - time);
    if (change > rate) doubts.fill(true, instant, later + 1);
  });
  return doubts;
}

// ---- the players

// Returns the middle of a player's hips on the grass at every instant, null where a hip is not sure.
export function groundPath(player: Player): (GroundPlace | null)[] {
  return player.times.map((_, instant) => {
    const joints = sureJoints(player, instant);
    const [left, right] = [joints[JOINT.leftHip], joints[JOINT.rightHip]];
    if (!left || !right) return null;
    const middle = middleOf(left, right);
    return [middle[0], middle[1]];
  });
}

// Returns a player's running speed.
export function runOf(player: Player): Curve {
  const { times } = player;
  const values = speedsAlong(times, groundPath(player), RUN_WINDOW);
  return { times, values, doubts: doubtsOf(times, values, 'run') };
}

// Returns the speed of a player's faster hand.
export function handOf(player: Player): Curve {
  const { times } = player;
  const bodies = times.map((_, instant) => sureJoints(player, instant));
  const [left, right] = [JOINT.leftWrist, JOINT.rightWrist].map((wrist) => (
    speedsAlong(times, bodies.map((body) => body[wrist]), HAND_WINDOW)
  ));
  const values = left.map((speed, instant) => (
    speed === null && right[instant] === null ? null : Math.max(speed ?? 0, right[instant] ?? 0)
  ));
  return { times, values, doubts: doubtsOf(times, values, 'hand') };
}

// Returns the part of a curve that lies in a stretch.
export function during({ times, values, doubts }: Curve, { start, end }: Span): Curve {
  const isInside = (_: unknown, instant: number) => times[instant] >= start && times[instant] <= end;
  return {
    times: times.filter(isInside), values: values.filter(isInside), doubts: doubts.filter(isInside),
  };
}

// Returns the swing of the foot that plays a pass, or null.
// It is measured like the kicking foot in kick_numbers.ts. Where the scene does not say which foot it was,
// it is the faster one. A speed that rests on an instant at which the ball placed the foot is in doubt, and
// with one of those near the pass there is no peak: the highest of the others would not be it.
export function passingFootOf(player: Player, passTime: number): PassingFoot | null {
  const isInReach = (time: number, { before, after }: { before: number; after: number }) => (
    time >= passTime - before && time <= passTime + after
  );
  const instants = [...player.times.keys()]
    .filter((instant) => isInReach(player.times[instant], FOOT_REACH));
  const times = instants.map((instant) => player.times[instant]);
  const isAnklePlaced = (index: number, ankle: number) => (
    times[index] !== undefined && isPlacedFromBall(player, times[index], ankle)
  );
  const ankles = { left: JOINT.leftAnkle, right: JOINT.rightAnkle };
  const feet = (player.kickingFoot ? [ankles[player.kickingFoot]] : Object.values(ankles)).flatMap((ankle) => {
    const joints = instants.map((instant, index) => sureJoints(player, instant).map((joint, place) => (
      place === ankle && isAnklePlaced(index, ankle) ? player.joints[instant][ankle] : joint
    )));
    const values = speedOfJoint({ times, joints }, ankle);
    const highest = highestOf({ times, values }, (time) => isInReach(time, PEAK_REACH));
    const isPlaced = values.map((_, index) => (
      [index - 1, index, index + 1].some((near) => isAnklePlaced(near, ankle))
    ));
    const doubts = values.map((value, index) => (
      value !== null && (value > FASTEST.foot || isPlaced[index])
    ));
    const hasPeak = !times.some((time, index) => isPlaced[index] && isInReach(time, PEAK_REACH));
    return highest ? [{ times, joints, values, doubts, highest, hasPeak }] : [];
  });
  const foot = feet.sort((first, second) => second.highest.value - first.highest.value).at(0);
  if (!foot) return null;
  const { highest, hasPeak } = foot;
  return { ...during(foot, swingRound(foot, foot.values, highest.time)), peak: hasPeak ? highest : null };
}

// Returns how far a player is from another, along the grass, at the first one's instants.
export function distanceBetween(player: Player, other: Player): Curve {
  const { times } = player;
  const [own, others] = [groundPath(player), groundPath(other)];
  const values = times.map((time, instant) => {
    const place = valueAt(other.times, others, time, { longestGap: LONGEST_HOLE });
    const ownPlace = own[instant];
    return ownPlace && place ? lengthOf(minus(ownPlace, place)) : null;
  });
  return { times, values, doubts: values.map(() => false) };
}

// ---- the ball

// Returns the ball's speed along its path. At an event it may turn sharply, so no line goes across one.
// Just after the kick the path can read more than the checked speed off the foot. That part is left out
// of the curve, and noted in `leftOut`.
export function ballSpeedOf(model: SceneModel): BallCurve {
  const sure = withDoubtfulBalls(model.ball?.points ?? [], model.events)
    .filter((point) => !point.isDoubtful);
  const limits = [-Infinity, ...model.events.map((event) => event.time), Infinity];
  const speedOffFoot = model.ball?.speedOffFoot;
  const most = speedOffFoot?.trust === TRUST.good
    ? speedOffFoot.value + Math.max(LEAST_GIVE, speedOffFoot.give ?? 0) : FASTEST.ball;
  const times: number[] = [];
  const values: (number | null)[] = [];
  const doubts: boolean[] = [];
  let leftOut: LeftOut | null = null;
  for (const [index, end] of limits.slice(1).entries()) {
    const start = limits[index];
    const stretch = sure.filter(({ time }) => time > start && time <= end);
    const ownTimes = stretch.map((point) => point.time);
    const speeds = speedsAlong(ownTimes, stretch.map((point) => point.position), RUN_WINDOW);
    const isFlight = start === 0; // from the shot to whatever it meets, nobody touches it
    if (isFlight) leftOut = leaveOutStart(ownTimes, speeds, most);
    times.push(...ownTimes);
    values.push(...speeds);
    doubts.push(...(isFlight ? gainsOf(speeds)
      : speeds.map((speed) => speed !== null && speed > FASTEST.ball)));
  }
  return { times, values, doubts, leftOut };
}

// Empties the speeds of a flight up to the last one above `most`, and returns what was left out, or null.
function leaveOutStart(
  times: readonly number[], values: (number | null)[], most: number,
): LeftOut | null {
  const last = values.findLastIndex((value) => value !== null && value > most);
  if (last < 0) return null;
  const highest = Math.max(...values.slice(0, last + 1).map((value) => value ?? 0));
  values.fill(null, 0, last + 1);
  return { until: times[last], highest };
}

// Returns for every speed of a flight whether the ball would have had to get much faster in the air: it is
// well below what comes after it.
function gainsOf(values: Speeds): boolean[] {
  return values.map((value, index) => {
    const later = values.slice(index + 1).filter((other) => other !== null);
    return value !== null && Math.max(0, ...later) - value > BALL_GAIN;
  });
}

// ---- two players

const CLOSING_SECONDS = 1.5; // before the shot, in which the nearest defender is looked for

// Returns the defender who gets closest to the scorer just before the shot, or null.
export function nearestDefenderOf(
  runners: readonly Runner[], scorer: Player | null,
): NearestDefender | null {
  if (!scorer) return null;
  const isClosing = (time: number) => time >= -CLOSING_SECONDS && time <= 0;
  const found = runners.filter(({ player }) => player.role.startsWith('defender'))
    .flatMap(({ player }) => {
      const { times, values } = distanceBetween(player, scorer);
      const nearness = values.map((metres) => (metres === null ? null : -metres));
      const closest = highestOf({ times, values: nearness }, isClosing);
      return closest ? [{ player, time: closest.time, metres: -closest.value }] : [];
    });
  return found.sort((first, second) => first.metres - second.metres).at(0) ?? null;
}

// ---- reading a curve

// Returns the highest value that is not in doubt, among the times that pass a test, or null.
export function highestOf(
  { times, values, doubts }: Pick<Curve, 'times' | 'values'> & Partial<Curve>,
  isWanted: (time: number) => boolean = () => true,
): Peak | null {
  let highest: Peak | null = null;
  for (const [instant, time] of times.entries()) {
    const value = values[instant];
    if (value === null || doubts?.[instant] || !isWanted(time)) continue;
    if (!highest || value > highest.value) highest = { time, value };
  }
  return highest;
}

// Returns the metres a player runs while his speed is known and not in doubt.
export function metresRun({ times, values, doubts }: Curve): number {
  return times.slice(1).reduce((sum, time, index) => {
    const [before, after] = [values[index], values[index + 1]];
    if (before === null || after === null || doubts[index] || doubts[index + 1]) return sum;
    return sum + ((before + after) / 2) * (time - times[index]);
  }, 0);
}

// Returns the players of a scene that have 3D.
export function runnersOf(model: SceneModel): Runner[] {
  return model.players.filter(hasMotion).map((player) => {
    const run = runOf(player);
    return { player, run, top: highestOf(run), metres: metresRun(run) };
  });
}
