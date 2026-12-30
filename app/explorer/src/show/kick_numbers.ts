// The numbers of a kick, in metres and seconds, from the stored 3D motion and ball.
import { valueAt } from './interpolation.js';
import { JOINT, deliveryOf, kickerOf, nearestBallPoint, strikeOf } from './scene_model.js';
import type { Motion, SceneModel, Span, Strike } from './scene_model.js';
import { eachAxis } from './space.js';
import type { NumberList, Place } from './space.js';
import { TRUST, plainReasons, trustOf, worstTrust } from './verdict_words.js';
import type { Trust } from './verdict_words.js';

// A number of the page. Its value is null where the run does not support one.
export type KickNumber = MeasuredNumber | MissingNumber;

export interface MeasuredNumber extends NumberNotes {
  readonly value: number;
  readonly trust: Trust;
}

export interface MissingNumber extends NumberNotes {
  readonly value: null;
  readonly trust: 'missing';
}

interface NumberNotes {
  readonly reason: string; // for its trust, in plain words, or ''
  readonly details: readonly string[]; // the chain's own words
  readonly give?: number | null; // its plus or minus, where the chain has one
  readonly isAlongPath?: boolean; // a ball speed read off the ball's path, which nothing has checked
}

// The foot's highest speed also has its moment.
export type FootPeak = PeakNumber | MissingNumber;
interface PeakNumber extends MeasuredNumber {
  readonly time: number;
}

// The speeds of the kicking leg round the kick, one for each time, in m/s, null where not known.
export interface FootCurves {
  readonly times: readonly number[];
  readonly ankle: Speeds;
  readonly toe: Speeds;
}
export type Speeds = readonly (number | null)[];

interface BallNumbers {
  readonly ballSpeed: KickNumber;
  readonly goalLineDistance: KickNumber;
  readonly contactHeight: KickNumber;
  readonly passSpeed: KickNumber; // of the delivery to the scorer: a pass, a cross or a header
  readonly passLength: KickNumber;
}

export interface SceneNumbers extends BallNumbers {
  readonly footPeak: FootPeak;
  readonly footAtContact: KickNumber;
  readonly kneeAngle: KickNumber;
  readonly swingTime: KickNumber;
  readonly ratio: KickNumber;
  readonly footSwing: Span | null; // the swing at the ball, in seconds
  readonly curves: FootCurves | null;
}

// The peak is looked for this close to contact, in seconds: the chain's own window (STRIKE_WINDOW in
// pipeline/live/sequence.py). Further out, the foot's highest speed can be the run-up's.
const STRIKE_START = -0.10;
const STRIKE_END = 0.02;

// The foot's direction into the ball is taken over this long before contact, in seconds.
const DIRECTION_SPAN = 0.07;

// A swing shorter than this (seconds) means the foot was not moving into the ball at contact.
const SHORTEST_SWING = 0.05;

// The most a ball can leave with, over the speed of what hits it: 2 would be a perfect bounce off a
// foot of endless weight. Above it the foot speed must be too low. This is the page's own check.
const HIGHEST_POSSIBLE_RATIO = 2;

const DEGREES_PER_RADIAN = 180 / Math.PI;

// ---- vectors

export const minus = <List extends NumberList>(point: List, other: List): List => (
  eachAxis(point, (value, axis) => value - other[axis])
);
export const dot = <List extends NumberList>(first: List, second: List): number => (
  first.reduce((sum, value, axis) => sum + value * second[axis], 0)
);
export const lengthOf = (vector: NumberList): number => Math.hypot(...vector);
export const middleOf = <List extends NumberList>(point: List, other: List): List => (
  eachAxis(point, (value, axis) => (value + other[axis]) / 2)
);

// ---- the speed of a joint

// Returns the speed of a joint at every instant, in m/s, null where it is not known. Taken from the
// instant before to the instant after: that is the light smoothing the page tells the reader about.
export function speedOfJoint(motion: Motion, joint: number): Speeds {
  return motion.times.map((_, instant) => {
    const before = motion.joints[instant - 1]?.[joint];
    const after = motion.joints[instant + 1]?.[joint];
    if (!before || !after || !motion.joints[instant][joint]) return null;
    const seconds = motion.times[instant + 1] - motion.times[instant - 1];
    return lengthOf(minus(after, before)) / seconds;
  });
}

const LONGEST_HOLE = 0.12; // seconds without a value over which a reading is not carried

// Returns the value of a curve {times, values} at a time, or null. Everything that shows a speed "now"
// reads it here.
export function readingAt(
  { times, values }: { readonly times: readonly number[]; readonly values: Speeds }, time: number,
): number | null {
  return valueAt(times, values, time, { longestGap: LONGEST_HOLE });
}

// Returns the instant nearest to contact.
function contactInstant(motion: Motion): number {
  const distances = motion.times.map(Math.abs);
  return distances.indexOf(Math.min(...distances));
}

// Returns {time, speed} of the fastest known instant of the strike, or null.
function peakOfStrike(motion: Motion, speeds: Speeds): { time: number; speed: number } | null {
  let peak: { time: number; speed: number } | null = null;
  for (const [instant, time] of motion.times.entries()) {
    const speed = speeds[instant];
    const isInStrike = time >= STRIKE_START && time <= STRIKE_END;
    if (isInStrike && speed !== null && (!peak || speed > peak.speed)) peak = { time, speed };
  }
  return peak;
}

// Returns how many instants of the strike, up to contact, have no foot speed.
function unseenInStrike(motion: Motion, speeds: Speeds): number {
  const isUnseen = (time: number, instant: number) => (
    time >= STRIKE_START && time <= 0 && speeds[instant] === null
  );
  return motion.times.filter(isUnseen).length;
}

// ---- the swing

// Returns the direction the foot moves in as it meets the ball, a vector of length 1, or null.
function directionIntoBall(motion: Strike): Place | null {
  const contact = contactInstant(motion);
  const start = motion.times.findIndex((time) => time >= motion.times[contact] - DIRECTION_SPAN);
  const from = motion.joints[start][motion.ankle];
  const to = motion.joints[contact][motion.ankle];
  if (!from || !to || start === contact) return null;
  const path = minus(to, from);
  return eachAxis(path, (value) => value / lengthOf(path));
}

// Returns how far the foot is ahead of the hips along a direction at an instant, in metres, or null.
function footAheadOfHips(motion: Strike, instant: number, direction: Place): number | null {
  const joints = motion.joints[instant];
  const leftHip = joints[JOINT.leftHip];
  const rightHip = joints[JOINT.rightHip];
  const ankle = joints[motion.ankle];
  if (!leftHip || !rightHip || !ankle) return null;
  return dot(minus(ankle, middleOf(leftHip, rightHip)), direction);
}

// Returns {seconds} from the foot's furthest-back point to contact, or {why} there is none.
function swingBeforeContact(motion: Strike): { seconds: number } | { seconds: null; why: string } {
  const direction = directionIntoBall(motion);
  if (!direction) return { seconds: null, why: 'the foot is not seen just before contact' };
  const contact = contactInstant(motion);
  let instant = contact;
  let ahead = footAheadOfHips(motion, contact, direction);
  if (ahead === null) return { seconds: null, why: 'the hips are not seen at contact' };
  // walk back in time for as long as the foot was further back an instant earlier
  while (instant > 0) {
    const earlier = footAheadOfHips(motion, instant - 1, direction);
    if (earlier === null) return { seconds: null, why: 'the foot is lost during the swing' };
    if (earlier >= ahead) break;
    ahead = earlier;
    instant -= 1;
  }
  if (instant === 0) return { seconds: null, why: 'the swing starts before the 3D does' };
  const seconds = motion.times[contact] - motion.times[instant];
  if (seconds < SHORTEST_SWING) {
    return { seconds: null, why: 'the foot is not moving into the ball at contact' };
  }
  return { seconds };
}

// Returns the angle at the kicking knee at contact, in degrees (180 is a straight leg), or null.
function kneeAngleAtContact(motion: Strike): number | null {
  const joints = motion.joints[contactInstant(motion)];
  const hip = joints[motion.hip];
  const knee = joints[motion.knee];
  const ankle = joints[motion.ankle];
  if (!hip || !knee || !ankle) return null;
  const thigh = minus(hip, knee);
  const shin = minus(ankle, knee);
  return Math.acos(dot(thigh, shin) / (lengthOf(thigh) * lengthOf(shin))) * DEGREES_PER_RADIAN;
}

// ---- the numbers, each with its verdict

// Returns a number that is not there, and why.
const missing = (reason: string): MissingNumber => (
  { value: null, trust: TRUST.missing, reason, details: [] }
);

// Returns a number that rests on the 3D motion, with the motion's verdict.
function fromMotion(motion: Strike, value: number): MeasuredNumber {
  return { value, trust: trustOf(motion.verdict), reason: plainReasons(motion.why), details: motion.why };
}

// Returns the same for a value that may not be known, with the reason why it is not.
function fromMotionOr(motion: Strike, value: number | null, whyMissing: string): KickNumber {
  return value === null ? missing(whyMissing) : fromMotion(motion, value);
}

// Returns the ball's speed over the foot's highest speed.
function ratioNumber(ballSpeed: KickNumber, footPeak: FootPeak): KickNumber {
  if (ballSpeed.value === null) return missing('it needs the ball speed');
  if (footPeak.value === null) return missing('it needs the foot speed');
  const value = ballSpeed.value / footPeak.value;
  const details = [...ballSpeed.details, ...footPeak.details];
  if (value > HIGHEST_POSSIBLE_RATIO) {
    const reason = 'above 2 is not physically possible: the foot speed is measured too low';
    return { value, trust: TRUST.unreliable, reason, details };
  }
  const trust = worstTrust(ballSpeed.trust, footPeak.trust);
  const isBallAtFault = ballSpeed.trust === TRUST.unreliable;
  const reason = isBallAtFault ? 'the ball speed is not reliable' : footPeak.reason;
  return { value, trust, reason, details };
}

// Returns the numbers that come from where the ball was met: metres from the goal line, and up.
function contactPlaceNumbers(
  model: SceneModel,
): Pick<BallNumbers, 'goalLineDistance' | 'contactHeight'> {
  const AT_CONTACT = 0.03; // seconds
  const point = nearestBallPoint(model, 0);
  if (!model.ball || !point || Math.abs(point.time) > AT_CONTACT) {
    const none = missing('the ball was not placed in 3D at contact');
    return { goalLineDistance: none, contactHeight: none };
  }
  const { placeTrust: trust, why } = model.ball;
  const shared = { trust, reason: plainReasons(why), details: why };
  return {
    goalLineDistance: { value: point.position[0], ...shared },
    contactHeight: { value: point.position[2], ...shared },
  };
}

// Returns the ball's average speed and its straight-line way from the delivery to the next event.
export function passNumbers(model: SceneModel): Pick<BallNumbers, 'passSpeed' | 'passLength'> {
  const pass = deliveryOf(model);
  if (!pass) {
    const none = missing('no pass in this scene');
    return { passSpeed: none, passLength: none };
  }
  const arrival = model.events.find((event) => event.time > pass.time);
  const points = (model.ball?.points ?? [])
    .filter(({ time }) => arrival && time >= pass.time && time <= arrival.time);
  if (points.length < 2) {
    const none = missing(`the ball was not placed in 3D on the ${pass.name}`);
    return { passSpeed: none, passLength: none };
  }
  const first = points[0];
  const last = points[points.length - 1];
  const steps = points.slice(1).map((point, index) => (
    lengthOf(minus(point.position, points[index].position))
  ));
  const way = steps.reduce((sum, step) => sum + step, 0);
  const shared = { trust: TRUST.unchecked, reason: '', details: ['No check of the chain covers it'] };
  return {
    passSpeed: { value: way / (last.time - first.time), ...shared },
    passLength: { value: lengthOf(minus(last.position, first.position)), ...shared },
  };
}

// Returns the foot's highest speed, marked when part of the strike was not seen.
function footPeakNumber(motion: Strike, speeds: Speeds): FootPeak {
  const peak = peakOfStrike(motion, speeds);
  if (!peak) return missing('the foot is not seen near contact');
  const number = { ...fromMotion(motion, peak.speed), time: peak.time };
  const unseen = unseenInStrike(motion, speeds);
  if (!unseen) return number;
  const reason = `the foot is lost for ${unseen} instants of the swing: the true peak may be higher`;
  return { ...number, trust: TRUST.unreliable, reason };
}

// Returns the swing round the foot's peak, between its slowest moments on either side. Outside it the same
// foot runs: in a stride it is about twice as fast as the body, which can be more than in the kick, and
// has nothing to do with it.
export function swingRound(motion: Motion, speeds: Speeds, peakTime: number): Span {
  const REACH = { before: 0.35, after: 0.3 }; // seconds from the peak: less than one stride of a leg
  const slowestTime = (start: number, end: number) => {
    const known = motion.times.flatMap((time, instant) => {
      const speed = speeds[instant];
      return speed !== null && time >= start && time <= end ? [{ time, speed }] : [];
    });
    return known.sort((first, second) => first.speed - second.speed)[0].time;
  };
  return {
    start: slowestTime(peakTime - REACH.before, peakTime),
    end: slowestTime(peakTime, peakTime + REACH.after),
  };
}

// Returns a foot speed, marked when the ball left faster than that foot could have sent it.
function doubtedByBall<Speed extends MeasuredNumber>(
  footSpeed: Speed | MissingNumber, ratio: KickNumber, ballSpeed: KickNumber,
): Speed | MissingNumber {
  const isBallSure = ballSpeed.trust === TRUST.good;
  const isTooSlow = ratio.value !== null && ratio.value > HIGHEST_POSSIBLE_RATIO;
  if (footSpeed.value === null || !isBallSure || !isTooSlow) return footSpeed;
  return { ...footSpeed, trust: TRUST.unreliable, reason: 'too slow for the ball it sent' };
}

// Returns the numbers of a scene without 3D of the kick: only the ball's can be there.
function numbersWithoutMotion(model: SceneModel, ballNumbers: BallNumbers): SceneNumbers {
  const kicker = kickerOf(model);
  const none = missing(plainReasons(kicker?.why ?? []) || 'there is no 3D of the kicking leg');
  return {
    footPeak: none, footAtContact: none, kneeAngle: none, swingTime: none, ratio: none,
    ...ballNumbers, footSwing: null, curves: null,
  };
}

// Returns every number of a scene, and the foot's speed curves for the chart.
export function sceneNumbers(model: SceneModel): SceneNumbers {
  const motion = strikeOf(model);
  const ballSpeed = model.ball?.speedOffFoot ?? missing('there is no ball in this scene');
  const ballNumbers = { ballSpeed, ...contactPlaceNumbers(model), ...passNumbers(model) };
  if (!motion) return numbersWithoutMotion(model, ballNumbers);
  const ankleSpeeds = speedOfJoint(motion, motion.ankle);
  const speedAtContact = ankleSpeeds[contactInstant(motion)];
  const kneeAngle = kneeAngleAtContact(motion);
  const footPeak = footPeakNumber(motion, ankleSpeeds);
  const footAtContact = fromMotionOr(motion, speedAtContact, 'the foot is not seen at contact');
  const ratio = ratioNumber(ballSpeed, footPeak);
  const swing = swingBeforeContact(motion);
  return {
    footPeak: doubtedByBall(footPeak, ratio, ballSpeed),
    footAtContact: doubtedByBall(footAtContact, ratio, ballSpeed),
    kneeAngle: fromMotionOr(motion, kneeAngle, 'the kicking leg is not all seen at contact'),
    swingTime: swing.seconds === null ? missing(swing.why) : fromMotion(motion, swing.seconds),
    ratio,
    ...ballNumbers,
    footSwing: footPeak.value === null ? null : swingRound(motion, ankleSpeeds, footPeak.time),
    curves: { times: motion.times, ankle: ankleSpeeds, toe: speedOfJoint(motion, motion.toe) },
  };
}
