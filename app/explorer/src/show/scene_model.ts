// The page's one model of a scene, whether it holds one kick or six players, and the questions that
// can be asked of it. Three modules build it, and nothing else on the page knows where it came from:
//   scene_file.ts  from a file in the format kick3d-scene
//   stored_run.ts  from the events of a stored run
//   old_scene.ts   from a scene file older than the format
// Times are seconds from the kick, places metres.
import type { BallKind } from './ball_kind.js';
import { kindBetween } from './ball_kind.js';
import { mix, placeIn, valueAt } from './interpolation.js';
import type { AngleFit } from './fit_check.js';
import type { KickNumber } from './kick_numbers.js';
import type { Camera, Pixel, Place } from './space.js';
import type { Trust } from './verdict_words.js';

export interface SceneModel {
  readonly name: string;
  readonly title: string;
  readonly comparison?: Comparison; // only where the scene compares several bodies of one man
  readonly made: Origin;
  readonly video: { readonly address: string; readonly framesPerSecond: number };
  readonly players: readonly Player[];
  readonly ball: Ball | null;
  readonly events: readonly SceneEvent[];
  readonly angles: readonly Angle[];
  readonly soundShot: number; // the shot whose sound is played
  readonly remarks: readonly string[]; // to go under the numbers
  readonly gaps: readonly string[]; // optional parts that were not there
}

// What a comparison says beside its bodies. They are drawn as they are stored, and have no speeds.
export interface Comparison {
  readonly figures: readonly { readonly value: string; readonly label: string }[]; // shown large
  readonly lines: readonly string[];
  readonly examples: readonly PictureExample[]; // where there are any, they are shown and not the 3D
}

// A place in the picture, in the video's own pixels, by the name of the joint that is there.
export type PictureJoints = ReadonlyMap<string, PicturePoint>;
export interface PicturePoint { readonly x: number; readonly y: number }

// Joints drawn on a picture, with the number shown large for them.
export interface JointsOnPicture {
  readonly name: string;
  readonly joints: PictureJoints;
  readonly figure: { readonly value: string; readonly label: string };
}

// One picture of the video on which a single model and several cameras are held against a hand mark.
export interface PictureExample {
  readonly title: string;
  readonly frame: number;
  readonly onePicture: JointsOnPicture;
  readonly severalViews: JointsOnPicture;
  readonly handMarks: PictureJoints;
  readonly wrongJoints: readonly string[]; // of `onePicture`
  readonly lines: readonly string[];
}

export interface Origin {
  readonly how: string; // such as 'Stored run'
  readonly date: string;
  readonly byHand: readonly string[]; // what a person chose
}

// A joint is null where it was not measured. A body has the 19 joints of JOINT, and as it is drawn also
// the two points of HEAD.
export type Joint = Place | null;
export type Body = readonly Joint[];

// A body for each time.
export interface Motion {
  readonly times: readonly number[];
  readonly joints: readonly Body[];
}

export type Foot = 'left' | 'right';
export type Verdict = 'good' | 'rough' | 'refused';

// A joint that is where it is, from one time to another, because the ball he played was there. No view
// measured it (pipeline/body_solver/ball_touch.py).
export interface PlacedJoint extends Span {
  readonly joint: number;
}

// The times and joints are empty for a player the 3D was refused for.
export interface Player extends Motion {
  readonly id: string;
  readonly role: string;
  readonly name: string | null;
  readonly kickingFoot: Foot | null;
  // for each time, in how many views each joint was measured; null where the source does not say
  readonly support: readonly (readonly (number | null)[] | null)[] | null;
  readonly placedFromBall?: readonly PlacedJoint[]; // left out: none
  readonly verdict: Verdict | null;
  readonly why: readonly string[];
}

export interface Ball {
  readonly points: readonly BallPoint[];
  readonly filled?: readonly BallPoint[]; // in short holes between them: only drawn, no number comes from them
  readonly speedOffFoot: KickNumber;
  readonly placeTrust: Trust;
  readonly why: readonly string[];
}

export interface BallPoint {
  readonly time: number;
  readonly position: Place;
  readonly kind?: BallKind; // left out: measured
}

export interface DoubtedBallPoint extends BallPoint {
  readonly isDoubtful: boolean;
}

export interface SceneEvent {
  readonly name: string;
  readonly time: number;
  readonly player: string | null; // his id
}

// One replay angle: a shot of the video.
export interface Angle {
  readonly shot: number;
  readonly key: string;
  readonly name: string;
  readonly kind: string;
  readonly description: string;
  readonly isUsable: boolean;
  readonly footage: FrameRange; // its shot of the video, from cut to cut
  readonly contactFrame: number;
  readonly replaySpeed: number;
  readonly isSpeedKnown?: boolean; // false: it is played as if it were real speed
  readonly isInMotion: boolean;
  readonly whyNoPose: string | null;
  // the pictures whose camera is known, in order: often only a part of the footage
  readonly moments: readonly Moment[];
  // what was found in 2D, to compare with
  readonly foundJoints: { readonly frame: number; readonly positions: readonly Pixel[] } | null;
  readonly foundBalls: readonly { readonly frame: number; readonly position: Pixel }[];
}

// An angle as the page shows it.
export interface ShownAngle extends Angle {
  readonly videoShot: string; // which shot of the video it is, in words
  readonly fit: AngleFit;
}

// A moment as a camera sees it.
export interface SeenMoment {
  readonly time: number;
  readonly camera: Camera;
  readonly misses?: Misses;
}

// The same for one picture of the video.
export interface Moment extends SeenMoment {
  readonly frame: number;
  readonly fit?: Fits | null;
}

// By player: the pixels from his pose to his 2D joints in a picture, null where he was not found in it.
export type Fits = Readonly<Partial<Record<string, number | null>>>;
// By player: true for whom that is too far (picture_fit.ts).
export type Misses = Readonly<Partial<Record<string, true>>>;

// A stretch of the video, with both its ends.
export interface FrameRange {
  readonly first: number;
  readonly last: number;
}

export interface Span {
  readonly start: number;
  readonly end: number;
}

// The body's 17 joints, in the format's order, then the two toes only some runs have.
export const JOINT = {
  nose: 0, leftEye: 1, rightEye: 2, leftEar: 3, rightEar: 4,
  leftShoulder: 5, rightShoulder: 6, leftElbow: 7, rightElbow: 8, leftWrist: 9, rightWrist: 10,
  leftHip: 11, rightHip: 12, leftKnee: 13, rightKnee: 14, leftAnkle: 15, rightAnkle: 16,
  leftToe: 17, rightToe: 18,
};
// Two more points, which display_track.ts puts behind the joints.
export const HEAD = { centre: 19, pointer: 20 };

// The joints of each leg, from the hip down.
interface LegJoints {
  readonly hip: number;
  readonly knee: number;
  readonly ankle: number;
  readonly toe: number;
}
const LEG_JOINTS: Readonly<Record<Foot, LegJoints>> = {
  left: {
    hip: JOINT.leftHip, knee: JOINT.leftKnee, ankle: JOINT.leftAnkle, toe: JOINT.leftToe,
  },
  right: {
    hip: JOINT.rightHip, knee: JOINT.rightKnee, ankle: JOINT.rightAnkle, toe: JOINT.rightToe,
  },
};

// The stretch round the kick the foot's numbers and its chart are taken from, in seconds.
const STRIKE = { start: -0.6, end: 0.35 };

// A view in slow motion has pictures between two instants of the 3D. Up to this many pictures apart
// the camera and the body are taken on a straight line between the two; further apart is a hole.
const LONGEST_BRIDGE_FRAMES = 5;

// Between two measured instants no further apart than this a player is drawn on a straight line: this
// many seconds, or this many of his own usual steps where those are longer.
const LONGEST_GAP_SECONDS = 0.05;
const LONGEST_GAP_STEPS = 1.5;
const LONGEST_BALL_GAP = 0.06; // seconds; over a longer gap between two points no ball is drawn

// ---- between two values

// Returns a joint between two instants. Right on an instant, the other one may be missing.
function jointBetween(before: Joint, after: Joint, share: number): Joint {
  const NEARLY_ON_IT = 0.05; // of the step between two instants
  if (before && after) return mix(before, after, share);
  if (share <= NEARLY_ON_IT) return before;
  return share >= 1 - NEARLY_ON_IT ? after : null;
}

// Returns the middle one of some numbers, or undefined where there are none.
export function middleValue(numbers: readonly number[]): number | undefined {
  const inOrder = [...numbers].sort((first, second) => first - second);
  return inOrder[Math.floor(inOrder.length / 2)];
}

// ---- the players

// Whether there is any 3D of a player.
export const hasMotion = (player: Player | null): player is Player => Boolean(player?.times.length);

// Returns a player's usual time between two instants, in seconds. Worked out once for each player.
const stepsOfPlayers = new WeakMap<Motion, number>();
function stepOf(player: Motion): number {
  const known = stepsOfPlayers.get(player);
  if (known !== undefined) return known;
  const steps = player.times.slice(1).map((time, index) => time - player.times[index]);
  const step = middleValue(steps) ?? 0;
  stepsOfPlayers.set(player, step);
  return step;
}

// Returns a player's joints at a time, each null where it was not measured on both sides of that
// time, or null where he was not measured at all.
export function bodyAtTime(player: Motion, time: number): Body | null {
  const { times, joints } = player;
  if (!times.length) return null;
  const step = stepOf(player);
  const lastInstant = times.length - 1;
  // half an instant of grace at both ends: frames and instants do not fall exactly together
  if (time < times[0] - step / 2 || time > times[lastInstant] + step / 2) return null;
  const place = placeIn(times, time);
  if (!place) return joints[time < times[0] ? 0 : lastInstant];
  const { before, after, share, gap } = place;
  if (gap > Math.max(LONGEST_GAP_SECONDS, step * LONGEST_GAP_STEPS)) {
    const nearest = share < 1 / 2 ? before : after;
    return Math.abs(times[nearest] - time) <= step / 2 ? joints[nearest] : null;
  }
  return joints[after].map((joint, index) => jointBetween(joints[before][index], joint, share));
}

// Returns the foot that a text such as "left_ankle" names first, or null.
export function footNamedIn(text: string | null | undefined): Foot | null {
  const named = String(text ?? '').match(/left|right/)?.[0];
  return named === 'left' || named === 'right' ? named : null;
}

// Returns the player who kicks at time 0: the one the event names, else the one with his role.
export function kickerOf(model: SceneModel): Player | null {
  const AT_CONTACT = 0.02; // seconds
  const { players, events } = model;
  const kick = events.find((event) => event.player && Math.abs(event.time) < AT_CONTACT);
  return players.find((player) => player.id === kick?.player)
    ?? players.find((player) => ['kicker', 'scorer'].includes(player.role))
    ?? players[0] ?? null;
}

// Whether a joint is part of a player's kicking leg, below the hip, at a time round the kick. The passer
// has a kicking foot too, but that is the foot of his pass.
export function isKickingLeg(player: Player, time: number, joint: number): boolean {
  if (!player.kickingFoot || player.role === 'passer' || time < STRIKE.start || time > STRIKE.end) return false;
  const { knee, ankle, toe } = LEG_JOINTS[player.kickingFoot];
  return [knee, ankle, toe].includes(joint);
}

// The kicker's motion round the kick, with the joints of his kicking leg.
export interface Strike extends Motion, LegJoints {
  readonly verdict: Verdict | null;
  readonly why: readonly string[];
}

// Returns the strike of a scene, or null where its kicker or his foot is not known.
export function strikeOf(model: SceneModel): Strike | null {
  const kicker = kickerOf(model);
  if (!hasMotion(kicker) || !kicker.kickingFoot) return null;
  const isInside = (time: number) => time >= STRIKE.start && time <= STRIKE.end;
  const times = kicker.times.filter(isInside);
  if (times.length < 3) return null; // a speed needs an instant on either side
  return {
    times,
    joints: kicker.joints.filter((_, instant) => isInside(kicker.times[instant])),
    ...LEG_JOINTS[kicker.kickingFoot],
    verdict: kicker.verdict,
    why: kicker.why,
  };
}

// Returns a player's name where the scene has one, else his role.
export const nameOf = (player: Player): string => player.name ?? player.role;

// Whether a scene has several players, and is about the whole move.
export const isWholeMove = (model: SceneModel): boolean => model.players.length > 1;

// Returns {start, end} of everything that was measured, or null.
export function measuredSpan(model: SceneModel): Span | null {
  const times = model.players.filter(hasMotion)
    .flatMap((player) => [player.times[0], player.times[player.times.length - 1]]);
  if (isWholeMove(model)) times.push(...(model.ball?.points ?? []).map((point) => point.time));
  return times.length ? { start: Math.min(...times), end: Math.max(...times) } : null;
}

// What an event is called that can play the scorer in.
const DELIVERIES = ['pass', 'cross', 'header'];

// Returns the event that plays the scorer in, whatever kind it is: the last one before the shot. Undefined
// where the scene has none.
export function deliveryOf({ events }: Pick<SceneModel, 'events'>): SceneEvent | undefined {
  return events.filter(({ name, time }) => DELIVERIES.includes(name) && time < 0)
    .reduce<SceneEvent | undefined>((last, event) => (last && last.time > event.time ? last : event), undefined);
}

// Whether a delivery came from a foot.
export const isByFoot = ({ name }: SceneEvent): boolean => name !== 'header';

// Returns the player who plays the scorer in, by that event or by his role, or undefined.
export function passerOf(model: SceneModel): Player | undefined {
  const id = deliveryOf(model)?.player;
  return model.players.find((player) => player.id === id)
    ?? model.players.find((player) => player.role === 'passer');
}

// ---- the ball

// Returns the ball's position at a time, or null where it was not measured.
export function ballAtTime(points: readonly BallPoint[], time: number): Place | null {
  const times = points.map((point) => point.time);
  const positions = points.map((point) => point.position);
  return valueAt(times, positions, time, { longestGap: LONGEST_BALL_GAP });
}

// Returns the ball's points with `isDoubtful` on those that jump off the straight way between their
// neighbours. The worst goes first, or a good point beside a bad one would be blamed as well. At an
// event the ball may turn sharply: there nothing is doubted.
export function withDoubtfulBalls(
  points: readonly BallPoint[], events: readonly SceneEvent[],
): DoubtedBallPoint[] {
  const LARGEST_JUMP = 0.3; // metres: at 30 m/s, what a ball flies in half a picture
  const NEAR_AN_EVENT = 0.05; // seconds
  const isAtEvent = ({ time }: BallPoint) => (
    events.some((event) => Math.abs(event.time - time) < NEAR_AN_EVENT)
  );
  const trusted = [...points];
  const jumpAt = (point: BallPoint, index: number) => {
    // at either end there is no neighbour; at(-1) would be the last point
    const before = index > 0 ? trusted[index - 1] : undefined;
    const after = trusted.at(index + 1);
    if (!before || !after || isAtEvent(point)) return 0;
    const share = (point.time - before.time) / (after.time - before.time);
    const expected = mix(before.position, after.position, share);
    return Math.hypot(...point.position.map((value, axis) => value - expected[axis]));
  };
  while (trusted.length) {
    const jumps = trusted.map(jumpAt);
    const largest = Math.max(...jumps);
    if (largest <= LARGEST_JUMP) break;
    trusted.splice(jumps.indexOf(largest), 1);
  }
  return points.map((point) => ({ ...point, isDoubtful: !trusted.includes(point) }));
}

// Returns the ball's points as they are drawn: with those that fill short holes. No other point is judged by
// those, and they are as doubtful as the points on both sides, from which they were worked out.
export function drawnBallPoints({ ball, events }: Pick<SceneModel, 'ball' | 'events'>): DoubtedBallPoint[] {
  const points = withDoubtfulBalls(ball?.points ?? [], events);
  const filled = (ball?.filled ?? []).map((point) => {
    const before = points.findLast(({ time }) => time < point.time);
    const after = points.find(({ time }) => time > point.time);
    return { ...point, isDoubtful: Boolean(before?.isDoubtful || after?.isDoubtful) };
  });
  return [...points, ...filled].sort((first, second) => first.time - second.time);
}

// Whether the ball at a time rests on a doubtful point.
export function isBallDoubtful(points: readonly DoubtedBallPoint[], time: number): boolean {
  const place = placeIn(points.map((point) => point.time), time);
  return Boolean(place && (points[place.before].isDoubtful || points[place.after].isDoubtful));
}

// Whether the ball at a time was worked out from its flight and not measured.
export function isBallFitted(points: readonly BallPoint[], time: number): boolean {
  const place = placeIn(points.map((point) => point.time), time);
  return Boolean(place && isFittedBetween(points[place.before], points[place.after]));
}
const isFittedBetween = (before: BallPoint, after: BallPoint) => kindBetween(before.kind ?? 'measured', after.kind ?? 'measured') === 'fitted';
// Returns the ways the ball went, one after the other: each measured all along, or fitted all along.
export function waysByKind(points: readonly BallPoint[]): { readonly kind: BallKind; readonly points: readonly BallPoint[] }[] {
  const ways: { kind: BallKind; points: BallPoint[] }[] = [];
  points.forEach((point, index) => {
    const before = index > 0 ? points[index - 1] : point;
    const kind = isFittedBetween(before, point) ? 'fitted' : 'measured';
    const way = ways.at(-1);
    if (way?.kind === kind) way.points.push(point);
    else ways.push({ kind, points: before === point ? [point] : [before, point] });
  });
  return ways;
}

// Returns the measured point of the ball nearest to a time, or null.
export function nearestBallPoint(model: SceneModel, time: number): BallPoint | null {
  const points = model.ball?.points ?? [];
  const distances = points.map((point) => Math.abs(point.time - time));
  return points[distances.indexOf(Math.min(...distances))] ?? null;
}

// ---- the angles

// Returns the moment of a frame of the video in this angle, with a fraction or without, or null where it
// has no camera. Between two pictures, a pose that misses in either one misses.
export function momentAtFrame(angle: Angle, frame: number): SeenMoment | null {
  const { moments } = angle;
  const place = placeIn(moments.map((moment) => moment.frame), frame);
  if (!place || place.gap > LONGEST_BRIDGE_FRAMES) return null;
  const [before, after] = [moments[place.before], moments[place.after]];
  if (before === after) return after;
  return {
    time: mix(before.time, after.time, place.share),
    camera: mix(before.camera, after.camera, place.share),
    misses: { ...before.misses, ...after.misses },
  };
}

// Whether the camera of a frame is known, so that the players and the ball can be drawn on its picture.
export function isCameraKnownAt(angle: Angle, frame: number): boolean {
  return momentAtFrame(angle, frame) !== null;
}

// Returns one moment for each frame, from lists that go together. Two instants can fall on one frame: its
// time is then the middle of theirs.
export function momentsFrom({ times, frames, cameras, fits }: {
  readonly times: readonly number[];
  readonly frames: readonly (number | null)[];
  readonly cameras: readonly (Camera | null)[];
  readonly fits?: readonly Fits[] | null;
}): Moment[] {
  const byFrame = new Map<number, Moment>();
  times.forEach((time, instant) => {
    const frame = frames[instant];
    const camera = cameras[instant];
    if (frame === null || !camera) return;
    const same = byFrame.get(frame);
    const middle = same ? (same.time + time) / 2 : time;
    byFrame.set(frame, { frame, camera, time: middle, fit: fits?.[instant] ?? null });
  });
  return [...byFrame.values()].sort((first, second) => first.frame - second.frame);
}

// Returns the seconds of the kick from contact at a frame of this angle, by its replay speed alone.
export function timeOfFrame(
  angle: Pick<Angle, 'contactFrame' | 'replaySpeed'>, frame: number, framesPerSecond: number,
): number {
  return ((frame - angle.contactFrame) / framesPerSecond) * angle.replaySpeed;
}

// Returns the frame of this angle, with a fraction, that shows a time in seconds from contact.
export function frameOfTime(
  angle: Pick<Angle, 'contactFrame' | 'replaySpeed'>, time: number, framesPerSecond: number,
): number {
  return angle.contactFrame + (time / angle.replaySpeed) * framesPerSecond;
}
