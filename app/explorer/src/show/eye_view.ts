// What a player sees: where his eyes are and which way his head is turned, at any time of a scene. It
// follows his head and nothing else: where the ball is plays no part. Worked out from the scene alone, so
// the same scene, player and time always give the same view.
import { PICTURE_WIDTH, cross, unit } from './camera_math.js';
import { sureJoints } from './confidence.js';
import { HEAD_ABOVE_SHOULDERS, betweenEars, degreesBetween } from './head.js';
import { mix } from './interpolation.js';
import { dot, lengthOf, middleOf, minus } from './kick_numbers.js';
import { JOINT, bodyAtTime } from './scene_model.js';
import type { Body, Joint, Motion, Player, SceneModel } from './scene_model.js';
import { eachAxis, placeFrom } from './space.js';
import type { Camera, Place, Rows } from './space.js';
import { averageTurn, degreesApart, rowsOfTurn, turnBetween, turnOfRows } from './turning.js';
import type { Quaternion } from './turning.js';

// From the left edge of the picture to the right one. Wide, so that the ball at his feet is in it more often.
export const VIEW_DEGREES = 120;
// The whole width of the measured instants that are averaged for one moment, in seconds. README.md says
// how they were chosen.
export const TURN_WINDOW = 0.3;
export const PLACE_WINDOW = 0.2;

const SHORTEST_EAR_LINE = 0.06; // metres from ear to ear: nearer, which way is right is only noise
const SHORTEST_EYE_LINE = 0.03; // the same from eye to eye
const SHORTEST_FACE = 0.025; // metres from between the ears to the face, square to the line of the ears
const LONGEST_FACE = 0.2; // metres: further off, the face was measured somewhere else
const FASTEST_TURN = 1200; // degrees in a second: a head that turns faster was measured wrong
const FASTEST_MOVE = 14; // metres in a second: a sprint, and the head thrown forward on top
const FURTHEST_NECK_TURN = 110; // degrees from how the trunk is turned
const LONGEST_STEP = 0.03; // seconds from one instant to the next, or there is a gap
const LONGEST_BRIDGE = 0.5; // seconds for which the directions round a hole fill it, before the shoulders do
const SHORTEST_SHOULDER_LINE = 0.1; // metres
const WORLD_UP: Place = [0, 0, 1];
const NO_BODY: Body = Object.values(JOINT).map(() => null);

// What is needed of a player. The live page knows nothing of how many views measured a joint.
export type Onlooker = Motion & Partial<Pick<Player, 'support' | 'placedFromBall'>>;

// How a player looks at a time.
export interface EyeView {
  readonly camera: Camera;
  readonly isMeasured: boolean; // false: he was not measured at that time, and the nearest view is held
}

// Where his eyes are and how his head is turned, at every instant he was measured.
interface EyeTrack {
  readonly times: readonly number[];
  readonly places: readonly Place[];
  readonly turns: readonly Quaternion[];
}

// ---- one instant

// Returns the rows of someone whose right is this way and whose face is that way, or null where the two
// say too little: the line to the right is too short, or the face lies almost on it.
function rowsFacing(
  toRight: Place, toFace: Place, shortest: { readonly right: number; readonly face: number },
): Rows | null {
  if (lengthOf(toRight) < shortest.right) return null;
  const right = unit(toRight);
  const along = dot(toFace, right);
  const ahead = eachAxis(toFace, (value, axis) => value - along * right[axis]);
  if (lengthOf(ahead) < shortest.face) return null;
  const forward = unit(ahead);
  return [right, cross(forward, right), forward];
}

const metresApart = (first: Place, second: Place): number => lengthOf(minus(first, second));
const placeBetween = (from: Place, to: Place, share: number): Place => mix(from, to, share);

// Returns the middle of a pair of joints, or null where one is missing.
const middleOfPair = (first: Joint, second: Joint): Joint => first && second && middleOf(first, second);

// Returns how the head is turned: its right from ear to ear (or eye to eye), ahead from between the ears to
// the face. The face is halfway between the nose and the eyes: the nose alone is too low, the eyes alone are
// too high. Null where the joints do not say.
export function rowsOfHead(body: Body): Rows | null {
  const [nose, leftEye, rightEye, leftEar, rightEar] = [
    JOINT.nose, JOINT.leftEye, JOINT.rightEye, JOINT.leftEar, JOINT.rightEar,
  ].map((joint) => body[joint]);
  const ears = betweenEars(body);
  const eyes = middleOfPair(leftEye, rightEye);
  const face = middleOfPair(nose, eyes) ?? eyes ?? nose;
  if (!ears || !face) return null;
  const toFace = minus(face, ears);
  if (lengthOf(toFace) > LONGEST_FACE) return null;
  if (leftEar && rightEar) {
    return rowsFacing(minus(rightEar, leftEar), toFace, { right: SHORTEST_EAR_LINE, face: SHORTEST_FACE });
  }
  return leftEye && rightEye
    && rowsFacing(minus(rightEye, leftEye), toFace, { right: SHORTEST_EYE_LINE, face: SHORTEST_FACE });
}

// Returns the level look the way the shoulders face, or null.
export function rowsOfShoulders(body: Body): Rows | null {
  const [left, right] = [body[JOINT.leftShoulder], body[JOINT.rightShoulder]];
  if (!left || !right) return null;
  const across = minus(right, left);
  const level: Place = [across[0], across[1], 0];
  const shortest = { right: SHORTEST_SHOULDER_LINE, face: SHORTEST_SHOULDER_LINE };
  return rowsFacing(level, cross(WORLD_UP, level), shortest);
}

// Returns where the eyes are: between them, else at the nose, between the ears, or above the shoulders.
export function placeOfEyes(body: Body): Joint {
  const shoulders = middleOfPair(body[JOINT.leftShoulder], body[JOINT.rightShoulder]);
  return middleOfPair(body[JOINT.leftEye], body[JOINT.rightEye])
    ?? body[JOINT.nose]
    ?? middleOfPair(body[JOINT.leftEar], body[JOINT.rightEar])
    ?? (shoulders && [shoulders[0], shoulders[1], shoulders[2] + HEAD_ABOVE_SHOULDERS]);
}

// ---- all instants

// Returns the instants with empty ones put into every gap between them, so that a view crosses a gap at an
// even pace.
function withoutGaps(
  measuredTimes: readonly number[], measuredBodies: readonly Body[],
): { readonly times: readonly number[]; readonly bodies: readonly Body[] } {
  const instants = measuredTimes.flatMap((time, instant) => {
    const gap = instant > 0 ? time - measuredTimes[instant - 1] : 0;
    const steps = Math.max(1, Math.ceil(gap / LONGEST_STEP));
    const empty = Array.from({ length: steps - 1 }, (_, index): { readonly time: number; readonly body: Body } => (
      { time: time - gap * (1 - (index + 1) / steps), body: NO_BODY }
    ));
    return [...empty, { time, body: measuredBodies[instant] }];
  });
  return { times: instants.map(({ time }) => time), bodies: instants.map(({ body }) => body) };
}

// Returns a list without its holes: what is missing is on the way between what comes before it and what
// comes after. At either end it stays as the first or the last one. Empty where there is nothing at all.
function withoutHoles<Value>(
  times: readonly number[], values: readonly (Value | null)[],
  between: (before: Value, after: Value, share: number) => Value,
): Value[] {
  const known = values.flatMap((value, instant) => (value === null ? [] : [{ value, time: times[instant] }]));
  if (!known.length) return [];
  let passed = 0; // how many of the known ones are at or before the instant
  return times.map((time) => {
    while (passed < known.length && known[passed].time <= time) passed += 1;
    const before = known[Math.max(0, passed - 1)];
    const after = known[Math.min(known.length - 1, passed)];
    if (after.time <= before.time) return before.value;
    return between(before.value, after.value, Math.max(0, (time - before.time) / (after.time - before.time)));
  });
}

// Returns the values with those left out that are further from the last good one than can be in the time
// between. `apart` measures in the unit that `fastest` has in a second.
function withoutJumps<Value>(
  times: readonly number[], values: readonly (Value | null)[],
  { apart, fastest }: { readonly apart: (first: Value, second: Value) => number; readonly fastest: number },
): (Value | null)[] {
  let last: { readonly time: number; readonly value: Value } | null = null;
  return values.map((value, instant) => {
    const time = times[instant];
    if (value === null || (last && apart(last.value, value) > fastest * (time - last.time))) return null;
    last = { time, value };
    return value;
  });
}

// Whether a neck allows a head to be turned like this: its right not far from that of the shoulders, its
// top not far from that of the trunk. A nose measured behind the ears fails: the head would be upside down.
function isOnNeck([right, down]: Rows, body: Body): boolean {
  const [leftShoulder, rightShoulder] = [body[JOINT.leftShoulder], body[JOINT.rightShoulder]];
  const shoulders = middleOfPair(leftShoulder, rightShoulder);
  const hips = middleOfPair(body[JOINT.leftHip], body[JOINT.rightHip]);
  const isFar = (ofHead: Place, ofTrunk: Place) => (
    lengthOf(ofTrunk) > 0 && degreesBetween(ofHead, unit(ofTrunk)) > FURTHEST_NECK_TURN
  );
  if (leftShoulder && rightShoulder && isFar(right, minus(rightShoulder, leftShoulder))) return false;
  return !shoulders || !hips || !isFar(down, minus(hips, shoulders));
}

// Returns the turn of the head in a body, or null where the joints do not say, or say what no neck allows.
function turnOfHead(body: Body): Quaternion | null {
  const rows = rowsOfHead(body);
  return rows && isOnNeck(rows, body) ? turnOfRows(rows) : null;
}

// Returns the turns with the way the shoulders face wherever the head has not said anything for long.
function withShoulders(
  times: readonly number[], bodies: readonly Body[], turns: readonly (Quaternion | null)[],
): (Quaternion | null)[] {
  let lastGood = -Infinity; // seconds
  return turns.map((turn, instant) => {
    if (turn) lastGood = times[instant];
    if (turn || times[instant] - lastGood <= LONGEST_BRIDGE) return turn;
    const shoulders = rowsOfShoulders(bodies[instant]);
    return shoulders && turnOfRows(shoulders);
  });
}

// Returns the way a player's eyes go, or null where nothing says where they are or where they look.
function trackOf(player: Onlooker): EyeTrack | null {
  const { times, bodies } = withoutGaps(player.times, player.times.map((_, instant) => sureJoints(player, instant)));
  const goodPlaces = withoutJumps(times, bodies.map(placeOfEyes), { apart: metresApart, fastest: FASTEST_MOVE });
  const goodTurns = withoutJumps(times, bodies.map(turnOfHead), { apart: degreesApart, fastest: FASTEST_TURN });
  const places = withoutHoles(times, goodPlaces, placeBetween);
  const turns = withoutHoles(times, withShoulders(times, bodies, goodTurns), turnBetween);
  return places.length && turns.length ? { times, places, turns } : null;
}

// Each player's way is worked out once.
const tracksOfPlayers = new WeakMap<Onlooker, { readonly track: EyeTrack | null }>();
function knownTrackOf(player: Onlooker): EyeTrack | null {
  const known = tracksOfPlayers.get(player) ?? { track: trackOf(player) };
  tracksOfPlayers.set(player, known);
  return known.track;
}

// ---- between the instants

// Returns the instants round a time with their weights: 1 at the time itself, falling to 0 at the edges.
function weightsAround(
  times: readonly number[], time: number, window: number,
): { readonly instant: number; readonly weight: number }[] {
  return times.flatMap((instantTime, instant) => {
    const away = Math.abs(instantTime - time) / (window / 2);
    return away < 1 ? [{ instant, weight: (1 - away ** 2) ** 2 }] : [];
  });
}

// Returns the place of the eyes at a time, averaged over PLACE_WINDOW.
function placeAt({ times, places }: EyeTrack, time: number): Place {
  const near = weightsAround(times, time, PLACE_WINDOW);
  const whole = near.reduce((sum, { weight }) => sum + weight, 0);
  return placeFrom((axis) => (
    near.reduce((sum, { instant, weight }) => sum + weight * places[instant][axis], 0) / whole
  ));
}

// Returns the turn of the head at a time, averaged over TURN_WINDOW.
function turnAt({ times, turns }: EyeTrack, time: number): Quaternion {
  const near = weightsAround(times, time, TURN_WINDOW);
  return averageTurn(near.map(({ instant, weight }) => ({ turn: turns[instant], weight })));
}

// Returns what a player sees at a time. Before and after he was measured, his first and his last view are
// held. Null for a player without any 3D.
export function eyeViewOf(player: Onlooker, time: number): EyeView | null {
  const track = knownTrackOf(player);
  if (!track) return null;
  const { times } = track;
  const heldTime = Math.min(times[times.length - 1], Math.max(times[0], time));
  const rows = rowsOfTurn(turnAt(track, heldTime));
  const focal = PICTURE_WIDTH / 2 / Math.tan((VIEW_DEGREES / 2) * (Math.PI / 180));
  return {
    camera: [...placeAt(track, heldTime), ...rows[0], ...rows[1], ...rows[2], focal, 0],
    isMeasured: bodyAtTime(player, time) !== null,
  };
}

// Returns what the player of a scene with this id sees at a time, or null.
export function eyeViewAt(model: SceneModel, playerId: string, time: number): EyeView | null {
  const player = model.players.find(({ id }) => id === playerId);
  return player ? eyeViewOf(player, time) : null;
}
