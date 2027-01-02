// Turns as quaternions: to average several of them, and to go from one to another. A turn is held as the
// rows of a camera (space.ts) everywhere else on the page.
import { mix } from './interpolation.js';
import { dot, lengthOf } from './kick_numbers.js';
import { eachAxis } from './space.js';
import type { Rows } from './space.js';

// A turn: the axis times the sine of half the angle, then the cosine of half the angle. Its length is 1,
// and the opposite of all four numbers is the same turn.
export type Quaternion = readonly [axisX: number, axisY: number, axisZ: number, cosine: number];

const ALMOST_THE_SAME = 0.9995; // the cosine from which the straight way and the round one are one

const unitTurn = (turn: Quaternion): Quaternion => eachAxis(turn, (value) => value / lengthOf(turn));
const isOpposite = (first: Quaternion, second: Quaternion) => dot(first, second) < 0;
// Returns the same turn, written with the signs that are nearer to another one.
const signedLike = (turn: Quaternion, other: Quaternion): Quaternion => (
  isOpposite(turn, other) ? eachAxis(turn, (value) => -value) : turn
);

// Returns the turn that some rows stand for. Starts from the largest of the four numbers, so that nothing
// is divided by almost 0.
export function turnOfRows([right, down, forward]: Rows): Quaternion {
  const [alongX, alongY, alongZ] = [right[0], down[1], forward[2]];
  const sums = [
    1 + alongX - alongY - alongZ, 1 - alongX + alongY - alongZ, 1 - alongX - alongY + alongZ,
    1 + alongX + alongY + alongZ,
  ];
  const [aroundX, aroundY, aroundZ] = [
    forward[1] - down[2], right[2] - forward[0], down[0] - right[1],
  ];
  const [sumXY, sumXZ, sumYZ] = [right[1] + down[0], right[2] + forward[0], down[2] + forward[1]];
  const turns: readonly Quaternion[] = [
    [sums[0], sumXY, sumXZ, aroundX], [sumXY, sums[1], sumYZ, aroundY],
    [sumXZ, sumYZ, sums[2], aroundZ], [aroundX, aroundY, aroundZ, sums[3]],
  ];
  return unitTurn(turns[sums.indexOf(Math.max(...sums))]);
}

// Returns the rows of a turn.
export function rowsOfTurn([axisX, axisY, axisZ, cosine]: Quaternion): Rows {
  return [
    [1 - 2 * (axisY ** 2 + axisZ ** 2), 2 * (axisX * axisY - axisZ * cosine), 2 * (axisX * axisZ + axisY * cosine)],
    [2 * (axisX * axisY + axisZ * cosine), 1 - 2 * (axisX ** 2 + axisZ ** 2), 2 * (axisY * axisZ - axisX * cosine)],
    [2 * (axisX * axisZ - axisY * cosine), 2 * (axisY * axisZ + axisX * cosine), 1 - 2 * (axisX ** 2 + axisY ** 2)],
  ];
}

// Returns the angle between two turns, in degrees.
export function degreesApart(first: Quaternion, second: Quaternion): number {
  return (2 * Math.acos(Math.min(1, Math.abs(dot(first, second)))) * 180) / Math.PI;
}

// Returns the turn part of the way from one to another, by the shorter way and at an even pace (slerp).
export function turnBetween(from: Quaternion, to: Quaternion, share: number): Quaternion {
  const end = signedLike(to, from);
  const cosine = dot(from, end);
  if (cosine > ALMOST_THE_SAME) return unitTurn(mix(from, end, share));
  const angle = Math.acos(cosine);
  const [fromWeight, toWeight] = [Math.sin((1 - share) * angle), Math.sin(share * angle)];
  return unitTurn(eachAxis(from, (value, axis) => value * fromWeight + end[axis] * toWeight));
}

// Returns the average of some turns, each with its weight. They are in the order of their times: each is
// written with the signs nearer to the one before it, so that the average of a long turn does not flip over.
export function averageTurn(
  turns: readonly { readonly turn: Quaternion; readonly weight: number }[],
): Quaternion {
  let last: Quaternion | null = null;
  let sum: Quaternion = [0, 0, 0, 0];
  for (const { turn, weight } of turns) {
    const signed: Quaternion = last ? signedLike(turn, last) : turn;
    sum = eachAxis(sum, (value, axis) => value + weight * signed[axis]);
    last = signed;
  }
  return unitTurn(sum);
}
