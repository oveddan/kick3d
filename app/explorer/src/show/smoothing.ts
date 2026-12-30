// A light smoothing over time, for display only: the numbers on the page never use it.
// At every instant a curve (a parabola) is fitted to the points around it, and its value there is
// taken. Unlike a plain average, that does not cut the corner a fast foot makes.
import { eachAxis } from './space.js';
import type { NumberList } from './space.js';
import { present } from './type_helpers.js';

export const SMOOTHING_SECONDS = 0.16; // the whole width of the points around an instant
const LONGEST_STEP = 0.06; // seconds between two points that still belong together
const FEWEST_POINTS = 4; // a parabola goes through any three: fewer than this would change nothing
const EDGE = 1.1; // the weight of a point falls to nothing just outside the width

// Returns the indices round an instant that are inside the width, without crossing a hole.
export function neighboursOf(
  times: readonly number[], values: readonly (NumberList | null)[], instant: number,
): number[] {
  const apart = (index: number, other: number) => Math.abs(times[index] - times[other]);
  const isNear = (index: number) => values[index] && apart(index, instant) <= SMOOTHING_SECONDS / 2;
  const isJoined = (index: number, other: number) => apart(index, other) <= LONGEST_STEP;
  const found = [instant];
  for (const direction of [-1, 1]) {
    let index = instant + direction;
    while (isNear(index) && isJoined(index, index - direction)) {
      found.push(index);
      index += direction;
    }
  }
  return found;
}

// Returns the weight of a point by its distance in time: 1 at the instant, almost 0 at the edge.
export function weightAt(seconds: number): number {
  return 1 - (seconds / ((EDGE * SMOOTHING_SECONDS) / 2)) ** 2;
}

// Returns the share of each point in the fitted value at distance 0, given all distances in seconds.
function sharesOf(distances: readonly number[]): number[] {
  const sumOf = (power: number) => distances.reduce((sum, x) => sum + weightAt(x) * x ** power, 0);
  const [s0, s1, s2, s3, s4] = [0, 1, 2, 3, 4].map(sumOf);
  const constant = s2 * s4 - s3 * s3;
  const linear = s2 * s3 - s1 * s4;
  const square = s1 * s3 - s2 * s2;
  const whole = s0 * constant + s1 * linear + s2 * square;
  return distances.map((x) => (weightAt(x) * (constant + linear * x + square * x * x)) / whole);
}

// Returns a list of points, such as places or cameras, smoothed over their times. Those that are null
// stay null.
export function smoothedPoints<Point extends NumberList | null>(
  times: readonly number[], points: readonly Point[],
): Point[] {
  return points.map((point, instant): Point => {
    if (!point) return point;
    const near = neighboursOf(times, points, instant);
    if (near.length < FEWEST_POINTS) return point;
    const shares = sharesOf(near.map((index) => times[index] - times[instant]));
    return eachAxis(point, (_, axis) => (
      near.reduce((sum, index, place) => sum + shares[place] * present(points[index])[axis], 0)
    ));
  });
}
