// Where the chart joins two parts of a curve with a short faint line.
import { longestStepOf } from './speeds.js';
import type { Peak } from './speeds.js';
import type { StoryCurve } from './story.js';

const LONGEST_JOIN = 0.25; // seconds between two parts of a curve that a faint line joins

// Returns the short lines between the parts of a curve, each its two ends: where the ball is touched, no speed
// can be measured across the touch. A curve that breaks at holes has none where nothing was measured at all.
export function joinsOf(
  { times, values, doubts, breaksAtHoles }: Pick<StoryCurve, 'times' | 'values' | 'doubts' | 'breaksAtHoles'>,
): [Peak, Peak][] {
  const longestStep = breaksAtHoles ? longestStepOf(times) : Infinity;
  const isMeasuredBetween = (first: number, last: number) => (
    times.slice(first + 1, last + 1).every((time, index) => time - times[first + index] <= longestStep)
  );
  const sure = times.flatMap((time, index) => {
    const value = values[index];
    return value !== null && !doubts[index] ? [{ time, value, index }] : [];
  });
  return sure.slice(1).flatMap((next, position): [Peak, Peak][] => {
    const last = sure[position];
    const isJoined = next.index > last.index + 1 && next.time - last.time <= LONGEST_JOIN
      && isMeasuredBetween(last.index, next.index);
    return isJoined ? [[last, next]] : [];
  });
}
