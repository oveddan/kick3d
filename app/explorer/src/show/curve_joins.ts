// Where the chart joins two parts of a curve with a short faint line.
import { longestStepOf } from './speeds.js';
import type { Peak } from './speeds.js';
import type { StoryCurve } from './story.js';

const LONGEST_JOIN = 0.25; // seconds between two parts of a curve that a faint line joins
const LONGEST_FILLED_JOIN = 0.45; // where filled places lie between them: beside a hole too no speed is known

// Returns the short lines between the parts of a curve, each its two ends: where the ball is touched, no speed
// can be measured across the touch. A curve that breaks at holes has none where nothing was measured at all, unless
// that hole is a short one with places that fill it.
export function joinsOf(
  { times, values, doubts, breaksAtHoles, filledTimes = [] }: (
    Pick<StoryCurve, 'times' | 'values' | 'doubts' | 'breaksAtHoles' | 'filledTimes'>),
): [Peak, Peak][] {
  const longestStep = breaksAtHoles ? longestStepOf(times) : Infinity;
  const placedTimes = [...times, ...filledTimes].sort((first, second) => first - second);
  const isPlacedBetween = (start: number, end: number) => {
    const between = placedTimes.filter((time) => time >= start && time <= end);
    return between.slice(1).every((time, index) => time - between[index] <= longestStep);
  };
  const sure = times.flatMap((time, index) => {
    const value = values[index];
    return value !== null && !doubts[index] ? [{ time, value, index }] : [];
  });
  return sure.slice(1).flatMap((next, position): [Peak, Peak][] => {
    const last = sure[position];
    const isFilled = filledTimes.some((time) => time > last.time && time < next.time);
    const isJoined = next.index > last.index + 1
      && next.time - last.time <= (isFilled ? LONGEST_FILLED_JOIN : LONGEST_JOIN)
      && isPlacedBetween(last.time, next.time);
    return isJoined ? [[last, next]] : [];
  });
}
