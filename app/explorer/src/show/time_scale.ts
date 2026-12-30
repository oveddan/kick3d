// Where the seconds of the clip go on the chart. The whole clip is on it, so that it can be the
// timeline; but the 3D of a single kick lasts under a second of seven, and that part, the focus, is
// drawn wider: the chart is of that part alone, and a bar under it has all three. Inside each part the
// scale is even.

import type { Span } from './scene_model.js';

export interface TimeScale {
  readonly x: (time: number) => number; // the place of a time, in pixels
  readonly timeAt: (place: number) => number;
  // where the focus is drawn, and its seconds; null where all seconds are drawn alike
  readonly focus: (Span & { readonly left: number; readonly right: number }) | null;
  readonly pixelsPerSecond: number; // in the focus
}

// A time with its place.
type Knot = readonly [time: number, place: number];

const SIDE_SHARE = 0.11; // of the chart's width, for what comes before the focus, and for what is after

// Returns the scale for a chart from `left` to `right`, in pixels.
export function timeScale({ axis, focus, left, right }: {
  axis: Span; focus: Span; left: number; right: number;
}): TimeScale {
  const knots: readonly Knot[] = isNarrow(axis, focus) ? [
    [axis.start, left],
    [Math.max(axis.start, focus.start), left + SIDE_SHARE * (right - left)],
    [Math.min(axis.end, focus.end), right - SIDE_SHARE * (right - left)],
    [axis.end, right],
  ] : [[axis.start, left], [axis.end, right]];
  const [first, second] = knots.length > 2 ? knots.slice(1, 3) : knots;
  return {
    x: (time) => between(knots, 0, 1, time),
    timeAt: (place) => between(knots, 1, 0, place),
    focus: knots.length > 2 ? { left: first[1], right: second[1], start: first[0], end: second[0] } : null,
    pixelsPerSecond: (second[1] - first[1]) / (second[0] - first[0]),
  };
}

// Whether the focus is so short a part of the clip that it needs more room.
function isNarrow(axis: Span, focus: Span): boolean {
  const NARROW = 0.5; // of the clip's length
  return (focus.end - focus.start) / (axis.end - axis.start) < NARROW;
}

// Returns the value in column `to` that goes with `value` in column `from` of a list of knots, on
// straight lines; outside the knots, that of the nearest one.
function between(knots: readonly Knot[], from: 0 | 1, to: 0 | 1, value: number): number {
  if (value <= knots[0][from]) return knots[0][to];
  const after = knots.findIndex((knot) => knot[from] >= value);
  if (after < 0) return knots[knots.length - 1][to];
  const [start, end] = [knots[after - 1], knots[after]];
  return start[to] + ((end[to] - start[to]) * (value - start[from])) / (end[from] - start[from]);
}
