// The value of something at a time, from lists of times and values that go together. Everything on the
// page that lies between two measured instants is worked out here, always on a straight line.
import type { NumberList } from './space.js';

// Returns a value on the straight line from `start` to `end`; arrays go number by number.
export function mix(start: number, end: number, share: number): number;
export function mix<Value extends number | NumberList>(start: Value, end: Value, share: number): Value;
export function mix(
  start: number | NumberList, end: number | NumberList, share: number,
): number | NumberList {
  if (typeof start === 'number' && typeof end === 'number') return start + (end - start) * share;
  if (typeof start === 'number' || typeof end === 'number') throw new Error('A number and a list do not mix');
  return start.map((value, index) => mix(value, end[index], share));
}

// Where a time lies among some instants.
export interface PlaceInTimes {
  readonly before: number; // the instants on either side of it; right on an instant, both are that one
  readonly after: number;
  readonly share: number; // how far it is on the way between them, from 0 to 1
  readonly gap: number; // the seconds between them
}

// Returns the place of a time, or null outside the times.
export function placeIn(times: readonly number[], time: number): PlaceInTimes | null {
  const after = times.findIndex((instantTime) => instantTime >= time);
  if (after < 0) return null;
  if (times[after] === time) return { before: after, after, share: 0, gap: 0 };
  if (after === 0) return null;
  const before = after - 1;
  const gap = times[after] - times[before];
  return { before, after, share: (time - times[before]) / gap, gap };
}

// Returns the value at a time, or null: where one of its neighbours is null, over a gap of more than
// `longestGap` seconds, and outside the times, unless `holdsEnds` keeps the first and the last value.
export function valueAt<Value extends number | NumberList>(
  times: readonly number[],
  values: readonly (Value | null)[],
  time: number,
  { longestGap = Infinity, holdsEnds = false }: { longestGap?: number; holdsEnds?: boolean } = {},
): Value | null {
  const place = placeIn(times, time);
  if (!place) {
    if (!holdsEnds || !times.length) return null;
    return time < times[0] ? values[0] : values.at(-1) ?? null;
  }
  const before = values[place.before];
  const after = values[place.after];
  if (before === null || after === null || place.gap > longestGap) return null;
  return place.before === place.after ? before : mix(before, after, place.share);
}
