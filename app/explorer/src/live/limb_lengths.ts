// How far a player's limbs change their length through a motion: a real limb does not, so this is what the body solver mends.
import type { MotionEvent } from './live_events.js';
import type { Place } from '../show/space.js';
import { present } from '../show/type_helpers.js';

export interface LimbDrift { readonly name: string; readonly centimetres: number } // off its middle length, on average; the worse side
const LIMBS = [['Upper arm', [5, 7], [6, 8]], ['Forearm', [7, 9], [8, 10]], ['Thigh', [11, 13], [12, 14]], ['Shin', [13, 15], [14, 16]]] as const;

export function limbDrifts({ joints }: MotionEvent): LimbDrift[] {
  return LIMBS.map(([name, ...sides]) => ({
    name, centimetres: Math.max(...sides.map(([from, to]) => driftOf((joints ?? []).flatMap((body) => { const [start, end] = [body[from], body[to]]; return start && end ? [lengthBetween(start, end)] : []; })))),
  }));
}
const lengthBetween = (start: Place, end: Place) => Math.hypot(end[0] - start[0], end[1] - start[1], end[2] - start[2]);
function driftOf(lengths: readonly number[]): number {
  if (!lengths.length) return 0;
  const sorted = [...lengths].sort((first, second) => first - second);
  const middle = present(sorted[sorted.length >> 1]);
  return 100 * lengths.reduce((sum, length) => sum + Math.abs(length - middle), 0) / lengths.length;
}
