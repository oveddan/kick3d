// The sums behind the 3D view: small ones on lists of numbers, and where a place is on the canvas for an eye. Pure.
import type { GroundPlace, NumberList, Pixel, Place } from '../show/space.js';
import { eachAxis, placeFrom } from '../show/space.js';
import { present } from '../show/type_helpers.js';

export const CLOCK_ROUNDING = 0.01; // seconds: of the clock on the screen
export const between = (low: number, value: number, high: number) => Math.max(low, Math.min(high, value));
export const middleOf = (values: NumberList) => (Math.min(...values) + Math.max(...values)) / 2;
export const spanOf = (values: NumberList) => Math.max(...values) - Math.min(...values);
export const range = (from: number, to: number) => Array.from({ length: Math.round(to - from) + 1 }, (_, index) => from + index);
// Returns what lies between two lists of numbers, at this share of the way.
export const mix = <List extends NumberList>(first: List, second: List, share: number): List => (
  eachAxis(first, (value, axis) => value + (present(second[axis]) - value) * share)
);
export const meanPlace = (places: readonly Place[]): Place => placeFrom((axis) => places.reduce((sum, place) => sum + place[axis], 0) / places.length);
export const onGrass = (place: Place): Place => [place[0], place[1], 0];

// The angles and the distance that a drag and the wheel change.
export interface Orbit { readonly turn: number; readonly tilt: number; readonly distance: number }
// Where the 3D is seen from: what stands in the middle, how far off, how large, and where on the canvas.
export interface Eye extends Orbit {
  readonly middle: Place;
  readonly metresOff: number;
  readonly focal: number;
  readonly centre: Pixel;
}
export type CanvasPoint = readonly [across: number, down: number, depth: number];
export type ToCanvas = (place: Place) => CanvasPoint | null;
// Returns what puts a place on the canvas for an eye; null for a place behind it.
export function canvasPlacer({ middle, metresOff, focal, centre, turn, tilt }: Eye): ToCanvas {
  const cosTurn = Math.cos(turn);
  const sinTurn = Math.sin(turn);
  const cosTilt = Math.cos(tilt);
  const sinTilt = Math.sin(tilt);
  return (place) => {
    const forward = place[0] - middle[0];
    const sideways = place[1] - middle[1];
    const up = place[2] - middle[2];
    const across = forward * cosTurn + sideways * sinTurn;
    const inward = -forward * sinTurn + sideways * cosTurn;
    const depth = metresOff + inward * cosTilt - up * sinTilt;
    return depth < 0.5 ? null : [centre[0] + focal * across / depth, centre[1] - focal * (up * cosTilt + inward * sinTilt) / depth, depth];
  };
}
// Returns the corners of the drawn grass, cut off just in front of the eye.
export function visibleGround({ middle, metresOff, turn, tilt }: Eye, farEnd: number): GroundPlace[] {
  const depthAt = ([forward, sideways]: GroundPlace) => (
    metresOff + (-(forward - middle[0]) * Math.sin(turn) + (sideways - middle[1]) * Math.cos(turn)) * Math.cos(tilt) + middle[2] * Math.sin(tilt) - 0.6
  );
  const corners: readonly GroundPlace[] = [[-4, -38], [farEnd, -38], [farEnd, 38], [-4, 38]];
  return corners.flatMap((corner, index): GroundPlace[] => {
    const next = present(corners[(index + 1) % corners.length]);
    const depth = depthAt(corner);
    const nextDepth = depthAt(next);
    const isCut = depth > 0 !== nextDepth > 0;
    return [...(depth > 0 ? [corner] : []), ...(isCut ? [mix(corner, next, depth / (depth - nextDepth))] : [])];
  });
}
