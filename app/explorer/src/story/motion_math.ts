// Small sums for things that move: how far along something is, eased.
import { Quaternion, Vector3 } from 'three';
import type { Place } from '../show/space.js';

export const clampShare = (value: number) => Math.max(0, Math.min(1, value));
export const easeInOut = (share: number) => (share < 0.5 ? 2 * share * share : 1 - (-2 * share + 2) ** 2 / 2);
// Returns how far a movement is, eased, that starts at one second of its step and takes so many.
export const eased = (seconds: number, start: number, length: number) => easeInOut(clampShare((seconds - start) / length));
export const mixNumbers = (from: number, to: number, share: number) => from + (to - from) * share;
export const vectorOf = (place: Place) => new Vector3(place[0], place[1], place[2]);
export const placeOf = ({ x, y, z }: Vector3): Place => [x, y, z];
// Returns an angle brought within half a turn of zero.
export const withinHalfTurn = (angle: number) => angle - 2 * Math.PI * Math.round(angle / (2 * Math.PI));

// A flat picture standing in the scene: its middle, the way it is turned (its face looks along its own z), its size in metres.
export interface CardPose { readonly centre: Vector3; readonly turn: Quaternion; readonly width: number; readonly height: number; readonly opacity: number }
export const mixPoses = (from: CardPose, to: CardPose, share: number): CardPose => ({
  centre: from.centre.clone().lerp(to.centre, share), turn: from.turn.clone().slerp(to.turn, share),
  width: mixNumbers(from.width, to.width, share), height: mixNumbers(from.height, to.height, share), opacity: mixNumbers(from.opacity, to.opacity, share),
});

// Where the scene is seen from: round a point, from a side (azimuth) and a height (elevation), in radians and metres.
export interface EyePose { readonly target: Vector3; readonly azimuth: number; readonly elevation: number; readonly distance: number }
export function eyePlace({ target, azimuth, elevation, distance }: EyePose): Vector3 {
  const level = Math.cos(elevation) * distance;
  return target.clone().add(new Vector3(level * Math.cos(azimuth), level * Math.sin(azimuth), Math.sin(elevation) * distance));
}
// The directions to the right, up and back towards an eye, which a card has to have to face it.
export interface EyeAxes { readonly right: Vector3; readonly up: Vector3; readonly back: Vector3 }
export function eyeAxes({ azimuth, elevation }: Pick<EyePose, 'azimuth' | 'elevation'>): EyeAxes {
  const back = new Vector3(Math.cos(elevation) * Math.cos(azimuth), Math.cos(elevation) * Math.sin(azimuth), Math.sin(elevation));
  const right = new Vector3(-Math.sin(azimuth), Math.cos(azimuth), 0);
  return { right, up: back.clone().cross(right), back };
}
