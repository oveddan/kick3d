// The types of app/explorer/geometry.js: only what the demo page and the live page take from it. The file
// itself stays JavaScript, because the first explorer (app.js) loads it too.
import type { Camera, NumberList, Pixel, Place, Rows } from './show/space.js';

// A camera as the runs and the older scene files store it.
export interface StoredCamera {
  readonly position: Place;
  readonly rotation?: Rows;
  readonly R?: Rows; // the same, under the name some files have for it
  readonly focal: number;
  readonly k1?: number;
}

// Returns how far a point is in front of a camera, in metres; negative behind it.
export function depthOf(camera: Camera, point: Place): number;

// Returns a stored camera as the 14 numbers.
export function pack(camera: Camera | StoredCamera): Camera;

// Returns where a camera sees a point in a picture of this size, or null where it does not.
export function projectIn(
  camera: Camera, point: Place, size: readonly [width: number, height: number],
): Pixel | null;

// ---- for the live page only

// Two joints, by their places in the list of joints.
export type Bone = readonly [from: number, to: number];

// Returns what a track holds at a time: the stored entry, or one between two at most `gap` apart.
export function at<Entry>(
  track: { readonly t: NumberList; readonly xyz: readonly Entry[] }, time: number, gap?: number,
): Entry | null;

// Draws a line through these points of the canvas; it is broken where one is null.
export function line(
  drawing: CanvasRenderingContext2D, points: readonly (NumberList | null)[], colour: string, width: number,
): void;

// Draws joints and the bones between them, with a dark edge.
export function skeleton(
  drawing: CanvasRenderingContext2D, joints: readonly (NumberList | null)[], bones: readonly Bone[],
  colour: string, width: number,
): void;

// Draws one body near the goal, seen from a turn and a tilt.
export function scene(canvas: HTMLCanvasElement, shown: {
  readonly pitch: readonly (readonly Place[])[];
  readonly bones: readonly Bone[];
  readonly body: readonly Place[] | null;
  readonly ball: Place | null | undefined;
  readonly turn: number;
  readonly tilt: number;
  readonly colour: string;
}): void;
