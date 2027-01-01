// The page's one virtual camera. A camera is the 14 numbers of geometry.js: position (3), rotation by
// rows (9: right, down, forward), focal length in pixels of a 1920 x 1080 picture, lens term k1.
// To move between two cameras, each is first written as a "rig": how it stands round a target point.
import { depthOf, projectIn } from '../geometry.js';
import { dot, lengthOf, minus } from './kick_numbers.js';
import { mix } from './interpolation.js';
import { eachAxis, placeFrom } from './space.js';
import type { Camera, Pixel, Place, Rows } from './space.js';

// Every stored camera is for a picture of this size, and the page draws in its pixels.
export const PICTURE_WIDTH = 1920;
export const PICTURE_HEIGHT = 1080;
const PICTURE_SIZE: readonly [number, number] = [PICTURE_WIDTH, PICTURE_HEIGHT];
export const PICTURE_CORNERS: readonly Pixel[] = [
  [0, 0], [PICTURE_WIDTH, 0], [PICTURE_WIDTH, PICTURE_HEIGHT], [0, PICTURE_HEIGHT],
];

const FOCAL = 12; // where the focal length and k1 stand among the 14 numbers
const LENS_TERM = 13;
const LENS_STEPS = 12; // enough repeats to undo the lens term to well under a pixel
const WORLD_UP: Place = [0, 0, 1];

// ---- reading a camera

export const positionOf = (camera: Camera): Place => [camera[0], camera[1], camera[2]];
export const focalOf = (camera: Camera): number => camera[FOCAL];

// Returns the directions to the right, down and ahead of a camera, each a vector of length 1.
export const rowsOf = (camera: Camera): Rows => [
  [camera[3], camera[4], camera[5]],
  [camera[6], camera[7], camera[8]],
  [camera[9], camera[10], camera[11]],
];

// Returns the pixel [x, y] a camera sees a point at, or null behind it.
export function toPicture(camera: Camera, point: Place): Pixel | null {
  return projectIn(camera, point, PICTURE_SIZE);
}

// Whether a pixel lies inside the picture.
export function isInPicture([across, down]: Pixel): boolean {
  return across >= 0 && across <= PICTURE_WIDTH && down >= 0 && down <= PICTURE_HEIGHT;
}

// Returns the pixels one metre spans in a camera's picture, at a point.
export function pixelsPerMetre(camera: Camera, point: Place): number {
  const forward = rowsOf(camera)[2];
  return focalOf(camera) / dot(forward, minus(point, positionOf(camera)));
}

// Returns the direction [right, down, 1] a pixel looks in, with the lens term undone.
function rayOfPixel(camera: Camera, [across, down]: Pixel): Place {
  const bent: Pixel = [
    (across - PICTURE_WIDTH / 2) / focalOf(camera),
    (down - PICTURE_HEIGHT / 2) / focalOf(camera),
  ];
  let straight = bent;
  for (let step = 0; step < LENS_STEPS; step += 1) {
    const stretch = 1 + camera[LENS_TERM] * dot(straight, straight);
    straight = eachAxis(bent, (value) => value / stretch);
  }
  return [...straight, 1];
}

// Returns the way a pixel looks in the world, as long as it takes to go one metre straight ahead.
export function directionOfPixel(camera: Camera, pixel: Pixel): Place {
  const ray = rayOfPixel(camera, pixel);
  const rows = rowsOf(camera);
  return placeFrom((axis) => (
    ray[0] * rows[0][axis] + ray[1] * rows[1][axis] + ray[2] * rows[2][axis]
  ));
}

// Returns the point a pixel sees at a depth in metres straight ahead of the camera.
export function pointAtPixel(camera: Camera, pixel: Pixel, depth: number): Place {
  const direction = directionOfPixel(camera, pixel);
  return eachAxis(positionOf(camera), (value, axis) => value + depth * direction[axis]);
}

// ---- rotations

// Returns the vector square to two others.
export function cross(first: Place, second: Place): Place {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0],
  ];
}

// Returns a vector of length 1 in the same direction.
export function unit(vector: Place): Place {
  const length = lengthOf(vector);
  return eachAxis(vector, (value) => value / length);
}

// Returns the rows of a level camera at `position` that looks straight at `target`.
function rowsLookingAt(position: Place, target: Place): Rows {
  const forward = unit(minus(target, position));
  const right = unit(cross(forward, WORLD_UP));
  return [right, cross(forward, right), forward];
}

// Returns the product of two rotations given by rows.
function multiply(first: Rows, second: Rows): Rows {
  const rowTimes = (row: Place) => placeFrom((column) => (
    row[0] * second[0][column] + row[1] * second[1][column] + row[2] * second[2][column]
  ));
  return [rowTimes(first[0]), rowTimes(first[1]), rowTimes(first[2])];
}

// Returns the opposite of a rotation given by rows.
function transposed(rows: Rows): Rows {
  const columnOf = (column: 0 | 1 | 2) => placeFrom((row) => rows[row][column]);
  return [columnOf(0), columnOf(1), columnOf(2)];
}

// Returns a rotation as one vector: its axis, as long as its angle in radians.
function vectorOfRotation(rows: Rows): Place {
  const trace = rows[0][0] + rows[1][1] + rows[2][2];
  const angle = Math.acos(Math.min(1, Math.max(-1, (trace - 1) / 2)));
  const axis: Place = [
    rows[2][1] - rows[1][2], rows[0][2] - rows[2][0], rows[1][0] - rows[0][1],
  ];
  const length = lengthOf(axis);
  return length === 0 ? [0, 0, 0] : eachAxis(axis, (value) => (value / length) * angle);
}

// Returns the rows of the rotation such a vector stands for (Rodrigues' formula).
function rotationOfVector(vector: Place): Rows {
  const angle = lengthOf(vector);
  if (angle === 0) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const [axisX, axisY, axisZ] = unit(vector);
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  const rest = 1 - cosine;
  return [
    [cosine + axisX * axisX * rest, axisX * axisY * rest - axisZ * sine, axisX * axisZ * rest + axisY * sine],
    [axisY * axisX * rest + axisZ * sine, cosine + axisY * axisY * rest, axisY * axisZ * rest - axisX * sine],
    [axisZ * axisX * rest - axisY * sine, axisZ * axisY * rest + axisX * sine, cosine + axisZ * axisZ * rest],
  ];
}

// ---- rigs

// How a camera stands round a target. Angles are in radians.
export interface Rig {
  target: Place;
  azimuth: number; // from which side it looks
  elevation: number; // and from how high
  distance: number;
  focal: number;
  edgeBend: number; // what the lens term does at the picture's edge
  offAim: Place; // the turn that is left because it does not look exactly at the target
}

// Returns the rig of a camera round a target.
export function rigOfCamera(camera: Camera, target: Place): Rig {
  const position = positionOf(camera);
  const away = minus(position, target);
  const distance = lengthOf(away);
  const aimed = rowsLookingAt(position, target);
  return {
    target,
    azimuth: Math.atan2(away[1], away[0]),
    elevation: Math.asin(away[2] / distance),
    distance,
    focal: focalOf(camera),
    // the bend at the picture's edge: unlike k1 itself, it means the same at every focal length
    edgeBend: camera[LENS_TERM] * (PICTURE_WIDTH / 2 / focalOf(camera)) ** 2,
    offAim: vectorOfRotation(multiply(rowsOf(camera), transposed(aimed))),
  };
}

// Returns the camera a rig stands for.
export function cameraOfRig(rig: Rig): Camera {
  const level = Math.cos(rig.elevation) * rig.distance;
  const position: Place = [
    rig.target[0] + level * Math.cos(rig.azimuth),
    rig.target[1] + level * Math.sin(rig.azimuth),
    rig.target[2] + rig.distance * Math.sin(rig.elevation),
  ];
  const rows = multiply(rotationOfVector(rig.offAim), rowsLookingAt(position, rig.target));
  const lensTerm = rig.edgeBend * (rig.focal / (PICTURE_WIDTH / 2)) ** 2;
  return [...position, ...rows[0], ...rows[1], ...rows[2], rig.focal, lensTerm];
}

// Returns an angle brought within half a turn of zero.
function withinHalfTurn(angle: number): number {
  return angle - 2 * Math.PI * Math.round(angle / (2 * Math.PI));
}

// Returns a value between two that grows by the same factor in every step: distances and lenses.
const mixByFactor = (start: number, end: number, share: number): number => start * (end / start) ** share;

// Returns the rig part of the way from one to another: round the target by the shorter side, with
// the distance and the lens changing together, so that the player never jumps in size.
export function mixRigs(from: Rig, to: Rig, share: number): Rig {
  return {
    target: mix(from.target, to.target, share),
    azimuth: from.azimuth + withinHalfTurn(to.azimuth - from.azimuth) * share,
    elevation: mix(from.elevation, to.elevation, share),
    distance: mixByFactor(from.distance, to.distance, share),
    focal: mixByFactor(from.focal, to.focal, share),
    edgeBend: mix(from.edgeBend, to.edgeBend, share),
    offAim: mix(from.offAim, to.offAim, share),
  };
}

// ---- the video as a card standing in the 3D

// Returns the CSS transform that puts an element of this size onto four corners (from the top left,
// clockwise), as a flat card seen in perspective.
export function transformOntoCorners(
  width: number, height: number, corners: readonly Pixel[],
): string {
  const [topLeft, topRight, bottomRight, bottomLeft] = corners;
  const rightEdge = minus(topRight, bottomRight);
  const bottomEdge = minus(bottomLeft, bottomRight);
  const skew = [0, 1].map((axis) => topLeft[axis] - topRight[axis] + bottomRight[axis] - bottomLeft[axis]);
  const area = rightEdge[0] * bottomEdge[1] - bottomEdge[0] * rightEdge[1];
  const vanishAcross = (skew[0] * bottomEdge[1] - bottomEdge[0] * skew[1]) / area;
  const vanishDown = (rightEdge[0] * skew[1] - skew[0] * rightEdge[1]) / area;
  const across = [0, 1].map((axis) => topRight[axis] - topLeft[axis] + vanishAcross * topRight[axis]);
  const down = [0, 1].map((axis) => bottomLeft[axis] - topLeft[axis] + vanishDown * bottomLeft[axis]);
  const columns = [
    across[0] / width, across[1] / width, 0, vanishAcross / width,
    down[0] / height, down[1] / height, 0, vanishDown / height,
    0, 0, 1, 0,
    topLeft[0], topLeft[1], 0, 1,
  ];
  return `matrix3d(${columns.join(',')})`;
}

// ---- what is behind the camera

// The part of a straight piece that is before the camera. The shares say where on the piece it starts and
// ends, from 0 to 1.
interface CutPiece {
  readonly start: Place;
  readonly end: Place;
  readonly startShare: number;
  readonly endShare: number;
}

// Returns a straight piece without what is behind the camera or nearer to it than `nearest` metres, or null
// where all of it is.
export function cutPiece(camera: Camera, start: Place, end: Place, nearest: number): CutPiece | null {
  const [startDepth, endDepth] = [start, end].map((point) => depthOf(camera, point) - nearest);
  if (startDepth < 0 && endDepth < 0) return null;
  const crossing = startDepth / (startDepth - endDepth);
  const startShare = startDepth < 0 ? crossing : 0;
  const endShare = endDepth < 0 ? crossing : 1;
  return {
    start: startShare ? mix(start, end, startShare) : start,
    end: endShare < 1 ? mix(start, end, endShare) : end,
    startShare,
    endShare,
  };
}
