// Where a camera has to stand to have some points well in the picture, looking in a given direction.
import {
  PICTURE_HEIGHT, PICTURE_WIDTH, cameraOfRig, rowsOf,
} from './camera_math.js';
import type { Rig } from './camera_math.js';
import { dot, minus } from './kick_numbers.js';
import { eachAxis, placeFrom } from './space.js';
import type { Place } from './space.js';

const SHARE_OF_WIDTH = 0.66; // of the picture that the points fill,
const SHARE_OF_HEIGHT = 0.6; // or of its height, whichever is reached first
const NEAREST = 5; // metres from the camera to the first of the points, at the least

// Returns the middle of the box round some points.
function middleOfAll(points: readonly Place[]): Place {
  return placeFrom((axis) => {
    const values = points.map((point) => point[axis]);
    return (Math.min(...values) + Math.max(...values)) / 2;
  });
}

// Returns {offset, distance} for one side of the picture: how far beside the middle of the points the
// camera stands, and how far back, for all of them to be within `slope` of its axis. `places` are
// [beside, ahead] of the middle, in metres.
function fitAlong(places: readonly (readonly [beside: number, ahead: number])[], slope: number) {
  const highest = Math.max(...places.map(([beside, ahead]) => beside - slope * ahead));
  const lowest = Math.max(...places.map(([beside, ahead]) => -beside - slope * ahead));
  return { offset: (highest - lowest) / 2, distance: (highest + lowest) / (2 * slope) };
}

// Returns where a rig that looks the same way has to stand to have the points in the picture.
export function framed(rig: Rig, points: readonly Place[]): Pick<Rig, 'target' | 'distance'> {
  const middle = middleOfAll(points);
  const [right, down, forward] = rowsOf(cameraOfRig({ ...rig, target: middle }));
  const placesAlong = (axis: Place) => points.map((point): [number, number] => {
    const way = minus(point, middle);
    return [dot(way, axis), dot(way, forward)];
  });
  const across = fitAlong(placesAlong(right), (SHARE_OF_WIDTH * PICTURE_WIDTH) / 2 / rig.focal);
  const upright = fitAlong(placesAlong(down), (SHARE_OF_HEIGHT * PICTURE_HEIGHT) / 2 / rig.focal);
  const firstAhead = Math.min(...points.map((point) => dot(minus(point, middle), forward)));
  return {
    target: eachAxis(middle, (value, axis) => (
      value + across.offset * right[axis] + upright.offset * down[axis]
    )),
    distance: Math.max(NEAREST - firstAhead, across.distance, upright.distance),
  };
}
