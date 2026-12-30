// The types of places, pixels and cameras, and the two ways the page makes one list of numbers from
// another without losing how long it is.

export type NumberList = readonly number[];

// A place in metres: x into the pitch, y along the goal line, z up.
export type Place = readonly [x: number, y: number, z: number];
// The same on the grass.
export type GroundPlace = readonly [x: number, y: number];
// A point of a picture or of a canvas, in its pixels.
export type Pixel = readonly [across: number, down: number];

// A rotation by its rows: the directions to the right, down and ahead of a camera.
export type Rows = readonly [right: Place, down: Place, forward: Place];

// A camera is these 14 numbers.
export type Camera = readonly [
  placeX: number, placeY: number, placeZ: number,
  rightX: number, rightY: number, rightZ: number,
  downX: number, downY: number, downZ: number,
  forwardX: number, forwardY: number, forwardZ: number,
  focal: number, lensTerm: number,
];

// Returns a list with every number changed, as long as it was.
export function eachAxis<List extends NumberList>(
  list: List, change: (value: number, axis: number) => number,
): List {
  // a cast: `map` keeps the length, but the library's type for it says only "some numbers"
  return list.map(change) as NumberList as List;
}

// Returns a place from what each of its axes is.
export const placeFrom = (valueOn: (axis: 0 | 1 | 2) => number): Place => (
  [valueOn(0), valueOn(1), valueOn(2)]
);
