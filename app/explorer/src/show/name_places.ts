// Where the names of the players and the distance between two of them go on the stage: never on a body or
// on another label, and never with a line to its player that runs across somebody else.
import { eachAxis } from './space.js';
import type { Pixel } from './space.js';

// A box on the canvas, in its pixels.
export interface Box {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}
// The box of a player, or of his name.
export interface PlayerBox extends Box {
  readonly id: string;
}

// A place a name may have.
interface NamePlace extends Box {
  readonly key: string;
  readonly leader?: Box; // the line down to the player, where there is one
}

// The bar that shows a distance: from start to end across the canvas, with a tick at each of them.
export interface Bar {
  readonly start: number;
  readonly end: number;
  readonly at: number;
  readonly tick: number;
}

const STEPS_UP = [1, 2, 3, 4, 5]; // heights of a plate that a name may be moved up, with a line down
const CLEARANCE = 0.25; // heights of a plate between it and any other body
const HEADROOM = 1; // height of a plate over any other head: a name there would seem to be his
const OWN_GAP = 0.15; // heights of a plate between it and the highest of its own player, head or hands
const EASE = 0.3; // the share of its way to a new place that a name goes at each drawing

const lastPlaces = new Map<string, string>(); // by player: the key of the place his name had
const offsets = new Map<string, Pixel>(); // by player: how far his name is from its usual place

// Whether two boxes cover each other in part.
export function doOverlap(first: Box, second: Box): boolean {
  return first.left < second.left + second.width && second.left < first.left + first.width
    && first.top < second.top + second.height && second.top < first.top + first.height;
}

// Returns a box with more room on every side.
const grown = ({ left, top, width, height }: Box, margin: number): Box => ({
  left: left - margin, top: top - margin, width: width + 2 * margin, height: height + 2 * margin,
});

// Returns the box of a body with the room over its head.
const withHeadroom = (box: Box, room: number): Box => (
  { ...box, top: box.top - room, height: box.height + room }
);

// Returns the box round some boxes.
function boxRound(boxes: readonly Box[]): Box {
  const left = Math.min(...boxes.map((box) => box.left));
  const top = Math.min(...boxes.map((box) => box.top));
  return {
    left,
    top,
    width: Math.max(...boxes.map((box) => box.left + box.width)) - left,
    height: Math.max(...boxes.map((box) => box.top + box.height)) - top,
  };
}

// Returns the places a name may have: over the head and raised hands, beside the player, under his feet,
// and higher and higher, there first like a flag to one side of its line.
function placesOfName(usual: Box, [across, down]: Pixel, body: Box | undefined): NamePlace[] {
  const { width, height } = usual;
  const gap = height / 2;
  const own = body ?? { left: across, top: down, width: 0, height: 0 };
  const feet = own.top + own.height;
  const lowest = Math.min(usual.top, own.top - (1 + OWN_GAP) * height);
  const sides = { right: across, left: across - width };
  const over = (step: number, left: number, name: string) => {
    const top = lowest - step * height;
    const foot = top + height;
    const leader = { left: across - 1, top: foot, width: 2, height: Math.max(0, down - foot) };
    return { key: `over ${step} ${name}`, left, top, leader };
  };
  const beside = (top: number, name: string) => [
    { key: `right ${name}`, left: own.left + own.width + gap, top },
    { key: `left ${name}`, left: own.left - gap - width, top },
  ];
  const flags = (step: number) => [over(step, sides.right, 'right'), over(step, sides.left, 'left')];
  return [
    over(0, usual.left, ''),
    ...beside(Math.max(own.top, down - height / 2), 'head'),
    { key: 'under', left: across - width / 2, top: feet + gap },
    { key: 'under right', left: sides.right, top: feet + gap },
    { key: 'under left', left: sides.left, top: feet + gap },
    ...flags(0),
    ...STEPS_UP.flatMap((step) => [...flags(step), over(step, usual.left, '')]),
    ...beside(feet - height, 'feet'),
  ].map((place) => ({ ...place, width, height }));
}

// Returns how much of a box is covered by others, in square pixels.
function coveredArea(box: Box, others: readonly Box[]): number {
  const shared = (start: number, size: number, otherStart: number, otherSize: number) => (
    Math.max(0, Math.min(start + size, otherStart + otherSize) - Math.max(start, otherStart))
  );
  return others.reduce((sum, other) => sum + shared(box.left, box.width, other.left, other.width)
    * shared(box.top, box.height, other.top, other.height), 0);
}

// Returns the place for a name: the one it had, if that is still free, or else the first free one.
// `others` are the boxes of the other bodies, `labels` those of the labels that are placed already, and
// `room` is the canvas. Where nothing is free, it is where it covers least.
export function placeOfName({ usual, point, body, id, others, labels, room }: {
  usual: Box;
  point: Pixel;
  body: Box | undefined;
  id: string;
  others: readonly Box[];
  labels: readonly Box[];
  room: { readonly width: number; readonly height: number };
}): NamePlace {
  const obstacles = [...others, ...labels];
  const isOnCanvas = ({ left, top, width, height }: Box) => (
    left >= 0 && top >= 0 && left + width <= room.width && top + height <= room.height
  );
  const near = [...others.map((box) => withHeadroom(box, HEADROOM * usual.height)), ...labels]
    .map((box) => grown(box, CLEARANCE * usual.height));
  const places = placesOfName(usual, point, body);
  const free = places.filter((place) => {
    const { leader } = place;
    return isOnCanvas(place) && !near.some((box) => doOverlap(place, box))
      && !(leader && obstacles.some((box) => doOverlap(leader, box)));
  });
  const costs = places.filter(isOnCanvas).map((place) => ({ place, cost: coveredArea(place, near) }));
  costs.sort((first, second) => first.cost - second.cost);
  const spare = costs.at(0)?.place ?? places[0];
  const former = free.find(({ key }) => key === lastPlaces.get(id));
  // over the head is where a name belongs: it goes back there once there is ample room
  const isAmple = free.includes(places[0])
    && !near.some((box) => doOverlap(places[0], grown(box, CLEARANCE * usual.height)));
  const place = isAmple ? places[0] : former ?? free.at(0) ?? spare;
  lastPlaces.set(id, place.key);
  return place;
}

// Returns the box of a name on its way to its place, so that it glides instead of jumping.
export function glidingBox(place: Box, usual: Box, id: string): Box {
  const wanted: Pixel = [place.left - usual.left, place.top - usual.top];
  const present = offsets.get(id) ?? wanted;
  const offset = eachAxis(present, (value, axis) => value + (wanted[axis] - value) * EASE);
  offsets.set(id, offset);
  return { ...place, left: usual.left + offset[0], top: usual.top + offset[1] };
}

// Returns the places for the distance between two players, or null where there is no room: a bar as wide
// as they are apart, under the feet of both or over their heads, and the text on its other side.
// `ends` are their two points, `pair` the boxes of their bodies.
export function placeOfDistance({ ends, pair, size: { width, height }, obstacles }: {
  ends: readonly [Pixel, Pixel];
  pair: readonly Box[];
  size: { readonly width: number; readonly height: number };
  obstacles: readonly Box[];
}): { box: Box; bar: Bar } | null {
  if (pair.length < 2) return null;
  const both = boxRound(pair);
  const [start, end] = ends.map(([across]) => across).sort((first, second) => first - second);
  const gap = height / 4;
  const left = (start + end - width) / 2;
  const under = both.top + both.height + gap;
  const over = both.top - gap;
  const places = [
    { box: { left, top: under + gap, width, height }, bar: { start, end, at: under, tick: -gap } },
    { box: { left, top: over - gap - height, width, height }, bar: { start, end, at: over, tick: gap } },
  ];
  return places.find(({ box }) => !obstacles.some((other) => doOverlap(box, other))) ?? null;
}

// Returns the box for a speed beside a foot or the ball: on its usual side, on the other one, or a little
// higher or lower. `usual` and `mirrored` are its boxes on the two sides. Where nothing is free, it is
// where it covers least: far off, it would seem to be somebody else's.
export function placeOfSpeed({ usual, mirrored, obstacles }: {
  usual: Box; mirrored: Box; obstacles: readonly Box[];
}): Box {
  const SHIFTS = [0, 1, -1, 2, -2]; // heights of the label
  const places = SHIFTS.flatMap((shift) => [usual, mirrored].map((box) => (
    { ...box, top: box.top + shift * box.height }
  )));
  const costs = places.map((place) => ({ place, cost: coveredArea(place, obstacles) }));
  return costs.sort((first, second) => first.cost - second.cost)[0].place;
}
