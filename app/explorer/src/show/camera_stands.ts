// The cameras of the replay angles as they stand in the free 3D: each turns and zooms as it did when it
// filmed the present moment. Also what a camera sees of the grass, and which marker is under the pointer.
import { PICTURE_CORNERS, directionOfPixel, positionOf, toPicture } from './camera_math.js';
import { PITCH } from './pitch.js';
import { mix, placeIn } from './interpolation.js';
import type { Angle } from './scene_model.js';
import { isOn } from './settings.js';
import { smoothedPoints } from './smoothing.js';
import { eachAxis } from './space.js';
import type { Camera, Pixel, Place } from './space.js';
import { isTruthy } from './type_helpers.js';

const LONGEST_HOLE = 0.06; // seconds between two pictures with a camera; over more, the nearest is held
const HELD_OPACITY = 0.35; // of the marker of a camera that is held
const CONE_METRES = 9; // from the lens to the end of the drawn cone
const PIECES_PER_EDGE = 16; // of the picture's edge, so that the horizon and the lens can bend it
const FURTHEST_METRES = 150; // along the grass: an edge that looks above the horizon ends here
const REACH_PIXELS = 14; // round a marker, within which the pointer is on it

// One for each camera, in the order of the angles. None is a player's.
const COLOURS = ['#8fd3ff', '#ffe066', '#c9b6ff', '#9ff0c8', '#ffb3a7', '#e6ebf2'];

// ---- where a camera looks at a time

// The motion of an angle's camera, as solved and smoothed, one for each time.
interface CameraTrack {
  readonly times: readonly number[];
  readonly raw: readonly Camera[];
  readonly smooth: readonly Camera[];
}

// Returns the motion of an angle's camera.
function trackOf(angle: Angle): CameraTrack {
  const times = angle.moments.map((moment) => moment.time);
  const raw = angle.moments.map((moment) => moment.camera);
  return { times, raw, smooth: smoothedPoints(times, raw) };
}

// Returns {camera, isHeld} of a motion at a time: between its two pictures there, or, where it has
// none, the nearest one, held.
function cameraAt(
  { times, raw, smooth }: CameraTrack, time: number,
): { camera: Camera; isHeld: boolean } {
  const cameras = isOn('smooth') ? smooth : raw;
  const place = placeIn(times, time);
  if (!place) {
    const nearest = time < times[0] ? 0 : times.length - 1;
    return { camera: cameras[nearest], isHeld: Math.abs(times[nearest] - time) > LONGEST_HOLE };
  }
  const { before, after, share, gap } = place;
  if (gap > LONGEST_HOLE) return { camera: cameras[share < 1 / 2 ? before : after], isHeld: true };
  return { camera: mix(cameras[before], cameras[after], share), isHeld: false };
}

// ---- what it sees of the grass

// Returns points along the edge of the picture, as pixels, all the way round.
function edgeOfPicture(): Pixel[] {
  return PICTURE_CORNERS.flatMap((corner, index) => {
    const next = PICTURE_CORNERS[(index + 1) % PICTURE_CORNERS.length];
    return Array.from({ length: PIECES_PER_EDGE }, (_, piece) => (
      mix(corner, next, piece / PIECES_PER_EDGE)
    ));
  });
}

// Returns where a pixel's line of sight meets the grass, or its end where that is too far or above
// the horizon.
function pointOnGrass(camera: Camera, pixel: Pixel): Place {
  const [eastward, northward, upward] = directionOfPixel(camera, pixel);
  const [placeX, placeY, height] = positionOf(camera);
  const level = Math.hypot(eastward, northward);
  const isDown = upward < 0;
  const metres = isDown ? Math.min(FURTHEST_METRES, (level * height) / -upward) : FURTHEST_METRES;
  if (level === 0) return [placeX, placeY, 0];
  return [placeX + (eastward / level) * metres, placeY + (northward / level) * metres, 0];
}

// Returns a flat shape without what lies beyond a straight limit: `side` 1 keeps the larger values
// of an axis, -1 the smaller ones.
function cutAt(points: readonly Place[], axis: 0 | 1, limit: number, side: 1 | -1): Place[] {
  const inside = (point: Place) => (point[axis] - limit) * side;
  return points.flatMap((point, index) => {
    const next = points[(index + 1) % points.length];
    const [here, there] = [inside(point), inside(next)];
    const kept = here >= 0 ? [point] : [];
    if ((here >= 0) !== (there >= 0)) kept.push(mix(point, next, here / (here - there)));
    return kept;
  });
}

// Returns the outline of what a camera sees of the grass, as points in metres; empty if nothing.
export function footprintOf(camera: Camera): Place[] {
  const { start, end, side } = PITCH.grass;
  const seen = edgeOfPicture().map((pixel) => pointOnGrass(camera, pixel));
  return cutAt(cutAt(cutAt(cutAt(seen, 0, start, 1), 0, end, -1), 1, -side, 1), 1, side, -1);
}

// ---- the markers

// Returns the four far corners of the cone that shows where a camera looks, and how wide.
export function coneOf(camera: Camera): Place[] {
  const place = positionOf(camera);
  return PICTURE_CORNERS.map((pixel) => {
    const direction = directionOfPixel(camera, pixel);
    return eachAxis(place, (value, axis) => value + CONE_METRES * direction[axis]);
  });
}

// A replay camera as it stands at a time.
export interface Stand<ShotAngle extends Angle = Angle> {
  readonly angle: ShotAngle;
  readonly name: string;
  readonly colour: string;
  readonly camera: Camera;
  readonly opacity: number;
  readonly isChosen: boolean;
  readonly footprint: readonly Place[] | null; // of what it sees of the grass, where it is chosen
}

export class CameraStands<ShotAngle extends Angle> {
  readonly #tracks: readonly {
    readonly angle: ShotAngle; readonly colour: string; readonly track: CameraTrack;
  }[];

  constructor(angles: readonly ShotAngle[]) {
    this.#tracks = angles.flatMap((angle, index) => (
      angle.moments.length
        ? [{ angle, colour: COLOURS[index % COLOURS.length], track: trackOf(angle) }] : []
    ));
  }

  // Returns every camera at a time. `chosen` are the angles that show their footprint.
  at(time: number, chosen: readonly ShotAngle[] = []): Stand<ShotAngle>[] {
    return this.#tracks.map(({ angle, colour, track }) => {
      const { camera, isHeld } = cameraAt(track, time);
      return {
        angle,
        name: angle.name,
        colour,
        camera,
        opacity: isHeld ? HELD_OPACITY : 1,
        isChosen: chosen.includes(angle),
        footprint: chosen.includes(angle) ? footprintOf(camera) : null,
      };
    });
  }
}

// Returns the angle whose marker is at a pixel of the picture seen through `camera`, or null; of
// several, the one whose lens is nearest.
export function standAtPixel<ShotAngle extends Angle>(
  stands: readonly Stand<ShotAngle>[], camera: Camera, [across, down]: Pixel,
): ShotAngle | null {
  const reached = stands.flatMap(({ angle, camera: standCamera }) => {
    const points = [positionOf(standCamera), ...coneOf(standCamera)]
      .map((point) => toPicture(camera, point));
    if (!points.every(isTruthy)) return [];
    const isWithin = (value: number, values: readonly number[]) => (
      value >= Math.min(...values) - REACH_PIXELS && value <= Math.max(...values) + REACH_PIXELS
    );
    const isOnIt = isWithin(across, points.map((point) => point[0]))
      && isWithin(down, points.map((point) => point[1]));
    const [lens] = points;
    return isOnIt ? [{ angle, away: Math.hypot(lens[0] - across, lens[1] - down) }] : [];
  });
  reached.sort((first, second) => first.away - second.away);
  return reached[0]?.angle ?? null;
}
