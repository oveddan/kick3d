// Returns the eye that has all the asked places in the view, whichever way it is turned. Pure.
import type { Place } from '../show/space.js';
import type { Eye, Orbit } from './pitch_3d.js';
import { canvasPlacer, middleOf, spanOf } from './pitch_3d.js';

export interface ViewSize { readonly width: number; readonly height: number }
export interface Room { readonly left: number; readonly right: number; readonly top: number; readonly bottom: number } // CSS pixels at the edges that stay free
const NEAREST = 8; // metres
const FARTHEST = 2500;
const ROUNDS = 18; // each halves what is left between too near and far enough

export function eyeOnAll(places: readonly Place[], { width, height }: ViewSize, focal: number, orbit: Orbit, room: Room): Eye {
  const middle: Place = [middleOf(places.map((place) => place[0])), middleOf(places.map((place) => place[1])), middleOf(places.map((place) => place[2]))];
  const eyeFrom = (metresOff: number): Eye => ({ ...orbit, middle, metresOff, focal, centre: [width / 2, height / 2] });
  const boundsFrom = (metresOff: number) => {
    const points = places.map(canvasPlacer(eyeFrom(metresOff))).filter((point) => point !== null);
    return points.length < places.length ? null : { across: points.map((point) => point[0]), down: points.map((point) => point[1]) };
  };
  const fits = (metresOff: number) => {
    const bounds = boundsFrom(metresOff);
    return bounds !== null && spanOf(bounds.across) < width - room.left - room.right && spanOf(bounds.down) < height - room.top - room.bottom;
  };
  let [near, far] = [NEAREST, FARTHEST];
  for (let round = 0; round < ROUNDS; round++) {
    const half = (near + far) / 2;
    if (fits(half)) far = half; else near = half;
  }
  const bounds = boundsFrom(far);
  const shift = bounds ? [(room.left + width - room.right) / 2 - middleOf(bounds.across), (room.top + height - room.bottom) / 2 - middleOf(bounds.down)] as const : [0, 0] as const;
  return { ...eyeFrom(far * orbit.distance), centre: [width / 2 + shift[0] / orbit.distance, height / 2 + shift[1] / orbit.distance] };
}
