// Lines of sight from the cameras: through a pixel, and those that a 3D body was made from.
import { projectIn } from '../geometry.js';
import { directionOfPixel, positionOf } from '../show/camera_math.js';
import type { Camera, Pixel, Place } from '../show/space.js';
import { eachAxis } from '../show/space.js';
import type { BallEvent } from './live_events.js';
import type { Run } from './run_model.js';

const PICTURE: readonly [number, number] = [1920, 1080]; // the pixels that every view's camera is given in
export interface SightLine { readonly shot: number; readonly from: Place; readonly to: Place; readonly isUsed: boolean } // from the camera to where it passes the point

// Returns the line of sight through a pixel, as far as where it passes nearest to a place.
export function sightThrough(camera: Camera, pixel: Pixel, place: Place): Pick<SightLine, 'from' | 'to'> {
  const from = positionOf(camera);
  const direction = directionOfPixel(camera, pixel);
  const squared = direction.reduce((sum, value) => sum + value * value, 0);
  const share = direction.reduce((sum, value, axis) => sum + value * ((place[axis] ?? 0) - (from[axis] ?? 0)), 0) / squared;
  return { from, to: eachAxis(from, (value, axis) => value + share * direction[axis]) };
}
// Returns where the ball at contact is in a view's picture.
export const positionInPicture = ({ contact }: BallEvent, camera: Camera): Pixel | null => (contact && projectIn(camera, contact.position, PICTURE));

// The lines of sight that a 3D body was made from: of a few joints that are easy to tell apart, so that they can be followed.
const JOINTS_SHOWN = [0, 9, 10, 15, 16]; // the head, the wrists, the ankles
export function bodySights({ body, cameras }: Run): SightLine[] {
  const joints = body?.joints;
  if (!body || !joints) return [];
  return (body.views ?? []).flatMap(({ shot, used: isUsed, xy }) => {
    const camera = cameras.get(shot)?.numbers;
    return camera && xy ? JOINTS_SHOWN.flatMap((joint) => {
      const [pixel, place] = [xy[joint], joints[joint]];
      return pixel && place ? [{ shot, isUsed, ...sightThrough(camera, pixel, place) }] : [];
    }) : [];
  });
}
