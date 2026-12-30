// The solved cameras as they stood round the pitch: where, what part of it each saw, and how far from the ball.
import { directionOfPixel, PICTURE_CORNERS, positionOf } from '../show/camera_math.js';
import type { Camera, Place } from '../show/space.js';
import { eachAxis } from '../show/space.js';
import { meanPlace, onGrass } from './pitch_3d.js';
import { isDropped } from './run_facts.js';
import type { Run } from './run_model.js';

export interface PlacedCamera {
  readonly shot: number;
  readonly position: Place;
  readonly corners: readonly Place[]; // of its field of view, this far in front of it
  readonly lookedAt: Place | null; // where the middle of its picture meets the grass
  readonly metresFromBall: number | null;
  readonly cameAt: number; // on the page's clock; 0: at once
}
const PYRAMID_LENGTH = 26; // metres
const SAME_PLACE = 3; // metres: replays from one camera

export function camerasPlaced(run: Run): PlacedCamera[] {
  const action = placeOfAction(run);
  return [...run.cameras.values()].flatMap(({ event: { shot }, numbers, cameAt }) => {
    if (!numbers || isDropped(run, shot)) return [];
    const position = positionOf(numbers);
    return [{ shot, position, cameAt, corners: PICTURE_CORNERS.map((corner) => along(position, unit(directionOfPixel(numbers, corner)), PYRAMID_LENGTH)), lookedAt: groundAhead(numbers), metresFromBall: action && lengthBetween(position, action) }];
  }).sort((first, second) => first.shot - second.shot);
}
// Returns the place of the ball at contact; until it is known, the kicker's.
export function placeOfAction({ ball, motion, body }: Run): Place | null {
  if (ball?.contact) return ball.contact.position;
  const joints = (body?.joints ?? motion?.joints?.[0] ?? []).filter((joint) => joint !== null);
  return joints.length ? onGrass(meanPlace(joints)) : null;
}
// Returns the cameras in groups that stood in one place.
export function camerasTogether(cameras: readonly PlacedCamera[]): PlacedCamera[][] {
  const groups: PlacedCamera[][] = [];
  for (const camera of cameras) {
    const group = groups.find(([first]) => first && lengthBetween(first.position, camera.position) < SAME_PLACE);
    if (group) group.push(camera); else groups.push([camera]);
  }
  return groups;
}
const along = (from: Place, direction: Place, metres: number): Place => eachAxis(from, (value, axis) => value + metres * direction[axis]);
function unit(direction: Place): Place {
  const length = Math.hypot(...direction);
  return eachAxis(direction, (value) => value / length);
}
const lengthBetween = (from: Place, to: Place) => Math.hypot(from[0] - to[0], from[1] - to[1], from[2] - to[2]);
function groundAhead(camera: Camera): Place | null {
  const position = positionOf(camera);
  const ahead = unit(directionOfPixel(camera, [960, 540]));
  return ahead[2] < -0.02 ? along(position, ahead, -position[2] / ahead[2]) : null;
}
