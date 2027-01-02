// A player's head: where it is, and which way it faces. Taken from the ears and the nose; the eyes
// are too close together, and only stand in where one ear is missing.
import { lengthOf, middleOf, minus } from './kick_numbers.js';
import { JOINT } from './scene_model.js';
import type { Body, Joint } from './scene_model.js';
import { neighboursOf, weightAt } from './smoothing.js';
import { eachAxis, placeFrom } from './space.js';
import type { Place } from './space.js';
import { present } from './type_helpers.js';

const EAR_TO_EAR = 0.175; // metres, the middle of what the two whole scenes measure
export const HEAD_ABOVE_SHOULDERS = 0.25; // metres, along the trunk
const SHORTEST_NOSE = 0.04; // metres from between the ears: nearer, the direction is only noise
const LARGEST_TURN = 45; // degrees off its neighbours at which a direction is dropped
const LARGEST_STEP_TURN = 20; // degrees from one instant to the next at which both are dropped
const POINTER_LENGTH = 0.26; // metres from the middle of the head to the pointer's tip

const plus = (point: Place, vector: Place, times = 1) => (
  eachAxis(point, (value, axis) => value + vector[axis] * times)
);
const unit = (vector: Place) => eachAxis(vector, (value) => value / lengthOf(vector));

// Returns the point between the ears, or null. A missing ear is put opposite the other one, along
// the line of the eyes.
export function betweenEars(joints: Body): Joint {
  const { leftEye, rightEye, leftEar, rightEar } = JOINT;
  if (joints[leftEar] && joints[rightEar]) return middleOf(joints[leftEar], joints[rightEar]);
  if (!joints[leftEye] || !joints[rightEye]) return null;
  const toLeft = unit(minus(joints[leftEye], joints[rightEye]));
  if (joints[rightEar]) return plus(joints[rightEar], toLeft, EAR_TO_EAR / 2);
  return joints[leftEar] ? plus(joints[leftEar], toLeft, -EAR_TO_EAR / 2) : null;
}

// Returns the place of the head above the shoulders, along the trunk, or null.
function aboveShoulders(joints: Body): Joint {
  const [leftShoulder, rightShoulder, leftHip, rightHip] = [
    JOINT.leftShoulder, JOINT.rightShoulder, JOINT.leftHip, JOINT.rightHip,
  ].map((joint) => joints[joint]);
  if (!leftShoulder || !rightShoulder || !leftHip || !rightHip) return null;
  const throat = middleOf(leftShoulder, rightShoulder);
  return plus(throat, unit(minus(throat, middleOf(leftHip, rightHip))), HEAD_ABOVE_SHOULDERS);
}

// Returns the middle of the head at one instant, or null.
export const headCentre = (joints: Body): Joint => betweenEars(joints) ?? aboveShoulders(joints);

// Returns the direction from between the ears to the nose, of length 1, or null.
export function facingOf(joints: Body): Place | null {
  const middle = betweenEars(joints);
  const nose = joints[JOINT.nose];
  if (!middle || !nose) return null;
  const forward = minus(nose, middle);
  return lengthOf(forward) < SHORTEST_NOSE ? null : unit(forward);
}

// Returns the angle between two directions of length 1, in degrees.
export function degreesBetween(first: Place, second: Place): number {
  const cosine = first.reduce((sum, value, axis) => sum + value * second[axis], 0);
  return (Math.acos(Math.min(1, Math.max(-1, cosine))) * 180) / Math.PI;
}

// Returns the average direction round an instant, or null where there is none.
function averageAround(
  times: readonly number[], directions: readonly (Place | null)[], instant: number,
): Place | null {
  const near = neighboursOf(times, directions, instant);
  const sum = placeFrom((axis) => near.reduce((total, index) => (
    total + weightAt(times[index] - times[instant]) * present(directions[index])[axis]
  ), 0));
  return lengthOf(sum) > 0 ? unit(sum) : null;
}

// Returns the direction at every instant, null where it is not known or jumps off its neighbours.
export function steadyDirections(
  times: readonly number[], directions: readonly (Place | null)[], isSmooth: boolean,
): (Place | null)[] {
  const averageAt = (list: readonly (Place | null)[], instant: number) => (
    list[instant] && averageAround(times, list, instant)
  );
  const kept = directions.map((direction, instant) => {
    const average = averageAt(directions, instant);
    return direction && average && degreesBetween(direction, average) <= LARGEST_TURN ? direction : null;
  });
  const steady = isSmooth ? kept.map((_, instant) => averageAt(kept, instant)) : kept;
  // at either end there is no neighbour
  const isJump = (first: Place | null | undefined, second: Place | null | undefined) => first && second
    && degreesBetween(first, second) > LARGEST_STEP_TURN;
  return steady.map((direction, instant) => (
    isJump(steady[instant - 1], direction) || isJump(direction, steady[instant + 1])
      ? null : direction
  ));
}

// Returns the tip of the pointer that shows where the head faces, or null.
export function pointerTip(centre: Joint, direction: Place | null): Joint {
  return centre && direction && plus(centre, direction, POINTER_LENGTH);
}
