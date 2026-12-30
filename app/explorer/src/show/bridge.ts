// Fills the holes in a player's motion: a joint that is missing for a moment is put on the way between
// where it was before and where it is after. It goes along with the joint it hangs on, so the bones
// keep their length.
import { lengthOf, minus } from './kick_numbers.js';
import { mix } from './interpolation.js';
import { JOINT } from './scene_model.js';
import type { Body, Joint } from './scene_model.js';
import { numberSetting } from './settings.js';
import { eachAxis } from './space.js';
import type { Place } from './space.js';
import { present } from './type_helpers.js';

// A joint, and the other one it is held by.
interface Link {
  readonly joint: number;
  readonly holder: number;
}
// Two instants on either side of another one.
interface InstantsAround {
  readonly before: number;
  readonly after: number;
}
// Says what stays as it was measured, whatever it looks like.
export type IsKept = (instant: number, joint: number) => boolean;

// The other joint each joint is held by. The trunk comes first, then each limb from the inside out.
const HOLDERS: readonly (readonly [joint: keyof typeof JOINT, holder: keyof typeof JOINT])[] = [
  ['leftHip', 'rightHip'], ['rightHip', 'leftHip'],
  ['leftShoulder', 'rightShoulder'], ['rightShoulder', 'leftShoulder'],
  ['leftElbow', 'leftShoulder'], ['rightElbow', 'rightShoulder'],
  ['leftWrist', 'leftElbow'], ['rightWrist', 'rightElbow'],
  ['leftKnee', 'leftHip'], ['rightKnee', 'rightHip'],
  ['leftAnkle', 'leftKnee'], ['rightAnkle', 'rightKnee'],
  ['leftToe', 'leftAnkle'], ['rightToe', 'rightAnkle'],
  ['nose', 'leftShoulder'], ['leftEye', 'leftShoulder'], ['rightEye', 'rightShoulder'],
  ['leftEar', 'leftShoulder'], ['rightEar', 'rightShoulder'],
];
const HELD_BY: readonly Link[] = HOLDERS
  .map(([joint, holder]) => ({ joint: JOINT[joint], holder: JOINT[holder] }));

// Returns the nearest instants before and after one that pass a test, close enough together to go
// straight from one to the other, or null.
export function goodInstantsAround(
  times: readonly number[], instant: number, isGood: (index: number) => boolean,
): InstantsAround | null {
  const longest = numberSetting('longest_bridge');
  const isNear = (index: number) => Math.abs(times[index] - times[instant]) <= longest;
  let before = instant - 1;
  while (before >= 0 && isNear(before) && !isGood(before)) before -= 1;
  let after = instant + 1;
  while (after < times.length && isNear(after) && !isGood(after)) after += 1;
  if (before < 0 || after >= times.length || times[after] - times[before] > longest) return null;
  return isGood(before) && isGood(after) ? { before, after } : null;
}

// Returns how far an instant is on the way between two others, from 0 to 1.
export const shareOfWay = (
  times: readonly number[], instant: number, { before, after }: InstantsAround,
): number => (
  (times[instant] - times[before]) / (times[after] - times[before])
);

// Returns the way from the holder to the joint, turned from one to the other. Its length goes evenly
// from the one to the other too, where a plain average of two directions would come out short.
function turnedWay(first: Place, second: Place, share: number): Place {
  const way = mix(first, second, share);
  const length = mix(lengthOf(first), lengthOf(second), share);
  const shortened = lengthOf(way);
  return shortened > 0 ? eachAxis(way, (value) => (value * length) / shortened) : way;
}

// Returns the joint at an instant from its good neighbours, or null where they are too far apart.
// `good`: the bodies with only what can be relied on; `body`: this instant, as far as it is filled.
function bridgedJoint(
  times: readonly number[], good: readonly Body[], body: Body, instant: number, { joint, holder }: Link,
): Joint {
  const holderPlace = body[holder];
  const held = holderPlace && goodInstantsAround(times, instant, (index) => (
    Boolean(good[index][joint] && good[index][holder])
  ));
  if (held) {
    const wayAt = (index: number) => minus(present(good[index][joint]), present(good[index][holder]));
    const way = turnedWay(wayAt(held.before), wayAt(held.after), shareOfWay(times, instant, held));
    return eachAxis(holderPlace, (value, axis) => value + way[axis]);
  }
  const free = goodInstantsAround(times, instant, (index) => Boolean(good[index][joint]));
  if (!free) return null;
  const [before, after] = [present(good[free.before][joint]), present(good[free.after][joint])];
  return mix(before, after, shareOfWay(times, instant, free));
}

// Returns the bodies with every short hole filled. What is there stays as it is, and so does a hole
// for which `isKept(instant, joint)` holds.
export function bridgedBodies(
  times: readonly number[], good: readonly Body[], isKept: IsKept,
): Joint[][] {
  return good.map((measured, instant) => {
    const body = [...measured];
    for (const link of HELD_BY) {
      if (link.joint < body.length && !body[link.joint] && !isKept(instant, link.joint)) {
        body[link.joint] = bridgedJoint(times, good, body, instant, link);
      }
    }
    return body;
  });
}
