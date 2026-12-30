// The bones a body is checked by: how long each one is on this player, and which are out of all
// proportion at an instant. A bone cannot change its length, so such a one has a joint in the wrong
// place.
import { lengthOf, minus } from './kick_numbers.js';
import { mix } from './interpolation.js';
import { JOINT, middleValue } from './scene_model.js';
import type { Body, Joint } from './scene_model.js';
import { numberSetting } from './settings.js';
import { present } from './type_helpers.js';

// The two joints of a bone; of a limb, the one nearer to the trunk first.
export type BoneEnds = readonly [inner: number, outer: number];
// A bone of a player that can be judged, with its usual length in metres.
export interface Bone {
  readonly ends: BoneEnds;
  readonly usual: number;
}

const LEAST_OFF_METRES = 0.08; // from his usual length: less is noise, also on a bone as short as a hip
const FEWEST_LENGTHS = 5; // instants a bone was measured at, to know its usual length
const LARGEST_ODD_SHARE = 1 / 3; // of a bone's instants: with more, its usual length says nothing

type JointName = keyof typeof JOINT;
const jointsOf = (bones: readonly (readonly [JointName, JointName])[]): BoneEnds[] => (
  bones.map(([inner, outer]) => [JOINT[inner], JOINT[outer]])
);

export const WIDTHS = jointsOf([['leftHip', 'rightHip'], ['leftShoulder', 'rightShoulder']]);
const ALONG_THE_TRUNK = jointsOf([['leftShoulder', 'leftHip'], ['rightShoulder', 'rightHip']]);
// Each from the joint nearer to the trunk to the one further out, and the inner bones first.
const LIMBS = jointsOf([
  ['leftShoulder', 'leftElbow'], ['leftElbow', 'leftWrist'],
  ['rightShoulder', 'rightElbow'], ['rightElbow', 'rightWrist'],
  ['leftHip', 'leftKnee'], ['leftKnee', 'leftAnkle'],
  ['rightHip', 'rightKnee'], ['rightKnee', 'rightAnkle'],
]);
const BONES = [...WIDTHS, ...ALONG_THE_TRUNK, ...LIMBS];

// Returns the length of a bone in a body, or null where one of its ends is missing.
function lengthIn(body: Body, [inner, outer]: BoneEnds): number | null {
  const [innerPlace, outerPlace] = [body[inner], body[outer]];
  return innerPlace && outerPlace ? lengthOf(minus(innerPlace, outerPlace)) : null;
}

const isAcross = (ends: BoneEnds): boolean => WIDTHS.includes(ends);
const isAlong = (ends: BoneEnds): boolean => ALONG_THE_TRUNK.includes(ends);

// Whether a bone's length in a body is out of all proportion to the player's usual one. Hips and
// shoulders that are too narrow do not count: nothing sticks out, and a repair would do more harm.
function isOdd(body: Body, { ends, usual }: Bone): boolean {
  const length = lengthIn(body, ends);
  if (length === null || Math.abs(length - usual) < LEAST_OFF_METRES) return false;
  if (length > numberSetting('max_bone') * usual) return true;
  return !isAcross(ends) && length < numberSetting('min_bone') * usual;
}

// Returns the bones of a player that can be judged.
export function bonesOf(bodies: readonly Body[]): Bone[] {
  return BONES.flatMap((ends) => {
    const lengths = bodies.map((body) => lengthIn(body, ends)).filter((length) => length !== null);
    if (lengths.length < FEWEST_LENGTHS) return [];
    const usual = present(middleValue(lengths));
    const odd = bodies.filter((body) => isOdd(body, { ends, usual }));
    return odd.length > LARGEST_ODD_SHARE * lengths.length ? [] : [{ ends, usual }];
  });
}

// Returns the bones of a body that are too long or too short, each as its two joints.
export function oddBones(body: Body, bones: readonly Bone[]): BoneEnds[] {
  return bones.filter((bone) => isOdd(body, bone)).map(({ ends }) => ends);
}

// Returns a body with its odd bones at their usual length. The hips and the shoulders keep their
// middle; of a limb, the outer joint moves.
export function withUsualLengths(body: Body, bones: readonly Bone[]): Joint[] {
  const changed = [...body];
  for (const { ends, usual } of bones) {
    const length = lengthIn(changed, ends);
    if (!length || isAlong(ends) || !isOdd(changed, { ends, usual })) continue;
    const [inner, outer] = [present(changed[ends[0]]), present(changed[ends[1]])];
    const surplus = 1 - usual / length; // as a share of the bone; negative where it is too short
    if (isAcross(ends)) changed[ends[0]] = mix(inner, outer, surplus / 2);
    changed[ends[1]] = mix(outer, inner, isAcross(ends) ? surplus / 2 : surplus);
  }
  return changed;
}
