// Repairs a player's motion for display. For a few instants a joint of the measured 3D can be far off,
// and a limb or half the body jumps out to the side. Two things no body does give it away: a bone that
// changes its length (bones.ts), and a joint that leaves and comes back faster than anyone moves. Such
// a joint is taken out and put between its good neighbours (bridge.ts); where those are too far apart
// it is not drawn. The numbers on the page never use this.
import { WIDTHS, bonesOf, oddBones, withUsualLengths } from './bones.js';
import type { Bone, BoneEnds } from './bones.js';
import { bridgedBodies, goodInstantsAround, shareOfWay } from './bridge.js';
import type { IsKept } from './bridge.js';
import { lengthOf, minus } from './kick_numbers.js';
import { mix } from './interpolation.js';
import { JOINT } from './scene_model.js';
import type { Body, Joint } from './scene_model.js';
import { placeFrom } from './space.js';
import { isTruthy, present } from './type_helpers.js';

// Takes a joint out at an instant.
type Drop = (instant: number, joint: number) => void;

const FASTEST_JOINT = 30; // metres a second against his own trunk; a kicking foot reaches about 20
const FASTEST_PLAYER = 13; // metres a second of the trunk; the fastest sprint is about 12
const LONGEST_EXCURSION = 0.2; // seconds from one such jump to the jump back
const LONGEST_STEP = 0.06; // seconds between two instants that a speed is taken from
const SAME_BLAME = 0.6; // of the worse end's distance from its path: then the other end is off as well
const MOST_ROUNDS = 6; // a repair can show the next joint that is off

const TRUNK = [JOINT.leftShoulder, JOINT.rightShoulder, JOINT.leftHip, JOINT.rightHip];

// Returns the middle of the trunk, or null where a part of it is missing.
function trunkOf(body: Body): Joint {
  const places = TRUNK.map((joint) => body[joint]);
  if (!places.every(isTruthy)) return null;
  return placeFrom((axis) => (
    places.reduce((sum, place) => sum + place[axis], 0) / TRUNK.length
  ));
}

// Returns the instants between a jump away and the jump back, on a path of points or nulls.
function excursionsOf(
  times: readonly number[], points: readonly Joint[], fastest: number,
): Set<number> {
  const jumps = times.flatMap((time, instant) => {
    const [before, now] = [points[instant - 1], points[instant]];
    const step = time - times[instant - 1];
    if (!before || !now || step > LONGEST_STEP) return [];
    return lengthOf(minus(now, before)) / step > fastest ? [instant] : [];
  });
  const found = new Set<number>();
  jumps.slice(1).forEach((back, index) => {
    const away = jumps[index];
    if (times[back] - times[away] > LONGEST_EXCURSION || found.has(away - 1)) return;
    for (let instant = away; instant < back; instant += 1) found.add(instant);
  });
  return found;
}

// Takes out the joints that jump away and back.
function dropJumps(times: readonly number[], bodies: readonly Body[], drop: Drop): void {
  const trunks = bodies.map(trunkOf);
  for (const instant of excursionsOf(times, trunks, FASTEST_PLAYER)) {
    bodies[instant].forEach((_, joint) => drop(instant, joint));
  }
  bodies[0].forEach((_, joint) => {
    const path = bodies.map((body, instant) => {
      const [place, trunk] = [body[joint], trunks[instant]];
      return place && trunk && minus(place, trunk);
    });
    excursionsOf(times, path, FASTEST_JOINT).forEach((instant) => drop(instant, joint));
  });
}

// Returns how far a joint is from the way between its neighbours that have sound bones, in metres.
function distanceOffPath(
  times: readonly number[],
  bodies: readonly Body[],
  oddAt: readonly (readonly BoneEnds[])[],
  instant: number,
  joint: number,
): number {
  const isSound = (index: number) => Boolean(bodies[index][joint])
    && !oddAt[index].some((ends) => ends.includes(joint));
  const around = goodInstantsAround(times, instant, isSound);
  if (!around) return 0;
  const before = present(bodies[around.before][joint]);
  const after = present(bodies[around.after][joint]);
  const onPath = mix(before, after, shareOfWay(times, instant, around));
  return lengthOf(minus(present(bodies[instant][joint]), onPath));
}

// Returns the joints to blame for the odd bones of an instant: first those that spoil most bones; of
// two that spoil one between them, the one that is off its path, or both.
function blamedJoints(
  odd: readonly BoneEnds[], offPath: (joint: number) => number,
): Set<number> {
  const blamed = new Set<number>();
  let left = odd;
  while (left.length) {
    const countOf = (joint: number) => left.filter((ends) => ends.includes(joint)).length;
    const joints = [...new Set(left.flat())];
    const most = Math.max(...joints.map(countOf));
    const [bone] = left.filter((ends) => ends.some((joint) => countOf(joint) === most));
    const candidates = bone.filter((joint) => countOf(joint) === most);
    const worst = Math.max(...candidates.map(offPath));
    candidates.filter((joint) => offPath(joint) >= SAME_BLAME * worst)
      .forEach((joint) => blamed.add(joint));
    left = left.filter((ends) => !ends.some((joint) => blamed.has(joint)));
  }
  return blamed;
}

// Takes out the joints at the wrong end of a bone that is too long or too short.
function dropOddBones(
  times: readonly number[], bodies: readonly Body[], bones: readonly Bone[], drop: Drop,
): void {
  const oddAt = bodies.map((body) => oddBones(body, bones));
  oddAt.forEach((odd, instant) => {
    const offPath = (joint: number) => distanceOffPath(times, bodies, oddAt, instant, joint);
    blamedJoints(odd, offPath).forEach((joint) => drop(instant, joint));
  });
}

// Returns a body whose trunk is whole wherever it was measured. Hips or shoulders that are off for too
// long to be bridged go back to where they were measured, to be brought to their usual width there:
// without them there would be no trunk at all.
function withTrunk(body: Body, measured: Body): Body {
  const whole = [...body];
  for (const [left, right] of WIDTHS) {
    if ((whole[left] && whole[right]) || !measured[left] || !measured[right]) continue;
    [whole[left], whole[right]] = [measured[left], measured[right]];
  }
  return whole;
}

// Returns a player's bodies, repaired for display. `bodies`: per time his joints, or nulls.
// `isKept(instant, joint)` says what stays as it was measured, whatever it looks like.
export function repairedBodies(
  times: readonly number[], bodies: readonly Body[], isKept: IsKept = () => false,
): Body[] {
  const bones = bonesOf(bodies);
  const good = bodies.map((body) => [...body]);
  const fill = () => bridgedBodies(times, good, isKept);
  let repaired = fill();
  for (let round = 0; round < MOST_ROUNDS; round += 1) {
    let dropped = 0;
    const drop: Drop = (instant, joint) => {
      if (!good[instant][joint] || isKept(instant, joint)) return;
      good[instant][joint] = null;
      dropped += 1;
    };
    dropJumps(times, repaired, drop);
    dropOddBones(times, repaired, bones, drop);
    if (!dropped) break;
    repaired = fill();
  }
  return repaired.map((body, instant) => {
    const sound = withUsualLengths(withTrunk(body, bodies[instant]), bones);
    return sound.map((point, joint) => (isKept(instant, joint) ? bodies[instant][joint] : point));
  });
}
