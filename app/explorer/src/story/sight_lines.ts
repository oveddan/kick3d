// The lines of sight: from each camera through a joint in its picture, to where they pass the joint in 3D.
import { Group, Vector3 } from 'three';
import { directionOfPixel, positionOf } from '../show/camera_math.js';
import { FACE_JOINTS } from '../live/run_model.js';
import { COLOURS } from './colours.js';
import { eased, vectorOf } from './motion_math.js';
import type { Clip, StoryData } from './story_model.js';
import { GrowingLine } from './thick_lines.js';

export const SIGHT_TIMES = { ankle: 5.8, ankleGrow: 0.9, others: 8, eachOther: 0.22, grow: 0.7, fade: 12.4 }; // seconds of the step
const SEEN_FROM = 26; // metres before the joint: further off a line is out of view

interface SightLine { readonly line: GrowingLine; readonly from: Vector3; readonly to: Vector3; readonly start: number; readonly grow: number; readonly strength: number }
// Returns the joint that is looked at first: the kicking ankle, or where that is not known or not found, one of the legs that is.
export function firstJointOf({ body, kickingAnkle }: StoryData): number {
  return [kickingAnkle, 15, 16, 13, 14, 11, 12].find((joint) => joint !== null && body?.joints[joint]) ?? 15;
}
// Returns the other joints in the order they form the body: the nearest to the first one come first.
export function orderOfJoints(data: StoryData): number[] {
  const { body } = data;
  const first = firstJointOf(data);
  const ankle = body?.joints[first];
  if (!body || !ankle) return [];
  const off = (joint: number) => { const place = body.joints[joint]; return place ? vectorOf(place).sub(vectorOf(ankle)).length() : Infinity; };
  return body.joints.flatMap((place, joint) => (place && joint >= FACE_JOINTS && joint !== first ? [joint] : [])).sort((one, other) => off(one) - off(other));
}
// Returns when a joint is there: as soon as its lines have met.
export function arrivalTimes(data: StoryData): ReadonlyMap<number, number> {
  const times = new Map([[firstJointOf(data), SIGHT_TIMES.ankle + SIGHT_TIMES.ankleGrow]]);
  orderOfJoints(data).forEach((joint, index) => times.set(joint, SIGHT_TIMES.others + index * SIGHT_TIMES.eachOther + SIGHT_TIMES.grow));
  return times;
}

export class SightLines extends Group {
  private readonly lines: SightLine[] = [];
  constructor(data: StoryData) {
    super();
    const order = orderOfJoints(data);
    for (const { shown, clips } of data.stands) {
      for (const clip of clips) if (clip === shown || clip.isInBody) {
        this.addLine(data, clip, firstJointOf(data), SIGHT_TIMES.ankle, true);
        // a view that the 3D left out sees somebody else, or him wrongly: one grey line shows that it goes past
        if (clip.isInBody) order.forEach((joint, index) => this.addLine(data, clip, joint, SIGHT_TIMES.others + index * SIGHT_TIMES.eachOther, false));
      }
    }
  }
  private addLine({ body, kickingAnkle }: StoryData, clip: Clip, joint: number, start: number, isFirst: boolean): void {
    const pixel = clip.joints?.[joint];
    const place = body?.joints[joint];
    if (!clip.camera || !pixel || !place) return;
    const camera = vectorOf(positionOf(clip.camera));
    const direction = vectorOf(directionOfPixel(clip.camera, pixel)).normalize();
    const depth = vectorOf(place).sub(camera).dot(direction); // where the line passes the joint
    const line = new GrowingLine({ colour: clip.isInBody ? joint === kickingAnkle ? COLOURS.sight : COLOURS.otherSight : COLOURS.leftOut, width: isFirst ? 4.5 : 3 });
    this.add(line);
    this.lines.push({
      line, start, grow: isFirst ? SIGHT_TIMES.ankleGrow : SIGHT_TIMES.grow, strength: clip.isInBody ? isFirst ? 1 : 0.8 : 0.6,
      from: camera.clone().addScaledVector(direction, Math.max(0, depth - SEEN_FROM)), to: camera.clone().addScaledVector(direction, depth),
    });
  }
  // The lines to a joint are clear while they come, and then make room for the next ones; those to the ankle stay.
  show(seconds: number, strengthOfAll: number): void {
    const left = (1 - eased(seconds, SIGHT_TIMES.fade, 1)) * strengthOfAll;
    this.visible = left > 0;
    for (const { line, from, to, start, grow, strength } of this.lines) line.show(from, to, eased(seconds, start, grow), (strength === 1 ? 1 : strength * (1 - 0.8 * eased(seconds, start + grow + 0.4, 0.8))) * left);
  }
}
