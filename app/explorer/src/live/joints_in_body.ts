// What the 3D body made of the joints of one shot, in words: whether it used them, and if not, why.
import type { BodyView } from './live_events.js';
import type { Run } from './run_model.js';
import { FACE_JOINTS, COCO_JOINT_COUNT } from './run_model.js';
import { capitalised } from './wording.js';

export interface JointsInBody {
  readonly isUsed: boolean;
  readonly label: string; // on the picture
  readonly details: readonly string[]; // beside it
}
const BODY_JOINT_COUNT = COCO_JOINT_COUNT - FACE_JOINTS; // the 3D body is held against these; the face does not count
const PUT_RIGHT: Partial<Record<string, string>> = {
  'legs swapped': 'Legs', 'arms swapped': 'Arms', 'whole body swapped': 'Left and right',
};

// Returns what the latest 3D body says of a shot's joints; null while there is no body, or it has not looked at this shot.
export function jointsInBody({ body }: Run, shot: number): JointsInBody | null {
  const view = body?.joints ? body.views?.find((candidate) => candidate.shot === shot) : undefined;
  if (!view) return null;
  if (!view.used) return { isUsed: false, label: 'Not used in the 3D body', details: [whyNotUsed(view.why ?? '')].filter(Boolean) };
  return { isUsed: true, label: 'Used in the 3D body', details: detailsOfUse(view) };
}
function whyNotUsed(why: string): string {
  if (why.startsWith('shows no person that agrees')) return 'These joints do not agree with the other views: likely another player, or another moment';
  const centimetresOff = /^does not fit the other views \((\d+) cm off\)/.exec(why)?.[1];
  return centimetresOff ? `These joints are ${centimetresOff} cm off the other views` : capitalised(why);
}
function detailsOfUse({ joints_used: count, naming }: BodyView): string[] {
  const sides = PUT_RIGHT[naming ?? ''];
  return [count == null ? '' : `${count} of ${BODY_JOINT_COUNT} body joints used`, sides ? `${sides} named the other way round, put right by the other views` : ''].filter(Boolean);
}
