// Where the 3D motion put the contact in one view, next to the picture that was named in that view by itself. Every contact is read
// from one view; the motion then lines the views up in time by the joints. Pure: the picture is the one the run gives, none is worked out.
import { byWorkflows } from './run_facts.js';
import type { Run } from './run_model.js';
import { CLOCK_ROUNDING } from './pitch_3d.js';
import { capitalised, inPlainWords, LEFT_OUT_WORDS, plural } from './wording.js';

export const NOT_IN_MOTION = 'Not used in the 3D motion';
export type ContactIn3d =
  | { readonly kind: 'not used'; readonly why: string }
  | { readonly kind: 'the clock' } // the other views are lined up to this one
  | { readonly kind: 'same picture' }
  | { readonly kind: 'moved'; readonly named: number; readonly linedUp: number; readonly away: string }; // two frames, and "2 pictures earlier"

// Returns what the motion made of a shot's contact; null while there is no motion, no contact, or the motion has not looked at the shot.
export function contactIn3d({ motion, contacts }: Run, shot: number): ContactIn3d | null {
  const named = contacts.get(shot)?.frame;
  const view = motion?.joints ? motion.views.find((candidate) => candidate.shot === shot) : undefined;
  if (named == null || !motion || !view) return null;
  if (!view.used) return { kind: 'not used', why: capitalised(inPlainWords(view.why ?? '', LEFT_OUT_WORDS)) };
  if (shot === motion.reference_shot) return { kind: 'the clock' };
  const linedUp = view.frames[motion.times.findIndex((time) => Math.abs(time) <= CLOCK_ROUNDING)];
  if (linedUp == null) return null;
  if (linedUp === named) return { kind: 'same picture' };
  return { kind: 'moved', named, linedUp, away: `${plural(Math.abs(linedUp - named), 'picture')} ${linedUp < named ? 'earlier' : 'later'}` };
}
// Returns who names a contact.
export const contactNamer = (run: Run) => (byWorkflows(run) ? 'Gemini' : 'The model');
