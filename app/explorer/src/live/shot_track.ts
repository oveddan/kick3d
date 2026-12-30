// How far each shot got through the steps, and why it stopped where it did.
import type { ContactEvent } from './live_events.js';
import { KICKER_NOT_FOUND } from './kicker_found.js';
import { isKickOver, newest3d, viewsUsed } from './run_facts.js';
import type { Run } from './run_model.js';
import { whyNoLabel } from './step_words.js';
import { COCO_JOINT_COUNT } from './run_model.js';
import { CAMERA_WORDS, CONTACT_WORDS, droppedWords, kindOf, lateWords, plainReason, plural, uncapitalised } from './wording.js';

export const TRACK_NAMES = ['Pick', 'Contact', 'Camera', 'Joints', '3D'] as const;
// ahead: not reached. running: the run works on it now. done. early: done, but the label is still to come.
// stopped: here the shot's way ends. aside: solved, but left out of the 3D.
export type TrackLook = 'ahead' | 'running' | 'done' | 'early' | 'stopped' | 'aside';
export interface TrackStep { readonly look: TrackLook; readonly words: string }
export interface Track { readonly look: string; readonly steps: readonly TrackStep[] }

// Collects the steps of one shot's way, and ends it.
class Way {
  private readonly steps: TrackStep[] = [];
  private readonly run: Run;
  private readonly shot: number;
  readonly isRunning: boolean;
  constructor(run: Run, shot: number) {
    this.run = run;
    this.shot = shot;
    this.isRunning = !isKickOver(run) && !run.late.has(shot);
  }
  add(step: TrackStep): void { this.steps.push(step); }
  endsAs(look: string, last: TrackStep): Track { return { look, steps: [...this.steps, last] }; }
  stopped(look: string, words: string): Track { return this.endsAs(look, { look: 'stopped', words: uncapitalised(words) }); }
  // The next step is being worked on, or never was.
  waiting(look: string, unsure: string, words = '', next: readonly TrackStep[] = []): Track {
    const late = this.run.late.get(this.shot);
    if (late !== undefined) return this.stopped(`missed${unsure}`, lateWords(late));
    const known: TrackStep[] = [...this.steps, this.isRunning ? { look: 'running', words } : { look: 'ahead', words: 'not run' }, ...next];
    return { look, steps: [...known, ...TRACK_NAMES.slice(known.length).map((): TrackStep => ({ look: 'ahead', words: '' }))] };
  }
}

// Returns how far a shot got, from the events alone and in whatever order they came.
export function trackOf(run: Run, shot: number): Track {
  const pick = run.picks.get(shot);
  const rough = run.roughContacts.get(shot);
  const contact = run.contacts.get(shot);
  const way = new Way(run, shot);
  const sheetWords = run.sheets.has(shot) ? whyNoLabel(run, shot) : '';
  if (pick && !pick.picked) return way.stopped('dropped', droppedWords(pick));
  if (!pick && !contact && !rough) return way.waiting(way.isRunning ? 'waiting' : 'dropped', '', sheetWords);
  if (pick) way.add({ look: 'done', words: uncapitalised(kindOf(pick)) });
  else way.add({ look: way.isRunning ? 'running' : 'ahead', words: contact ? 'unconfirmed' : sheetWords });
  if (contact) return trackFromContact(run, shot, contact, way);
  if (rough && rough.frame === null) return way.stopped('missed', plainReason(rough.why, CONTACT_WORDS) || 'none found');
  return way.waiting('kept', '', rough ? `rough ${rough.frame}` : '');
}

// The rest of the way of a shot whose contact was answered.
function trackFromContact(run: Run, shot: number, contact: ContactEvent, way: Way): Track {
  const unsure = run.picks.has(shot) ? '' : ' unsure';
  const found = unsure ? 'early' : 'done';
  if (contact.frame === null) return way.stopped(`missed${unsure}`, plainReason(contact.why, CONTACT_WORDS) || 'none found');
  way.add({ look: found, words: `frame ${contact.frame}` });
  const camera = run.cameras.get(shot);
  const hasJoints = run.jointsFound.get(shot);
  const jointCount = run.joints.get(shot)?.[contact.frame]?.slice(0, COCO_JOINT_COUNT).filter((joint) => joint !== null).length;
  const jointsDone: TrackStep = { look: found, words: jointCount ? plural(jointCount, 'joint') : 'found' };
  if (!camera) {
    const itsJoints: TrackStep = hasJoints ? jointsDone : { look: way.isRunning && run.areJointsFirst ? 'running' : 'ahead', words: '' };
    return way.waiting(`contact${unsure}`, unsure, '', [itsJoints]);
  }
  if (!camera.event.accepted) return way.stopped(`missed${unsure}`, plainReason(camera.event.why, CAMERA_WORDS) || 'not solved');
  way.add({ look: found, words: 'solved' });
  if (hasJoints === undefined) return way.waiting(`solved${unsure}`, unsure);
  if (!hasJoints) return way.stopped(`missed${unsure}`, KICKER_NOT_FOUND);
  way.add(jointsDone);
  const late = run.late.get(shot);
  return late === undefined ? trackInto3d(run, shot, way, found, unsure) : way.stopped(`missed${unsure}`, lateWords(late));
}

// The end of the way of a shot with a camera and joints: whether the 3D uses it.
function trackInto3d(run: Run, shot: number, way: Way, found: TrackLook, unsure: string): Track {
  const latest = newest3d(run);
  const views = viewsUsed(run);
  const leftOut = views?.leftOut.find((left) => left.shot === shot);
  if (leftOut && !latest?.provisional) return way.endsAs('left-out', { look: 'aside', words: `not used, ${leftOut.why.replace('camera as shot', 'camera as')}` });
  if (!views && !way.isRunning) return way.endsAs('solved', { look: 'ahead', words: 'none made' });
  const isIn3d = latest?.views?.some((itsView) => itsView.shot === shot && itsView.used);
  return way.endsAs(`solved${unsure}`, { look: found, words: isIn3d ? 'in the 3D' : 'feeds 3D' });
}
