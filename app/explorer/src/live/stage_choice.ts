// What the one large stage shows: for a selected step, a selected shot, or both; with neither, the newest of the run.
import type { ClipOf } from './clip_views.js';
import { clipViewOf } from './clip_views.js';
import type { Excerpt } from './footage.js';
import { AFTER_CUT, excerptOfFrames, footageAround, highlightOf } from './footage.js';
import { foundContacts, framesPerSecond, isKickOver, isRunOver, isWholeRefused, solvedCameras } from './run_facts.js';
import { contactIn3d, contactNamer, NOT_IN_MOTION } from './contact_in_3d.js';
import { jointsInBody } from './joints_in_body.js';
import type { Run } from './run_model.js';
import type { Selection } from './selection_url.js';
import { trackOf, TRACK_NAMES } from './shot_track.js';
import type { StepName } from './step_table.js';
import { STEP_BOXES } from './step_table.js';
import { stateOf, whyNoLabel } from './step_words.js';
import { CAMERA_WORDS, capitalised, checkReason, CONTACT_WORDS, droppedWords, lateWords, plainReason, whyNoBall } from './wording.js';
import { isTruthy } from '../show/type_helpers.js';

export type PictureOf = 'contact' | 'camera' | 'missed' | 'joints' | 'ball';
export type OverviewOf = 'cuts' | 'labels' | 'contact' | 'joints';
export interface StageNote { readonly words: string; readonly tone?: 'joints' | 'body' | 'refused'; readonly link?: string }
// A shot of the video, or an excerpt of it (footage.ts): it plays once and holds at its end.
export interface VideoOnStage {
  readonly kind: 'video';
  readonly shot: number | null;
  readonly excerpt: Excerpt;
  readonly title: string;
  readonly notes: readonly StageNote[];
}
// One picture of a shot, held, with what a step found drawn on it.
export interface PictureOnStage {
  readonly kind: 'picture';
  readonly of: PictureOf;
  readonly shot: number;
  readonly frame: number;
  readonly isLinesOnly?: boolean; // of a camera
  readonly playsFrom: number | null; // the video plays from this frame up to the one it is held at; null: held at once
  readonly title: string;
  readonly notes: readonly StageNote[];
}
export type Stage =
  | VideoOnStage
  | { readonly kind: 'overview'; readonly of: OverviewOf; readonly shots: readonly number[] } // a picture of each of these shots
  | { readonly kind: 'cameras in 3D' } // every solved camera where it stood
  | PictureOnStage
  | { readonly kind: 'clip in 3D'; readonly shot: number; readonly of: ClipOf } // a shot's clip with the 3D on it, which can be turned out of the picture
  | { readonly kind: 'kick in 3D'; readonly of: 'body' | 'motion'; readonly isAboutSolver?: boolean }
  | { readonly kind: 'ball in the views' } // what each view saw of the ball, and where their lines of sight meet
  | { readonly kind: 'whole move in 3D' }
  | { readonly kind: 'nothing'; readonly shot: number | null; readonly title: string; readonly why: string };

// Which part of the selected shot the stage is asked for.
export interface StageAim {
  readonly isAtContact: boolean; // else at the start of the shot
  readonly count: number; // one more each time, so that asking twice for the same place goes there twice
  readonly isLinesOnly: boolean; // the camera's picture shows what was found in it, without the pitch that was fitted
  readonly isAsNamed: boolean; // the contact is the picture that was named in its view, not the one the 3D lined it up at
  readonly opensAt: number; // the second of the video that is played from while the run knows no kick
}
export const FIRST_AIM: StageAim = { isAtContact: false, count: 0, isLinesOnly: false, isAsNamed: false, opensAt: 0 };
const LEAD_IN = 1; // seconds of video before a contact that is held
// Whether a clip, or a still of one, is on the stage.
export function showsFootage(stage: Stage, isWithClips: boolean): boolean {
  switch (stage.kind) {
    case 'nothing': case 'cameras in 3D': return false;
    case 'whole move in 3D': return isWithClips;
    default: return true; // the kick in 3D has its clips beside it
  }
}
const wholeVideo = (run: Run, { opensAt }: StageAim): Stage => ({ kind: 'video', shot: null, excerpt: highlightOf(run, opensAt), title: '', notes: [] });

// Returns what the stage shows: the selected step is what, the selected shot is where.
export function stageOf(run: Run, { step, shot }: Selection, aim: StageAim): Stage {
  if (shot !== null && !run.shots[shot]) return { kind: 'nothing', shot: null, title: `Shot ${shot + 1}`, why: run.cutsDone ? 'This run has no such shot' : 'Not cut yet' };
  if (step && shot !== null) return stageForStepAndShot(run, step, shot, aim);
  if (step === 'video') return wholeVideo(run, aim);
  if (step) return stageForStep(run, step);
  if (shot === null) return stageThatFollows(run) ?? wholeVideo(run, aim);
  return (isRunOver(run) && clipIn3d(run, shot, hasWholeMove(run) ? 'whole' : 'motion')) || kickInVideo(run, shot, aim);
}

export const hasWholeMove = (run: Run) => run.whole !== null && !isWholeRefused(run) && (run.whole.scene !== null || run.whole.ball.size >= 2);
const has3dKick = (run: Run) => Boolean(run.motion?.joints ?? run.body?.joints) || run.tracks.size > 0;

// With nothing selected: the newest thing there is. Once the kick is done that is the whole move, as it grows.
function stageThatFollows(run: Run): Stage | null {
  const newest = newestStepOf(run);
  if (hasWholeMove(run) && (isKickOver(run) || !has3dKick(run))) return { kind: 'whole move in 3D' };
  if (has3dKick(run)) return { kind: 'kick in 3D', of: 'motion' };
  return newest ? stageForStep(run, newest) : null;
}
// Returns the furthest step before the 3D that has something to show; null before the first shot.
export const newestStepOf = (run: Run): 'pick' | 'contact' | 'camera' | 'joints' | null => (
  (['joints', 'camera', 'contact', 'pick'] as const).find((step) => (step === 'pick' ? run.shots.length && (run.cutsDone || run.picks.size) : shotsWith(run, step).length)) ?? null
);
export const IN_3D: ReadonlySet<StepName> = new Set(['body3d', 'body3d_seq', 'body3d_solved', 'ball', 'whole']);

// Whether a stage plays through time on a clock that counts seconds from the kick: the clip's sound can go with it.
export const isOnKickClock = (stage: Stage) => (stage.kind === 'clip in 3D' && stage.of !== 'body') || stage.kind === 'ball in the views' || stage.kind === 'whole move in 3D' || (stage.kind === 'kick in 3D' && stage.of === 'motion');
// Whether a stage shows the 3D through a shot's camera, over its picture.
export const isThroughCamera = (stage: Stage) => stage.kind === 'clip in 3D';
export const isIn3d = (stage: Stage) => stage.kind === 'cameras in 3D' || stage.kind === 'kick in 3D' || stage.kind === 'ball in the views' || stage.kind === 'whole move in 3D' || isThroughCamera(stage);

function stageForStep(run: Run, step: Exclude<StepName, 'video'>): Stage {
  switch (step) {
    case 'cuts':
    case 'pick': return run.shots.length ? { kind: 'overview', of: step === 'cuts' ? 'cuts' : 'labels', shots: run.shots.map((_, shot) => shot) } : nothingFor(run, step);
    case 'contact':
    case 'joints': {
      const shots = shotsWith(run, step);
      return shots.length ? { kind: 'overview', of: step, shots } : nothingFor(run, step);
    }
    case 'camera': return solvedCameras(run).length ? { kind: 'cameras in 3D' } : nothingFor(run, step);
    case 'body3d': return run.body?.joints || run.tracks.size ? { kind: 'kick in 3D', of: 'body' } : nothingFor(run, step);
    case 'body3d_seq':
    case 'body3d_solved': return run.motion?.joints && (step === 'body3d_seq' || run.solved) ? { kind: 'kick in 3D', of: 'motion', isAboutSolver: step === 'body3d_solved' } : nothingFor(run, step);
    case 'ball': return run.ball?.contact ? { kind: 'ball in the views' } : nothingFor(run, step);
    case 'whole': return hasWholeMove(run) ? { kind: 'whole move in 3D' } : nothingFor(run, step);
  }
}
// Returns the shots that have something to show for a step: those of its overview, and those the arrows go through.
export function shotsWith(run: Run, step: StepName | null): number[] {
  const shotsOf = (found: readonly { readonly shot: number }[]) => found.map(({ shot }) => shot);
  switch (step) {
    case 'contact': return shotsOf(foundContacts(run));
    case 'camera': return shotsOf(foundContacts(run)).filter((shot) => run.cameras.has(shot));
    case 'joints': return shotsOf(foundContacts(run)).filter((shot) => run.jointsFound.get(shot));
    default: return run.shots.map((_, shot) => shot);
  }
}

// Returns the video round a shot's kick; where none was found, the shot's start.
function kickInVideo(run: Run, shot: number, aim: StageAim): Stage {
  const stage = videoAt(run, shot, aim, `Shot ${shot + 1}`);
  const contactFrame = run.contacts.get(shot)?.frame ?? null;
  return stage.kind !== 'video' || aim.isAtContact || contactFrame === null ? stage : { ...stage, excerpt: footageAround(run, shot, contactFrame) };
}
// Returns the video, at the start of a shot or held at its contact.
function videoAt(run: Run, shot: number, { isAtContact }: StageAim, title: string, ...notes: (string | false)[]): Stage {
  const contactFrame = isAtContact ? run.contacts.get(shot)?.frame ?? null : null;
  return {
    kind: 'video', shot, title, excerpt: contactFrame === null ? footageAround(run, shot, null) : excerptOfFrames(run, contactFrame, contactFrame),
    notes: [contactFrame !== null && 'Contact', ...notes].filter(isTruthy).map((words) => ({ words })),
  };
}

function stageForStepAndShot(run: Run, step: StepName, shot: number, aim: StageAim): Stage {
  const pick = run.picks.get(shot);
  switch (step) {
    case 'video': return kickInVideo(run, shot, aim);
    case 'cuts': return videoAt(run, shot, aim, `Shot ${shot + 1}`, shot > 0 && `Cut from shot ${shot}`);
    case 'pick': return videoAt(run, shot, aim, `Shot ${shot + 1}: ${pick ? (pick.picked ? 'kept' : 'skipped') : whyNoLabel(run, shot)}`, pick !== undefined && !pick.picked && droppedWords(pick));
    case 'contact': return ledIn(run, contactPicture(run, shot, aim), aim);
    case 'camera': return aim.isLinesOnly && hasMarkings(run, shot) ? linesPicture(run, shot) : ledIn(run, cameraPicture(run, shot), aim);
    case 'joints': return ledIn(run, jointsPicture(run, shot), aim);
    // a 3D step is seen through the shot's camera; where the 3D does not use that shot, it stays as it is
    case 'body3d': return clipIn3d(run, shot, 'body') ?? stageForStep(run, step);
    case 'body3d_seq':
    case 'body3d_solved': return clipIn3d(run, shot, 'motion') ?? stageForStep(run, step);
    case 'ball': return ballPicture(run, shot, aim) ?? stageForStep(run, step);
    case 'whole': return (hasWholeMove(run) && clipIn3d(run, shot, 'whole')) || stageForStep(run, step);
  }
}
// Returns a held picture with the second of video that leads up to it, unless the held one was asked for.
function ledIn(run: Run, stage: Stage, { isAtContact }: StageAim): Stage {
  if (stage.kind !== 'picture' || isAtContact) return stage;
  const firstFrame = (run.shots[stage.shot]?.[0] ?? 0) + AFTER_CUT;
  return { ...stage, playsFrom: Math.min(stage.frame, Math.max(firstFrame, stage.frame - Math.round(LEAD_IN * framesPerSecond(run)))) };
}
// Returns a shot's clip for a 3D result. A shot that the whole move does without is shown as the kick has it; null: it has no camera.
function clipIn3d(run: Run, shot: number, of: ClipOf): Stage | null {
  if (clipViewOf(run, run.motion, shot, of)) return { kind: 'clip in 3D', shot, of };
  return of === 'body' ? null : of === 'whole' ? clipIn3d(run, shot, 'motion') : clipIn3d(run, shot, 'body');
}
// Returns the picture of the contact: where the 3D motion lined the view up, once it did, else as it was named.
function contactPicture(run: Run, shot: number, { isAsNamed }: StageAim): Stage {
  const contact = run.contacts.get(shot);
  if (contact?.frame == null) return nothingFor(run, 'contact', shot, plainReason(contact?.why, CONTACT_WORDS));
  const in3d = contactIn3d(run, shot);
  const picture = { kind: 'picture', of: 'contact', shot, frame: contact.frame, playsFrom: null, title: `Contact in shot ${shot + 1}`, notes: [] } as const;
  if (in3d?.kind === 'not used') return { ...picture, notes: [{ words: NOT_IN_MOTION, tone: 'refused' }] };
  if (in3d?.kind !== 'moved') return picture;
  if (isAsNamed) return { ...picture, notes: [{ words: `As ${contactNamer(run)} named it` }] };
  return { ...picture, frame: in3d.linedUp, notes: [{ words: `Lined up by the 3D, ${in3d.away}` }] };
}
function cameraPicture(run: Run, shot: number): Stage {
  const camera = run.cameras.get(shot)?.event;
  if (!camera || camera.frame === null) return nothingFor(run, 'camera', shot, plainReason(camera?.why, CAMERA_WORDS));
  if (!camera.accepted) {
    return { kind: 'picture', of: 'missed', shot, frame: camera.markings?.length ? camera.markings_frame ?? camera.frame : camera.frame, playsFrom: null, title: `No camera for shot ${shot + 1}`,
      notes: [{ words: plainReason(camera.why, CAMERA_WORDS) }, ...(camera.markings?.length ? [{ words: `Orange: ${camera.markings.length === 1 ? 'the only marking' : 'all'} the model saw` }] : [])] };
  }
  const framesAway = camera.frame - (run.contacts.get(shot)?.frame ?? camera.frame);
  return {
    kind: 'picture', of: 'camera', shot, frame: camera.frame, playsFrom: null, title: `Camera of shot ${shot + 1}, solved`,
    notes: framesAway ? [{ words: `${Math.abs(framesAway)} frames ${framesAway > 0 ? 'after' : 'before'} contact` }] : [],
  };
}
// Whether a solved camera's run says which markings were found.
export const hasMarkings = (run: Run, shot: number) => Boolean(run.cameras.get(shot)?.event.accepted && run.cameras.get(shot)?.event.markings?.length);
// Returns the picture that the markings were found in, which can be another one than that of the contact.
function linesPicture(run: Run, shot: number): Stage {
  const event = run.cameras.get(shot)?.event;
  const frame = event?.markings_frame ?? event?.frame;
  if (!event || frame == null) return nothingFor(run, 'camera', shot);
  const secondsAway = (frame - (event.frame ?? frame)) / framesPerSecond(run);
  return {
    kind: 'picture', of: 'camera', shot, frame, playsFrom: null, isLinesOnly: true, title: `Pitch markings in shot ${shot + 1}`,
    notes: [
      { words: event.markings_on_paint ? 'Each confirmed on the paint' : 'What the model saw, not confirmed' },
      ...(secondsAway ? [{ words: `${Math.abs(secondsAway).toFixed(1)} s ${secondsAway > 0 ? 'after' : 'before'} contact, the camera followed from here` }] : []),
    ],
  };
}
function jointsPicture(run: Run, shot: number): Stage {
  const joints = run.joints.get(shot) ?? {};
  const contactFrame = run.contacts.get(shot)?.frame;
  const frame = contactFrame != null && joints[contactFrame] ? contactFrame : Number(Object.keys(joints).find((name) => joints[name]) ?? NaN);
  if (!run.jointsFound.get(shot) || Number.isNaN(frame)) return nothingFor(run, 'joints', shot);
  return { kind: 'picture', of: 'joints', shot, frame, playsFrom: null, title: `Joints in shot ${shot + 1}`, notes: [jointsInBody(run, shot)].filter(isTruthy).map(({ label, isUsed }) => ({ words: label, ...(!isUsed && { tone: 'refused' as const }) })) };
}
const BEFORE_FLIGHT = 0.3; // seconds
// Returns the ball in one view: from just before contact along its flight, or the contact picture where it was not found.
function ballPicture(run: Run, shot: number, { isAtContact }: StageAim): Stage | null {
  const ballView = run.ball?.views.find((candidate) => candidate.shot === shot);
  if (ballView?.frame == null) return null;
  const picture = { kind: 'picture', of: 'ball', shot, frame: ballView.frame, playsFrom: null } as const;
  if (!ballView.at_contact) return { ...picture, title: `Ball not found in shot ${shot + 1}`, notes: ballView.why ? [{ words: capitalised(ballView.why) }] : [] };
  const title = `Ball in shot ${shot + 1}`;
  if (isAtContact) return { ...picture, title, notes: [{ words: 'Contact' }] };
  return {
    ...picture, title, notes: [{ words: 'A quarter of real speed' }],
    frame: ballView.flight.at(-1)?.frame ?? ballView.frame, playsFrom: ballView.frame - Math.round(BEFORE_FLIGHT * framesPerSecond(run)),
  };
}

// Returns the stage for a step that has nothing to show, and why: the shot's own reason, or the step's.
function nothingFor(run: Run, step: StepName, shot: number | null = null, reason = ''): Stage {
  const pick = shot === null ? undefined : run.picks.get(shot);
  const late = shot === null ? undefined : run.late.get(shot);
  const { look, words } = stateOf(run, step);
  const isDecided = look === 'done' || look === 'failed';
  const why = pick && !pick.picked ? `This shot was not picked: ${droppedWords(pick)}` : reason
    || (late !== undefined ? lateWords(late) : '')
    || whyNoResult(run, step)
    || (shot !== null && isDecided ? whereShotStopped(run, shot) : words);
  return { kind: 'nothing', shot, title: `${STEP_BOXES[step].title}${shot === null ? '' : ` of shot ${shot + 1}`}: ${isDecided || look === '' && run.done ? 'none' : 'not yet'}`, why };
}
// Returns the step at which a shot's way ended, and why.
function whereShotStopped(run: Run, shot: number): string {
  const { steps } = trackOf(run, shot);
  const stoppedAt = steps.findIndex(({ look }) => look === 'stopped');
  return stoppedAt < 0 ? 'This shot did not get that far' : `It stopped at \u201c${TRACK_NAMES[stoppedAt] ?? ''}\u201d: ${steps[stoppedAt]?.words ?? ''}`;
}
function whyNoResult(run: Run, step: StepName): string {
  if (step === 'body3d' && run.body && !run.body.joints) return checkReason(run.body);
  if (step === 'body3d_seq' && run.motion && !run.motion.joints) return checkReason(run.motion);
  if (step === 'ball' && run.ball && !run.ball.contact) return whyNoBall(run.ball);
  return step === 'whole' && isWholeRefused(run) ? 'The checks refused it. The kick stays as it was' : '';
}
