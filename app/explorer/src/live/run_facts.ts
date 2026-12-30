// Questions about a run, answered from what its events have said. Nothing here changes anything.
import type { Box, BodyEvent, CameraEvent, ContactEvent, MotionEvent } from './live_events.js';
import type { Run } from './run_model.js';
import type { ExplainedStep, StepName } from './step_table.js';
import { STEPS } from './step_table.js';
import { KICKER_NOT_FOUND } from './kicker_found.js';
import { inPlainWords, LEFT_OUT_WORDS } from './wording.js';
import { present } from '../show/type_helpers.js';

const byShot = (first: { readonly shot: number }, second: { readonly shot: number }) => first.shot - second.shot;

// Whether the label dropped this shot.
export const isDropped = (run: Run, shot: number) => run.picks.get(shot)?.picked === false;
// Returns the shots that the label kept, in order.
export const kickShots = (run: Run) => [...run.picks.values()].filter((pick) => pick.picked).map((pick) => pick.shot).sort((first, second) => first - second);
export const frameCount = (run: Run) => run.video?.frames ?? (run.shots.length ? present(run.shots.at(-1))[1] + 1 : 1);
export const framesPerSecond = (run: Run) => run.video?.fps ?? 50;
// Returns how long a shot is, in seconds.
export function shotSeconds(run: Run, shot: number): number {
  const [firstFrame, lastFrame] = run.shots[shot] ?? [0, -1];
  return (lastFrame + 1 - firstFrame) / framesPerSecond(run);
}
// Returns where the video is read from; null until its size and frame rate are known.
export const videoSource = (run: Run): string | null => run.video && (run.localVideo ?? run.video.url);
// Returns the size of the video's picture.
export const videoSize = (run: Run): readonly [width: number, height: number] => run.video?.size ?? [1920, 1080];
// Returns the size of the picture that the run's joints and boxes are given in: the Workflows look at every video as 1920 x 1080.
export const markSize = (run: Run): readonly [width: number, height: number] => (byWorkflows(run) ? [1920, 1080] : videoSize(run));
// Returns the kicker's box at the contact of a shot, in pixels of the marks. The Workflows give it in thousandths of the picture.
export function kickerBox(run: Run, shot: number): Box | null {
  const contact = run.contacts.get(shot);
  if (!contact?.kicker_box) return contact?.box ?? null;
  const [width, height] = markSize(run);
  const [top, left, bottom, right] = contact.kicker_box;
  return [left * width / 1000, top * height / 1000, right * width / 1000, bottom * height / 1000];
}
// Returns the shots that are worked on: the picked ones, and in a run that does not wait for the labels also those without one.
export const shotsWorkedOn = (run: Run) => (run.isEarly ? run.shots.map((_, shot) => shot).filter((shot) => !isDropped(run, shot)) : kickShots(run));
export const hasFinalBody = (run: Run) => run.body !== null && !run.body.provisional;
export const hasFinalMotion = (run: Run) => run.motion !== null && !run.motion.provisional;
// Returns the cameras that were accepted, by shot.
export const solvedCameras = (run: Run): CameraEvent[] => [...run.cameras.values()]
  .filter((camera) => camera.event.accepted && !isDropped(run, camera.event.shot)).map((camera) => camera.event).sort(byShot);
// Returns the contacts that have a frame, by shot.
export const foundContacts = (run: Run): (ContactEvent & { readonly frame: number })[] => [...run.contacts.values()]
  .flatMap((contact) => (contact.frame !== null && !isDropped(run, contact.shot) ? [{ ...contact, frame: contact.frame }] : [])).sort(byShot);
const shotsForJoints = (run: Run) => (run.areJointsFirst ? foundContacts(run) : solvedCameras(run)).map(({ shot }) => shot);

type CountedStep = 'pick' | 'contact' | 'camera' | 'joints';
const isCounted = (step: StepName): step is CountedStep => step === 'pick' || step === 'contact' || step === 'camera' || step === 'joints';
// Returns the shots that a step has to answer: what it counts, and what it waits for before it is done.
function shotsFor(run: Run, step: CountedStep): readonly number[] {
  switch (step) {
    case 'pick': return run.shots.map((_, shot) => shot);
    case 'contact': return shotsWorkedOn(run);
    case 'camera': return foundContacts(run).map(({ shot }) => shot); // only a shot with a contact picture gets one
    case 'joints': return shotsForJoints(run);
  }
}
const answersOf = (run: Run, step: CountedStep): ReadonlyMap<number, unknown> => (
  { pick: run.picks, contact: run.contacts, camera: run.cameras, joints: run.jointsFound }[step]
);
const areAnswered = (run: Run, step: CountedStep) => shotsFor(run, step).every((shot) => answersOf(run, step).has(shot) || run.late.has(shot));

// Whether pipeline/workflows_run/run.py makes this run, or made it.
export const byWorkflows = (run: Run) => run.mode === 'live-workflows'
  || [...run.ranWhere.values()].some((names) => [...names.values()].some((where) => where.startsWith('workflow, ')));

// Whether the body solver has answered: with a body, or with why there is none.
export const hasSolverSaid = (run: Run) => run.solved !== null || run.whyNotSolved !== null;
// Whether a step has given its last result.
export function isDone(run: Run, step: StepName): boolean {
  switch (step) {
    case 'video': return run.video !== null;
    case 'cuts': return run.cutsDone || (run.done !== null && run.shots.length > 0);
    case 'pick': return isDone(run, 'cuts') && areAnswered(run, 'pick');
    case 'contact': return hasFinalBody(run) || (isDone(run, 'pick') && areAnswered(run, 'contact'));
    case 'camera': return hasFinalBody(run) || (isDone(run, 'contact') && areAnswered(run, 'camera'));
    case 'joints': return run.jointsFound.size > 0 && (hasFinalBody(run) || (isDone(run, 'camera') && areAnswered(run, 'joints')));
    case 'body3d': return hasFinalBody(run) || (run.done !== null && (run.body !== null || run.tracks.size > 0));
    case 'body3d_seq': return hasFinalMotion(run) || (run.done !== null && run.motion !== null);
    case 'ball': return run.ball !== null && (!run.ball.provisional || run.done !== null);
    case 'body3d_solved': return hasSolverSaid(run);
    case 'whole': return run.whole !== null && (run.whole.end !== null || run.over);
  }
}
// Whether a step has something to work on.
export function hasBegun(run: Run, step: StepName): boolean {
  switch (step) {
    case 'video': return run.transfer !== null || run.localVideo !== null;
    case 'cuts': return run.clockStart !== null;
    case 'pick': return run.shots.length > 0;
    case 'contact': return shotsWorkedOn(run).length > 0 || run.roughContacts.size > 0;
    case 'camera': return foundContacts(run).length > 0;
    case 'joints': return shotsForJoints(run).length > 0;
    case 'body3d': return run.body !== null || (isDone(run, 'joints') && isDone(run, 'camera'));
    case 'body3d_seq': return run.motionRuns || run.motion !== null;
    case 'ball': return run.motion !== null;
    case 'body3d_solved': return hasSolverSaid(run); // nothing says that it has begun
    case 'whole': return run.whole !== null;
  }
}
// Whether the kick's own part of the run is over.
export const isKickOver = (run: Run) => run.stored || run.over || run.done !== null || run.problem !== null;
// Whether all of it is over: the whole move runs beside the kick, and goes on after "done".
export const isRunOver = (run: Run) => isKickOver(run) && (run.stored || run.over || run.problem !== null || !run.whole || run.whole.end !== null);
export const isWholeRefused = (run: Run) => run.whole?.end?.step === 'whole_refused';

// Returns the steps that run now, from the events alone.
export function stepsRunning(run: Run): ExplainedStep[] {
  if (isRunOver(run)) return [];
  if (isKickOver(run)) return ['whole']; // it goes on after the kick is done
  if (!run.video || run.clockStart === null) return ['video'];
  const running: ExplainedStep[] = STEPS.filter((step) => step !== 'video' && hasBegun(run, step) && !isDone(run, step));
  return !running.length && run.ball && !run.hasScene && byWorkflows(run) ? ['scene'] : running;
}
// Returns when what a step waited for had come, in seconds of the run.
export function startOf(run: Run, step: ExplainedStep): number | null {
  const { startedAt, lastAt } = run;
  switch (step) {
    case 'video': return null;
    case 'cuts': return 0;
    case 'body3d': return startedAt.body3d ?? Math.max(lastAt.contact ?? 0, lastAt.camera ?? 0, lastAt.joints ?? 0);
    case 'body3d_seq': return startedAt.body3d_seq ?? lastAt.body3d_seq_started ?? 0;
    case 'ball': return startedAt.ball ?? lastAt.body3d_seq ?? 0;
    case 'scene': return lastAt.ball ?? 0;
    case 'whole': return run.whole?.since ?? 0;
    default: return startedAt[step] ?? 0;
  }
}

export interface Count { readonly good: number; readonly answered: number; readonly of: number }
// Returns how many shots a step has answered, and how many of them well; null for a step that is not counted by shots.
export function countOf(run: Run, step: StepName): Count | null {
  if (!isCounted(step)) return null;
  const shots = shotsFor(run, step);
  const answers = answersOf(run, step);
  return { good: goodShots(run, step).length, answered: shots.filter((shot) => answers.has(shot)).length, of: shots.length };
}
function goodShots(run: Run, step: CountedStep): readonly unknown[] {
  switch (step) {
    case 'pick': return kickShots(run);
    case 'contact': return foundContacts(run);
    case 'camera': return solvedCameras(run);
    case 'joints': return shotsForJoints(run).filter((shot) => run.jointsFound.get(shot));
  }
}

// Returns the seconds of the kick's part: they stand still once it is done, whatever the whole move still does.
export function kickSeconds(run: Run, now: number): number {
  if (run.done) return run.done.seconds ?? run.done.t ?? 0;
  if (run.clockStart === null) return 0;
  return run.over ? run.stoppedAt : now - run.clockStart;
}
// Returns the seconds the whole move has taken so far, or took; null where there is none, or it was made after the run.
export function wholeSeconds(run: Run, now: number): number | null {
  if (!run.whole || run.whole.isMadeAfterwards || run.clockStart === null) return null;
  const until = run.whole.end ? run.whole.endedAt : run.over ? run.stoppedAt : now - run.clockStart;
  return Math.max(0, until - run.whole.since);
}

// Returns the newest 3D there is: the motion, before it the body at contact.
export const newest3d = (run: Run): MotionEvent | BodyEvent | null => (run.motion?.joints ? run.motion : run.body?.joints ? run.body : null);

// Returns the place in a motion of the instant nearest to the contact.
export const momentOfContact = ({ times }: MotionEvent) => times.reduce((best, time, index) => (Math.abs(time) < Math.abs(times[best] ?? Infinity) ? index : best), 0);
const [LEFT_HIP, RIGHT_HIP] = [11, 12];
// Returns how high the middle of the kicker's hips is above the grass at contact, in meters, from the newest 3D of the kick; null where a hip is missing.
export function hipHeightAtContact({ motion, body }: Run): number | null {
  const joints = motion?.joints ? motion.joints[momentOfContact(motion)] : body?.verdict === 'refused' ? null : body?.joints;
  const [left, right] = [joints?.[LEFT_HIP], joints?.[RIGHT_HIP]];
  return left && right ? (left[2] + right[2]) / 2 : null;
}

export interface ViewsUsed {
  readonly used: number;
  readonly leftOut: readonly { readonly shot: number; readonly why: string }[]; // solved cameras only
}
// Returns how many cameras a 3D result, by default the newest, is made from, and which solved ones it leaves out.
export function viewsUsed(run: Run, latest: MotionEvent | BodyEvent | null = newest3d(run)): ViewsUsed | null {
  if (!latest) return null;
  const views: readonly { readonly shot: number; readonly used: boolean; readonly why?: string | null }[] = latest.views ?? [];
  const leftOut = solvedCameras(run).flatMap(({ shot }) => {
    const itsView = views.find((candidate) => candidate.shot === shot);
    if (itsView?.used || (!itsView && (latest.provisional || run.late.has(shot)))) return []; // not looked at yet, or not at all
    const isKickerMissing = run.jointsFound.get(shot) === false || !itsView?.why;
    return [{ shot, why: isKickerMissing ? KICKER_NOT_FOUND : inPlainWords(itsView.why, LEFT_OUT_WORDS) }];
  });
  return { used: views.filter((candidate) => candidate.used).length, leftOut };
}
