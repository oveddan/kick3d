// Takes in the events of a run, one after another. The event format is in app/explorer/README.md.
import { pack } from '../geometry.js';
import type {
  BodyEvent, BodyTrackEvent, CameraEvent, DefinitionsEvent, DoneEvent, ErrorEvent, JointsEvent, LiveEvent, MotionEvent
} from './live_events.js';
import { withoutUnsureJoints } from './kicker_found.js';
import { byWorkflows, frameCount, hasBegun, isDone, markSize } from './run_facts.js';
import type { Run, RunEvent, WholeMove } from './run_model.js';
import { copyOfRun, withToes } from './run_model.js';
import type { ExplainedStep, StepName } from './step_table.js';
import { HOME_STEP, isStepName, STEPS, stepTitle } from './step_table.js';
import { motionWithToes, solverSide } from './solver_sides.js';
import { stateOf } from './step_words.js';
import type { WholeEvent } from './whole_events.js';
import { failedCall, roboflowRefusal } from './wording.js';

const AFTER_CONTACT: readonly StepName[] = ['camera', 'joints', 'body3d', 'body3d_seq', 'ball'];
const isOfWhole = (event: RunEvent): event is WholeEvent => event.step.startsWith('whole_');

// Returns the run after one more event, which came at this time of the page's own clock.
export function applyEvent(run: Run, event: RunEvent, now: number): Run {
  const next = copyOfRun(run);
  if (isOfWhole(event)) { applyWhole(next, event, now); return next; }
  if (typeof event.t === 'number' && next.clockStart !== null) noteTimes(next, event, event.t, now);
  if ('provisional' in event && event.provisional && event.step !== 'body3d') next.isEarly = true;
  noteWhereAndFailures(next, event);
  apply(next, event, now);
  return next;
}

function noteWhere(run: Run, step: ExplainedStep, name: string, where: string): void {
  run.ranWhere.set(step, new Map(run.ranWhere.get(step)).set(name, where));
}
function noteFailure(run: Run, step: StepName, shot: number | null, why: string): void {
  run.failures.set(step, [...run.failures.get(step) ?? [], { shot, why: roboflowRefusal(why) ?? why }]);
}
function noteWhereAndFailures(run: Run, event: LiveEvent): void {
  const homeStep = HOME_STEP[event.step] ?? (isStepName(event.step) ? event.step : null);
  const where = event.where ?? (event.step === 'body3d_solved' ? 'This laptop, local code' : ''); // before it was a Workflow
  if (where && homeStep) {
    noteWhere(run, homeStep, event.workflow ?? '', where);
    for (const [name, where] of Object.entries(event.parts ?? {})) noteWhere(run, homeStep, name, where);
  }
  const why = 'why' in event ? [event.why].flat()[0] : null;
  // without the solver's body the run still has its motion: that is no failure of the run
  if (!homeStep || homeStep === 'scene' || event.step === 'body_solver_failed' || typeof why !== 'string') return;
  const failure = failedCall(why);
  if (failure !== null) noteFailure(run, homeStep, 'shot' in event ? event.shot : null, failure);
}

function noteTimes(run: Run, event: LiveEvent, time: number, now: number): void {
  // after a reload old events come in a burst: the latest one sets the clock
  run.clockStart = Math.min(run.clockStart ?? Infinity, now - time);
  run.lastAt[event.step] = time;
  const { startedAt, lastAt } = run;
  // a shot is looked at as soon as it is cut; its contact, then its camera, follow without waiting for the other shots
  if (event.step === 'cuts') { startedAt.cuts ??= 0; startedAt.pick ??= time; }
  if (event.step === 'pick' && event.picked) startedAt.contact ??= time;
  if (event.step === 'contact' || event.step === 'rough_contact') startedAt.contact ??= lastAt.cuts ?? time; // the contacts did not wait for the labels
  if (event.step === 'contact' && event.frame !== null) startedAt.camera ??= time;
  if (event.step === 'camera' && event.accepted && byWorkflows(run)) startedAt.joints ??= time; // these joints come without their own seconds
  if ((event.step === 'joints' || event.step === 'body3d' || event.step === 'body3d_seq' || event.step === 'body3d_solved' || event.step === 'ball') && event.seconds != null) {
    startedAt[event.step] = Math.min(startedAt[event.step] ?? Infinity, time - event.seconds);
  }
  if (event.time_unsure) run.untimed.add(event.step);
  if (event.step === 'contact' && event.frame !== null) run.firstSeen = { contact: time, ...run.firstSeen };
  if (event.step === 'body3d' && (event.verdict === undefined || event.joints)) run.firstSeen = { body3d: time, ...run.firstSeen };
}

// One case for each kind of event. To add a step, add its type to live_events.ts and a case here.
function apply(run: Run, event: LiveEvent, now: number): void {
  switch (event.step) {
    case 'settings': run.settings = event; break;
    case 'call': run.calls.set(event.id, event); break;
    case 'upload': run.transfer = { name: 'Upload', percent: event.percent }; break;
    case 'download': run.transfer = { name: 'Download', percent: event.percent }; break;
    case 'video': run.video = event; break;
    case 'started':
      run.clockStart = now;
      run.mode = event.mode;
      run.timing = event.timing ?? null;
      run.recorded = event.recorded ?? null;
      break;
    case 'cuts': {
      if (event.shots) run.shots = event.shots;
      const end = run.shots.at(-1)?.[1] ?? 0;
      run.cutsDone = event.partial === false || (event.partial !== true && end >= frameCount(run) - 5);
      break;
    }
    case 'sheet': run.sheets.add(event.shot); break;
    case 'rough_contact': run.roughContacts.set(event.shot, event); break;
    case 'late': run.late.set(event.shot, event.why ?? ''); break;
    case 'pick': run.picks.set(event.shot, event); break;
    case 'contact':
      if (!run.picks.has(event.shot)) run.isEarly = true; // the shots do not wait for the labels
      if (run.contacts.has(event.shot) && run.contacts.get(event.shot)?.frame !== event.frame) forgetView(run, event.shot);
      run.contacts.set(event.shot, event);
      break;
    case 'camera': applyCamera(run, event, now); break;
    case 'joints': applyJoints(run, event); break;
    case 'body3d': applyBody(run, event); break;
    case 'body3d_seq_started': run.motionRuns = true; break;
    case 'body3d_seq': run.solved = null; run.whyNotSolved = null; applyMotion(run, event); break;
    case 'body3d_solved': run.solved = event; run.whyNotSolved = null; applyMotion(run, solverSide(event, false)); break;
    case 'body_solver_failed': if (!run.solved) run.whyNotSolved = [event.why].flat()[0] ?? ''; break;
    case 'ball':
      if (event.provisional && !event.contact && run.ball?.contact) break; // what is on show stays until there is better
      // runs stored before `use` asked for a good verdict
      run.ball = event.launch?.use && event.verdict !== 'good' ? { ...event, launch: { ...event.launch, use: false } } : event;
      break;
    case 'scene': run.hasScene = event.scene !== null; break; // the whole scene in one file
    case 'definitions': applyDefinitions(run, event); break;
    case 'following': noteFailure(run, 'body3d_seq', event.shot, event.failed); break; // these pictures feed the 3D motion
    case 'done': applyDone(run, event); break;
    case 'error': applyError(run, event); break;
    case 'end':
      run.stoppedAt = run.clockStart === null ? 0 : now - run.clockStart;
      run.over = true;
      break;
  }
}

// The contact of a shot was changed: what came from the old one goes, until the run has made it again.
function forgetView(run: Run, shot: number): void {
  for (const ofEachShot of [run.cameras, run.joints, run.jointsFound, run.crops, run.tracks]) ofEachShot.delete(shot);
  for (const step of AFTER_CONTACT) {
    const others = (run.failures.get(step) ?? []).filter((failure) => failure.shot !== shot);
    if (others.length) run.failures.set(step, others); else run.failures.delete(step);
  }
  if (run.lastTrack === shot) run.lastTrack = null;
  const isIn = (views: readonly { readonly shot: number }[] | undefined) => views?.some((view) => view.shot === shot) ?? false;
  if (!isIn(run.body?.views) && !isIn(run.motion?.views)) return;
  run.body = null;
  run.motion = null;
  run.solved = null;
  run.whyNotSolved = null;
  run.ball = null;
  run.hasScene = false;
}
function applyCamera(run: Run, event: CameraEvent, now: number): void {
  const numbers = event.accepted && event.camera ? pack(event.camera) : null;
  run.cameras.set(event.shot, { event, numbers, cameAt: run.stored ? 0 : now });
}
function applyJoints(run: Run, sent: JointsEvent): void {
  const event = withoutUnsureJoints(sent);
  if (event.pose_name) run.poseNames.add(event.pose_name);
  const ofFrames = event.frames ?? (event.frame != null && event.xy ? { [event.frame]: withToes(event.xy, event.left_toe, event.right_toe) } : {});
  run.joints.set(event.shot, { ...run.joints.get(event.shot), ...ofFrames });
  if (!run.cameras.has(event.shot)) run.areJointsFirst = true;
  run.jointsFound.set(event.shot, Boolean(event.frames ?? event.xy));
  // a Workflow run gives no crop: its close-up goes by the joints
  const crop = event.crop ?? (byWorkflows(run) && event.xy ? [0, 0, ...markSize(run)] as const : null);
  if (crop) run.crops.set(event.shot, crop);
}
function applyBody(run: Run, event: BodyEvent | BodyTrackEvent): void {
  if (event.verdict === undefined) {
    if (!event.frames.length) return;
    run.tracks.set(event.shot, { t: event.frames, xyz: event.xyz, ball: event.ball ? { t: event.frames, xyz: event.ball } : null });
    run.lastTrack = event.shot;
    return;
  }
  if (event.provisional && !event.joints && run.body?.joints) return;
  run.body = { ...event, joints: event.joints && withToes(event.joints, event.left_toe, event.right_toe) };
  for (const bodyView of event.views ?? []) { // the person and the sides the views agreed on
    if (!bodyView.used || !bodyView.xy || bodyView.frame == null) continue;
    const joints = withToes(bodyView.xy, bodyView.left_toe, bodyView.right_toe);
    run.joints.set(bodyView.shot, { ...run.joints.get(bodyView.shot), [bodyView.frame]: joints });
  }
}
function applyMotion(run: Run, event: MotionEvent): void {
  run.motionRuns = false;
  if (event.provisional && !event.joints && run.motion?.joints) return;
  run.motion = motionWithToes(event);
}
// The Workflows that the run's other events do not name go to the step they belong to.
function applyDefinitions(run: Run, event: DefinitionsEvent): void {
  run.definitions = event.steps;
  for (const [name, { where }] of Object.entries(event.steps)) {
    if (![...run.ranWhere.values()].some((names) => names.has(name))) noteWhere(run, HOME_STEP[name] ?? 'ball', name, where);
  }
}

const runningSteps = (run: Run) => (run.ranWhere.size ? STEPS.filter((step) => step !== 'video' && !isDone(run, step) && hasBegun(run, step)) : []);
const failedAt = (steps: readonly StepName[], why: string) => (steps.length
  ? `Failed at \u201c${steps.map(stepTitle).join('\u201d, \u201c')}\u201d: ${why}` : `Failed before the first step: ${why}`);
function applyDone(run: Run, event: DoneEvent): void {
  const steps = runningSteps(run);
  const error = event.error && (roboflowRefusal(event.error) ?? event.error);
  run.done = event;
  for (const shot of event.late_shots ?? []) if (!run.late.has(shot)) run.late.set(shot, '');
  if (error) { run.problem = byWorkflows(run) ? failedAt(steps, error) : `The run failed: ${error}`; return; }
  if (!byWorkflows(run)) return;
  // the run went on to its end, but a step gave nothing because its calls failed
  const broken = STEPS.find((step) => run.failures.has(step) && stateOf(run, step).look === 'failed');
  if (broken) run.problem = failedAt([broken], run.failures.get(broken)?.[0]?.why ?? '');
}
function applyError(run: Run, event: ErrorEvent): void {
  const message = roboflowRefusal(event.message) ?? event.message;
  if (message === 'No stored run of this name') run.problem = `${message}. To open one: ?run=NAME, with the name of a folder in app/explorer/runs`;
  else if (!run.video && run.wantedMode === 'live-workflows') run.problem = `Failed at \u201cVideo\u201d: ${message}`;
  else if (!byWorkflows(run) || message === 'Stopped') run.problem = message;
  else if (!run.done?.error) run.problem = failedAt(runningSteps(run), message);
}

// An event comes when its work is over. Without its seconds, that work began at the earliest when the event before it came.
function noteRoboflowTime(whole: WholeMove, { where = '', seconds, step }: WholeEvent, time: number): void {
  if (!/^Roboflow/.test(where) || step === 'whole_done' || step === 'whole_refused') return;
  whole.atRoboflow = whole.atRoboflow ? { ...whole.atRoboflow, end: time } : { start: seconds == null ? whole.latestAt : time - seconds, end: time, isStartInferred: seconds == null };
}

// Notes that a scene's file is there, or there anew. The page loads it, and shows the one before it until then.
function noteScene(whole: WholeMove, address: string | null): void {
  whole.address = address;
  whole.sceneCount += 1;
}

// ---- the whole move: its events are in pipeline/whole_move/README.md

function applyWhole(run: Run, event: WholeEvent, now: number): void {
  const time = event.run_t ?? (run.done?.seconds ?? 0) + (event.t ?? 0);
  if (run.clockStart !== null) run.clockStart = Math.min(run.clockStart, now - time);
  run.whole ??= {
    latest: event, since: time, latestAt: time, atRoboflow: null, span: null, views: [], cameras: new Set(), scorerIn: new Set(), passerIn: new Set(), ball: new Map(),
    touches: [], passer: null, bodies: new Map(), keeper: null, places: new Map(), end: null, endedAt: 0, hasBodySolver: false, isMadeAfterwards: false, address: null, sceneCount: 0, scene: null, loadedCount: 0,
  };
  const { whole } = run;
  if (!whole.end) noteRoboflowTime(whole, event, time); // what comes after its end, a late goalkeeper, is not part of its time
  whole.latest = event;
  whole.latestAt = time;
  if (event.where) whole.places.set(event.where, new Set([...whole.places.get(event.where) ?? [], ...[event.workflow ?? []].flat()]));
  switch (event.step) {
    case 'whole_start':
      whole.views = event.shots ?? [];
      whole.span = event.window ?? null;
      whole.hasBodySolver = event.body_solver === true;
      whole.isMadeAfterwards = event.made_afterwards === true;
      break;
    case 'whole_cameras': if (event.shot !== undefined) whole.cameras.add(event.shot); break;
    case 'whole_scorer': if (event.shot !== undefined) whole.scorerIn.add(event.shot); break;
    case 'whole_passer_track': if (event.shot !== undefined) whole.passerIn.add(event.shot); break;
    case 'whole_clocks': whole.views = event.used ?? whole.views; break;
    case 'whole_ball': for (const { time: ballTime, place } of event.points ?? []) whole.ball.set(ballTime, place); break;
    case 'whole_touches': whole.touches = event.touches ?? []; break;
    case 'whole_passer': whole.passer = event; break;
    case 'whole_bodies': if (event.role) whole.bodies.set(event.role, event); break;
    case 'whole_keeper':
      whole.keeper = event;
      if (event.state === 'shown') noteScene(whole, event.address ?? whole.address);
      break;
    case 'whole_scene': noteScene(whole, event.address ?? null); break;
    case 'whole_done':
    case 'whole_refused':
      if (whole.end?.step === 'whole_done' && event.step === 'whole_refused') break; // what was finished stays: only something after it broke off
      if (whole.end?.step !== 'whole_done') whole.endedAt = time; // it ends a second time when the goalkeeper came late
      whole.end = event;
      break;
  }
}
