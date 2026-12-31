// The live page: events in, picture out. The event format is in app/explorer/README.md, its types in
// live/live_events.ts. Events with an unknown "step" are ignored.
//
// This is one file because the page server hands out live.js and the modules under show/, and no other
// names. The files in live/ hold only types, which the browser never loads.
import {
  at, depthOf, line, pack, projectIn, scene as drawOldScene, skeleton,
} from './geometry.js';
import type { Bone } from './geometry.js';
import type {
  BallEvent, BallPoint, BodyEvent, BodyJoints, BodyTrackEvent, Box, CameraEvent, ContactEvent, CutsEvent,
  DefinitionsEvent, DoneEvent, ErrorEvent, JointsEvent, Launch, LiveEvent, MotionEvent, MotionView, PickEvent,
  PictureJoints, RoughContactEvent, ServerConfig, Shot, SolvedMotionEvent, VideoEvent,
} from './live/live_events.js';
import { KICKER_NOT_FOUND, withoutUnsureJoints } from './live/kicker_found.js';
import type {
  BallBeforePass, BallToGoal, CheckedPart, FormatPlayer, FormatScene, KeeperQuality, ScenePlayer, SceneQuality, StoredScene,
} from './live/stored_scene.js';
import type {
  WholeBodiesEvent, WholeEndEvent, WholeEvent, WholePasserEvent, WholeSceneEvent, WholeTouch,
} from './live/whole_events.js';
import { drawingOn, element } from './show/page_parts.js';
import { jointsPlacedFromBall, placedJointsIn, WEAK_OPACITY } from './show/placed_from_ball.js';
import type { Camera, GroundPlace, NumberList, Pixel, Place } from './show/space.js';
import { eachAxis, placeFrom } from './show/space.js';
import { entriesOf, isTruthy, present } from './show/type_helpers.js';

// ---- the page's elements

// Returns the element of live.html with this id, which has to be of this kind.
function byId<Kind extends HTMLElement>(id: string, kind: new () => Kind): Kind {
  const found = document.getElementById(id);
  if (!(found instanceof kind)) throw new Error(`The page has no such element: "${id}"`);
  return found;
}
const block = (id: string) => byId(id, HTMLElement);
const button = (id: string) => byId(id, HTMLButtonElement);
const input = (id: string) => byId(id, HTMLInputElement);

const page = {
  graph: block('graph'), map: byId('map', HTMLCanvasElement), mapLabel: block('maplabel'), cameras: block('cameras'), clock: block('clock'), storedNote: block('stored'), legend: block('legend'), cards: block('cards'),
  stage: block('stage'), frame: block('frame'), flash: block('flash'), tiles: block('kicks'), main: block('main'), say: block('say'),
  dropForm: byId('drop', HTMLFormElement), source: input('source'), cancel: button('cancel'),
  mode: byId('mode', HTMLSelectElement), pose: byId('pose', HTMLSelectElement),
  bodyCanvas: byId('three', HTMLCanvasElement), bodyLabel: block('three-label'), facts: block('verdict3d'), onlyBody: button('only3d'), solver: block('solver'), showBefore: button('unsolved'), showAfter: button('solved'), solverKey: block('solverkey'), solverVerdict: block('solververdict'),
  motionBar: block('seqbar'), motionPlay: button('playseq'), motionTime: input('scrub'), motionWhen: block('when'), motionMarks: block('seqmarks'),
  blocks: block('blocks'), scan: block('scan'), playhead: block('playhead'), error: block('error'), newVideo: button('new'),
  scene: block('scene'), sceneSays: block('scenesays'), sceneKey: block('scenekey'), sceneLooks: block('looks'), sceneNote: block('scenenote'),
  scenePlay: button('playscene'), sceneTime: input('scenetime'), sceneWhen: block('scenewhen'), sceneSpeeds: block('speeds'),
  sceneEvents: block('events'), sceneSpans: block('spans'),
};
const video = byId('video', HTMLVideoElement);
const videoDrawing = byId('draw', HTMLCanvasElement);
const onVideo = drawingOn(videoDrawing);

// Casts, here and at the other places where JSON comes in: the types say what the server sends.
const { pitch: PITCH, bones: PROJECT_BONES } = await (await fetch('data.json')).json() as {
  readonly pitch: readonly (readonly Place[])[]; readonly bones: readonly Bone[];
};
const CONFIG = await (await fetch('api/config')).json() as ServerConfig;
const CALM = matchMedia('(prefers-reduced-motion: reduce)');
const pageStyle = getComputedStyle(document.documentElement);
const colour = (name: string) => pageStyle.getPropertyValue(`--${name}`).trim();
const PITCH_COLOUR = colour('auto');
const JOINTS_COLOUR = colour('good');
const TRACK_COLOUR = colour('body');
const BODY_COLOUR = colour('solid');
const TRAIL_COLOUR = colour('ball');
const DARK = '#0c0e12';
const LINE_COLOUR = '#dfe5ee';
const GRASS = '#1f5b36';

// 17 and 18 are the toes, where the run has them.
const COCO_BONES: readonly Bone[] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [11, 12], [5, 11], [6, 12], [11, 13], [13, 15], [12, 14], [14, 16], [15, 17], [16, 18],
];
const FACE_JOINTS = 5; // the first joints are the nose, the eyes and the ears

// Returns the joints with the two toes behind them.
const withToes = <Point>(
  joints: readonly (Point | null)[], leftToe: Point | null | undefined, rightToe: Point | null | undefined,
): (Point | null)[] => [...joints, leftToe ?? null, rightToe ?? null];

function bonesFor(joints: PictureJoints): readonly Bone[] {
  if (joints.length >= 17) return COCO_BONES;
  if (joints.length === 12) return COCO_BONES.map(([from, to]): Bone => [from - FACE_JOINTS, to - FACE_JOINTS]);
  return PROJECT_BONES;
}

// ---- small helpers

const nowSeconds = () => performance.now() / 1000;
const capitalised = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
const plural = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;
const byShot = (first: { readonly shot: number }, second: { readonly shot: number }) => first.shot - second.shot;
const upwards = (first: number, second: number) => first - second;
const middleOf = (values: NumberList) => (Math.min(...values) + Math.max(...values)) / 2;
const spanOf = (values: NumberList) => Math.max(...values) - Math.min(...values);
const between = (low: number, value: number, high: number) => Math.max(low, Math.min(high, value));
const mix = <List extends NumberList>(first: List, second: List, share: number): List => (
  eachAxis(first, (value, axis) => value + (present(second[axis]) - value) * share)
);
function setText(target: Element, text: string): void { if (target.textContent !== text) target.textContent = text; }
function setClass(target: Element, className: string): void { if (target.className !== className) target.className = className; }

// ---- what is known so far

const STEPS = ['video', 'cuts', 'pick', 'contact', 'camera', 'joints', 'body3d', 'body3d_seq', 'ball', 'body3d_solved', 'whole'] as const;
type StepName = typeof STEPS[number];
const isStepName = (name: string): name is StepName => (STEPS as readonly string[]).includes(name);

interface SolvedCamera {
  readonly event: CameraEvent;
  readonly numbers: Camera | null; // null: no camera
  readonly cameAt: number; // on the page's own clock
}

interface BodyTrack {
  readonly t: NumberList;
  readonly xyz: BodyTrackEvent['xyz'];
  readonly ball: { readonly t: NumberList; readonly xyz: readonly Place[] } | null;
}

interface Transfer {
  readonly name: 'Upload' | 'Download';
  readonly percent: number;
}

// The whole move, from the pass to the goal, as far as it is there.
interface WholeMove {
  latest: WholeEvent;
  since: number; // seconds of the run's clock
  span: readonly [from: number, to: number] | null; // seconds from the shot
  views: readonly number[];
  readonly cameras: Set<number>;
  readonly scorerIn: Set<number>;
  readonly passerIn: Set<number>;
  readonly ball: Map<number, Place>; // by its time
  touches: readonly WholeTouch[];
  passer: WholePasserEvent | null;
  readonly bodies: Map<string, WholeBodiesEvent>; // by role
  readonly places: Map<string, Set<string>>; // where it ran, and the Workflows there
  end: WholeEndEvent | null;
  endedAt: number;
  scene: PlayedScene | null; // the finished one
  shown: PlayedScene | null; // what the 3D shows: the pieces so far, then the finished scene
}

const freshRun = () => ({
  video: null as VideoEvent | null,
  shots: [] as readonly Shot[],
  cutsDone: false,
  sheets: new Set<number>(), // the shots whose sheet for the label is made
  picks: new Map<number, PickEvent>(),
  roughContacts: new Map<number, RoughContactEvent>(),
  contacts: new Map<number, ContactEvent>(),
  cameras: new Map<number, SolvedCamera>(),
  joints: new Map<number, Record<string, PictureJoints>>(), // of each shot, by the frame number
  jointsFound: new Map<number, boolean>(), // the shots whose joints were asked for
  crops: new Map<number, Box>(),
  tracks: new Map<number, BodyTrack>(),
  lastTrack: null as number | null,
  poseNames: new Set<string>(),
  body: null as BodyEvent | null,
  motion: null as MotionEvent | null, // the one on show: with a solved body it is one side of the switch
  solved: null as SolvedMotionEvent | null,
  whyNotSolved: null as string | null, // the body solver gave no body: its reason, as the run says it
  isBeforeSolver: false, // the switch is on "before"
  motionRuns: false,
  late: new Map<number, string>(), // the shots the run went on without, and why
  areJointsFirst: false, // the joints do not wait for the camera
  isEarly: false, // the shots are worked on before their labels are in
  ball: null as BallEvent | null,
  hasScene: false,
  whole: null as WholeMove | null, // what follows the live run, where the server makes it
  transfer: null as Transfer | null,
  clockStart: null as number | null, // on the page's own clock
  startedAt: {} as Partial<Record<StepName, number>>,
  lastAt: {} as Partial<Record<string, number>>,
  untimed: new Set<string>(),
  timing: null as string | null,
  ranWhere: new Map<ExplainedStep, Map<string, string>>(), // the Workflows of each step, and where they ran
  failures: new Map<StepName, { shot: number | null; why: string }[]>(),
  done: null as DoneEvent | null,
  over: false,
  stoppedAt: 0,
  failed: false,
  mode: null as string | null,
  stored: false,
  unknownSeen: new Set<string>(),
});
let run = freshRun();
let stream: EventSource | null = null;
let droppedUrl: string | null = null;
let ticket = 0; // goes up with every new run, so that an answer for an old one is dropped

const isDropped = (shot: number) => run.picks.get(shot)?.picked === false;
const kickShots = () => [...run.picks.values()].filter((pick) => pick.picked).map((pick) => pick.shot).sort(upwards);
const frameCount = () => run.video?.frames ?? (run.shots.length ? present(run.shots.at(-1))[1] + 1 : 1);
const framesPerSecond = () => run.video?.fps ?? 50;
// The shots that are worked on: the picked ones, and in a run that does not wait for the labels also those without one.
const shotsWorkedOn = () => (run.isEarly ? run.shots.map((_, shot) => shot).filter((shot) => !isDropped(shot)) : kickShots());
const answeredOf = (answers: ReadonlyMap<number, unknown>) => [...answers.keys()].filter((shot) => !isDropped(shot)).length;
const hasFinalBody = () => run.body !== null && !run.body.provisional;
const hasFinalMotion = () => run.motion !== null && !run.motion.provisional;
const solvedCameras = () => [...run.cameras.values()].filter((camera) => camera.event.accepted && !isDropped(camera.event.shot)).map((camera) => camera.event);
const foundContacts = () => [...run.contacts.values()].filter((contact) => contact.frame !== null && !isDropped(contact.shot));
// The shots whose joints are asked for.
const shotsForJoints = () => (run.areJointsFirst ? foundContacts() : solvedCameras()).map(({ shot }) => shot);
const areAnswered = (shots: readonly number[], answers: ReadonlyMap<number, unknown>) => shots.every((shot) => answers.has(shot) || run.late.has(shot));
function runSeconds(): number {
  if (run.whole && run.clockStart !== null) {
    if (run.whole.end) return run.whole.endedAt;
    return run.over ? run.stoppedAt : nowSeconds() - run.clockStart;
  }
  if (run.done) return run.done.seconds ?? run.done.t ?? 0;
  if (run.clockStart === null) return 0;
  return run.over ? run.stoppedAt : nowSeconds() - run.clockStart;
}

// ---- one case for each kind of event. To add a step, add its type to live_events.ts and a case here (and a
// box in STEP_BOXES if it should show in the graph).

// Takes in what an event says; returns false where the page does not know the step.
function apply(event: LiveEvent): boolean {
  switch (event.step) {
    case 'upload': run.transfer = { name: 'Upload', percent: event.percent }; return true;
    case 'download': run.transfer = { name: 'Download', percent: event.percent }; return true;
    case 'video': applyVideo(event); return true;
    case 'started':
      run.clockStart = nowSeconds();
      run.mode = event.mode;
      run.timing = event.timing ?? null;
      return true;
    case 'cuts': applyCuts(event); return true;
    case 'sheet': run.sheets.add(event.shot); return true;
    case 'rough_contact':
      run.roughContacts.set(event.shot, event);
      if (event.frame !== null && !run.contacts.has(event.shot)) wantStill(event.shot, event.frame, 'rough');
      return true;
    case 'late': run.late.set(event.shot, event.why ?? ''); return true;
    case 'pick':
      run.picks.set(event.shot, event);
      if (event.picked && !run.stored && !isShowing()) playShot(event.shot);
      return true;
    case 'contact':
      if (!run.picks.has(event.shot)) run.isEarly = true; // the shots do not wait for the labels
      run.contacts.set(event.shot, event);
      if (event.frame !== null) {
        const still = stills.get(event.shot);
        if (still?.of !== 'contact' || still.frame !== event.frame) wantStill(event.shot, event.frame, 'contact');
        queueView({ shot: event.shot, frame: event.frame, why: 'contact', milliseconds: 1500 });
      }
      return true;
    case 'camera': applyCamera(event); return true;
    case 'joints': applyJoints(event); return true;
    case 'body3d': applyBody(event); return true;
    case 'body3d_seq_started': run.motionRuns = true; return true;
    case 'body3d_seq': run.solved = null; run.whyNotSolved = null; applyMotion(event); return true;
    case 'body3d_solved': run.solved = event; run.whyNotSolved = null; run.isBeforeSolver = false; applyMotion(solverSide(event)); return true;
    case 'body_solver_failed': if (!run.solved) run.whyNotSolved = [event.why].flat()[0] ?? ''; return true;
    case 'ball': {
      const hadBall = Boolean(run.ball?.contact);
      if (event.provisional && !event.contact && hadBall) return true; // what is on show stays until there is better
      // runs stored before `use` asked for a good verdict
      run.ball = event.launch?.use && event.verdict !== 'good' ? { ...event, launch: { ...event.launch, use: false } } : event;
      if (!hadBall) turnSideOn();
      showFacts();
      return true;
    }
    case 'scene': run.hasScene = event.scene !== null; return true; // the whole scene in one file
    case 'definitions': applyDefinitions(event); return true;
    case 'following': noteFailure('body3d_seq', event.shot, event.failed); return true; // these pictures feed the 3D motion
    case 'done': applyDone(event); return true;
    case 'error': applyError(event); return true;
    case 'end':
      run.stoppedAt = runSeconds();
      run.over = true;
      stream?.close();
      if (run.stored) openAtTheEnd(); else goRound();
      return true;
    default: return false;
  }
}

function applyVideo(event: VideoEvent): void {
  run.video = event;
  if (!droppedUrl) loadVideo(event.url);
  stillReader.src = droppedUrl ?? event.url;
  fitStage();
}

function applyCuts(event: CutsEvent): void {
  if (event.shots) run.shots = event.shots;
  const end = run.shots.at(-1)?.[1] ?? 0;
  run.cutsDone = event.partial === false || (event.partial !== true && end >= frameCount() - 5);
  run.shots.forEach(([firstFrame, lastFrame], shot) => {
    if (!stills.has(shot) && !wantedStills.has(shot) && stillBeingRead?.shot !== shot) wantStill(shot, (firstFrame + lastFrame) >> 1, 'middle');
  });
}

function applyCamera(event: CameraEvent): void {
  const numbers = event.accepted && event.camera ? pack(event.camera) : null;
  run.cameras.set(event.shot, { event, numbers, cameAt: run.stored ? 0 : nowSeconds() });
  if (event.frame === null) return;
  if (numbers) queueView({ shot: event.shot, frame: event.frame, why: 'solved', milliseconds: 3600 });
  else queueView({ shot: event.shot, frame: event.frame, why: 'missed', milliseconds: 900 });
}

function applyJoints(sent: JointsEvent): void {
  const event = withoutUnsureJoints(sent);
  const known = run.joints.get(event.shot) ?? {};
  run.joints.set(event.shot, known);
  if (event.pose_name) run.poseNames.add(event.pose_name);
  if (event.frames) Object.assign(known, event.frames);
  else if (event.frame != null && event.xy) known[event.frame] = withToes(event.xy, event.left_toe, event.right_toe);
  if (!run.cameras.has(event.shot)) run.areJointsFirst = true;
  run.jointsFound.set(event.shot, Boolean(event.frames ?? event.xy));
  // a Workflow run gives no crop: its close-up goes by the joints
  const crop: Box | null = event.crop ?? (byWorkflows() && event.xy ? [0, 0, ...videoSize()] : null);
  if (crop) run.crops.set(event.shot, crop);
  if (event.frame == null) {
    if (!run.stored && !isShowing()) playShot(event.shot);
  } else if (view?.shot === event.shot && view.frame === event.frame) { // he appears on the picture already on show
    labelView();
    if (view.until) view.until = Math.max(view.until, nowSeconds() + 2.5);
  } else if (event.xy && !queue.some((queued) => queued.shot === event.shot)) {
    queueView({ shot: event.shot, frame: event.frame, why: 'joints', milliseconds: 2500 });
  }
}

function applyBody(event: BodyEvent | BodyTrackEvent): void {
  if (event.verdict !== undefined) {
    if (event.provisional && !event.joints && run.body?.joints) return;
    run.body = { ...event, joints: event.joints && withToes(event.joints, event.left_toe, event.right_toe) };
    for (const bodyView of event.views ?? []) { // the person and the sides the views agreed on
      if (!bodyView.used || !bodyView.xy || bodyView.frame == null) continue;
      const joints = withToes(bodyView.xy, bodyView.left_toe, bodyView.right_toe);
      run.joints.set(bodyView.shot, { ...run.joints.get(bodyView.shot), [bodyView.frame]: joints });
    }
    labelView();
    return;
  }
  if (!event.frames.length) return;
  run.tracks.set(event.shot, { t: event.frames, xyz: event.xyz, ball: event.ball ? { t: event.frames, xyz: event.ball } : null });
  run.lastTrack = event.shot;
}

function applyMotion(event: MotionEvent): void {
  run.motionRuns = false;
  const isUpdate = Boolean(run.motion?.joints);
  if (event.provisional && !event.joints && isUpdate) return;
  const timeOnShow = motionTime();
  const joints = event.joints?.map((body, index) => withToes(body, event.left_toe?.[index], event.right_toe?.[index])) ?? null;
  run.motion = { ...event, joints };
  if (isUpdate) motionAt = between(0, timeOnShow - present(motionTimes()[0]), motionSpan()); // it plays on from where it is
  else {
    motionAt = 0;
    motionPlays = !CALM.matches;
  }
  showFacts();
  if (!joints) return;
  const usedViews = event.views.filter((motionView) => motionView.used);
  for (const motionView of usedViews) if (hasPictures(motionView)) film.want(motionView);
  const onShow = view?.motionView && motionViewOf(view.motionView.shot);
  if (onShow) { view = { ...view, motionView: onShow }; return; }
  if (isPinned) return;
  queue = [];
  const first = usedViews.find((motionView) => motionView.shot === event.reference_shot) ?? usedViews[0];
  if (first) showMotion(first.shot, motionLoop() * 2);
}

// Returns the motion with the solver's body in it, or with the body from before.
function solverSide(event: SolvedMotionEvent, isBefore = run.isBeforeSolver): MotionEvent {
  return { ...event, ...(isBefore ? event.before : {}), step: 'body3d_seq' };
}
// Whether the solved body was checked itself. In runs stored earlier the checks are those of the motion before it.
const hasOwnChecks = ({ checks_are_of: checksAreOf }: SolvedMotionEvent) => !checksAreOf?.includes('before');
// Returns the verdict of the side on show with all its reasons, for the box with the switch.
function sideVerdict(solved: SolvedMotionEvent): { readonly verdict: string; readonly words: string } {
  if (!run.isBeforeSolver && !hasOwnChecks(solved)) return { verdict: '', words: 'Not checked after solving' };
  const side = solverSide(solved);
  const reasons = side.verdict === 'good' ? '' : checkReasons(side).join(', ');
  return { verdict: side.verdict, words: `3D ${side.verdict}${reasons && `: ${reasons}`}` };
}
function showSolverSide(isBefore: boolean): void {
  if (!run.solved) return;
  run.isBeforeSolver = isBefore;
  const { joints, left_toe: leftToe, right_toe: rightToe, ...rest } = solverSide(run.solved);
  run.motion = { ...rest, joints: joints?.map((body, index) => withToes(body, leftToe?.[index], rightToe?.[index])) ?? null };
  showFacts();
  paint();
}
page.showBefore.onclick = () => showSolverSide(true);
page.showAfter.onclick = () => showSolverSide(false);
// Returns the joints on show now that no two views saw: the solver's body put them there.
function placedNow(): ReadonlySet<number> {
  const placed = run.solved && !run.isBeforeSolver ? run.solved.placed_by_body[nearestMoment()] ?? [] : [];
  return new Set(placed.flatMap((isPlaced, joint) => (isPlaced ? [joint] : [])));
}

// The Workflows that the run's other events do not name go to the step they belong to.
function applyDefinitions(event: DefinitionsEvent): void {
  for (const [name, { where }] of Object.entries(event.steps)) {
    if (![...run.ranWhere.values()].some((names) => names.has(name))) noteWhere(HOME_STEP[name] ?? 'ball', name, where);
  }
}

function applyDone(event: DoneEvent): void {
  const steps = runningSteps();
  run.done = event;
  for (const shot of event.late_shots ?? []) if (!run.late.has(shot)) run.late.set(shot, '');
  if (event.error) fail(byWorkflows() ? failedAt(steps, roboflowRefusal(event.error) ?? event.error) : `The run failed: ${roboflowRefusal(event.error) ?? event.error}`);
  else failWhereStepBroke();
  showFacts();
}

function applyError(event: ErrorEvent): void {
  if (event.message === 'No stored run of this name') { fail(`${event.message}. To open one: live.html?look=new&run=NAME, with the name of a folder in app/explorer/runs`); return; }
  if (!run.video && page.mode.value === 'live-workflows') { fail(`Failed at \u201cVideo\u201d: ${event.message}`); return; }
  if (byWorkflows() && run.done?.error) return;
  fail(byWorkflows() && event.message !== 'Stopped' ? failedAt(runningSteps(), roboflowRefusal(event.message) ?? event.message) : event.message);
}

type RunEvent = LiveEvent | WholeEvent;
const isOfWhole = (event: RunEvent): event is WholeEvent => event.step.startsWith('whole_');
function handle(event: RunEvent): void {
  if (isOfWhole(event)) { applyWhole(event); showFacts(); paint(); return; }
  if (typeof event.t === 'number' && run.clockStart !== null) noteTimes(event, event.t);
  if ('provisional' in event && event.provisional && event.step !== 'body3d') run.isEarly = true;
  const step: string = event.step;
  const homeStep = HOME_STEP[step] ?? (isStepName(step) ? step : null);
  const itsPlace = event.where ?? (event.step === 'body3d_solved' ? 'This laptop, local code' : ''); // before it was a Workflow
  if (itsPlace && homeStep) {
    noteWhere(homeStep, event.workflow ?? '', itsPlace);
    for (const [name, where] of Object.entries(event.parts ?? {})) noteWhere(homeStep, name, where);
  }
  const why = 'why' in event ? [event.why].flat()[0] : null;
  // without the solver's body the run still has its motion: that is no failure of the run
  if (homeStep && homeStep !== 'scene' && event.step !== 'body_solver_failed' && typeof why === 'string') {
    const failure = failedCall(why);
    if (failure !== null) noteFailure(homeStep, 'shot' in event ? event.shot : null, failure);
  }
  if (!apply(event) && !run.unknownSeen.has(step)) {
    run.unknownSeen.add(step);
    console.info('No handler for step', step);
  }
  paint();
}

function noteTimes(event: LiveEvent, time: number): void {
  // after a reload old events come in a burst: the latest one sets the clock
  run.clockStart = Math.min(present(run.clockStart), nowSeconds() - time);
  run.lastAt[event.step] = time;
  const { startedAt, lastAt } = run;
  // a shot is looked at as soon as it is cut; its contact, then its camera, follow without waiting for the other shots
  if (event.step === 'cuts') { startedAt.cuts ??= 0; startedAt.pick ??= time; }
  if (event.step === 'pick' && event.picked) startedAt.contact ??= time;
  if (event.step === 'contact' || event.step === 'rough_contact') startedAt.contact ??= lastAt.cuts ?? time; // the contacts did not wait for the labels
  if (event.step === 'contact' && event.frame !== null) startedAt.camera ??= time;
  if (event.step === 'camera' && event.accepted && byWorkflows()) startedAt.joints ??= time; // these joints come without their own seconds
  if ((event.step === 'joints' || event.step === 'body3d' || event.step === 'body3d_seq' || event.step === 'body3d_solved' || event.step === 'ball') && event.seconds != null) {
    startedAt[event.step] = Math.min(startedAt[event.step] ?? Infinity, time - event.seconds);
  }
  if (event.time_unsure) run.untimed.add(event.step);
}

// ---- the whole move: its events are in pipeline/whole_move/README.md

function applyWhole(event: WholeEvent): void {
  const time = event.run_t ?? (run.done?.seconds ?? 0) + (event.t ?? 0);
  if (run.clockStart !== null) run.clockStart = Math.min(run.clockStart, nowSeconds() - time);
  run.whole ??= {
    latest: event, since: time, span: null, views: [], cameras: new Set(), scorerIn: new Set(), passerIn: new Set(), ball: new Map(),
    touches: [], passer: null, bodies: new Map(), places: new Map(), end: null, endedAt: 0, scene: null, shown: null,
  };
  const { whole } = run;
  whole.latest = event;
  if (event.where) {
    const names = whole.places.get(event.where) ?? new Set<string>();
    whole.places.set(event.where, names);
    for (const name of [event.workflow ?? []].flat()) names.add(name);
  }
  switch (event.step) {
    case 'whole_start':
      whole.views = event.shots ?? [];
      whole.span = event.window ?? null;
      break;
    case 'whole_cameras': if (event.shot !== undefined) whole.cameras.add(event.shot); break;
    case 'whole_scorer': if (event.shot !== undefined) whole.scorerIn.add(event.shot); break;
    case 'whole_passer_track': if (event.shot !== undefined) whole.passerIn.add(event.shot); break;
    case 'whole_clocks': whole.views = event.used ?? whole.views; break;
    case 'whole_ball': for (const { time: ballTime, place } of event.points ?? []) whole.ball.set(ballTime, place); break;
    case 'whole_touches': whole.touches = event.touches ?? []; break;
    case 'whole_passer': whole.passer = event; break;
    case 'whole_bodies': if (event.role) whole.bodies.set(event.role, event); break;
    case 'whole_scene': void loadWholeScene(event, whole); break;
    case 'whole_done':
    case 'whole_refused':
      whole.end = event;
      whole.endedAt = time;
      break;
    default: console.info('No handler for this step of the whole move', event);
  }
  if (!whole.scene) showPieces(whole);
}
const isWholeRefused = () => run.whole?.end?.step === 'whole_refused';
// Returns the whole move, where the 3D shows it: from its first points of the ball on, unless it was refused
// or a click asked for the kick.
function wholeOnShow(): PlayedScene | null {
  if (!run.whole || isWholeRefused() || shownStep === 'body3d' || shownStep === 'body3d_seq' || shownStep === 'body3d_solved' || shownStep === 'ball') return null;
  return run.whole.shown;
}
// Puts the pieces that are there on one clock: the ball's points, the bodies, and until his own body is there the
// scorer's from the kick.
function showPieces(whole: WholeMove): void {
  if (whole.ball.size < 2) return;
  const { motion } = run;
  const players = [...whole.bodies.values()].map(({ role = '', times = [], joints = [], placed_from_ball }) => playerFrom({ role, times, joints, placed_from_ball }));
  if (motion?.joints && !whole.bodies.has('scorer')) players.push(playerFrom({ role: 'scorer', times: motion.times, joints: motion.joints }));
  const ball = [...whole.ball].sort(([first], [second]) => first - second).map(([t, xyz]) => ({ t, xyz, kind: 'measured' as const }));
  const pieces = played({ players, ball, events: [] }, 'whole move, so far');
  const { shown } = whole;
  whole.shown = { ...pieces, longestStep: 0.15, ...(shown && { time: between(pieces.from, shown.time, pieces.to), plays: shown.plays }) }; // about 10 bodies a second
  if (!shown) turn = SCENE_LOOKS.whole.open(pieces)[0];
}
async function loadWholeScene({ address }: WholeSceneEvent, whole: WholeMove): Promise<void> {
  const name = /^\/scenes\/([\w-]+)\.json$/.exec(address ?? '')?.[1];
  const loaded = name ? await fetchScene(name) : null;
  if (run.whole !== whole) return; // another run by now
  if (!name || !loaded?.ball.length) { console.info('The scene of the whole move could not be read', address); return; }
  whole.scene = whole.shown = played(loaded, name);
  lookAt(whole.scene, 'ball');
  showFacts();
  paint();
}

// Returns how far the whole move is, in a few words.
function wholeWords(whole: WholeMove): string {
  if (whole.end) return whole.end.step === 'whole_refused' ? 'not shown' : whole.end.verdict ?? 'done';
  const ofViews = (found: ReadonlySet<number>) => (whole.views.length ? `${found.size} of ${whole.views.length}` : plural(found.size, 'view'));
  switch (whole.latest.step) {
    case 'whole_cameras': return `cameras ${ofViews(whole.cameras)}`;
    case 'whole_scorer': return `scorer in ${ofViews(whole.scorerIn)}`;
    case 'whole_clocks': return 'views lined up';
    case 'whole_ball': return `ball, ${plural(whole.ball.size, 'point')}`;
    case 'whole_touches': return `ball, ${plural(whole.touches.length, 'touch', 'touches')}`;
    case 'whole_passer': return whole.passer?.verdict === 'found' ? 'passer found' : 'no passer';
    case 'whole_passer_track': return `passer in ${ofViews(whole.passerIn)}`;
    case 'whole_bodies': return `${plural(whole.bodies.size, 'body', 'bodies')} in 3D`;
    case 'whole_scene': return 'scene written';
    default: return 'running';
  }
}
// Returns who passed, as the event says it.
function passerSays(passer: WholePasserEvent): string {
  if (passer.verdict !== 'found') return [passer.why ?? 'not found'].flat()[0] ?? 'not found';
  return `nearest to the ball at the pass${passer.distance == null ? '' : `, ${passer.distance.toFixed(2)} m`}`;
}
// What is said of the whole move beside the 3D.
function wholeSays(whole: WholeMove): HTMLElement[] {
  const line = (name: string, verdict: string, words: string) => element(
    'p', { className: `part ${verdict}` }, element('b', { textContent: capitalised(name) }), ...(verdict ? [element('i', { textContent: verdict })] : []), element('span', { textContent: words, title: words }),
  );
  const { end, passer } = whole;
  if (isWholeRefused()) {
    const reasons = end?.reasons ?? Object.entries(end?.parts ?? {}).filter(([, part]) => part?.verdict === 'refused').map(([name, part]) => `${name}: ${part?.why?.[0] ?? 'refused'}`);
    return [element('h3', { textContent: 'Whole move: refused' }), ...reasons.map((reason) => element('p', { textContent: capitalised(reason) })), element('p', { textContent: 'The kick stays as it was.' })];
  }
  const passerWords = passer ? passerSays(passer) : '';
  if (end) {
    return [element('h3', { textContent: `Whole move: ${end.verdict ?? 'done'}` }), ...Object.entries(end.parts ?? {}).sort(([first], [second]) => first.localeCompare(second)).map(([name, part]) => (
      line(name, part?.verdict ?? '', name === 'passer' && passerWords ? passerWords : part?.why?.[0] ?? '')))];
  }
  return [
    element('h3', { textContent: 'Whole move, so far' }),
    ...(whole.ball.size ? [line('ball', '', `${plural(whole.ball.size, 'point')} in 3D, rough`)] : []),
    ...(passer ? [line('passer', '', passerWords)] : []),
  ];
}

// ---- where a step ran, and which one failed

// The steps the page explains: those of the graph, and the scene, which has no box of its own.
type ExplainedStep = StepName | 'scene';

// The Workflow definitions of each step, in the order they are called, and where they run: the diagram in
// pipeline/workflows_run/README.md. Always the same, but for `sometimes`.
interface StepWorkflows {
  readonly hosted: readonly string[];
  readonly local: readonly string[];
  readonly sometimes?: readonly string[];
}
const STEP_WORKFLOWS: Readonly<Record<ExplainedStep, StepWorkflows>> = {
  video: { hosted: [], local: [] },
  cuts: { hosted: [], local: ['video-to-shots'], sometimes: ['video-to-pieces', 'kick3d-piece-cuts', 'kick3d-join-cuts'] },
  pick: { hosted: ['kick3d-sheets', 'kick3d-pick'], local: ['sheet-frames'] },
  contact: { hosted: ['kick3d-contact', 'kick3d-contact-exact'], local: ['contact-frames'] },
  camera: { hosted: [], local: ['contact-to-camera'] },
  joints: { hosted: ['kick3d-picture'], local: ['contact-toes'] },
  body3d: { hosted: ['kick3d-body'], local: [] },
  body3d_seq: { hosted: ['kick3d-motion-joints', 'kick3d-motion-further'], local: ['follow-camera', 'kicker-crops', 'view-to-numbers'], sometimes: ['following'] },
  ball: { hosted: ['kick3d-ball-looks', 'kick3d-ball'], local: ['ball-crops'], sometimes: ['kick3d-ball-streaks'] },
  scene: { hosted: ['kick3d-combine'], local: [] },
  body3d_solved: { hosted: [], local: [], sometimes: ['body-solver', 'kick3d-body-solver'] }, // its event says it
  whole: { hosted: [], local: [] }, // each of its events says it
};
// Workflows that, on this laptop, only get something ready for a step, and what that is. The page names them with
// these words, but they earn no chip: a chip says where the real work of a step is done.
const PREPARATION: Partial<Record<string, string>> = {
  'video-to-pieces': 'video cut into pieces',
  'sheet-frames': 'frames read from the video',
  'kick3d-sheets': 'frames laid out on a sheet',
  'contact-frames': 'frames read from the video',
  'follow-camera': 'camera followed', // the camera step's kind of work, done again for the motion
  'kicker-crops': 'crops cut from the video',
  'view-to-numbers': 'numbers prepared',
  'ball-crops': 'crops cut from the video',
};
// Events and definitions that are no step of their own: the step they belong to.
const HOME_STEP: Partial<Record<string, ExplainedStep>> = { scene: 'scene', sheet: 'pick', rough_contact: 'contact', body_solver_failed: 'body3d_solved' };
for (const [step, { hosted, local, sometimes = [] }] of entriesOf(STEP_WORKFLOWS)) {
  for (const name of [...hosted, ...local, ...sometimes]) HOME_STEP[name] = step;
}

function noteWhere(step: ExplainedStep, name: string, where: string): void {
  const names = run.ranWhere.get(step) ?? new Map<string, string>();
  run.ranWhere.set(step, names.set(name, where));
}
function noteFailure(step: StepName, shot: number | null, why: string): void {
  run.failures.set(step, [...run.failures.get(step) ?? [], { shot, why: roboflowRefusal(why) ?? why }]);
}
// Whether pipeline/workflows_run/run.py makes this run, or made it.
const byWorkflows = () => run.mode === 'live-workflows'
  || [...run.ranWhere.values()].some((names) => [...names.values()].some((where) => where.startsWith('workflow, ')));
const runningSteps = () => (run.ranWhere.size ? STEPS.filter((step) => step !== 'video' && !isDone(step) && hasBegun(step)) : []);
const failedAt = (steps: readonly StepName[], why: string) => (steps.length
  ? `Failed at \u201c${steps.map(stepTitle).join('\u201d, \u201c')}\u201d: ${why}` : `Failed before the first step: ${why}`);

// The run went on to its end, but a step gave nothing because its calls failed.
function failWhereStepBroke(): void {
  if (!byWorkflows()) return;
  const broken = STEPS.find((step) => run.failures.has(step) && stateOf(step).look === 'failed');
  if (broken) fail(failedAt([broken], present(run.failures.get(broken)?.[0]).why));
}

// Opens a run made earlier: straight at its end, nothing is acted out.
function openStored(events: readonly RunEvent[]): void {
  run.stored = true;
  for (const event of events) handle(event);
  const started = events[0];
  const recorded = started?.step === 'started' ? started.recorded : null;
  const day = recorded && new Date(recorded * 1000).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
  page.storedNote.replaceChildren(
    element('b', { textContent: 'Stored run' }),
    ...[day && `recorded ${day}`, howLongItTook()].filter(isTruthy).map((textContent) => element('span', { textContent })),
    ...(run.solved?.added_afterwards ? [element('span', { className: 'added', textContent: 'body solver added afterwards' })] : []),
  );
}
function howLongItTook(): string {
  if (run.done?.error) return `failed after ${Math.round(run.done.seconds)} s`;
  if (run.timing === 'staged') return 'step times not recorded';
  if (run.untimed.size || run.done?.from_run) return 'some steps redone later';
  return run.done ? `took ${Math.round(run.done.seconds)} s` : '';
}
// What a stored run opens on: the 3D, or why there is none.
function openAtTheEnd(): void {
  if (run.motion?.joints) return;
  if (run.body) lookAtStep('body3d');
  else if (solvedCameras().length) lookAtStep('camera');
  else playWhole();
}
function fail(message: string): void {
  run.failed = true;
  page.error.textContent = message;
  page.error.hidden = false;
}

// ---- the words of the models and the checks, made plain

// Returns the first sentence, cut at a word.
function firstSentence(text: string | null | undefined): string {
  const sentence = present((text ?? '').split(/(?<=[a-z)])[.;] /)[0]).replace(/\.$/, '');
  return sentence.length <= 110 ? sentence : `${sentence.slice(0, 110).replace(/[\s,]+\S*$/, '')}...`;
}

// Returns as much of a sentence as fits in this many letters, ended where a phrase ends.
function phraseWithin(text: string, mostLetters: number): string {
  const whole = capitalised(text.trim().replace(/\.$/, ''));
  if (whole.length <= mostLetters) return whole;
  const phraseEnds = [...whole.matchAll(/[,;:.]\s|\s(?=(?:and|as|while|showing|with|before|after|where|near|on|in|into|for|from|past)\s)/g)]
    .map((match) => match.index).filter((end) => end <= mostLetters && end >= mostLetters * 0.35);
  const end = phraseEnds.at(-1) ?? whole.lastIndexOf(' ', mostLetters);
  return end > 0 ? whole.slice(0, end).replace(/(?:[\s,]+(?:of|the|a|an|and|with|to|in|on|at|for|from|by|as|his))+$/i, '') : whole;
}

// Whether a shot is live or a replay is not said: a label made from one shot alone cannot tell.
const KIND_WORDS: Partial<Record<string, string>> = {
  graphic: 'Graphic', celebration: 'Celebration', crowd_bench: 'Crowd or bench', other_action: 'Other play', other: 'Something else',
};
function kindOf(pick: PickEvent): string {
  if (pick.picked) return /\bkick is seen\b/.test(pick.why ?? '') ? 'Kick seen' : 'Kept';
  if (!pick.kind) return 'No label';
  if (/^(live|replay)/.test(pick.kind)) return 'Not the kick';
  return KIND_WORDS[pick.kind] ?? capitalised(pick.kind.replaceAll('_', ' '));
}
// Returns a call that Roboflow refused for credits or for its rate, in the words pipeline/whole_move/run.py uses; null for anything else.
const WHY_REFUSED: Readonly<Record<string, string>> = { 402: 'the workspace is out of credits', 429: 'too many calls at once' };
function roboflowRefusal(reason: string): string | null {
  const said = /(?:^|: )(Roboflow refused the call.*)/s.exec(reason)?.[1]; // "no label, kept: Roboflow refused ..." is one too
  if (said) return said;
  const words = WHY_REFUSED[/\bHTTP (?:Error )?(402|429)\b/.exec(reason)?.[1] ?? ''];
  return words ? `Roboflow refused the call: ${words}` : null;
}
// Returns why a call of a step failed, from the reason it gave; null where the reason is no failure but the step's own answer.
const failedCall = (reason: string): string | null => roboflowRefusal(reason) ?? /(?:^|: )failed: (.*)/s.exec(reason)?.[1] ?? null;

const pickReason = (pick: PickEvent) => (failedCall(pick.why ?? '') !== null ? roboflowRefusal(pick.why ?? '') ?? 'The model did not answer' : pick.why || pick.description || '');

// What a reason looks like, and what the page says for it. The first that fits counts.
type PlainWords = readonly (readonly [pattern: RegExp, words: string])[];
function inPlainWords(reason: string, words: PlainWords): string {
  const said = roboflowRefusal(reason) ?? words.find(([pattern]) => pattern.test(reason))?.[1] ?? firstSentence(reason);
  // a run counts its shots from 0, the page from 1
  return said.replace(/^the same/, 'same').replace(/\bshot (\d+)\b/g, (_, shot: string) => `shot ${Number(shot) + 1}`);
}
const CONTACT_WORDS: PlainWords = [
  [/^failed: /, 'The model did not answer'],
  [/kicker was not found/, 'The kicker was not found'],
  [/never jumps from no to yes/, 'No clear moment of contact'],
  [/without enough confidence/, 'Not sure enough of the moment'],
  [/no contact/, 'No contact was seen'],
];
const CAMERA_WORDS: PlainWords = [
  [/^failed: /, 'The solver stopped'],
  [/^left out: the exact contact/, 'Late: the contact took too long'],
  [/^no camera found/, 'No camera fits'],
  [/^only 0 markings/, 'Pitch lines unclear'],
  [/^only \d+ markings/, 'Too few pitch lines confirmed'],
  [/^too few constraints/, 'Too few lines to place it'],
  [/^goal frame/, 'The goal does not line up'],
  [/^left-out marking|visible template/, 'The pitch lines do not line up'],
  [/^no contact/, 'No contact to start from'],
];
const LEFT_OUT_WORDS: PlainWords = [
  [/^shows no person that agrees|^does not fit the other views/, 'does not fit the others'],
  [/pictures with a camera and joints/, 'too few pictures'],
];
function plainReason(why: CameraEvent['why'], words: PlainWords): string {
  const first = [why].flat()[0];
  return first ? inPlainWords(first, words) : '';
}

function lateWords(why: string): string {
  const seconds = /not finished (\d+) seconds after/.exec(why)?.[1];
  if (seconds) return `late, left out after ${seconds} s`;
  const reason = firstSentence(why.replace(/^left out: /, ''));
  return reason ? `late: ${reason}` : 'late, left out';
}

// The checks of the 3D, by how their reasons start.
const CHECK_WORDS: PlainWords = [
  [/^(no|only 1) view/, 'Needs 2 views'], [/^views at each/, 'Too few views'], [/^length, s/, 'Short'], [/^limbs keep/, 'Limb lengths drift'],
  [/^joints found/, 'Joints missing'], [/^shaking/, 'It shakes'], [/^speed of each/, 'Replay speed unsure'], [/^kicking foot/, 'Foot speed unlikely'],
  [/^same body/, 'Differs from the body at contact'], [/^no 3D body/, 'No body at contact'], [/^no joints/, 'No joints'], [/^fewer than 2/, 'Needs 2 views'],
  [/^all views/, 'Needs 2 cameras'], [/^views:/, 'Too few views agree'], [/^body joints/, 'Joints missing'], [/^miss against/, 'Off the pictures'],
  [/^standing height/, 'Wrong height'], [/^left and right limbs/, 'Left and right limbs differ'], [/^left is left/, 'Left or right unclear'],
  [/^joints without/, 'Views disagree on some joints'], [/^no limb/, 'One limb seen twice'], [/^feet/, 'Feet below the grass'], [/^on the pitch/, 'Off the pitch'],
];
// Returns the first failed check in a few words; the event has them all.
function checkReason(checked: { readonly why?: readonly string[] }): string {
  const reason = checked.why?.[0] ?? '';
  return roboflowRefusal(reason) ?? CHECK_WORDS.find(([pattern]) => pattern.test(reason))?.[1] ?? firstSentence(capitalised(reason));
}
// Returns all failed checks, each in a few words and once: "limb lengths drift".
const checkReasons = ({ why = [] }: { readonly why?: readonly string[] }) => [...new Set(why.map((reason) => uncapitalised(checkReason({ why: [reason] }))))].filter(Boolean);
// Returns why there is no solved body.
function solverFailureWords(why: string): string {
  const refusal = roboflowRefusal(why);
  if (refusal) return refusal;
  const seconds = /^took over (\d+) seconds/.exec(why)?.[1];
  if (seconds) return `It took over ${seconds} s`;
  if (why.startsWith('stopped: ')) return 'The rest of the run was done first';
  const failedChecks = why.split('the fitted body is refused: ')[1];
  if (failedChecks) return `The fitted body failed its checks: ${checkReasons({ why: failedChecks.split('; ') }).join(', ')}`;
  return 'The solver stopped with an error';
}
// Returns what the final body says of an earlier one that was better, and of the views it does not fit; a line for each.
function bodyNotes(body: BodyEvent): string[] {
  const { replaces_provisional: earlier, views_that_miss: misses = [], views = [], verdict } = body;
  const lines = misses.map(({ shot, miss_pct: miss, limit_pct: limit }) => `Shot ${shot + 1} misses by ${Number(miss.toFixed(1))}% of his height (limit ${limit}%)`);
  if (!earlier) return lines;
  const before = earlier.from_shots ?? [];
  const added = views.filter(({ used, shot }) => used && !before.includes(shot)).map(({ shot }) => shot);
  const now = added.length ? `with ${shotsInWords(added)} added it is ${verdict}` : `the final one is ${verdict}`;
  return [`An earlier body${before.length ? ` from ${shotsInWords(before)}` : ''} was ${earlier.verdict}; ${now}`, ...lines];
}
// Returns shots by the numbers the page gives them: "shots 1, 4 and 7".
function shotsInWords(shots: readonly number[]): string {
  const numbers = [...shots].sort((first, second) => first - second).map((shot) => String(shot + 1));
  const last = numbers.pop() ?? '';
  return numbers.length ? `shots ${numbers.join(', ')} and ${last}` : `shot ${last}`;
}


// ---- which cameras the 3D is made from

interface ViewsUsed {
  readonly used: number;
  readonly leftOut: readonly { readonly shot: number; readonly why: string }[]; // solved cameras only
}
// Returns how many cameras the newest 3D is made from, and which solved ones it leaves out.
function viewsUsed(): ViewsUsed | null {
  const latest = run.motion?.joints ? run.motion : run.body?.joints ? run.body : null;
  if (!latest) return null;
  const views: readonly { readonly shot: number; readonly used: boolean; readonly why?: string | null }[] = latest.views ?? [];
  const leftOut = solvedCameras().sort(byShot).flatMap(({ shot }) => {
    const itsView = views.find((candidate) => candidate.shot === shot);
    if (itsView?.used || (!itsView && (latest.provisional || run.late.has(shot)))) return []; // not looked at yet, or not at all
    const isKickerMissing = run.jointsFound.get(shot) === false || !itsView?.why;
    return [{ shot, why: isKickerMissing ? KICKER_NOT_FOUND : inPlainWords(itsView.why, LEFT_OUT_WORDS) }];
  });
  return { used: views.filter((candidate) => candidate.used).length, leftOut };
}

// Returns one line for each reason, with its shots.
function leftOutLines({ leftOut }: ViewsUsed): string[] {
  const shotsByReason = new Map<string, number[]>();
  for (const { shot, why } of leftOut) {
    const reason = leftOut.length > 1 ? why.replace(/^same camera as shot \d+$/, 'same camera as another shot') : why;
    shotsByReason.set(reason, [...shotsByReason.get(reason) ?? [], shot + 1]);
  }
  return [...shotsByReason].map(([reason, shots]) => `Shot${shots.length > 1 ? 's' : ''} ${shots.join(', ')}: ${reason}`);
}

// ---- the graph of the steps
// What each step waits for is what pipeline/live/run.py and pipeline/live/finish.py do: a shot's joints are asked for only once its
// camera is accepted; the ball comes last, after the motion.

interface StepBox {
  readonly title: string;
  readonly column: number;
  readonly row: 0 | 1 | 2; // 0: between the two
  readonly takes: string;
  // Whether the step also exists as a Workflow that was tested: the step table of pipeline/workflows_hosted/README.md,
  // 2026-12-24. Not where a run was made: an event's `where` says that.
  readonly hosted: string;
  readonly hostedNote: string;
}
const STEP_BOXES: Readonly<Record<StepName, StepBox>> = {
  video: { title: 'Video', column: 1, row: 0, takes: '', hosted: 'Local only', hostedNote: 'Reading a video file: a hosted Workflow takes no video file. Sending it in pieces was tested on one clip only' },
  cuts: { title: 'Cuts', column: 2, row: 0, takes: 'the video', hosted: 'Workflow', hostedNote: 'Workflow: pipeline/cuts_cloud/cut_chunk.json, not saved in the workspace' },
  pick: { title: 'Labels', column: 3, row: 0, takes: 'each shot, as soon as it is cut', hosted: 'Workflow', hostedNote: 'Workflow: kick3d-pick' },
  contact: { title: 'Contact', column: 4, row: 0, takes: 'each picked shot', hosted: 'Workflow', hostedNote: 'Workflows: kick3d-contact, then kick3d-contact-exact' },
  camera: { title: 'Camera', column: 5, row: 1, takes: 'the contact picture', hosted: 'Workflow + local', hostedNote: 'The solver was tested as a hosted Workflow (pipeline/workflows_hosted/camera). The two camera networks are local only' },
  joints: { title: 'Joints', column: 5, row: 2, takes: 'the contact picture, once its camera is accepted', hosted: 'Workflow + local', hostedNote: 'Workflow: kick3d-picture, with our RF-DETR Pose. Toes are local only' },
  body3d: { title: '3D body', column: 6, row: 0, takes: 'the joints and cameras of all views', hosted: 'Workflow', hostedNote: 'Workflow: kick3d-body, or kick3d-views-to-body with the joints in the same request' },
  body3d_seq: { title: '3D motion', column: 7, row: 1, takes: 'the 3D body, the cameras and the video', hosted: 'Workflow', hostedNote: 'Workflows: kick3d-motion-joints, kick3d-motion' },
  body3d_solved: { title: 'Body solver', column: 8, row: 1, takes: 'the 3D motion and the joints of all views', hosted: 'Workflow', hostedNote: 'Workflow: body-solver, on this laptop' },
  whole: { title: 'Whole move', column: 8, row: 0, takes: 'the finished run and the video', hosted: '', hostedNote: '' },
  ball: { title: 'Ball', column: 7, row: 2, takes: 'the cameras, the 3D body, the motion and the video', hosted: 'Workflow', hostedNote: 'Workflows: kick3d-ball-pictures, kick3d-ball, kick3d-ball-streaks' },
};
const EDGES: readonly (readonly [from: StepName, to: StepName])[] = [
  ['video', 'cuts'], ['cuts', 'pick'], ['pick', 'contact'], ['contact', 'camera'], ['contact', 'joints'], ['camera', 'joints'],
  ['camera', 'body3d'], ['joints', 'body3d'], ['body3d', 'body3d_seq'], ['body3d', 'ball'], ['body3d_seq', 'ball'],
  ['body3d_seq', 'body3d_solved'], ['body3d_seq', 'whole'], ['ball', 'whole'],
];
const stepTitle = (step: ExplainedStep) => (step === 'scene' ? 'Scene' : STEP_BOXES[step].title);

// Whether the body solver has answered: with a body, or with why there is none.
const hasSolverSaid = () => run.solved !== null || run.whyNotSolved !== null;
function isDone(step: StepName): boolean {
  switch (step) {
    case 'video': return run.video !== null;
    case 'cuts': return run.cutsDone || (run.done !== null && run.shots.length > 0);
    case 'pick': return isDone('cuts') && areAnswered(run.shots.map((_, shot) => shot), run.picks);
    case 'contact': return hasFinalBody() || (isDone('pick') && areAnswered(kickShots(), run.contacts));
    case 'camera': return hasFinalBody() || (isDone('contact') && areAnswered(kickShots(), run.cameras));
    case 'joints': return run.jointsFound.size > 0 && (hasFinalBody() || (isDone('camera') && areAnswered(shotsForJoints(), run.jointsFound)));
    case 'body3d': return hasFinalBody() || (run.done !== null && (run.body !== null || run.tracks.size > 0));
    case 'body3d_seq': return hasFinalMotion() || (run.done !== null && run.motion !== null);
    case 'ball': return run.ball !== null && (!run.ball.provisional || run.done !== null);
    case 'body3d_solved': return hasSolverSaid();
    case 'whole': return run.whole !== null && (run.whole.end !== null || run.over);
  }
}
function hasBegun(step: StepName): boolean {
  switch (step) {
    case 'video': return run.transfer !== null || droppedUrl !== null;
    case 'cuts': return run.clockStart !== null;
    case 'pick': return run.shots.length > 0;
    case 'contact': return shotsWorkedOn().length > 0 || run.roughContacts.size > 0;
    case 'camera': return foundContacts().length > 0;
    case 'joints': return shotsForJoints().length > 0;
    case 'body3d': return run.body !== null || (isDone('joints') && isDone('camera'));
    case 'body3d_seq': return run.motionRuns || run.motion !== null;
    case 'ball': return run.motion !== null;
    case 'body3d_solved': return hasSolverSaid(); // nothing says that it has begun
    case 'whole': return run.whole !== null;
  }
}

interface Count { readonly good: number; readonly answered: number; readonly of: number }
function countOf(step: StepName): Count | null {
  const workedOn = shotsWorkedOn().length;
  if (step === 'pick') return { good: kickShots().length, answered: run.picks.size, of: run.shots.length };
  if (step === 'contact') return { good: foundContacts().length, answered: answeredOf(run.contacts), of: workedOn };
  if (step === 'camera') { // only a shot with a contact picture gets one
    const contacts = foundContacts();
    return { good: solvedCameras().length, answered: contacts.filter(({ shot }) => run.cameras.has(shot)).length, of: contacts.length };
  }
  if (step === 'joints') {
    const shots = shotsForJoints();
    return { good: shots.filter((shot) => run.jointsFound.get(shot)).length, answered: shots.filter((shot) => run.jointsFound.has(shot)).length, of: shots.length };
  }
  return null;
}

const stepButtons = new Map(STEPS.map((step) => {
  const { title, column, row } = STEP_BOXES[step];
  const parts = { tags: element('span', { className: 'tags' }), state: element('span', { className: 'state' }) };
  const box = element('button', { type: 'button', onclick: () => lookAtStep(step) }, element('b', { textContent: title }), parts.tags, parts.state);
  box.dataset.step = step;
  box.style.gridColumn = String(column);
  box.style.gridRow = row ? String(row) : '1 / 3';
  page.graph.append(box);
  return [step, { box, ...parts }] as const;
}));

// What the graph and the panel under it both say of a step.
interface StepState { readonly look: '' | 'running' | 'done' | 'failed'; readonly words: string; readonly took?: string }
function stateOf(step: StepName): StepState {
  const count = countOf(step);
  if (step === 'video') {
    if (run.video) {
      const seconds = Math.round(run.video.frames / run.video.fps);
      return { look: 'done', words: `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}` };
    }
    if (run.failed) return { look: 'failed', words: 'stopped' };
    if (!run.transfer) return { look: '', words: 'waiting' };
    return { look: 'running', words: `${run.transfer.name} ${Math.round(run.transfer.percent)}%` };
  }
  if (step === 'whole') {
    if (!run.whole) return { look: '', words: 'waiting' };
    const { end, since, endedAt } = run.whole;
    if (!end) return isRunOver() ? { look: 'failed', words: 'stopped' } : { look: 'running', words: wholeWords(run.whole) };
    return { look: isWholeRefused() ? 'failed' : 'done', words: wholeWords(run.whole), took: `${Math.round(endedAt - since)} s` };
  }
  if (isDone(step)) return stateOnceDone(step, count);
  if (run.over || run.done) return run.failed && hasBegun(step) ? { look: 'failed', words: 'stopped' } : { look: '', words: 'not run' };
  if (!hasBegun(step)) return { look: '', words: 'waiting' };
  if (count) return { look: 'running', words: firstSigns(step, count) ?? `${count.answered} of ${count.of} done` };
  const soFar = step === 'body3d' ? run.body : step === 'body3d_seq' ? run.motion : null;
  if (soFar?.joints) return { look: 'running', words: fromViews(soFar) };
  if (step === 'ball' && run.ball?.contact) return { look: 'running', words: run.ball.launch?.use ? `${resultOf(step)}, not final` : 'found, not final' };
  return { look: 'running', words: step === 'cuts' && run.shots.length ? `${plural(run.shots.length, 'shot')} so far` : 'running' };
}
// Returns what has come of a step before its first shot is done.
function firstSigns(step: StepName, { answered }: Count): string | null {
  if (answered) return null;
  if (step === 'pick' && run.sheets.size) return `${run.sheets.size} of ${plural(run.shots.length, 'sheet')}`;
  const found = [...run.roughContacts.values()].filter(({ shot, frame }) => frame !== null && !isDropped(shot)).length;
  return step === 'contact' && found ? `${found} rough so far` : null;
}
function stateOnceDone(step: StepName, count: Count | null): StepState {
  const last = run.lastAt[step];
  const start = run.startedAt[step];
  const isTimed = last !== undefined && start !== undefined && run.timing !== 'staged' && !run.untimed.has(step);
  const took = isTimed ? `${Math.round(Math.max(0, last - start))} s` : '';
  if (count) {
    if (!count.of) return { look: '', words: 'none' };
    const [poseName = ''] = run.poseNames;
    // a run by Workflows names the model in the panel
    const pose = step === 'joints' && poseName && !byWorkflows() ? `, ${run.poseNames.size > 1 ? 'mixed' : shortPoseName(poseName)}` : '';
    return { look: count.good ? 'done' : 'failed', words: `${count.good} ${COUNTED_AS[step] ?? ''} of ${count.of}${pose}`, took };
  }
  if (step === 'cuts') return { look: 'done', words: `${plural(run.shots.length, 'shot')}`, took };
  if (step === 'body3d_solved') {
    if (!run.solved) return { look: 'failed', words: 'no solved body' };
    return { look: 'done', words: `fitted to ${plural(run.solved.views.filter(({ used }) => used).length, 'view')}${hasOwnChecks(run.solved) ? `, ${run.solved.verdict}` : ''}`, took };
  }
  const result = step === 'body3d' ? run.body : step === 'body3d_seq' ? run.motion : run.ball;
  if (!result) return { look: 'done', words: 'done' };
  return { look: result.verdict === 'refused' ? 'failed' : 'done', words: resultOf(step), took };
}
// What the shots of a finished step are counted as.
const COUNTED_AS: Partial<Record<StepName, string>> = { pick: 'kept', contact: 'found', camera: 'solved', joints: 'found' };
// Returns what came of a step of the 3D, in a few words.
function resultOf(step: StepName): string {
  const { body, ball } = run;
  if (step === 'ball') return ball?.launch?.use ? speedWords(ball.launch).speed : ball?.contact ? 'speed not reliable' : 'not found';
  const result = step === 'body3d' ? body : run.solved ? solverSide(run.solved, true) : run.motion; // the solver's body has its own step
  if (result?.joints && result.provisional) return fromViews(result);
  if (!result?.joints) return result && checkReason(result) ? `none: ${checkReason(result)}` : 'none';
  return `from ${plural((result.views ?? []).filter((itsView) => itsView.used).length, 'view')}, ${result.verdict}`;
}
const shortPoseName = (name: string) => (name.includes('fine-tuned') ? 'Fine-tuned' : present(name.split(' ')[0])); // stock RF-DETR keeps the plain name

function paintGraph(): void {
  const isByWorkflows = byWorkflows();
  const saysWhere = isByWorkflows || run.ranWhere.size > 0;
  page.graph.classList.toggle('whole', run.whole !== null || hasSolverSaid()); // without them the graph ends at the ball
  for (const [step, { box, tags, state }] of stepButtons) {
    if (step === 'whole') { box.hidden = !run.whole; box.style.gridRow = hasSolverSaid() ? '2' : '1 / 3'; }
    if (step === 'body3d_solved') box.hidden = !hasSolverSaid();
    const { look, words } = stateOf(step);
    const isShown = view?.step === step || (view?.motionView !== undefined && step === (run.solved && !run.isBeforeSolver ? 'body3d_solved' : 'body3d_seq') && !wholeOnShow());
    setClass(box, `${look}${isShown ? ' now' : ''}`);
    setText(state, words);
    box.disabled = !look || !run.video;
    const { hosted, hostedNote, takes } = STEP_BOXES[step];
    const places = saysWhere ? placesOf(step, look === 'running' && step !== 'whole') : []; // the run itself says where: then only that is shown
    const working = places.filter(({ isPreparation }) => !isPreparation);
    const sidesShown = new Set((working.length ? working : places).map(({ side }) => side));
    if (saysWhere) showTags(tags, [...sidesShown].map((side) => [`tag ran ${side}`, `${SIDE_WORDS[side].place}\n${SIDE_WORDS[side].kind}`]));
    else showTags(tags, [[`tag${hosted === 'Local only' ? '' : ' workflow'}`, hosted]]);
    const title = [
      takes && `Takes in ${takes}.`,
      step === 'joints' && run.poseNames.size ? `Drawn by ${[...run.poseNames].join(' and ')}.` : '',
      ...(saysWhere ? places.map(inWords) : [`${hostedNote}.`]),
      failureNote(step),
    ].filter(isTruthy).join('\n');
    if (box.title !== title) box.title = title;
  }
  const madeWhere = run.mode && run.timing !== 'staged' ? `This run ${run.stored ? 'was' : 'is'} made on the laptop. ` : '';
  setText(page.legend, saysWhere ? kindsExplained() : `${madeWhere}Tags show which steps also exist as Roboflow Workflows.`);
  setText(page.clock, run.stored ? '' : runSeconds().toFixed(1));
  page.scan.classList.toggle('on', run.clockStart !== null && !run.cutsDone && !run.over);
}
function showTags(target: HTMLElement, tags: readonly (readonly [className: string, words: string])[]): void {
  const key = tags.flat().join('|');
  if (target.dataset.shown === key) return;
  target.dataset.shown = key;
  target.replaceChildren(...tags.map(([className, textContent]) => element('span', { className, textContent })));
}
function failureNote(step: StepName): string {
  const failures = run.failures.get(step);
  const first = failures?.[0];
  if (step === 'body3d_solved' && run.whyNotSolved !== null) return `${solverFailureWords(run.whyNotSolved)}.\n${run.whyNotSolved}`;
  if (!failures || !first) return '';
  const shots = first.shot === null ? '' : ` in shot ${failures.map(({ shot }) => present(shot) + 1).join(', ')}`;
  return `Failed${shots}: ${first.why}`;
}

// Returns what the panel says in place of what a step does, where the step gave nothing: '' elsewhere.
function whyNothingCame(step: ExplainedStep): string {
  if (step === 'body3d_solved' && run.whyNotSolved !== null) return `${solverFailureWords(run.whyNotSolved)}. The motion stays as it was.`;
  const refused = step === 'scene' ? undefined : run.failures.get(step)?.find(({ why }) => roboflowRefusal(why));
  const count = refused && step !== 'scene' ? countOf(step) : null;
  if (!refused || (count && count.good === count.of)) return ''; // each shot has its result after all
  return `${count?.good && refused.shot !== null ? `Shot ${refused.shot + 1}: ` : ''}${refused.why}.`;
}

// Draws the arrows, from box to box.
function drawEdges(): void {
  const placeOf = (step: StepName) => {
    const { box } = present(stepButtons.get(step));
    return { left: box.offsetLeft, top: box.offsetTop, width: box.offsetWidth, height: box.offsetHeight };
  };
  const tip = '<defs><marker id="tip" viewBox="0 0 6 6" refX="5.5" refY="3" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M0 0L6 3L0 6z"/></marker></defs>';
  const arrows = EDGES.filter(([, toStep]) => (toStep !== 'whole' || run.whole) && (toStep !== 'body3d_solved' || hasSolverSaid())).map(([fromStep, toStep]) => {
    const from = placeOf(fromStep);
    const to = placeOf(toStep);
    if (from.left === to.left) return `<path marker-end="url(#tip)" d="M${from.left + from.width / 2} ${from.top + from.height}V${to.top}"/>`;
    const right = from.left + from.width;
    const startHeight = from.top + from.height / 2;
    const endHeight = to.top + to.height / 2;
    const halfway = (right + to.left) / 2;
    return `<path marker-end="url(#tip)" d="M${right} ${startHeight}C${halfway} ${startHeight} ${halfway} ${endHeight} ${to.left} ${endHeight}"/>`;
  });
  present(document.getElementById('edges')).innerHTML = tip + arrows.join('');
}
const graphSizes = new ResizeObserver(drawEdges);
graphSizes.observe(page.graph);
for (const { box } of stepButtons.values()) graphSizes.observe(box);

// ---- the cards under the graph: what each step does, where it runs, for how long, and what came of it

// Where work is done, and whether it is a Workflow: hosted and local are Workflows, model and laptop are not.
type Side = 'hosted' | 'model' | 'local' | 'laptop';
const SIDE_WORDS: Readonly<Record<Side, { readonly place: string; readonly kind: string }>> = {
  hosted: { place: 'Roboflow', kind: 'Workflow' },
  model: { place: 'Roboflow', kind: 'model' },
  local: { place: 'Laptop', kind: 'Workflow' },
  laptop: { place: 'Laptop', kind: 'code' },
};
const chipWords = (side: Side) => `${SIDE_WORDS[side].place} \u00b7 ${SIDE_WORDS[side].kind}`;
// Returns the side of an event's `where`: 'workflow, hosted', 'Roboflow, hosted model', 'This laptop, local code', ...
function sideOf(where: string): Side {
  const isWorkflow = /workflow/i.test(where);
  if (/hosted/i.test(where)) return isWorkflow ? 'hosted' : 'model';
  return isWorkflow ? 'local' : 'laptop';
}
function kindsExplained(): string {
  const callsModel = [...(run.whole?.places.keys() ?? [])].some((where) => sideOf(where) === 'model');
  return `Workflow: a Roboflow Workflow definition, run on Roboflow or by the same engine on this laptop. Code: plain Python, not a Workflow yet.${callsModel ? ' Model: called directly, outside a Workflow.' : ''}`;
}
interface PlaceOfWork { readonly side: Side; readonly names: readonly string[]; readonly isPreparation?: boolean }
// Returns a place as one sentence, for the note on a box of the graph.
const inWords = ({ side, names, isPreparation }: PlaceOfWork) => (isPreparation
  ? `${PREPARED_BY}: ${names.map((name) => `${PREPARATION[name] ?? ''} (${name})`).join(', ')}.`
  : `${chipWords(side)}${names.length ? `: ${names.join(', ')}` : ''}.`);
const PREPARED_BY = 'Also, by Workflows on this laptop';
// The same for the whole move: the newest event says where it is now, all of them where it was.
function placesOfWhole(isRunning: boolean): PlaceOfWork[] {
  if (!run.whole) return [];
  const { latest, places } = run.whole;
  const all = [...places].filter(([where]) => !isRunning || where === latest.where);
  return all.map(([where, names]) => ({ side: sideOf(where), names: [...names] }));
}
// Returns where a step runs or ran, and the Workflows it calls there. While it runs, that is also what
// STEP_WORKFLOWS says of it; once it is over, only what the run itself has said. The motion's event names its
// last Workflows only, and the others come at the end of the run: until then they are from STEP_WORKFLOWS too.
function placesOf(step: ExplainedStep, isRunning = false): PlaceOfWork[] {
  if (step === 'whole') return placesOfWhole(isRunning);
  const { hosted, local } = STEP_WORKFLOWS[step];
  const names: Record<Side, Set<string>> = { hosted: new Set(), model: new Set(), local: new Set(), laptop: new Set() };
  if ((isRunning || (step === 'body3d_seq' && run.ranWhere.has(step) && !isKickOver())) && byWorkflows()) {
    const said = run.ranWhere.get(step); // what the run says of a Workflow counts, not where it usually runs
    for (const name of hosted) if (!said?.has(name)) names.hosted.add(name);
    for (const name of local) if (!said?.has(name)) names.local.add(name);
  }
  for (const [name, where] of run.ranWhere.get(step) ?? []) {
    names[sideOf(where)].add(name);
  }
  const order = [...hosted, ...local];
  const placeInOrder = (name: string) => (order.includes(name) ? order.indexOf(name) : order.length);
  return entriesOf(names).flatMap(([side, found]): PlaceOfWork[] => {
    const inOrder = [...found].sort((first, second) => placeInOrder(first) - placeInOrder(second));
    const isPreparation = (name: string) => side === 'local' && PREPARATION[name] !== undefined;
    const working = inOrder.filter((name) => !isPreparation(name));
    const preparing = inOrder.filter(isPreparation);
    return [
      ...(working.length ? [{ side, names: working.filter(isTruthy) }] : []),
      ...(preparing.length ? [{ side, names: preparing, isPreparation: true }] : []),
    ];
  });
}

// Returns what a step does, in a sentence: pipeline/workflows_run/README.md and the definitions it names. Only for a run
// where every step is a Workflow; the other modes use other models.
function whatItDoes(step: ExplainedStep): string {
  if (step === 'video') return 'The video file is opened on this laptop. A hosted Workflow takes no video file.';
  if (step === 'whole') return run.whole?.latest.what ?? '';
  if (step === 'body3d_solved') return 'Fits one body to the joints seen in all views over the whole clip. Its limbs keep their length, and its knees and elbows bend one way only.';
  if (!byWorkflows()) return '';
  switch (step) {
    case 'cuts': return 'Compares each picture with the ones before it, to find where one camera cuts to the next. No model.';
    case 'pick': return 'Gemini 4 Argon, inside a Workflow block, looks at a sheet of small pictures of each shot and says what it shows.';
    case 'contact': return 'Gemini 4 Argon, inside a Workflow block, names the rough moment, then the exact picture where foot meets ball.';
    case 'camera': return 'Two networks find the pitch lines in the contact picture. A solver works out where the camera stood, its aim and its zoom.';
    case 'joints': return `${[...run.poseNames].join(' and ') || 'RF-DETR Pose, fine-tuned'}, marks the kicker\u2019s joints in the contact picture. The toes come from a pose service on this laptop, ViTPose.`;
    case 'body3d': return 'Puts the joints from all solved cameras together into one 3D body at contact. Geometry, no model.';
    case 'body3d_seq': return 'Follows each camera round the contact, reads the joints with RF-DETR Pose, and joins all views into one 3D motion.';
    case 'ball': return 'A ball detector and SAM 3 look for the ball in each view. Where the views meet gives its path and its speed.';
    case 'scene': return 'Puts the player, the ball and the cameras on one clock, as one scene.';
  }
}

// The same in a few words, for when three or more steps run at once and each gets one line.
const IN_A_FEW_WORDS: Readonly<Record<ExplainedStep, string>> = {
  video: 'The file is opened on this laptop', cuts: 'Compares pictures to find the cuts, no model', pick: 'Gemini 4 Argon says what each shot shows',
  contact: 'Gemini 4 Argon finds where foot meets ball', camera: 'Two networks and a solver place the camera',
  joints: 'RF-DETR Pose; toes by a local pose service', body3d: 'Geometry joins the views into one 3D body',
  body3d_seq: 'RF-DETR Pose and geometry follow the kick', ball: 'A ball detector and SAM 3 look for the ball', scene: 'All of it on one clock',
  body3d_solved: 'One body whose limbs keep their length, fitted to every view', whole: 'From the pass to the goal',
};

interface Card {
  readonly step: ExplainedStep;
  readonly isRunning: boolean;
  readonly isLine: boolean; // one line: its name, its result and where it ran
  readonly result: string;
  readonly since: number | null; // seconds of the run's clock
}
const isKickOver = () => run.stored || run.over || run.done !== null || run.failed;
const isRunOver = () => isKickOver() && (run.stored || run.over || run.failed || !run.whole || run.whole.end !== null); // the whole move comes after "done"
// Returns the steps that run now, from the events alone.
function stepsRunning(): ExplainedStep[] {
  if (isRunOver()) return [];
  if (run.whole) return ['whole'];
  if (!run.video || run.clockStart === null) return ['video'];
  const running: ExplainedStep[] = STEPS.filter((step) => step !== 'video' && hasBegun(step) && !isDone(step));
  return !running.length && run.ball && !run.hasScene && byWorkflows() ? ['scene'] : running;
}
// Returns when what a step waited for had come, in seconds of the run.
function startOf(step: ExplainedStep): number | null {
  if (step === 'video') return null;
  const { startedAt, lastAt } = run;
  switch (step) {
    case 'cuts': return 0;
    case 'body3d': return startedAt.body3d ?? Math.max(lastAt.contact ?? 0, lastAt.camera ?? 0, lastAt.joints ?? 0);
    case 'body3d_seq': return startedAt.body3d_seq ?? lastAt.body3d_seq_started ?? 0;
    case 'ball': return startedAt.ball ?? lastAt.body3d_seq ?? 0;
    case 'scene': return lastAt.ball ?? 0;
    case 'whole': return run.whole?.since ?? 0;
    default: return startedAt[step] ?? 0;
  }
}
// Returns what a body that is not the last one is made from so far.
const fromViews = ({ from_shots: fromShots, views = [] }: BodyEvent | MotionEvent) => `${plural(views.filter(({ used }) => used).length || (fromShots?.length ?? 0), 'view')}, not final`;
const wordsFor = (step: ExplainedStep, isRunning: boolean) => (step !== 'scene' ? stateOf(step).words : isRunning ? 'running' : 'done');
const runningCard = (step: ExplainedStep): Card => ({ step, isRunning: true, isLine: false, result: wordsFor(step, true), since: startOf(step) });
function finishedCard(step: ExplainedStep, isLine = true): Card {
  const took = step === 'scene' ? '' : stateOf(step).took ?? '';
  return { step, isRunning: false, isLine, result: [wordsFor(step, false), took].filter(isTruthy).join(', '), since: null };
}
// Returns the steps that run now, and above them the last one that ended, shrunk to a line.
function cardsNow(): Card[] {
  if (shownStep && (isRunOver() || isDone(shownStep))) return [finishedCard(shownStep, false)];
  // beside the 3D there is room for three; the graph shows them all
  const running = stepsRunning().slice(layoutNow() === 'result' ? -3 : 0);
  const finished: ExplainedStep[] = STEPS.filter((step) => step !== 'video' && step !== 'whole' && isDone(step) && stateOf(step).look !== '');
  if (run.hasScene) finished.push('scene');
  if (run.whole && isDone('whole')) finished.push('whole');
  if (isRunOver()) return finished.slice(-2).map((step) => finishedCard(step));
  // three or more that run take all the room: the result is then in the graph and on the tiles
  return [...(running.length < 3 ? finished.slice(-1).map((step) => finishedCard(step)) : []), ...running.map(runningCard)];
}
// Returns the line of one place: its chip's words and its Workflows. What only prepares is dim, has no mark, and
// with 'long' says what it prepares.
function whereLine({ side, names, isPreparation }: PlaceOfWork, length: 'short' | 'long'): HTMLElement {
  const isLong = length === 'long';
  return element(
    'p', { className: `where ${side}${isPreparation ? ' preparation' : ''}` },
    element('b', { textContent: !isPreparation ? chipWords(side) : isLong ? `${PREPARED_BY}:` : '+ laptop' }),
    ...names.map((name) => element('span', {}, isPreparation && isLong ? `${PREPARATION[name] ?? ''} ` : '', element('code', { textContent: name }))),
  );
}
const elapsedMarks: { readonly mark: HTMLElement; readonly since: number }[] = [];
let cardsShown = '';
function paintCards(): void {
  const cards = cardsNow().map((card) => ({ ...card, trouble: whyNothingCame(card.step), what: whyNothingCame(card.step) || whatItDoes(card.step), places: placesOf(card.step, card.isRunning) }));
  const key = JSON.stringify(cards);
  if (key !== cardsShown) {
    cardsShown = key;
    elapsedMarks.length = 0;
    const areLines = cards.filter(({ isRunning }) => isRunning).length > 2;
    page.cards.classList.toggle('lines', areLines);
    page.cards.replaceChildren(...cards.map(({ step, isRunning, isLine, result, since, trouble, what, places }) => {
      const elapsed = element('time');
      if (isRunning && since !== null) elapsedMarks.push({ mark: elapsed, since });
      const heading = element('h2', {}, element('b', { textContent: stepTitle(step) }), element('span', { textContent: result }), elapsed);
      if (isLine) return element('div', { className: `card done line${step !== 'scene' && stateOf(step).look === 'failed' ? ' failed' : ''}` }, heading, ...(trouble || step === 'body3d_solved' ? [element('p', { textContent: trouble || IN_A_FEW_WORDS[step] })] : []), ...places.map((place) => whereLine(place, 'short')));
      if (!areLines) {
        return element(
          'div', { className: `card ${isRunning ? 'running' : 'done'}${!isRunning && step !== 'scene' && stateOf(step).look === 'failed' ? ' failed' : ''}` },
          heading, element('p', { className: 'what', textContent: what }), element('div', { className: 'places' }, ...places.map((place) => whereLine(place, 'long'))),
        );
      }
      return element('div', { className: 'card running' }, heading, element('p', { textContent: trouble || (what && IN_A_FEW_WORDS[step]) }), element('div', {}, ...places.map((place) => whereLine(place, 'short'))));
    }));
  }
  for (const { mark, since } of elapsedMarks) setText(mark, `${Math.max(0, Math.floor(runSeconds() - since))} s`);
}

// ---- which parts of the page are on show

// video: the video alone. shots: a card for every shot. views: the video beside the cards, after a click.
// result: the 3D, large, beside the cards, with the video and the facts under it.
type Layout = 'video' | 'shots' | 'views' | 'result';
let shownStep: StepName | null = null; // the one that was clicked
function layoutNow(): Layout {
  if (storedScene || isOnlyBody) return 'result';
  if (shownStep === 'video') return 'video';
  if (shownStep && !['body3d', 'body3d_seq', 'body3d_solved', 'ball', 'whole'].includes(shownStep)) return 'views';
  if (run.motion?.joints || run.body?.joints || run.tracks.size || wholeOnShow()) return 'result';
  if (!run.shots.length || (!isDone('cuts') && !run.picks.size && !run.contacts.size)) return 'video';
  return isPinned ? 'views' : 'shots';
}
function phaseNow(): string {
  if (storedScene) return 'scene';
  if (!run.video && !droppedUrl && !run.transfer && run.clockStart === null) return 'empty';
  return run.done?.usable_shots ? 'done' : 'run';
}
// The map comes with the first solved camera: beside what the running step does, later on the 3D.
function placeMap(): void {
  page.cameras.hidden = !solvedCameras().length;
  const home = document.body.dataset.layout === 'result' ? page.main : page.say;
  if (page.cameras.parentElement !== home) home.append(page.cameras);
}
function paint(): void {
  document.body.dataset.phase = phaseNow();
  document.body.dataset.layout = layoutNow();
  document.body.classList.toggle('whole3d', !storedScene && wholeOnShow() !== null);
  placeMap();
  paintGraph();
  paintCards();
  paintTimeline();
  paintTiles();
}

// ---- the timeline

const timelineMarks = new Map<string, HTMLElement>(); // kept from one event to the next, so each new thing moves in once
function timelineMark(key: string, make: () => HTMLElement): HTMLElement {
  const known = timelineMarks.get(key);
  if (known) return known;
  const made = make();
  timelineMarks.set(key, made);
  page.blocks.append(made);
  return made;
}
function paintTimeline(): void {
  const placeOf = (frame: number) => `${100 * frame / frameCount()}%`;
  const wanted = new Set<string>();
  run.shots.forEach(([firstFrame, lastFrame], shot) => {
    const pick = run.picks.get(shot);
    const contact = run.contacts.get(shot);
    const blockKey = `shot ${firstFrame}`;
    wanted.add(blockKey);
    const shotBlock = timelineMark(blockKey, () => element('button', { type: 'button' }));
    shotBlock.style.left = placeOf(firstFrame);
    shotBlock.style.width = placeOf(lastFrame + 1 - firstFrame);
    shotBlock.onclick = () => pin(shot);
    setText(shotBlock, String(shot + 1));
    shotBlock.title = pick ? firstSentence(pick.description) : `Shot ${shot + 1}`;
    setClass(shotBlock, `shot${pick ? pick.picked ? ' kick' : ' no' : ''}${view?.shot === shot ? ' now' : ''}`);
    if (contact?.frame == null) return;
    const contactKey = `contact ${shot}`;
    wanted.add(contactKey);
    timelineMark(contactKey, () => element('span', { className: 'mark' })).style.left = placeOf(contact.frame);
  });
  for (const [key, mark] of timelineMarks) if (!wanted.has(key)) { mark.remove(); timelineMarks.delete(key); }
}

// ---- the shots as cards: each with its picture and its own way through the steps

const TRACK_NAMES = ['Label', 'Contact', 'Camera', 'Joints', '3D'];
// ahead: not reached. running: the run works on it now. done. early: done, but the label is still to come.
// stopped: here the shot's way ends. aside: solved, but left out of the 3D.
type TrackLook = 'ahead' | 'running' | 'done' | 'early' | 'stopped' | 'aside';
interface TrackStep { readonly look: TrackLook; readonly words: string }
const TRACK_MARKS: Readonly<Record<TrackLook, string>> = { ahead: '\u00b7', running: '\u25cb', done: '\u2713', early: '\u2713', stopped: '\u00d7', aside: '\u2212' };
interface Track { readonly look: string; readonly steps: readonly TrackStep[] }

const uncapitalised = (text: string) => (/^[A-Z][a-z ]/.test(text) ? text.charAt(0).toLowerCase() + text.slice(1) : text);
// Returns why the label dropped a shot: what it shows, and the model's reason.
function droppedWords(pick: PickEvent): string {
  const reason = phraseWithin(pickReason(pick), 48).replace(/\s*\([^)]*$/, ''); // no bracket left open
  return reason ? `${uncapitalised(kindOf(pick))}: ${uncapitalised(reason)}` : uncapitalised(kindOf(pick));
}
// Returns how far a shot got, from the events alone and in whatever order they came. The way ends at the step
// that dropped it.
function trackOf(shot: number): Track {
  const pick = run.picks.get(shot);
  const rough = run.roughContacts.get(shot);
  const contact = run.contacts.get(shot);
  const camera = run.cameras.get(shot);
  const late = run.late.get(shot);
  const isRunning = !isKickOver() && late === undefined;
  const unsure = pick || !contact ? '' : ' unsure';
  const found = pick ? 'done' : 'early';
  const steps: TrackStep[] = [];
  const stopped = (look: string, words: string): Track => ({ look, steps: [...steps, { look: 'stopped', words: uncapitalised(words) }] });
  const waiting = (look: string, words = '', next: readonly TrackStep[] = []): Track => {
    if (late !== undefined) return stopped(`missed${unsure}`, lateWords(late));
    const known: TrackStep[] = [...steps, isRunning ? { look: 'running', words } : { look: 'ahead', words: 'not run' }, ...next];
    return { look, steps: [...known, ...TRACK_NAMES.slice(known.length).map((): TrackStep => ({ look: 'ahead', words: '' }))] };
  };
  const hasJoints = run.jointsFound.get(shot);
  const joints = contact?.frame == null ? undefined : run.joints.get(shot)?.[contact.frame];
  const jointCount = joints?.slice(0, COCO_JOINT_COUNT).filter((joint) => joint !== null).length;
  const jointsDone: TrackStep = { look: found, words: jointCount ? plural(jointCount, 'joint') : 'found' };

  if (pick && !pick.picked) return stopped('dropped', droppedWords(pick));
  if (!pick && !contact && !rough) return waiting(isRunning ? 'waiting' : 'dropped', run.sheets.has(shot) ? 'sheet made' : '');
  if (pick) steps.push({ look: 'done', words: uncapitalised(kindOf(pick)) });
  else steps.push({ look: isRunning ? 'running' : 'ahead', words: contact ? 'unconfirmed' : run.sheets.has(shot) ? 'sheet made' : '' });
  if (!contact) {
    if (rough && rough.frame === null) return stopped('missed', plainReason(rough.why, CONTACT_WORDS) || 'none found');
    return waiting('kept', rough ? `rough ${rough.frame}` : '');
  }
  if (contact.frame === null) return stopped(`missed${unsure}`, plainReason(contact.why, CONTACT_WORDS) || 'none found');
  steps.push({ look: found, words: `frame ${contact.frame}` });
  if (!camera) {
    const itsJoints: TrackStep = hasJoints ? jointsDone : { look: isRunning && run.areJointsFirst ? 'running' : 'ahead', words: '' };
    return waiting(`contact${unsure}`, '', [itsJoints]);
  }
  if (!camera.event.accepted) return stopped(`missed${unsure}`, plainReason(camera.event.why, CAMERA_WORDS) || 'not solved');
  steps.push({ look: found, words: 'solved' });
  if (hasJoints === undefined) return waiting(`solved${unsure}`);
  if (!hasJoints) return stopped(`missed${unsure}`, KICKER_NOT_FOUND);
  steps.push(jointsDone);
  if (late !== undefined) return stopped(`missed${unsure}`, lateWords(late));
  const { motion, body } = run;
  const latest = motion?.joints ? motion : body?.joints ? body : null;
  const views = latest && viewsUsed();
  const leftOut = views?.leftOut.find((left) => left.shot === shot);
  if (leftOut && !latest?.provisional) return { look: 'left-out', steps: [...steps, { look: 'aside', words: `not used, ${leftOut.why.replace('camera as shot', 'camera as')}` }] };
  if (!views && !isRunning) return { look: 'solved', steps: [...steps, { look: 'ahead', words: 'none made' }] };
  const isIn3d = latest?.views?.some((itsView) => itsView.shot === shot && itsView.used);
  return { look: `solved${unsure}`, steps: [...steps, { look: found, words: isIn3d ? 'in the 3D' : 'feeds 3D' }] };
}
const COCO_JOINT_COUNT = 17; // the toes come after them

interface Tile {
  readonly box: HTMLButtonElement;
  readonly canvas: HTMLCanvasElement;
  readonly caption: HTMLElement; // on the picture
  readonly track: HTMLElement;
}
const tiles = new Map<number, Tile>();
const tileSizes = new ResizeObserver((entries) => {
  for (const [shot, { canvas }] of tiles) if (entries.some((entry) => entry.target === canvas)) drawTile(shot);
});
function newTile(shot: number): Tile {
  const [firstFrame, lastFrame] = present(run.shots[shot]);
  const canvas = element('canvas');
  const caption = element('small');
  const track = element('span', { className: 'way' });
  const length = `${((lastFrame + 1 - firstFrame) / framesPerSecond()).toFixed(1)} s`;
  const box = element(
    'button', { type: 'button', onclick: () => pin(shot) },
    element('span', { className: 'picture' }, canvas, element('b', { textContent: String(shot + 1) }), element('i', { textContent: length }), caption),
    track,
  );
  tileSizes.observe(canvas);
  return { box, canvas, caption, track };
}

// Writes a track. The last step that says something is said again as `latest`: beside the 3D, where the cards
// are small, only that line and the names of the steps are shown.
function paintTrack(target: HTMLElement, { steps }: Track): void {
  const key = JSON.stringify(steps);
  if (target.dataset.shown === key) return;
  target.dataset.shown = key;
  const rowOf = ({ look, words }: TrackStep, index: number, className = '') => element(
    'span', { className: `${look}${className}` },
    element('i', { textContent: TRACK_MARKS[look] }), element('b', { textContent: present(TRACK_NAMES[index]) }), ' ', element('em', { textContent: words }),
  );
  const latest = steps.findLastIndex(({ words }) => words);
  target.replaceChildren(
    ...steps.map((step, index) => rowOf(step, index)),
    ...(latest >= 0 ? [rowOf(present(steps[latest]), latest, ' latest')] : []),
  );
}

// Returns how many cards stand in each row: as even as can be.
function rowsFor(count: number, mostInRow: number): number[] {
  const rows = Math.max(1, Math.ceil(count / mostInRow));
  return Array.from({ length: rows }, (_, row) => Math.floor(count / rows) + (row < count % rows ? 1 : 0));
}
let rowsShown = '';
// Puts the cards in rows, always in the order of the shots: a card keeps its place in its row, whatever comes of it.
function placeTiles(layout: Layout): void {
  const made: HTMLElement[] = [];
  run.shots.forEach((_, shot) => {
    if (tiles.has(shot)) return;
    const tile = newTile(shot);
    tiles.set(shot, tile);
    made.push(tile.box);
  });
  const isWall = layout === 'shots';
  const rows = rowsFor(tiles.size, isWall ? 8 : tiles.size > 16 ? 5 : 4);
  const key = `${ticket} ${rows.join()}`;
  if (key !== rowsShown || made.length) {
    rowsShown = key;
    const boxes = [...tiles].sort(([first], [second]) => first - second).map(([, { box }]) => box);
    let next = 0;
    page.tiles.replaceChildren(...rows.map((count) => element('div', { className: 'shotrow' }, ...boxes.slice(next, next += count))));
  }
  if (isWall && made.length && !run.stored && !CALM.matches) splitFromVideo(made);
}
// The video comes apart into its shots: each card moves from the middle, where the video was, to its place.
function splitFromVideo(cards: readonly HTMLElement[]): void {
  const whole = page.main.getBoundingClientRect();
  for (const card of cards) {
    const place = card.getBoundingClientRect();
    const across = whole.left + whole.width / 2 - place.left - place.width / 2;
    const down = whole.top + whole.height / 2 - place.top - place.height / 2;
    card.animate([{ transform: `translate(${across}px, ${down}px) scale(1.6)` }, { transform: 'none' }], { duration: 600, easing: 'cubic-bezier(.2, .8, .3, 1)' });
  }
}

const rootFontSize = () => parseFloat(pageStyle.fontSize);
function paintTiles(): void {
  const layout = layoutNow();
  if (layout !== 'video') placeTiles(layout);
  for (const [shot, tile] of tiles) {
    const track = trackOf(shot);
    const pick = run.picks.get(shot);
    setClass(tile.box, `tile ${track.look}${view?.shot === shot ? ' now' : ''}`);
    paintTrack(tile.track, track);
    tile.box.title = pick ? [`Shot ${shot + 1}: ${kindOf(pick)}`, pickReason(pick), pick.description].filter(isTruthy).join('\n') : `Shot ${shot + 1}`;
    drawTile(shot);
  }
}

// ---- the pictures on the tiles: a second copy of the video, never shown, that jumps from frame to frame

type StillOf = 'middle' | 'rough' | 'contact'; // of the shot, or the moment of contact
interface Still {
  readonly frame: number;
  readonly of: StillOf;
  readonly picture: HTMLCanvasElement;
}
const stills = new Map<number, Still>();
const wantedStills = new Map<number, { readonly frame: number; readonly of: StillOf }>();
const stillReader = element('video', { muted: true, preload: 'auto', playsInline: true });
let stillBeingRead: { readonly shot: number; readonly frame: number; readonly of: StillOf } | null = null;

function wantStill(shot: number, frame: number, of: StillOf): void {
  wantedStills.set(shot, { frame, of });
  readNextStill();
}
function readNextStill(): void {
  if (stillBeingRead || !run.video || stillReader.readyState < 1) return;
  const inOrder: readonly StillOf[] = ['contact', 'rough', 'middle'];
  const [next] = [...wantedStills].sort(([, first], [, second]) => inOrder.indexOf(first.of) - inOrder.indexOf(second.of));
  if (!next) return;
  const [shot, wanted] = next;
  wantedStills.delete(shot);
  stillBeingRead = { shot, ...wanted };
  stillReader.currentTime = (wanted.frame + 0.25) / run.video.fps;
}
stillReader.onloadedmetadata = readNextStill;
stillReader.onseeked = () => {
  if (stillBeingRead) {
    const { shot, frame, of } = stillBeingRead;
    const [videoWidth, videoHeight] = videoSize();
    const width = Math.min(videoWidth, of === 'contact' ? 1920 : 960); // a contact picture is shown enlarged
    const picture = element('canvas', { width, height: Math.round(width * videoHeight / videoWidth) });
    drawingOn(picture).drawImage(stillReader, 0, 0, picture.width, picture.height);
    stills.set(shot, { frame, of, picture });
    drawTile(shot);
  }
  stillBeingRead = null;
  readNextStill();
};

// Returns the part of a shot's picture that its tile shows, in pixels of the video: round the kicker once his
// joints are known; before that the middle of a contact picture (in 36 of 37 stored ones he is inside it).
function partShown(shot: number, still: Still, shape: number): Box {
  const [videoWidth, videoHeight] = videoSize();
  let height = Math.min(videoHeight, videoWidth / shape);
  let centre: Pixel = [videoWidth / 2, videoHeight / 2];
  if (still.of === 'contact') {
    const joints = run.joints.get(shot)?.[still.frame]?.filter((joint) => joint !== null) ?? [];
    if (joints.length) {
      const across = joints.map((joint) => joint[0]);
      const down = joints.map((joint) => joint[1]);
      centre = [middleOf(across), middleOf(down)];
      height = Math.min(height, Math.max(videoHeight * 0.12, 1.7 * Math.max(spanOf(down), spanOf(across) / shape)));
    } else if (run.contacts.get(shot)?.box) {
      const [left, top, right, bottom] = present(run.contacts.get(shot)?.box);
      centre = [(left + right) / 2, (top + bottom) / 2];
      height = Math.min(height, 1.7 * Math.max(bottom - top, (right - left) / shape));
    } else {
      centre = [videoWidth / 2, videoHeight * 0.55];
      height *= 0.55;
    }
  }
  const width = height * shape;
  const left = between(0, centre[0] - width / 2, videoWidth - width);
  const top = between(0, centre[1] - height / 2, videoHeight - height);
  return [left, top, left + width, top + height];
}

const scaledPixel = (point: Pixel | null, scale: number): Pixel | null => point && [point[0] * scale, point[1] * scale];
function drawTile(shot: number): void {
  const canvas = tiles.get(shot)?.canvas;
  const still = stills.get(shot);
  const width = Math.round((canvas?.clientWidth ?? 0) * (devicePixelRatio || 1));
  const height = Math.round((canvas?.clientHeight ?? 0) * (devicePixelRatio || 1));
  if (!canvas || !still || !width || !height) return;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const drawing = drawingOn(canvas);
  const [left, top, right, bottom] = partShown(shot, still, width / height);
  const scale = width / (right - left);
  const pictureScale = still.picture.width / videoSize()[0];
  drawing.imageSmoothingQuality = 'high';
  drawing.drawImage(still.picture, left * pictureScale, top * pictureScale, (right - left) * pictureScale, (bottom - top) * pictureScale, 0, 0, width, height);
  setText(present(tiles.get(shot)).caption, still.of === 'rough' ? 'rough contact' : '');
  if (still.of !== 'contact') return;
  drawing.lineCap = drawing.lineJoin = 'round';
  const toTile = (point: Pixel | null): Pixel | null => point && [(point[0] + 0.5 - left) * scale, (point[1] + 0.5 - top) * scale];
  const camera = run.cameras.get(shot);
  if (camera?.numbers && camera.event.frame === still.frame) {
    const { numbers } = camera;
    const size = camera.event.camera?.size ?? videoSize();
    const perPixel = videoSize()[0] / size[0];
    for (const pitchLine of PITCH) {
      line(drawing, pitchLine.map((place) => toTile(scaledPixel(projectIn(numbers, place, size), perPixel))), PITCH_COLOUR, width / 130);
    }
  }
  const box = run.contacts.get(shot)?.box;
  if (box) {
    drawing.strokeStyle = '#fff';
    drawing.lineWidth = width / 160;
    drawing.strokeRect((box[0] - left) * scale, (box[1] - top) * scale, (box[2] - box[0]) * scale, (box[3] - box[1]) * scale);
  }
  const joints = run.joints.get(shot)?.[still.frame];
  if (joints) skeleton(drawing, joints.map(toTile), bonesFor(joints), JOINTS_COLOUR, width / 150);
}

// ---- the cameras round the pitch: one small drawing, seen from midfield at a slant; each solved camera joins it

const onMap = drawingOn(page.map);
const MAP_SLANT = 0.62; // how much of the distance along the pitch is left
const MAP_LIFT = 0.8; // and of the height
const FARTHEST_AIM = 60; // metres
const GROWS_FOR = 0.9; // seconds a new camera's view takes to open
// Returns a place on the map, in metres to the right and down.
const slanted = ([forward, sideways, up]: Place): Pixel => [sideways, forward * MAP_SLANT - up * MAP_LIFT];

// Returns the left and right end of what a camera sees, on the ground where its middle meets it.
function viewEnds(camera: Camera, pictureWidth: number, share: number): [Place, Place] {
  const along = (axis: 0 | 1 | 2) => camera[(9 + axis) as 9 | 10 | 11];
  const across = (axis: 0 | 1 | 2) => camera[(3 + axis) as 3 | 4 | 5];
  const toGround = along(2) < -0.01 ? -camera[2] / along(2) : FARTHEST_AIM;
  const reach = Math.min(FARTHEST_AIM, toGround);
  const half = pictureWidth / 2 / camera[12];
  const end = (side: number) => placeFrom((axis) => camera[axis] + share * reach * (along(axis) + side * half * across(axis)));
  return [end(-1), end(1)];
}
function drawMap(): void {
  const width = page.map.clientWidth;
  const height = page.map.clientHeight;
  if (!width || !height) return;
  const ratio = devicePixelRatio || 1;
  if (page.map.width !== Math.round(width * ratio) || page.map.height !== Math.round(height * ratio)) {
    page.map.width = Math.round(width * ratio);
    page.map.height = Math.round(height * ratio);
  }
  const solved = [...run.cameras.values()].filter(({ event }) => !isDropped(event.shot))
    .flatMap(({ event, numbers, cameAt }) => (numbers ? [{ event, numbers, cameAt }] : []));
  const spots = solved.map(({ numbers }) => slanted([numbers[0], numbers[1], numbers[2]]));
  const right = Math.max(40, ...spots.map((spot) => Math.abs(spot[0]) + 4));
  const top = Math.min(-8, ...spots.map((spot) => spot[1] - 4));
  const bottom = Math.max(36, ...spots.map((spot) => spot[1] + 4));
  const scale = Math.min(width / (2 * right), height / (bottom - top));
  const toMap = (place: Place): Pixel => {
    const [across, down] = slanted(place);
    return [width / 2 + across * scale, height / 2 + (down - (top + bottom) / 2) * scale];
  };
  onMap.setTransform(ratio, 0, 0, ratio, 0, 0);
  onMap.clearRect(0, 0, width, height);
  onMap.lineCap = onMap.lineJoin = 'round';
  const fill = (places: readonly Place[], fillColour: string) => {
    onMap.beginPath();
    for (const place of places) onMap.lineTo(...toMap(place));
    onMap.closePath();
    onMap.fillStyle = fillColour;
    onMap.fill();
  };
  fill([[0, -34, 0], [52.5, -34, 0], [52.5, 34, 0], [0, 34, 0]], GRASS);
  for (const pitchLine of PITCH) line(onMap, pitchLine.map(toMap), LINE_COLOUR, 1.5);
  const radius = 0.75 * rootFontSize();
  const leftOut = new Set(hasFinalMotion() || hasFinalBody() ? viewsUsed()?.leftOut.map(({ shot }) => shot) : []);
  const colourOf = (shot: number) => (leftOut.has(shot) ? colour('hand') : JOINTS_COLOUR);
  for (const { event, numbers, cameAt } of solved) {
    const share = CALM.matches ? 1 : Math.min(1, (nowSeconds() - cameAt) / GROWS_FOR);
    const place: Place = [numbers[0], numbers[1], numbers[2]];
    fill([place, ...viewEnds(numbers, (event.camera?.size ?? videoSize())[0], share)], `${colourOf(event.shot)}38`);
    line(onMap, [toMap(place), toMap(onGrass(place))], `${colourOf(event.shot)}90`, 1.5);
  }
  const labels: Pixel[] = []; // replays from one camera: their numbers stand side by side
  onMap.font = `700 ${radius * 1.35}px system-ui, sans-serif`;
  onMap.textAlign = 'center';
  onMap.textBaseline = 'middle';
  for (const { event, numbers } of [...solved].sort((first, second) => byShot(first.event, second.event))) {
    const [across, down] = toMap([numbers[0], numbers[1], numbers[2]]);
    const step = across > width / 2 ? -1 : 1;
    let spot: Pixel = [between(radius, across, width - radius), between(radius, down, height - radius)];
    while (labels.some((label) => Math.hypot(label[0] - spot[0], label[1] - spot[1]) < 2 * radius)) spot = [spot[0] + step * radius, spot[1]];
    labels.push(spot);
    onMap.beginPath();
    onMap.arc(spot[0], spot[1], radius, 0, 7);
    onMap.fillStyle = colourOf(event.shot);
    onMap.fill();
    onMap.fillStyle = DARK;
    onMap.fillText(String(event.shot + 1), spot[0], spot[1] + 1);
  }
  const found = (run.motion?.joints?.[nearestMoment()] ?? run.body?.joints ?? []).filter((joint) => joint !== null);
  if (found.length) {
    const [across, down] = toMap(onGrass(meanPlace(found)));
    onMap.beginPath();
    onMap.arc(across, down, 0.35 * rootFontSize(), 0, 7);
    onMap.fillStyle = BODY_COLOUR;
    onMap.fill();
  }
  setText(page.mapLabel, solved.length ? `${plural(solved.length, 'camera')} placed` : '');
}

// ---- the director: which part of the video is on show

type ViewReason = 'contact' | 'solved' | 'missed' | 'joints' | 'cut' | 'kick' | 'body' | 'ball' | 'none';
// Null: the whole clip. With firstFrame and lastFrame: that stretch, over and over. With frame: that one,
// held. With motionView: the kick as this view saw it, with the 3D on it.
interface View {
  shot?: number;
  why?: ViewReason;
  frame?: number;
  milliseconds?: number; // how long to hold it
  until?: number | null; // null: from when the frame is there
  firstFrame?: number;
  lastFrame?: number;
  motionView?: MotionView;
  step?: StepName; // the click on a step that asked for it, and which of its pictures this is
  nth?: number;
  of?: number;
  title?: string;
  note?: string;
  tourUntil?: number;
}
type HeldView = View & { readonly frame: number };
type QueuedView = HeldView & { readonly shot: number };
let view: View | null = null;
let queue: QueuedView[] = [];
let isPinned = false;
let isSettled = true; // the video shows the frame that was asked for
let settledAt = 0;
let isTouring = false;

const isShowing = () => isPinned || queue.length > 0 || view?.frame !== undefined || view?.motionView !== undefined;
function seekTo(frame: number): void {
  isSettled = false;
  video.currentTime = (Math.max(0, frame) + 0.25) / framesPerSecond();
}
function startVideo(): void { video.play().catch(() => { /* a browser may refuse, then it stands still */ }); }
function playShot(shot: number): void {
  const frames = run.shots[shot];
  if (!frames || !run.video) return;
  view = { shot, firstFrame: frames[0], lastFrame: frames[1] };
  video.loop = false;
  seekTo(frames[0] + 2);
  startVideo();
  labelView();
}
function playWhole(): void {
  view = null;
  video.loop = true;
  startVideo();
  labelView();
}
function hold(held: HeldView): void {
  view = { ...held, until: null };
  video.pause();
  video.loop = false;
  seekTo(held.frame);
  labelView();
}
function queueView(next: QueuedView): void {
  if (isPinned || run.stored) return;
  if (next.why === 'missed' && isShowing()) return; // its tile says it; do not keep the audience waiting for it
  if (next.why === 'contact' && solvedCameras().length) return; // from the first solved camera on, the tiles say it
  if (next.why === 'solved') queue = queue.filter((queued) => queued.why === 'solved' && queued.shot !== next.shot); // solved cameras go first, and none is dropped
  queue.push(next);
  while (queue.length > 3) {
    const least = queue.findIndex((queued) => queued.why !== 'solved');
    if (least < 0) break;
    queue.splice(least, 1);
  }
}
const SHORT_HOLD = 1.2; // seconds a solved camera stays when another one waits
// Whether the held picture may go. A waiting solved camera replaces anything else at once, and another solved
// camera after a short hold.
function mayGo(held: View, time: number): boolean {
  const until = held.until ?? null;
  if (queue[0]?.why !== 'solved') return until !== null && time > until;
  return held.why !== 'solved' || (until !== null && time > Math.min(until, settledAt + SHORT_HOLD));
}
// Returns what to hold for a shot: its solved camera, else its contact.
function bestPicture(shot: number): QueuedView | null {
  const contactFrame = run.contacts.get(shot)?.frame ?? null;
  const camera = run.cameras.get(shot)?.event;
  if (camera?.accepted && camera.frame !== null) return { shot, frame: camera.frame, why: 'solved' };
  return contactFrame === null ? null : { shot, frame: contactFrame, why: 'contact' };
}
const hasPictures = (motionView: MotionView) => motionView.frames.some((frame) => frame !== null);
const motionViews = () => (run.motion?.joints ? run.motion.views.filter((motionView) => motionView.used && hasPictures(motionView)) : []);
const motionViewOf = (shot: number) => motionViews().find((motionView) => motionView.shot === shot);
function showMotion(shot: number, seconds: number | null): void {
  view = { shot, motionView: motionViewOf(shot), until: seconds === null ? Infinity : nowSeconds() + seconds };
  film.putFirst(shot);
  video.pause();
  video.loop = false;
  isSettled = true;
  labelView();
}
// A click on a shot: hold it; on the next click let go.
function pin(shot: number): void {
  if (!run.video) return;
  shownStep = null;
  if (isPinned && view?.shot === shot) {
    isPinned = false;
    if (view.motionView || view.frame !== undefined) playShot(shot); else playWhole();
    if (run.over) isPinned = true;
  } else {
    isPinned = true;
    queue = [];
    const picture = bestPicture(shot);
    if (motionViewOf(shot)) showMotion(shot, null);
    else if (picture) hold(picture);
    else playShot(shot);
  }
  paint();
}

// Returns what a step has to show, one after another.
function viewsOf(step: StepName): View[] {
  switch (step) {
    case 'video': return [{}];
    case 'cuts': return run.shots.slice(1).map(([firstFrame, lastFrame], index) => ({
      shot: index + 1, why: 'cut',
      firstFrame: Math.max(0, Math.round(firstFrame - framesPerSecond())),
      lastFrame: Math.min(lastFrame, Math.round(firstFrame + framesPerSecond())),
    }));
    case 'pick': return kickShots().map((shot) => {
      const [firstFrame, lastFrame] = present(run.shots[shot]);
      return { shot, why: 'kick', firstFrame, lastFrame };
    });
    case 'contact': return foundContacts().sort(byShot).map(({ shot, frame }) => ({ shot, frame: present(frame), why: 'contact' }));
    case 'camera': {
      const solved = solvedCameras();
      const shown = solved.length ? solved : [...run.cameras.values()].map((camera) => camera.event);
      return shown.filter((camera) => camera.frame !== null).sort(byShot)
        .map(({ shot, frame, accepted }) => ({ shot, frame: present(frame), why: accepted ? 'solved' : 'missed' }));
    }
    case 'joints': return [...run.jointsFound].filter(([shot, isFound]) => isFound && !isDropped(shot)).map(([shot]): QueuedView => {
      const joints = run.joints.get(shot) ?? {};
      return { shot, frame: Number(Object.keys(joints).find((frame) => joints[frame])), why: 'joints' };
    }).sort(byShot);
    case 'body3d': return (run.body?.joints ? run.body.views ?? [] : []).filter((bodyView) => bodyView.used && bodyView.frame != null)
      .map((bodyView) => ({ shot: bodyView.shot, frame: present(bodyView.frame), why: 'body' }));
    case 'whole': return [];
    case 'body3d_seq':
    case 'body3d_solved': {
      const isReference = (motionView: MotionView) => Number(motionView.shot === run.motion?.reference_shot);
      return motionViews().sort((first, second) => isReference(second) - isReference(first))
        .map((motionView) => ({ shot: motionView.shot, motionView }));
    }
    case 'ball': {
      if (!run.ball?.contact) return [];
      const note = run.ball.launch?.use ? speedWords(run.ball.launch).speed : 'Speed not reliable';
      return run.ball.views.filter((ballView) => ballView.at_contact && ballView.frame !== null)
        .map((ballView) => ({ shot: ballView.shot, frame: present(ballView.frame), why: 'ball', note }));
    }
  }
}
// Returns the picture for a step that came to nothing: the last good one, and why.
function nothingFrom(step: StepName): View {
  const earlierSteps: readonly StepName[] = ['joints', 'camera', 'contact', 'pick'];
  const from = earlierSteps.map((earlier) => viewsOf(earlier)[0]).find((found) => found !== undefined) ?? {};
  const words: Partial<Record<StepName, readonly [title: string, note: string]>> = {
    contact: ['No contact found', ''], joints: ['No joints found', ''],
    body3d: ['No 3D body', run.body ? checkReason(run.body) : ''],
    body3d_seq: ['No 3D motion', run.motion ? checkReason(run.motion) : ''],
    ball: ['No ball', run.ball ? whyNoBall(run.ball) : ''],
  };
  const [title, note] = words[step] ?? ['Nothing to show', ''];
  return { ...from, why: 'none', title, note };
}
// A click on a step: its first picture, on the next click the next one.
function lookAtStep(step: StepName): void {
  if (!run.video) return;
  if (step === 'whole') { letGo(); return; } // the 3D shows it whenever nothing else is asked for
  const all = viewsOf(step);
  const index = view?.step === step && all.length ? (view.nth ?? 0) % all.length : 0;
  const next: View = { ...(all[index] ?? nothingFrom(step)), step, nth: index + 1, of: all.length };
  isPinned = true;
  shownStep = step;
  queue = [];
  if (next.motionView && next.shot !== undefined) {
    showMotion(next.shot, null);
    view = { ...next, until: Infinity };
    labelView();
  } else if (next.frame !== undefined) hold({ ...next, frame: next.frame });
  else if (next.firstFrame !== undefined) {
    view = next;
    video.loop = false;
    seekTo(next.firstFrame + 2);
    startVideo();
    labelView();
  } else {
    playWhole();
    view = step === 'video' ? null : next;
    labelView();
  }
  paint();
}
// After the end: goes round the views of the 3D, or the solved cameras.
function goRound(): void {
  if (run.motion?.joints) {
    if (!isShowing()) showMotion(run.motion.reference_shot, motionLoop());
    return;
  }
  isTouring = run.done !== null && solvedCameras().length > 0;
  if (!isTouring && !isShowing()) playWhole();
}

function direct(): void {
  if (run.video) directVideo();
  paintGraph();
  paintCards();
}
function directVideo(): void {
  const time = nowSeconds();
  if (view?.motionView) { // the next view, or whatever waits, once it has been round
    if (isPinned || (!queue.length && time <= (view.until ?? Infinity))) return;
    const waiting = queue.shift();
    const shots = motionViews().map((motionView) => motionView.shot);
    if (waiting) hold(waiting);
    else showMotion(present(shots[(shots.indexOf(view.shot ?? -1) + 1) % shots.length]), motionLoop());
    paint();
  } else if (view?.frame !== undefined) {
    if (isSettled && view.until === null) view.until = time + (view.milliseconds ?? Infinity) / 1000;
    if (isPinned || !mayGo(view, time)) return;
    const { shot, frame } = view;
    const waiting = queue.shift();
    if (waiting) hold(waiting);
    else if (shot !== undefined) {
      playShot(shot);
      if (isTouring && view) { view.tourUntil = time + 4; seekTo(frame); }
    }
    paint();
  } else {
    const frame = video.currentTime * framesPerSecond();
    if (view?.firstFrame !== undefined && view.lastFrame !== undefined && isSettled && !video.seeking
      && (frame >= view.lastFrame - 1 || frame < view.firstFrame - 2 || video.ended)) {
      seekTo(view.firstFrame + 2);
      startVideo();
    }
    if (isPinned) return;
    const waiting = queue.shift();
    if (waiting) { hold(waiting); paint(); } else if (isTouring && time > (view?.tourUntil ?? 0)) {
      const solved = solvedCameras().map((camera) => camera.shot).sort(upwards);
      const next = bestPicture(present(solved.find((shot) => shot > (view?.shot ?? -1)) ?? solved[0]));
      if (next) hold({ ...next, milliseconds: 4500 });
      paint();
    }
  }
}
video.onseeked = () => {
  if (video.seeking) return;
  isSettled = true;
  settledAt = nowSeconds();
  drawVideo();
};

const VIEW_TITLES: Readonly<Record<Exclude<ViewReason, 'cut' | 'none'>, string>> = {
  contact: 'Contact', solved: 'Camera solved', missed: 'No camera', joints: 'Joints', kick: 'Kick shot', body: '3D body at contact', ball: 'Ball',
};
// Writes on the video what it shows.
function labelView(): void {
  showFacts();
  const { flash } = page;
  const small = (textContent: string, className = '') => element('small', { textContent, className });
  const more = view?.of && view.of > 1 ? [small(`${view.nth} of ${view.of}, click the step for the next`, 'nth')] : [];
  if (view?.motionView) {
    flash.className = 'seq';
    flash.replaceChildren('3D on the picture', element('small', { id: 'moment' }), element('small', { id: 'lag' }), ...more);
    return;
  }
  flash.className = view?.why ?? '';
  if (!view?.why) { flash.replaceChildren(); return; }
  const { why, shot = -1, frame } = view;
  flash.replaceChildren(why === 'cut' ? `Cut to shot ${shot + 1}` : why === 'none' ? view.title ?? '' : VIEW_TITLES[why]);
  const missReason = why === 'missed' ? plainReason(run.cameras.get(shot)?.event.why, CAMERA_WORDS) : '';
  if (missReason) flash.append(small(missReason));
  if (view.note) flash.append(small(view.note));
  if (why === 'contact') {
    flash.append(element('small', {}, element('a', { href: 'contact.html', target: '_blank', rel: 'noopener', textContent: 'How do we know?' })));
  }
  const contactFrame = run.contacts.get(shot)?.frame ?? null;
  const framesAway = contactFrame !== null && frame !== undefined ? frame - contactFrame : 0;
  if (why === 'solved' && framesAway) flash.append(small(`${Math.abs(framesAway)} frames ${framesAway > 0 ? 'after' : 'before'} contact`));
  if (['solved', 'joints', 'body'].includes(why) && frame !== undefined && run.joints.get(shot)?.[frame]) {
    const bodyView = why !== 'joints' && run.body?.joints ? run.body.views?.find((candidate) => candidate.shot === shot && candidate.used) : undefined;
    if (why !== 'joints') flash.append(small('Joints in this picture', 'k2d'));
    if (bodyView?.miss_px !== undefined) flash.append(small(`3D body, ${bodyView.miss_px.toFixed(bodyView.miss_px < 10 ? 1 : 0)} px off`, 'k3d'));
  }
  flash.append(...more);
}

// ---- drawing on the video

let stageWidth = 0;
let stageHeight = 0;
const videoSize = (): readonly [width: number, height: number] => run.video?.size ?? [video.videoWidth || 1920, video.videoHeight || 1080];
const HD: readonly [number, number] = [1920, 1080]; // the picture size that the motion and the ball are given in

function fitStage(): void {
  const [width, height] = videoSize();
  const scale = Math.min(page.stage.clientWidth / width, page.stage.clientHeight / height);
  const ratio = devicePixelRatio || 1;
  stageWidth = width * scale;
  stageHeight = height * scale;
  page.frame.style.width = `${stageWidth}px`;
  page.frame.style.height = `${stageHeight}px`;
  videoDrawing.width = stageWidth * ratio;
  videoDrawing.height = stageHeight * ratio;
  onVideo.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawVideo();
}
// Returns where the pixels of a picture of this size are on the stage.
const toStage = (size: readonly [number, number]) => (point: Pixel | null): Pixel | null => (
  point && [(point[0] + 0.5) * stageWidth / size[0], (point[1] + 0.5) * stageHeight / size[1]]
);

let playedFrame = 0;
function drawVideo(): void {
  if (!stageWidth || !run.video) return;
  onVideo.clearRect(0, 0, stageWidth, stageHeight);
  onVideo.lineCap = onVideo.lineJoin = 'round';
  if (view?.motionView) { drawMotionPicture(view.motionView); return; }
  if (!isSettled) return; // the picture still belongs to another frame
  const frame = view?.frame ?? playedFrame;
  const shot = view?.shot ?? -1;
  const camera = run.cameras.get(shot);
  const numbers = camera?.numbers ?? null;
  let bodyOver: (Pixel | null)[] | null = null;
  if (numbers && camera?.event.frame === frame && ['solved', 'joints', 'body'].includes(view?.why ?? '')) {
    bodyOver = drawSolvedView(shot, frame, numbers, camera.event.camera?.size ?? videoSize());
  }
  const ofShot = run.joints.get(shot);
  const joints = ofShot?.[frame] ?? (video.paused ? undefined : ofShot?.[frame - 1]);
  if (joints) skeleton(onVideo, joints.map(toStage(videoSize())), bonesFor(joints), JOINTS_COLOUR, stageWidth / 300);
  if (bodyOver) skeleton(onVideo, withoutFace(bodyOver), sureBones(), BODY_COLOUR, stageWidth / 550); // thinner, on top: green shows where they differ
  const isHeld = view?.frame === frame;
  const ball = isHeld ? ballSeen(shot, frame, numbers) : null;
  if (ball) drawRing(toStage(HD)(ball.centre), ball.radius * stageWidth / HD[0], stageWidth / 550);
  const crop = run.crops.get(shot);
  if (joints && isHeld && crop) drawCloseUp(crop, joints, bodyOver, ball);
}
const withoutFace = <Point>(joints: readonly (Point | null)[]) => joints.map((joint, index) => (index < FACE_JOINTS ? null : joint));

// Draws the pitch lines as the solved camera sees them; returns the 3D body, where this shot is part of it.
function drawSolvedView(shot: number, frame: number, numbers: Camera, size: readonly [number, number]): (Pixel | null)[] | null {
  const place = toStage(size);
  const onStage = (point: Place | null) => point && place(projectIn(numbers, point, size));
  const shownPart = CALM.matches || run.stored ? 1 : Math.min(1, (nowSeconds() - settledAt) / 1.1);
  const unit = stageWidth / 1000;
  for (const [lineColour, width] of [[`${DARK}99`, 6 * unit], [PITCH_COLOUR, 3 * unit]] as const) {
    for (const pitchLine of PITCH) {
      line(onVideo, pitchLine.slice(0, Math.max(2, Math.ceil(pitchLine.length * shownPart))).map(onStage), lineColour, width);
    }
  }
  const track = run.tracks.get(shot);
  const tracked = track ? at(track, frame, 4) : null;
  if (tracked) skeleton(onVideo, tracked.map(onStage), PROJECT_BONES, TRACK_COLOUR, 4 * unit);
  const isInBody = view?.why !== 'joints' && run.body?.views?.some((bodyView) => bodyView.shot === shot && bodyView.used);
  return isInBody && run.body?.joints ? run.body.joints.map(onStage) : null;
}

// ---- the ball: where it was at contact, then along the flight worked out for it

// Returns the points measured in 3D: at contact, then wherever 2 views saw it at once.
function ballPoints(): BallPoint[] {
  if (!run.ball?.contact) return [];
  return [{ t: 0, position: run.ball.contact.position }, ...(run.ball.track ?? []).filter((point) => point.t > 0)];
}
// The one path the ball is drawn on. Points from different views are never joined: views that miss each other
// by half a metre would make a zigzag that no ball flew.
interface Flight {
  readonly placeAt: (time: number) => Place;
  readonly until: number; // seconds: the last measured point
  readonly fittedBy: 'run' | 'page';
}
const GRAVITY = 9.81;
let knownFlight: { readonly of: BallEvent; readonly flight: Flight | null } | null = null;
function flightOf(ball: BallEvent): Flight | null {
  if (knownFlight?.of !== ball) knownFlight = { of: ball, flight: findFlight(ball) };
  return knownFlight.flight;
}
function findFlight(ball: BallEvent): Flight | null {
  const points = ballPoints().slice(1);
  const until = points.at(-1)?.t;
  if (!until) return null;
  const { start, velocity } = ball.launch ?? {};
  if (start && velocity) { // what the run fitted to all views at once, and gravity
    return { fittedBy: 'run', until, placeAt: (time) => placeFrom((axis) => start[axis] + velocity[axis] * time - (axis === 2 ? GRAVITY * time * time / 2 : 0)) };
  }
  // an older run: a straight line through the points of the views that agree best
  const ofViews = new Map<string, BallPoint[]>();
  for (const point of points) {
    const key = (point.shots ?? []).join();
    ofViews.set(key, [...ofViews.get(key) ?? [], point]);
  }
  const lines = [...ofViews.values()].filter((group) => group.length >= 3).map(straightLine);
  const best = lines.sort((first, second) => first.miss - second.miss)[0] ?? (points.length >= 2 ? straightLine(points) : null);
  return best && { fittedBy: 'page', until, placeAt: best.placeAt };
}
// Returns the line nearest to the points, by least squares over their times, and its mean miss in metres.
function straightLine(points: readonly BallPoint[]): { readonly placeAt: (time: number) => Place; readonly miss: number } {
  const meanTime = points.reduce((sum, point) => sum + point.t, 0) / points.length;
  const middle = meanPlace(points.map((point) => point.position));
  const spread = points.reduce((sum, point) => sum + (point.t - meanTime) ** 2, 0) || 1;
  const speed = placeFrom((axis) => points.reduce((sum, point) => sum + (point.t - meanTime) * (point.position[axis] - middle[axis]), 0) / spread);
  const placeAt = (time: number) => placeFrom((axis) => middle[axis] + speed[axis] * (time - meanTime));
  const missOf = ({ t, position }: BallPoint) => Math.hypot(...eachAxis(position, (value, axis) => value - present(placeAt(t)[axis])));
  return { placeAt, miss: points.reduce((sum, point) => sum + missOf(point), 0) / points.length };
}
// Returns the ball at a moment: from where it was measured at contact it comes onto the path by the first
// measured point; null before contact and after the last point.
function ballAt(ball: BallEvent, time: number): Place | null {
  const contact = ball.contact?.position;
  if (!contact || time < -CLOCK_ROUNDING) return null;
  const flight = flightOf(ball);
  if (!flight) return time <= CLOCK_ROUNDING ? contact : null;
  if (time > flight.until + CLOCK_ROUNDING) return null;
  const first = present(ballPoints()[1]).t;
  return time >= first ? flight.placeAt(time) : mix(contact, flight.placeAt(first), Math.max(0, time) / first);
}
const FAR_OFF = 3; // times as far from the flight as the middle one of the other views
// Returns the views that miss the flight by far more than the others do.
function viewsOff(ball: BallEvent): { readonly shot: number; readonly miss: number }[] {
  const misses = ball.views.flatMap(({ shot, flight_miss_cm: miss }) => (miss == null ? [] : [{ shot, miss }]));
  return misses.filter(({ shot, miss }) => {
    const others = misses.filter((other) => other.shot !== shot).map((other) => other.miss).sort(upwards);
    const middle = others.length ? (present(others[(others.length - 1) >> 1]) + present(others[others.length >> 1])) / 2 : Infinity;
    return miss > FAR_OFF * middle;
  });
}
// Whether one of only two views of a point is such a view: with more of them it does not decide where the point is.
const isDoubtful = (point: BallPoint, off: readonly { readonly shot: number }[]) => (
  point.shots?.length === 2 && off.some(({ shot }) => point.shots?.includes(shot))
);
interface BallInPicture { readonly centre: Pixel; readonly radius: number } // in 1920x1080 pixels
function ballSeen(shot: number, frame: number, camera: Camera | null): BallInPicture | null {
  const { ball } = run;
  const ballView = ball?.contact ? ball.views.find((candidate) => candidate.shot === shot) : undefined;
  if (!ball?.contact || !ballView || !camera) return null;
  const isAtContact = ballView.at_contact && ballView.frame === frame;
  const inFlight = ball.launch?.use ? ballView.flight.find((sighting) => sighting.frame === frame)?.xy : null;
  const centre = isAtContact ? ballView.xy : inFlight;
  return centre ? { centre, radius: Math.max(5, 1.5 * ball.radius * camera[12] / depthOf(camera, ball.contact.position)) } : null;
}
function drawRing(centre: Pixel | null, radius: number, width: number): void {
  if (!centre) return;
  for (const [ringColour, ringWidth] of [[`${DARK}b0`, width + 3], ['#fff', width]] as const) {
    onVideo.beginPath();
    onVideo.arc(centre[0], centre[1], radius, 0, 7);
    onVideo.strokeStyle = ringColour;
    onVideo.lineWidth = ringWidth;
    onVideo.stroke();
  }
}
// Draws the kicker enlarged in the corner away from him, with the same joints.
function drawCloseUp(crop: Box, joints: PictureJoints, bodyOver: (Pixel | null)[] | null, ball: BallInPicture | null): void {
  const [width, height] = videoSize();
  const seen = joints.filter((joint) => joint !== null);
  const across = seen.map((joint) => joint[0]);
  const down = seen.map((joint) => joint[1]);
  const half = Math.max(spanOf(across), spanOf(down)) * 0.75;
  const left = Math.max(crop[0], middleOf(across) - half);
  const top = Math.max(crop[1], middleOf(down) - half);
  const right = Math.min(crop[2], middleOf(across) + half);
  const bottom = Math.min(crop[3], middleOf(down) + half);
  const edge = stageHeight * 0.62;
  const scale = Math.min(edge / (right - left), edge / (bottom - top));
  const insetWidth = (right - left) * scale;
  const insetHeight = (bottom - top) * scale;
  const insetLeft = (left + right) / 2 > width / 2 ? stageWidth * 0.012 : stageWidth * 0.988 - insetWidth;
  const insetTop = stageHeight * 0.98 - insetHeight;
  onVideo.strokeStyle = '#fff';
  onVideo.lineWidth = 1.5;
  onVideo.strokeRect(left * stageWidth / width, top * stageHeight / height, (right - left) * stageWidth / width, (bottom - top) * stageHeight / height);
  onVideo.save();
  onVideo.beginPath();
  onVideo.rect(insetLeft, insetTop, insetWidth, insetHeight);
  onVideo.clip();
  onVideo.imageSmoothingQuality = 'high';
  onVideo.drawImage(video, left, top, right - left, bottom - top, insetLeft, insetTop, insetWidth, insetHeight);
  const toInset = (point: Pixel | null): Pixel | null => point && [insetLeft + (point[0] + 0.5 - left) * scale, insetTop + (point[1] + 0.5 - top) * scale];
  const fromStage = (point: Pixel | null) => point && toInset([point[0] * width / stageWidth - 0.5, point[1] * height / stageHeight - 0.5]);
  const inInset = joints.map(toInset);
  skeleton(onVideo, joints.length >= 17 ? withoutFace(inInset) : inInset, bonesFor(joints), JOINTS_COLOUR, edge / 60);
  if (bodyOver) skeleton(onVideo, withoutFace(bodyOver.map(fromStage)), sureBones(), BODY_COLOUR, edge / 110);
  if (ball) drawRing(fromStage(toStage(HD)(ball.centre)), ball.radius * width / HD[0] * scale, edge / 110);
  onVideo.restore();
  onVideo.strokeRect(insetLeft, insetTop, insetWidth, insetHeight);
}

// ---- the 3D body through the kick: one clock for the 3D panel and the picture

const TIMES_SLOWER = 6; // than life
const REST_AT_END = 0.8; // seconds
let motionAt = 0; // seconds since its first moment
let motionPlays = true;
let motionClock = nowSeconds();
let motionRested = 0;
let isScrubbing = false;
const motionTimes = (): NumberList => run.motion?.times ?? [0];
const motionSpan = () => present(motionTimes().at(-1)) - present(motionTimes()[0]);
const motionLoop = () => motionSpan() * TIMES_SLOWER + REST_AT_END;
const motionTime = () => present(motionTimes()[0]) + motionAt; // seconds from contact
function nearestMoment(): number {
  const times = motionTimes();
  const distance = (index: number) => Math.abs(present(times[index]) - motionTime());
  return times.reduce((nearest, _, index) => (distance(index) < distance(nearest) ? index : nearest), 0);
}
// Returns the stretch of the slider: the kick's, or as soon as the whole move runs all of that.
function barSpan(): readonly [from: number, to: number] {
  const times = motionTimes();
  const kick = run.motion ? [present(times[0]), present(times.at(-1))] : [];
  const { whole } = run;
  if (!whole || isWholeRefused()) return [Math.min(...kick), Math.max(...kick)];
  const { shown } = whole;
  const all = [...kick, ...(whole.span ?? []), ...(shown ? [shown.from, shown.to] : [])];
  return all.length ? [Math.min(...all), Math.max(...all)] : [0, 1];
}
function moveMotion(): void {
  const time = nowSeconds();
  const passed = Math.min(0.1, time - motionClock);
  motionClock = time;
  const whole = wholeOnShow();
  if (run.motion?.joints && motionPlays && (whole || !isScrubbing)) {
    if (motionAt < motionSpan()) motionAt = Math.min(motionSpan(), motionAt + passed / TIMES_SLOWER);
    else {
      motionRested += passed;
      if (motionRested > REST_AT_END) { motionAt = 0; motionRested = 0; }
    }
  }
  const words = (seconds: number) => (Math.abs(seconds) < 0.009 ? 'Contact' : `${Math.abs(seconds).toFixed(2)} s ${seconds < 0 ? 'before' : 'after'} contact`);
  const onPicture = document.getElementById('moment');
  if (onPicture && run.motion?.joints) setText(onPicture, words(present(motionTimes()[nearestMoment()])));
  if (whole) moveWhole(whole, passed);
  else if (!run.motion?.joints) return;
  const [from, to] = barSpan();
  page.motionTime.value = String(1000 * ((whole ? whole.time : motionTime()) - from) / (to - from));
  setText(page.motionPlay, (whole ? whole.plays : motionPlays) ? '\u275a\u275a' : '\u25b6');
  setText(page.motionWhen, words(whole ? whole.time : present(motionTimes()[nearestMoment()])));
  paintBarMarks(from, to);
}
let wholeRested = 0;
// Plays the whole move as fast as it was, over and over.
function moveWhole(whole: PlayedScene, passed: number): void {
  if (!whole.plays || isScrubbing) return;
  if (whole.time < whole.to) { whole.time = Math.min(whole.to, whole.time + passed); return; }
  wholeRested += passed;
  if (wholeRested > REST_AT_END) { whole.time = whole.from; wholeRested = 0; }
}
let barMarksShown = '';
// Marks on the slider what the whole move has found: who touched the ball when, and which stretch has the ball.
function paintBarMarks(from: number, to: number): void {
  const whole = isWholeRefused() ? null : run.whole;
  const { passer = null, touches = [], shown = null } = whole ?? {};
  const isAt = (time: number, other: number | null | undefined) => other != null && Math.abs(time - other) < 0.03;
  const named = touches.map(({ time, kind }) => ({
    time, name: isAt(time, passer?.time) ? 'Pass' : passer?.scorer_touches?.some((touch) => isAt(time, touch.time)) ? 'Scorer' : capitalised(kind ?? 'touch'),
  }));
  const marks = whole ? [...named.filter(({ time }) => !isAt(time, 0)), { time: 0, name: 'Shot' }] : [];
  marks.sort((first, second) => first.time - second.time);
  const spans = whole ? stretchesOf(shown?.ballTimes ?? []) : [];
  const key = JSON.stringify([from, to, marks, spans]);
  if (key === barMarksShown) return;
  barMarksShown = key;
  const partOf = (time: number) => (time - from) / (to - from);
  const placeOn = (time: number) => `calc(8px + (100% - 16px) * ${partOf(time)})`; // 8 px: half the slider's knob
  page.motionMarks.replaceChildren(
    ...marks.map(({ time, name }, index) => {
      const isNear = (other: { readonly time: number } | undefined) => other !== undefined && Math.abs(partOf(other.time) - partOf(time)) < 0.2;
      const mark = element('span', { className: `touch${isNear(marks[index + 1]) ? ' before' : isNear(marks[index - 1]) ? ' after' : ''}` }, element('b', { textContent: name }), time ? ` ${time < 0 ? '\u2212' : '+'}${Math.abs(time).toFixed(1)} s` : '');
      mark.style.left = placeOn(time);
      return mark;
    }),
    ...spans.map(([start, end]) => {
      const stretch = element('i');
      stretch.style.cssText = `left:${placeOn(start)};width:calc((100% - 16px) * ${partOf(end) - partOf(start)})`;
      return stretch;
    }),
  );
  page.motionMarks.classList.toggle('on', marks.length > 0);
}
// Returns the body between two moments: in proportion.
function bodyNow(bodies: readonly BodyJoints[]): BodyJoints {
  const times = motionTimes();
  let index = 0;
  while (index < times.length - 2 && present(times[index + 1]) <= motionTime()) index++;
  const before = present(times[index]);
  const share = between(0, (motionTime() - before) / (present(times[index + 1]) - before), 1);
  const next = present(bodies[index + 1]);
  return present(bodies[index]).map((joint, which) => {
    const nextJoint = next[which];
    return joint && nextJoint ? mix(joint, nextJoint, share) : null;
  });
}
page.motionTime.oninput = () => {
  const [from, to] = barSpan();
  const time = from + Number(page.motionTime.value) / 1000 * (to - from);
  const whole = wholeOnShow();
  if (whole) { whole.time = between(whole.from, time, whole.to); whole.plays = false; return; }
  motionAt = between(0, time - present(motionTimes()[0]), motionSpan());
  motionRested = 0;
  motionPlays = false;
};
page.motionTime.onpointerdown = () => { isScrubbing = true; };
page.motionTime.onpointerup = page.motionTime.onpointercancel = () => { isScrubbing = false; };
page.motionPlay.onclick = () => {
  const whole = wholeOnShow();
  if (whole) { whole.plays = !whole.plays; if (whole.plays && whole.time >= whole.to) whole.time = whole.from; return; }
  motionPlays = !motionPlays;
  if (motionPlays && motionAt >= motionSpan()) motionAt = 0;
};

interface FilmPicture {
  readonly whole: HTMLCanvasElement;
  readonly near: HTMLCanvasElement; // round the kicker
  readonly centre: Pixel;
}
interface FilmOfShot {
  readonly pictures: Map<number, FilmPicture>; // by frame
  readonly side: number; // of the square round the kicker, in 1920x1080 pixels
  readonly centres: readonly (Pixel | null)[]; // of that square, for each moment
}
interface FilmFrame { readonly shot: number; readonly frame: number; readonly moment: number }
// The pictures of each view, taken once from a hidden copy of the video, so that they can follow the 3D body without waiting.
const film = {
  reader: element('video', { muted: true, preload: 'auto', playsInline: true }),
  shots: new Map<number, FilmOfShot>(),
  wanted: [] as FilmFrame[],
  beingRead: null as FilmFrame | null,
  want(motionView: MotionView): void {
    const bodies = run.motion?.joints ?? [];
    const seen = motionView.frames.map((frame, moment) => {
      const camera = motionView.cameras[moment];
      if (frame === null || !camera) return [];
      return present(bodies[moment]).map((joint) => joint && projectIn(camera, joint, HD)).filter((point) => point !== null);
    });
    const spans = seen.filter((points) => points.length)
      .map((points) => Math.max(spanOf(points.map((point) => point[0])), spanOf(points.map((point) => point[1]))));
    const centres = seen.map((points): Pixel | null => (
      points.length ? [middleOf(points.map((point) => point[0])), middleOf(points.map((point) => point[1]))] : null
    ));
    const known = this.shots.get(motionView.shot); // from an earlier motion: its pictures stay on show
    const pictures = known?.pictures ?? new Map<number, FilmPicture>();
    this.shots.set(motionView.shot, { pictures, side: known?.side ?? 1.35 * Math.max(...spans), centres });
    this.wanted = this.wanted.filter((wanted) => wanted.shot !== motionView.shot); // its moments may have changed
    motionView.frames.forEach((frame, moment) => {
      if (frame !== null && !pictures.has(frame)) this.wanted.push({ shot: motionView.shot, frame, moment });
    });
    const source = droppedUrl ?? present(run.video).url;
    if (this.reader.getAttribute('src') !== source) this.reader.src = source;
    this.readNext();
  },
  putFirst(shot: number): void { this.wanted.sort((first, second) => Number(second.shot === shot) - Number(first.shot === shot)); },
  readNext(): void {
    if (this.beingRead || this.reader.readyState < 1) return;
    this.beingRead = this.wanted.shift() ?? null;
    if (this.beingRead) this.reader.currentTime = (this.beingRead.frame + 0.25) / framesPerSecond();
  },
  take(): void {
    const read = this.beingRead;
    const ofShot = read ? this.shots.get(read.shot) : undefined;
    const centre = read ? ofShot?.centres[read.moment] : null;
    this.beingRead = null;
    if (read && ofShot && centre) {
      const [width, height] = videoSize();
      const { side } = ofShot;
      const acrossScale = width / HD[0];
      const downScale = height / HD[1];
      const whole = element('canvas', { width: 1280, height: 720 });
      drawingOn(whole).drawImage(this.reader, 0, 0, 1280, 720);
      const nearSide = Math.max(1, Math.round(Math.min(900, side * acrossScale)));
      const near = element('canvas', { width: nearSide, height: nearSide });
      drawingOn(near).drawImage(
        this.reader, (centre[0] - side / 2) * acrossScale, (centre[1] - side / 2) * downScale, side * acrossScale, side * downScale, 0, 0, nearSide, nearSide,
      );
      ofShot.pictures.set(read.frame, { whole, near, centre });
    }
    this.readNext();
  },
  clear(): void {
    this.shots.clear();
    this.wanted = [];
    this.beingRead = null;
    this.reader.removeAttribute('src');
    this.reader.load();
  },
};
film.reader.onloadedmetadata = () => film.readNext();
film.reader.onseeked = () => film.take();

function drawMotionPicture(motionView: MotionView): void {
  const ofShot = film.shots.get(motionView.shot);
  const bodies = run.motion?.joints;
  if (!ofShot || !bodies || !run.motion) return;
  const pictureAt = (moment: number) => {
    const frame = motionView.frames[moment];
    return frame == null ? undefined : ofShot.pictures.get(frame);
  };
  const asked = nearestMoment();
  let moment = asked;
  if (!pictureAt(moment)) { // not read yet, or this view does not have that moment: the nearest one it has
    const have = motionView.frames.map((_, index) => index).filter(pictureAt);
    if (!have.length) return;
    moment = have.reduce((nearest, index) => (Math.abs(index - asked) < Math.abs(nearest - asked) ? index : nearest));
  }
  const lag = document.getElementById('lag');
  const behind = present(motionTimes()[moment]) - present(motionTimes()[asked]);
  if (lag) setText(lag, moment === asked ? '' : `This picture is from ${Math.abs(behind).toFixed(2)} s ${behind < 0 ? 'earlier' : 'later'}`);
  const picture = present(pictureAt(moment));
  const camera = motionView.cameras[moment];
  if (!camera) return;
  const inPicture = (joint: Place | null | undefined) => (joint ? projectIn(camera, joint, HD) : null);
  const foot = run.motion.names.indexOf(run.motion.kicking_foot);
  const footPath = bodies.slice(0, moment + 1).map((body) => inPicture(body[foot]));
  const body = withoutFace(present(bodies[moment]).map(inPicture));
  const place = toStage(HD);
  onVideo.drawImage(picture.whole, 0, 0, stageWidth, stageHeight);
  line(onVideo, footPath.map(place), TRAIL_COLOUR, stageWidth / 420);
  skeleton(onVideo, body.map(place), COCO_BONES, BODY_COLOUR, stageWidth / 420);
  const ball = ballSeen(motionView.shot, present(motionView.frames[moment]), camera);
  if (ball) drawRing(place(ball.centre), ball.radius * stageWidth / HD[0], stageWidth / 550);

  // the kicker enlarged, in the corner away from him
  const { side } = ofShot;
  const { centre } = picture;
  const edge = stageHeight * 0.62;
  const left = centre[0] > HD[0] / 2 ? stageWidth * 0.012 : stageWidth * 0.988 - edge;
  const top = stageHeight * 0.98 - edge;
  const scale = edge / side;
  const toInset = (point: Pixel | null): Pixel | null => (
    point && [left + (point[0] + 0.5 - centre[0] + side / 2) * scale, top + (point[1] + 0.5 - centre[1] + side / 2) * scale]
  );
  onVideo.strokeStyle = '#fff';
  onVideo.lineWidth = 1.5;
  const corner = present(place([centre[0] - side / 2, centre[1] - side / 2]));
  onVideo.strokeRect(corner[0], corner[1], side * stageWidth / HD[0], side * stageHeight / HD[1]);
  onVideo.save();
  onVideo.beginPath();
  onVideo.rect(left, top, edge, edge);
  onVideo.clip();
  onVideo.imageSmoothingQuality = 'high';
  onVideo.drawImage(picture.near, left, top, edge, edge);
  line(onVideo, footPath.map(toInset), TRAIL_COLOUR, edge / 90);
  skeleton(onVideo, body.map(toInset), COCO_BONES, BODY_COLOUR, edge / 100);
  for (const joint of placedNow()) drawPlacedJoint(onVideo, toInset(body[joint] ?? null), edge / 45);
  if (ball) drawRing(toInset(ball.centre), ball.radius * scale, edge / 110);
  onVideo.restore();
  onVideo.strokeRect(left, top, edge, edge);
}
function sureBones(): readonly Bone[] {
  const doubtful = new Set(run.body?.doubtful.map((name) => run.body?.names.indexOf(name)));
  return COCO_BONES.filter(([from, to]) => !doubtful.has(from) && !doubtful.has(to));
}
if ('requestVideoFrameCallback' in video) {
  const noteFrame = (_: number, { mediaTime }: VideoFrameCallbackMetadata) => {
    if (run.video) playedFrame = Math.round(mediaTime * run.video.fps);
    video.requestVideoFrameCallback(noteFrame);
  };
  video.requestVideoFrameCallback(noteFrame);
}

// ---- the 3D panel

let turn = -0.9;
let tilt = 0.22;
let distance = 1; // how far off the 3D is seen from, 1 = as it opens
let heldAt: Pixel | null = null;
let hasBodyOnShow = false;
let isOnlyBody = false;
const { bodyCanvas } = page;
const onBody = drawingOn(bodyCanvas);
bodyCanvas.onpointerdown = (event) => { heldAt = [event.clientX, event.clientY]; bodyCanvas.setPointerCapture(event.pointerId); };
bodyCanvas.onpointermove = (event) => {
  if (!heldAt) return;
  turn -= (event.clientX - heldAt[0]) * 0.01;
  tilt = between(0.02, tilt + (event.clientY - heldAt[1]) * 0.008, 1.5);
  heldAt = [event.clientX, event.clientY];
};
bodyCanvas.onpointerup = bodyCanvas.onpointercancel = () => { heldAt = null; };
bodyCanvas.addEventListener('wheel', (event) => {
  event.preventDefault();
  distance = between(storedScene ?? wholeOnShow() ? 0.05 : 0.35, distance * Math.exp(event.deltaY * 0.0012), 5);
}, { passive: false });

// Changes the address without loading the page again.
function changeAddress(change: (address: URL) => void): void {
  const address = new URL(location.href);
  change(address);
  history.replaceState(null, '', address);
}
// Shows only the 3D view, in the whole window; &view=3d in the address.
function showOnlyBody(isOnly: boolean): void {
  isOnlyBody = isOnly;
  distance = 1;
  document.body.classList.toggle('only3d', isOnly);
  document.body.dataset.layout = layoutNow();
  turnSideOn();
  page.onlyBody.textContent = isOnly ? 'Show all' : '3D only';
  changeAddress((address) => { if (isOnly) address.searchParams.set('view', '3d'); else address.searchParams.delete('view'); });
  showFacts();
}
page.onlyBody.onclick = () => { showOnlyBody(!isOnlyBody); paint(); };
// Turns the 3D square to the ball's path, so that the path is as long as it can be.
function turnSideOn(): void {
  const points = isOnlyBody ? ballPoints() : [];
  const first = points[0]?.position;
  const last = points.at(-1)?.position;
  if (!first || !last || points.length < 2) return;
  turn = headingFrom(first, last);
  const width = bodyCanvas.clientWidth || innerWidth;
  const height = bodyCanvas.clientHeight || innerHeight;
  const pathLength = Math.hypot(last[0] - first[0], last[1] - first[1]);
  distance = between(1, (pathLength + 0.8) * Math.min(height * 2.7, width * 3.4) / (width / 2) / 10, 1.8); // and far enough off to have it all in, within reason
}

// Writes what is said beside the 3D: about the body at contact while that is on show, else about the latest there is.
function showFacts(): void {
  const { facts } = page;
  const motion = view?.why === 'body' ? null : run.motion;
  const has3d = Boolean(run.body?.joints ?? run.motion?.joints);
  page.motionBar.hidden = !motion?.joints && !wholeOnShow();
  page.onlyBody.hidden = !isOnlyBody && !has3d;
  page.solver.hidden = !run.solved || !motion?.joints || wholeOnShow() !== null;
  page.showBefore.ariaPressed = String(run.isBeforeSolver);
  page.showAfter.ariaPressed = String(!run.isBeforeSolver);
  const side = run.solved && sideVerdict(run.solved);
  page.solverVerdict.className = side?.verdict ?? '';
  setText(page.solverVerdict, side?.words ?? '');
  page.solverKey.hidden = run.isBeforeSolver || !run.solved?.placed_by_body.some((placed) => placed.some((isPlaced, joint) => isPlaced && joint >= FACE_JOINTS));
  facts.hidden = !run.body && !run.motion && !run.ball && !run.whole;
  const parts: HTMLElement[] = [];
  const latest = motion?.joints ? motion : run.body;
  const notes = latest && latest === run.body ? bodyNotes(run.body) : [];
  const isAboutBody = view?.why === 'body' && notes.length > 0; // the body's own lines need the room
  if (!isAboutBody && (run.ball || (run.done && has3d))) parts.push(element('div', { className: 'shotspeed' }, ...ballSays()));
  facts.className = latest?.verdict ?? '';
  if (latest) {
    const isOfBefore = latest === run.motion && !run.isBeforeSolver && run.solved !== null && !hasOwnChecks(run.solved);
    const reason = latest.verdict === 'good' ? '' : checkReason(latest);
    const dashed = latest === run.body && latest.joints && run.body.doubtful.length ? '. Dashed: not sure' : '';
    parts.push(element(
      'div', { className: 'rating' },
      element('b', { textContent: latest.joints ? `3D: ${latest.verdict}` : 'No 3D' }),
      ...(reason || dashed ? [element('p', { textContent: `${reason}${dashed}`.replace(/^\. /, '') })] : []),
      ...(isOfBefore ? [element('small', { textContent: 'Checked before solving' })] : []),
    ));
  }
  parts.push(...notes.map((textContent) => element('p', { className: 'doubt', textContent })));
  if (motion && !motion.joints) parts.push(element('p', { className: 'noseq', textContent: `No motion: ${checkReason(motion)}` }));
  const views = viewsUsed();
  if (views && (run.motion?.joints ? hasFinalMotion() : hasFinalBody())) {
    parts.push(element(
      'div', { className: 'views' },
      element('b', { textContent: `${views.used} of ${plural(views.used + views.leftOut.length, 'solved camera')} used` }),
      ...leftOutLines(views).map((textContent) => element('p', { className: 'left', textContent })), // beside the cards these are on the cards
    ));
  }
  facts.replaceChildren(element('div', {}, ...parts), ...(run.whole && !isAboutBody ? [element('div', { className: 'wholesays' }, ...wholeSays(run.whole))] : []));
}

const MPH_PER_METRE_PER_SECOND = 2.236936;
const isMetric = new URLSearchParams(location.search).get('units') === 'metric';
// The only place that writes a speed: in mph, or with &units=metric in km/h and m/s.
const speedWords = (launch: Launch) => (isMetric
  ? { speed: `${launch.speed_kmh} km/h`, beside: `${Math.round(launch.speed_ms)} m/s, ` }
  : { speed: `${Math.round(launch.speed_ms * MPH_PER_METRE_PER_SECOND)} mph`, beside: '' });
function ballSays(): (HTMLElement | string)[] {
  const { ball } = run;
  if (!ball?.contact) return ['No ball in this run', ...(ball ? [element('p', { textContent: whyNoBall(ball) })] : [])];
  const flight = flightOf(ball);
  const off = viewsOff(ball).filter(({ shot }) => ballPoints().some((point) => isDoubtful(point, [{ shot }])));
  const fitted = !flight ? 'The ball was measured in 3D at contact only.' : flight.fittedBy === 'run'
    ? 'Dots: the ball measured in 3D. Line: one flight with gravity, fitted by the run to all views.'
    : 'Dots: the ball measured in 3D. Line: a straight line fitted by this page, as the run sent no flight.';
  const measured = element('p', { className: 'measured', textContent: fitted });
  const faint = off.length ? [element('p', {
    className: 'measured', textContent: `Faint dots lean on ${off.map(({ shot, miss }) => `shot ${shot + 1}, ${Math.round(miss)} cm off the flight`).join(' and ')}.`,
  })] : [];
  const rough = ball.verdict === 'good' ? [] : [element('p', { className: 'doubt', textContent: `Ball path rough: ${roughReason(ball)}` })];
  if (!ball.launch?.use) return [element('p', { textContent: 'Ball found, speed not reliable' }), ...rough, measured, ...faint];
  const { speed, beside } = speedWords(ball.launch);
  return [element('small', { textContent: `Ball speed${ball.provisional ? ', not final' : ''}` }), element('b', { textContent: speed }), element('span', { textContent: `${beside}${ball.verdict}` }), ...rough, measured, ...faint];
}
// Returns why the run does not trust its ball, in plain words.
function roughReason(ball: BallEvent): string {
  const reason = ball.launch?.why_not ?? ball.why?.[0] ?? '';
  const views = /^views at contact: (\d+)/.exec(reason)?.[1];
  if (views) return `only ${plural(Number(views), 'view sees', 'views see')} the ball at contact`;
  return uncapitalised(firstSentence(reason.replace(/ \(should be.*$/, ''))) || 'the run does not say why';
}
function whyNoBall(ball: BallEvent): string {
  const reason = ball.why?.[0] ?? '';
  return roboflowRefusal(reason) ?? (reason.startsWith('failed: POST') ? 'SAM 3 did not answer' : firstSentence(capitalised(reason)));
}

type CanvasPoint = readonly [across: number, down: number, depth: number];
type ToCanvas = (place: Place) => CanvasPoint | null;
// Makes the canvas as sharp as the screen and empties it; returns its size, or null while it is not on show.
function clearBodyCanvas(): { readonly width: number; readonly height: number } | null {
  const width = bodyCanvas.clientWidth;
  const height = bodyCanvas.clientHeight;
  const ratio = devicePixelRatio || 1;
  if (!width || !height) return null;
  if (bodyCanvas.width !== Math.round(width * ratio) || bodyCanvas.height !== Math.round(height * ratio)) {
    bodyCanvas.width = Math.round(width * ratio);
    bodyCanvas.height = Math.round(height * ratio);
  }
  onBody.setTransform(ratio, 0, 0, ratio, 0, 0);
  onBody.clearRect(0, 0, width, height);
  onBody.lineCap = onBody.lineJoin = 'round';
  return { width, height };
}
function emptyBodyCanvas(): void { onBody.reset(); }

// Where the 3D is seen from: what stands in the middle, how far off, how large, and where on the canvas.
interface Eye {
  readonly middle: Place;
  readonly metresOff: number;
  readonly focal: number;
  readonly centre: Pixel;
}
function canvasPlacer({ middle, metresOff, focal, centre }: Eye): ToCanvas {
  const cosTurn = Math.cos(turn);
  const sinTurn = Math.sin(turn);
  const cosTilt = Math.cos(tilt);
  const sinTilt = Math.sin(tilt);
  return (place) => {
    const forward = place[0] - middle[0];
    const sideways = place[1] - middle[1];
    const up = place[2] - middle[2];
    const across = forward * cosTurn + sideways * sinTurn;
    const inward = -forward * sinTurn + sideways * cosTurn;
    const depth = metresOff + inward * cosTilt - up * sinTilt;
    return depth < 0.5 ? null : [centre[0] + focal * across / depth, centre[1] - focal * (up * cosTilt + inward * sinTilt) / depth, depth];
  };
}
const onGrass = (place: Place): Place => [place[0], place[1], 0];

interface MotionPose {
  readonly middle: GroundPlace;
  readonly footPath: readonly (Place | null)[];
  readonly moment: number;
  readonly foot: Place | null;
  readonly time: number;
}
// Draws the body at the kick, on a patch of grass, with the pitch lines near it.
function drawBody(joints: BodyJoints, motion: MotionPose | null): void {
  const canvas = clearBodyCanvas();
  if (!canvas) return;
  const { width, height } = canvas;
  const found = joints.filter((joint) => joint !== null);
  const meanOn = (axis: 0 | 1) => found.reduce((sum, joint) => sum + joint[axis], 0) / found.length;
  const [middleX, middleY] = motion?.middle ?? [meanOn(0), meanOn(1)];
  const room = motion && isOnlyBody ? Math.max(60, height - page.motionBar.offsetHeight - 16) : height; // there the controls lie on the canvas
  const metresOff = (isOnlyBody ? 10 : 7) * distance;
  const focal = Math.min(room * (motion ? 2.7 : 1.9), width * 3.4);
  const toCanvas = canvasPlacer({ middle: [middleX, middleY, 0.8], metresOff, focal, centre: [width / 2, room * (motion ? 0.55 : 0.6)] });
  const thickness = between(0.6, focal / metresOff / 115, 4); // goes with the size he is drawn at
  if (isOnlyBody) drawGround(toCanvas, [middleX, middleY], metresOff);
  else {
    onBody.beginPath();
    for (let part = 0; part < 48; part++) {
      const angle = part / 48 * 2 * Math.PI;
      const edge = toCanvas([middleX + 3.5 * Math.cos(angle), middleY + 3.5 * Math.sin(angle), 0]);
      if (edge) onBody.lineTo(edge[0], edge[1]);
    }
    onBody.fillStyle = GRASS;
    onBody.fill();
  }
  const isNear = (place: Place) => isOnlyBody || Math.hypot(place[0] - middleX, place[1] - middleY) < 16;
  for (const pitchLine of PITCH) line(onBody, pitchLine.map((place) => (isNear(place) ? toCanvas(place) : null)), LINE_COLOUR, 2.5);
  if (motion) {
    const onCanvas = (place: Place | null) => place && toCanvas(place);
    line(onBody, motion.footPath.map(onCanvas), `${TRAIL_COLOUR}55`, 3 * thickness);
    line(onBody, [...motion.footPath.slice(0, motion.moment + 1), motion.foot].map(onCanvas), TRAIL_COLOUR, 6 * thickness);
  }
  drawPerson(toCanvas, focal, joints, new Set(motion ? COCO_BONES : sureBones()), BODY_COLOUR, thickness, motion ? placedNow() : new Set());
  if (run.ball?.contact) drawBall(run.ball, toCanvas, motion ? motion.time : 0, focal, thickness);
}
function drawDisc(centre: CanvasPoint, radius: number, fill: string): void {
  onBody.beginPath();
  onBody.arc(centre[0], centre[1], radius, 0, 7);
  onBody.fillStyle = fill;
  onBody.fill();
}
function drawPlacedJoint(drawing: CanvasRenderingContext2D, centre: Pixel | CanvasPoint | null, radius: number): void {
  if (!centre) return;
  drawing.beginPath();
  drawing.arc(centre[0], centre[1], radius, 0, 7);
  drawing.fillStyle = DARK;
  drawing.fill();
  drawing.strokeStyle = BODY_COLOUR;
  drawing.lineWidth = radius * 0.45;
  drawing.stroke();
}
const meanPlace = (places: readonly Place[]): Place => placeFrom((axis) => places.reduce((sum, place) => sum + place[axis], 0) / places.length);
const faceOf = (joints: BodyJoints) => joints.slice(0, FACE_JOINTS).filter((joint) => joint !== null);
// Draws his shadow, the limbs (dashed: not sure) and the head.
// Those in `placed` were put there by the solver's body: hollow, on a fainter limb. The limbs to those in `faint`, which the
// ball placed, are faint, as on the page of the scenes.
function drawPerson(
  toCanvas: ToCanvas, focal: number, joints: BodyJoints, sure: ReadonlySet<Bone>, bodyColour: string, thickness: number,
  placed: ReadonlySet<number> = new Set(), faint: ReadonlySet<number> = new Set(),
): void {
  const limbs = COCO_BONES.flatMap((bone) => {
    const from = joints[bone[0]];
    const to = joints[bone[1]];
    return from && to ? [{ from, to, isSure: sure.has(bone), isPlaced: placed.has(bone[0]) || placed.has(bone[1]), isFaint: faint.has(bone[0]) || faint.has(bone[1]) }] : [];
  });
  for (const { from, to } of limbs) line(onBody, [toCanvas(onGrass(from)), toCanvas(onGrass(to))], `${DARK}70`, 6 * thickness);
  for (const { from, to, isSure, isPlaced, isFaint } of limbs) {
    onBody.globalAlpha = isFaint ? WEAK_OPACITY : 1;
    onBody.setLineDash(isSure ? [] : [4 * thickness, 9 * thickness]);
    line(onBody, [toCanvas(from), toCanvas(to)], isPlaced ? `${bodyColour}80` : isSure ? bodyColour : `${bodyColour}aa`, (isSure ? 7 : 4) * thickness);
  }
  onBody.globalAlpha = 1;
  onBody.setLineDash([]);
  for (const which of placed) {
    const joint = joints[which];
    if (which >= FACE_JOINTS && joint) drawPlacedJoint(onBody, toCanvas(joint), 7 * thickness);
  }
  const [leftShoulder, rightShoulder] = joints.slice(5, 7);
  const face = faceOf(joints);
  if (!face.length) return;
  const head = toCanvas(meanPlace(face));
  if (leftShoulder && rightShoulder) line(onBody, [toCanvas(meanPlace([leftShoulder, rightShoulder])), head], bodyColour, 7 * thickness);
  if (head) drawDisc(head, 0.11 * focal / head[2], bodyColour);
}
// Writes a shirt number above a head.
function drawShirtNumber(toCanvas: ToCanvas, joints: BodyJoints | null, shirtNumber: number | null, textColour: string): void {
  const face = joints ? faceOf(joints) : [];
  if (shirtNumber === null || !face.length) return;
  const [forward, sideways, up] = meanPlace(face);
  const above = toCanvas([forward, sideways, up + 0.35]);
  if (!above) return;
  onBody.font = `700 ${1.3 * rootFontSize()}px system-ui, sans-serif`;
  onBody.textAlign = 'center';
  onBody.textBaseline = 'bottom';
  onBody.lineWidth = 4;
  onBody.strokeStyle = DARK;
  onBody.strokeText(String(shirtNumber), above[0], above[1]);
  onBody.fillStyle = textColour;
  onBody.fillText(String(shirtNumber), above[0], above[1]);
}
// Draws our half of the pitch as one green field, cut off just in front of the eye.
function drawGround(toCanvas: ToCanvas, middle: GroundPlace, metresOff: number, farEnd = 56, middleHeight = 0.8): void {
  const depthAt = ([forward, sideways]: GroundPlace) => (
    metresOff + (-(forward - middle[0]) * Math.sin(turn) + (sideways - middle[1]) * Math.cos(turn)) * Math.cos(tilt) + middleHeight * Math.sin(tilt) - 0.6
  );
  const corners: readonly GroundPlace[] = [[-4, -38], [farEnd, -38], [farEnd, 38], [-4, 38]];
  const visible = corners.flatMap((corner, index): GroundPlace[] => {
    const next = present(corners[(index + 1) % corners.length]);
    const depth = depthAt(corner);
    const nextDepth = depthAt(next);
    const isCut = depth > 0 !== nextDepth > 0;
    return [...(depth > 0 ? [corner] : []), ...(isCut ? [mix(corner, next, depth / (depth - nextDepth))] : [])];
  });
  onBody.beginPath();
  for (const [forward, sideways] of visible) {
    const point = toCanvas([forward, sideways, 0]);
    if (point) onBody.lineTo(point[0], point[1]);
  }
  onBody.fillStyle = GRASS;
  onBody.fill();
}
// Draws the measured points as marks, the one path, and the ball on it. Dashed and grey where the run does not
// trust its ball, or the path is the page's own.
function drawBall(ball: BallEvent, toCanvas: ToCanvas, time: number, focal: number, thickness: number): void {
  const flight = flightOf(ball);
  const isSure = ball.verdict === 'good' && flight?.fittedBy !== 'page';
  const ballColour = isSure ? '#ffffff' : '#c3c9d6';
  const dot = (place: Place, metres: number, fill: string) => {
    const point = toCanvas(place);
    if (point) drawDisc(point, Math.max(metres * focal / point[2], 2), fill);
  };
  if (flight) {
    const pathTo = (from: number, to: number) => range(0, 24).map((part) => toCanvas(flight.placeAt(from + (to - from) * part / 24)));
    const reached = between(0, time, flight.until);
    onBody.setLineDash(isSure ? [] : [5 * thickness, 6 * thickness]);
    line(onBody, pathTo(0, flight.until), `${ballColour}${isSure ? '60' : '80'}`, (isSure ? 2 : 2.5) * thickness);
    if (isSure && reached > 0) line(onBody, pathTo(0, reached), ballColour, 3 * thickness);
    onBody.setLineDash([]);
  }
  const off = viewsOff(ball);
  for (const point of ballPoints()) dot(point.position, 0.03, isDoubtful(point, off) ? `${ballColour}48` : point.t <= time ? ballColour : `${ballColour}90`);
  const ballNow = ballAt(ball, time);
  if (!ballNow) return;
  const shadow = toCanvas(onGrass(ballNow));
  if (shadow) {
    const radius = ball.radius * focal / shadow[2];
    onBody.beginPath();
    onBody.ellipse(shadow[0], shadow[1], radius, radius * Math.max(0.15, Math.sin(tilt)), 0, 0, 7);
    onBody.fillStyle = `${DARK}70`;
    onBody.fill();
  }
  dot(ballNow, ball.radius, ballColour);
}

// Where the 3D panel looks: along with the body, smoothly.
interface MotionPath {
  readonly of: MotionEvent;
  readonly middles: readonly GroundPlace[];
  readonly foot: readonly (Place | null)[];
}
let knownPath: MotionPath | null = null;
function pathOf(motion: MotionEvent, bodies: readonly BodyJoints[]): MotionPath {
  if (knownPath?.of === motion) return knownPath;
  const mean = (places: readonly (Place | GroundPlace)[]): GroundPlace => {
    const meanOn = (axis: 0 | 1) => places.reduce((sum, place) => sum + place[axis], 0) / places.length;
    return [meanOn(0), meanOn(1)];
  };
  const middles = bodies.map((body) => mean(body.filter((joint) => joint !== null)));
  const foot = motion.names.indexOf(motion.kicking_foot);
  knownPath = {
    of: motion,
    middles: middles.map((_, index) => mean(middles.slice(Math.max(0, index - 6), index + 7))),
    foot: bodies.map((body) => body[foot] ?? null),
  };
  return knownPath;
}
function drawMotion(motion: MotionEvent, bodies: readonly BodyJoints[]): void {
  const path = pathOf(motion, bodies);
  const time = motionTime();
  const moment = Math.max(0, motion.times.findLastIndex((stored) => stored <= time));
  const before = present(path.middles[moment]);
  const after = path.middles[moment + 1] ?? before;
  const start = present(motion.times[moment]);
  const next = motion.times[moment + 1];
  const joints = bodyNow(bodies);
  drawBody(joints, {
    middle: mix(before, after, next === undefined ? 0 : (time - start) / (next - start)),
    footPath: path.foot, moment, foot: joints[motion.names.indexOf(motion.kicking_foot)] ?? null, time,
  });
}
function noBodyOnShow(): void {
  if (hasBodyOnShow) emptyBodyCanvas();
  hasBodyOnShow = false;
}
function draw3d(): void {
  if (storedScene) { drawStoredScene(storedScene); return; }
  const whole = wholeOnShow();
  if (whole) {
    setText(page.bodyLabel, run.whole?.scene ? '' : 'Whole move, so far');
    hasBodyOnShow = true;
    drawPlayers(whole);
    return;
  }
  const turnsItself = !heldAt && !CALM.matches;
  if (run.motion?.joints && view?.why !== 'body') {
    setText(page.bodyLabel, run.motion.provisional ? `From ${fromViews(run.motion)}` : '');
    hasBodyOnShow = true;
    if (turnsItself && !isOnlyBody) turn += 0.0015;
    drawMotion(run.motion, run.motion.joints);
    return;
  }
  if (run.body && !run.tracks.size) {
    setText(page.bodyLabel, run.body.joints && !isDone('body3d') ? `From ${fromViews(run.body)}` : '');
    if (!run.body.joints) { noBodyOnShow(); return; }
    if (turnsItself && !isOnlyBody) turn += 0.003;
    hasBodyOnShow = true;
    drawBody(run.body.joints, null);
    return;
  }
  const track = run.tracks.get(view?.shot ?? -1) ?? run.tracks.get(run.lastTrack ?? -1);
  setText(page.bodyLabel, track ? '3D' : '3D next');
  if (!track) { noBodyOnShow(); return; }
  hasBodyOnShow = true;
  const firstFrame = present(track.t[0]);
  const frameSpan = Math.max(1, present(track.t.at(-1)) - firstFrame);
  const frame = firstFrame + (nowSeconds() * framesPerSecond() / 4) % frameSpan; // its own loop, quarter speed
  if (turnsItself) turn += 0.003;
  drawOldScene(bodyCanvas, {
    pitch: PITCH, bones: PROJECT_BONES, body: at(track, frame, 1e9), ball: track.ball && at(track.ball, frame, 1e9), turn, tilt, colour: TRACK_COLOUR,
  });
}

// ---- a stored scene: live.html?scene=NAME. Several players and the ball on one clock, read from scenes/NAME.json.
// Nothing is worked out here

interface AboutScene {
  readonly title: string;
  readonly hand: string; // what was chosen by hand
  readonly numbers?: Readonly<Partial<Record<string, number>>>; // the shirts, by role
}
const LONG_PASS_BY_HAND = 'By hand: the picture of the pass in each view, and which player is the passer. The passer and the scorer were checked by eye on cut-outs, to be sure who is who. 19 pictures of the scorer were dropped where a pose was more than 25 cm off. Who the passer is has not been confirmed.';
const ABOUT_SCENES: Partial<Record<string, AboutScene>> = {
  'seriea-pass': {
    title: 'Serie A: the long pass and the shot',
    hand: 'The pictures of the pass, and which player made it, were chosen by hand. Who he is has not been confirmed.',
  },
  'seriea-pass-long': { title: 'Serie A: the pass, the trap, the shot and the goal', hand: LONG_PASS_BY_HAND },
  'seriea-pass-all': {
    title: 'Serie A: the pass, the shot, the keeper and three defenders',
    hand: `${LONG_PASS_BY_HAND} The defenders were found by rule: everyone near the ball's path. They were told apart across views by where they stand. Their team and who is who were checked by eye on sample pictures.`,
    numbers: { 'defender 1': 5, 'defender 2': 25, 'defender 3': 4 },
  },
  'yamal-all': {
    title: 'Lamine Yamal: the shot, the keeper, six defenders and two teammates',
    hand: 'The players were found by rule: everyone near the ball or the scorer, and the keeper as the man nearest the middle of the goal at the shot. One limit was widened by hand, after shirt number 13 showed that two tracks were one man. Who is who was checked by eye on cut-outs, and the shirt numbers were read by eye.',
    numbers: { scorer: 19, 'defender 1': 17, 'defender 2': 14, 'defender 3': 8, 'defender 4': 13, 'defender 5': 22, 'defender 6': 4, 'teammate 1': 7, 'teammate 2': 10 },
  },
};
const PASSER_COLOUR = PITCH_COLOUR;
const ROLE_COLOURS: Partial<Record<string, string>> = { passer: PASSER_COLOUR, scorer: BODY_COLOUR, keeper: TRACK_COLOUR };
const DEFENDER_COLOURS = ['#ffd699', '#ff9f1c', '#e8560a'];
const SCENE_SPEEDS = [1, 0.5, 0.25];
const GRASS_END = 70; // metres from the goal line to where the drawn grass stops
// Returns a player's colour: one family of shades a team.
function roleColour(role: string): string {
  const defender = /^defender (\d+)$/.exec(role)?.[1];
  if (defender) return present(DEFENDER_COLOURS[(Number(defender) - 1) % DEFENDER_COLOURS.length]);
  return ROLE_COLOURS[role] ?? '#b8c0cc';
}
const LONGEST_STEP = 0.05; // seconds: points further apart are a gap, and nothing is drawn in it
const CLOCK_ROUNDING = 0.01; // seconds: of the clock on the screen
const range = (from: number, to: number) => Array.from({ length: Math.round(to - from) + 1 }, (_, index) => from + index);
const FAR_PITCH: readonly (readonly Place[])[] = [
  range(-34, 34).map((sideways): Place => [52.5, between(-33.94, sideways, 33.94), 0]),
  range(0, 72).map((part): Place => [52.5 + 9.09 * Math.cos(part * Math.PI / 36), 9.09 * Math.sin(part * Math.PI / 36), 0]),
  ...[33.94, -33.94].map((sideways) => [52.5, ...range(53, GRASS_END)].map((forward): Place => [forward, sideways, 0])),
];
const SPOTS: readonly Place[] = [[11, 0, 0], [52.5, 0, 0]];

type LookName = 'whole' | 'ball' | 'kick';
interface PlayedScene extends StoredScene {
  readonly longestStep: number; // between two of a player's bodies, in seconds
  readonly name: string;
  readonly scorer: ScenePlayer | null;
  readonly ballTimes: NumberList;
  readonly from: number;
  readonly to: number;
  readonly middle: Place;
  readonly width: number;
  time: number;
  plays: boolean;
  speed: number;
  look: LookName;
  clock: number;
}
let storedScene: PlayedScene | null = null;

interface SpotBetween { readonly before: number; readonly after: number; readonly share: number }
// Returns the two neighbouring instants round a time, or null where there is no data at it.
function spotBetween(times: NumberList, time: number, longestStep = LONGEST_STEP): SpotBetween | null {
  const before = times.findLastIndex((stored) => stored <= time);
  const earlier = times[before];
  const later = times[before + 1];
  if (earlier !== undefined && later !== undefined && later - earlier <= longestStep) {
    return { before, after: before + 1, share: (time - earlier) / (later - earlier) };
  }
  if (earlier !== undefined && time - earlier <= CLOCK_ROUNDING) return { before, after: before, share: 0 };
  return later !== undefined && later - time <= CLOCK_ROUNDING ? { before: before + 1, after: before + 1, share: 0 } : null;
}
function poseOf(player: ScenePlayer, time: number, longestStep: number): BodyJoints | null {
  const spot = spotBetween(player.times, time, longestStep);
  if (!spot) return null;
  const after = present(player.joints[spot.after]);
  return present(player.joints[spot.before]).map((joint, index) => {
    const next = after[index];
    return joint && next ? mix(joint, next, spot.share) : null;
  });
}
function sceneBallAt(shown: PlayedScene, time: number): { readonly xyz: Place; readonly kind: 'measured' | 'fitted' } | null {
  const spot = spotBetween(shown.ballTimes, time);
  if (!spot) return null;
  const before = present(shown.ball[spot.before]);
  const after = present(shown.ball[spot.after]);
  return { xyz: mix(before.xyz, after.xyz, spot.share), kind: before.kind === 'measured' && after.kind === 'measured' ? 'measured' : 'fitted' };
}
// Returns where the eye looks: along the points, smoothed and carried over the gaps. Only the eye: nothing is drawn from this.
function aimAlong<Point extends NumberList>(times: NumberList, points: readonly Point[], time: number): Point {
  const pointAt = (moment: number): Point => {
    const index = times.findLastIndex((stored) => stored <= moment);
    if (index < 0) return present(points[0]);
    if (index >= times.length - 1) return present(points[times.length - 1]);
    const start = present(times[index]);
    return mix(present(points[index]), present(points[index + 1]), (moment - start) / (present(times[index + 1]) - start));
  };
  const around = range(-5, 5).map((step) => pointAt(time + step * 0.02));
  return eachAxis(present(points[0]), (_, axis) => around.reduce((sum, point) => sum + present(point[axis]), 0) / around.length);
}
const headingFrom = (from: Place, to: Place) => Math.atan2(to[1] - from[1], to[0] - from[0]);
const ballHeading = (ball: StoredScene['ball']) => headingFrom(present(ball[0]).xyz, present(ball.at(-1)).xyz);

// The eye: turn and tilt to start with, what it looks at, how many metres off (whole: far enough to have it all in).
interface SceneLook {
  readonly name: string;
  readonly open: (shown: PlayedScene) => readonly [turn: number, tilt: number];
  readonly middle: (shown: PlayedScene) => Place;
  readonly metresOff: (shown: PlayedScene, focal: number, width: number) => number;
}
const SCENE_LOOKS: Readonly<Record<LookName, SceneLook>> = {
  whole: {
    name: 'Whole scene', open: (shown) => [ballHeading(shown.ball), 0.2],
    middle: (shown) => shown.middle, metresOff: (shown, focal, width) => 1.2 * shown.width * focal / width,
  },
  ball: {
    name: 'Follow the ball', open: (shown) => [ballHeading(shown.ball) + 0.45, 0.14],
    middle: (shown) => aimAlong(shown.ballTimes, shown.ball.map((point) => point.xyz), shown.time), metresOff: () => 26,
  },
  kick: {
    name: "The scorer's kick", open: (shown) => [ballHeading(shown.ball.filter((point) => point.t >= 0)), 0.18],
    middle: (shown) => {
      const scorer = present(shown.scorer);
      const [forward, sideways] = aimAlong(scorer.times, scorer.track, shown.time);
      return [forward, sideways, 0.9];
    },
    metresOff: () => 11,
  },
};
function lookAt(shown: PlayedScene, look: LookName): void {
  shown.look = look;
  [turn, tilt] = SCENE_LOOKS[look].open(shown);
  distance = 1;
  // elsewhere on the clock he is not there to look at
  if (look === 'kick' && shown.scorer && !spotBetween(shown.scorer.times, shown.time)) shown.time = present(shown.scorer.times[0]);
  for (const choice of page.sceneLooks.querySelectorAll('button')) choice.setAttribute('aria-pressed', String(choice.dataset.look === look));
}
function jumpTo(shown: PlayedScene, time: number): void {
  shown.time = between(shown.from, time, shown.to);
  shown.plays = false;
}
function playOrPauseScene(): void {
  if (!storedScene) return;
  storedScene.plays = !storedScene.plays;
  if (storedScene.plays && storedScene.time >= storedScene.to) {
    storedScene.time = storedScene.look === 'kick' ? present(storedScene.scorer?.times[0]) : storedScene.from;
  }
}

// ---- how good a stored scene is, from its own `quality`

const viewCounts = (...stretches: readonly Readonly<Record<string, number>>[]) => (
  [...new Set(stretches.flatMap((byViews) => Object.keys(byViews).filter((views) => byViews[views])))].map(Number).sort(upwards)
);
// The ball from the trap into the goal.
function goalNote(ball: BallToGoal | undefined): string | null {
  const before = ball?.parts?.['trap to shot'];
  const after = ball?.parts?.['after the shot, all'];
  const goalLine = ball?.goal_line;
  if (!ball || !before || !after || !goalLine) return null;
  const views = viewCounts(before.by_views, after.by_views);
  return `Ball from the trap into the goal: ${before.instants + after.instants} points, ${ball.fitted} fitted. Each was measured by ${views[0]} to ${views.at(-1)} views. The views miss it by ${before.miss_cm_middle} cm (middle) before the shot and ${after.miss_cm_middle} cm after, ${Math.max(before.miss_cm_worst, after.miss_cm_worst)} cm at worst. It crosses the goal line ${goalLine.t.toFixed(1)} s after the shot, ${Math.abs(goalLine.xyz[1]).toFixed(1)} m from the middle of the goal and ${goalLine.xyz[2].toFixed(1)} m up.`;
}
function beforePassNote(ball: BallBeforePass | undefined): string | null {
  if (!ball) return null;
  const views = viewCounts(ball.by_views);
  return `Ball before the pass: ${ball.measured} points, each measured by ${views[0]} to ${views.at(-1)} views. The views miss it by ${ball.miss_cm[0]} cm (middle), ${ball.miss_cm[1]} cm at worst.`;
}
// The touches found by rule, beside the choices made by hand.
const ruleNote = (rule: SceneQuality['touches_found_by_rule']) => rule
  && `A rule also found these touches in the ball's path and named who made them (${rule.touches.map((touch) => `${touch.event}: ${touch.named}`).join(', ')}). The views were still lined up by hand.`;
// The goalkeeper and the ball off him.
function keeperNotes(quality: KeeperQuality | undefined, keeper: ScenePlayer | undefined): string[] {
  if (!quality || !keeper) return [];
  const misses = Object.values(quality.miss_cm_middle).sort(upwards);
  const tracked = `Keeper: ${quality.verdict} by our own checks. He is tracked from ${Math.abs(present(keeper.times[0])).toFixed(1)} s before the shot to ${present(keeper.times.at(-1)).toFixed(1)} s after it. The views miss his joints by ${misses[0]} to ${misses.at(-1)} cm (middle).`;
  const { deflection } = quality;
  if (!deflection) return [tracked];
  const climb = ([forward, sideways, up]: Place) => Math.round(Math.atan2(up, Math.hypot(forward, sideways)) * 180 / Math.PI);
  const nearest = (deflection.joints ?? []).slice(0, 2).map(([joint, metres]) => `${joint.replace('_', ' ')} (${Math.round(metres * 100)} cm)`);
  return [tracked, `When the ball hit him, his ${nearest.join(' and ')} were nearest it. We cannot settle whether it was his leg or his arm. After it hit him, the ball's climb went from about ${climb(deflection.velocity_before_ms)} to about ${climb(deflection.velocity_after_ms)} degrees.`];
}
function defenderNote(others: SceneQuality['others']): string | null {
  const defenders = Object.entries(others?.men ?? {}).filter(([role]) => role.startsWith('defender')).map(([, player]) => player);
  if (!defenders.length) return null;
  const spanWords = (values: NumberList) => {
    const low = Math.min(...values);
    const high = Math.max(...values);
    return low === high ? `${low}` : `${low} to ${high}`;
  };
  const verdicts = [...new Set(defenders.flatMap((player) => player.verdicts))].join(' or ');
  return `Defenders: ${defenders.length}, each tracked for ${spanWords(defenders.map((player) => Number(player.seconds.toFixed(1))))} s. The views miss their joints by ${spanWords(defenders.map((player) => player.joints_miss_cm[0]))} cm (middle), ${Math.max(...defenders.map((player) => player.joints_miss_cm[1]))} cm at worst. By our own checks: ${verdicts}.`;
}
function sceneNotes(quality: SceneQuality, about: AboutScene | undefined, players: readonly ScenePlayer[]): string[] {
  const apart = [...(quality.cameras ?? '').matchAll(/: (\d+\.\d+)/g)].map((match) => Number(match[1]));
  const failedChecks = (part: CheckedPart) => (part.why ?? []).map((why) => present(why.split(':')[0]).replace(/, m$/, '')).join('; ');
  const passerMisses = Object.values(quality.passer_joints?.miss_cm_middle ?? {}).sort(upwards);
  const flight = quality.ball_pass_to_trap;
  return [
    quality.note,
    apart.length && `The passer's cameras were fitted separately from the scorer's. For the same shots the camera places differ by ${Math.min(...apart).toFixed(1)} to ${Math.max(...apart).toFixed(1)} m.`,
    about?.hand,
    quality.passer_joints && `Passer: ${quality.passer_joints.verdict} by our own checks. The views miss his joints by ${passerMisses.filter((_, index) => index === 0 || index === passerMisses.length - 1).join(' to ')} cm (middle).`,
    beforePassNote(quality.ball_before_the_pass),
    flight && `Ball in flight: ${flight.measured} points measured, ${flight.fitted} fitted.`,
    goalNote(quality.ball_trap_to_goal),
    ruleNote(quality.touches_found_by_rule),
    quality.scorer && `Scorer: ${quality.scorer.verdict}. Checks failed: ${failedChecks(quality.scorer)}.`,
    quality.ball_at_shot && `Ball at the shot: ${quality.ball_at_shot.verdict}. Checks failed: ${failedChecks(quality.ball_at_shot)}.`,
    ...keeperNotes(quality.keeper, players.find((player) => player.role === 'keeper')),
    defenderNote(quality.others),
    'Between two neighbouring instants (at most 0.05 s apart) things move in a straight line. Where nothing was measured, nothing is drawn.',
  ].filter(isTruthy);
}

// Returns a player with his path on the ground: the middle of his hips.
function playerFrom({ role, times, joints, placed_from_ball: placed }: FormatPlayer): ScenePlayer {
  const bodies = times.flatMap((time, index) => {
    const body = joints[index];
    const found = body?.filter((joint) => joint !== null) ?? [];
    if (!body || !found.length) return [];
    const hips = body.slice(11, 13).filter((joint) => joint !== null);
    const [forward, sideways] = meanPlace(hips.length ? hips : found);
    return [{ time, body, place: [forward, sideways] as const }];
  });
  return {
    role, times: bodies.map(({ time }) => time), joints: bodies.map(({ body }) => body), track: bodies.map(({ place }): GroundPlace => [...place]),
    placedFromBall: placedJointsIn(placed),
  };
}
// Returns a scene in either format as the page plays it.
function toStoredScene(scene: StoredScene | FormatScene): StoredScene {
  if (!('points' in scene.ball)) return scene as StoredScene;
  const { players, ball, events, quality } = scene as FormatScene;
  return {
    players: players.map(playerFrom).filter(({ times }) => times.length), ball: ball.points,
    events: events.flatMap(({ name, t }) => (t === null ? [] : [{ name, t }])), ...(quality?.note && { quality: { note: quality.note } }),
  };
}
async function fetchScene(name: string): Promise<StoredScene | null> {
  try {
    const answer = await fetch(`scenes/${encodeURIComponent(name)}.json`);
    return answer.ok ? toStoredScene(await answer.json() as StoredScene | FormatScene) : null;
  } catch { return null; }
}
// Returns a scene ready to play from its start.
function played(loaded: StoredScene, name: string): PlayedScene {
  const { players, ball } = loaded;
  const ballTimes = ball.map((point) => point.t);
  const times = [...players.flatMap((player) => player.times), ...ballTimes];
  const spots: GroundPlace[] = [
    ...players.flatMap((player) => player.track), ...ball.map((point): GroundPlace => [point.xyz[0], point.xyz[1]]), [0, -3.72], [0, 3.72],
  ];
  const direction = ballHeading(ball);
  const from = Math.min(...times);
  return {
    ...loaded, name, ballTimes, from, to: Math.max(...times), longestStep: LONGEST_STEP,
    scorer: players.find((player) => player.role === 'scorer') ?? null,
    middle: [middleOf(spots.map((spot) => spot[0])), middleOf(spots.map((spot) => spot[1])), 2],
    width: spanOf(spots.map(([forward, sideways]) => forward * Math.cos(direction) + sideways * Math.sin(direction))),
    time: from, plays: !CALM.matches, speed: 1, look: 'whole', clock: nowSeconds(),
  };
}
async function openScene(name: string): Promise<void> {
  const loaded = await fetchScene(name);
  if (!loaded) { showOnlyBody(false); fail('No stored scene of this name'); paint(); return; }
  const shown = played(loaded, name);
  storedScene = shown;
  fillScenePanel(shown);
  page.scene.hidden = false;
  document.body.classList.add('scene');
  setText(page.bodyLabel, '');
  showOnlyBody(true);
  lookAt(shown, 'whole');
  paint();
  stackEvents();
}
function fillScenePanel(shown: PlayedScene): void {
  const { players, ball } = shown;
  const about = ABOUT_SCENES[shown.name];
  const partOf = (time: number) => (time - shown.from) / (shown.to - shown.from);
  const placeOn = (time: number) => `calc(8px + (100% - 16px) * ${partOf(time)})`; // 8 px: half the slider's knob
  page.sceneSays.replaceChildren(
    element('b', { textContent: 'Stored scene' }), element('span', { textContent: about?.title ?? shown.name }),
    element('p', { textContent: 'Worked out earlier, from the video. This page only plays it.' }),
  );
  const keyRow = (key: string, className: string, rowColour: string, words: string) => {
    const row = element('li', {}, element('i', { className }), words, element('small', { textContent: 'no data now' }));
    row.dataset.key = key;
    row.style.setProperty('--c', rowColour);
    return row;
  };
  page.sceneKey.replaceChildren(
    ...players.map((player) => keyRow(player.role, 'person', roleColour(player.role), legendName(player, shirtOf(player, shown)))),
    ...(players.some((player) => player.role === 'passer') ? [keyRow('', 'path', PASSER_COLOUR, "the passer's path on the ground")] : []),
    keyRow('ball', 'measured', '#fff', 'the ball, measured'),
    ...(ball.some((point) => point.kind === 'fitted') ? [keyRow('', 'fitted', TRAIL_COLOUR, 'the ball, fitted (not measured)')] : []),
  );
  page.sceneLooks.replaceChildren(...entriesOf(SCENE_LOOKS).filter(([look]) => look !== 'kick' || shown.scorer).map(([look, { name }]) => {
    const choice = element('button', { type: 'button', textContent: name, onclick: () => lookAt(shown, look) });
    choice.dataset.look = look;
    return choice;
  }));
  page.sceneNote.replaceChildren(
    element('summary', { textContent: 'How good is this?' }),
    element('ul', {}, ...sceneNotes(shown.quality ?? {}, about, players).map((textContent) => element('li', { textContent }))),
  );
  const speedButtons = SCENE_SPEEDS.map((speed) => element('button', {
    type: 'button', textContent: `${speed}x`, ariaPressed: String(speed === 1),
    onclick: () => {
      shown.speed = speed;
      speedButtons.forEach((choice, index) => choice.setAttribute('aria-pressed', String(SCENE_SPEEDS[index] === speed)));
    },
  }));
  page.sceneSpeeds.replaceChildren(...speedButtons);
  page.sceneEvents.replaceChildren(...shown.events.map((sceneEvent) => {
    const mark = element('button', { type: 'button', textContent: capitalised(sceneEvent.name), onclick: () => jumpTo(shown, sceneEvent.t) });
    mark.style.left = placeOn(sceneEvent.t);
    return mark;
  }));
  const spanBar = (times: NumberList, barColour: string) => element('div', {}, ...stretchesOf(times).map(([start, end]) => {
    const stretch = element('i');
    stretch.style.cssText = `left:${placeOn(start)};width:calc((100% - 16px) * ${partOf(end) - partOf(start)});background:${barColour}`;
    return stretch;
  }));
  page.sceneSpans.replaceChildren(...players.map((player) => spanBar(player.times, roleColour(player.role))), spanBar(shown.ballTimes, '#fff'));
  Object.assign(page.sceneTime, { min: String(shown.from), max: String(shown.to), step: 'any', value: String(shown.time) });
}
// Puts each label on the timeline in the lowest row where it covers no other.
function stackEvents(): void {
  const rowEnds: number[] = [];
  for (const label of page.sceneEvents.querySelectorAll('button')) {
    const width = label.offsetWidth;
    const left = label.offsetLeft - width / 2;
    const free = rowEnds.findIndex((end) => left >= end + 2);
    const row = free < 0 ? rowEnds.length : free;
    rowEnds[row] = left + width;
    if (row) label.style.setProperty('--row', String(row)); else label.style.removeProperty('--row');
  }
  if (rowEnds.length > 1) page.sceneEvents.style.setProperty('--rows', String(rowEnds.length - 1));
  else page.sceneEvents.removeAttribute('style');
}
addEventListener('resize', () => { if (storedScene) stackEvents(); else paint(); });
// Returns the number on a player's shirt: the scene's own wins.
const shirtOf = (player: ScenePlayer, shown: PlayedScene): number | null => (
  player.number ?? shown.quality?.others?.men?.[player.role]?.number ?? ABOUT_SCENES[shown.name]?.numbers?.[player.role] ?? null
);
// Returns "the keeper"; "defender 1", with his shirt number where there is one.
function legendName({ role }: ScenePlayer, shirtNumber: number | null): string {
  const name = / \d+$/.test(role) ? role : `the ${role}`;
  return shirtNumber === null ? name : `${name} (${shirtNumber})`;
}
// Returns the stretches with data.
function stretchesOf(times: NumberList): [start: number, end: number][] {
  const stretches: [number, number][] = [];
  times.forEach((time, index) => {
    const current = stretches.at(-1);
    if (current && time - present(times[index - 1]) <= LONGEST_STEP) current[1] = time;
    else stretches.push([time, time]);
  });
  return stretches;
}
function closeScene(): void {
  if (!storedScene) return;
  storedScene = null;
  page.scene.hidden = true;
  document.body.classList.remove('scene');
  emptyBodyCanvas();
  showOnlyBody(false);
  changeAddress((address) => address.searchParams.delete('scene'));
}
page.scenePlay.onclick = playOrPauseScene;
page.sceneTime.oninput = () => { if (storedScene) jumpTo(storedScene, Number(page.sceneTime.value)); };

function drawStoredScene(shown: PlayedScene): void {
  const clock = nowSeconds();
  const passed = Math.min(0.1, clock - shown.clock);
  shown.clock = clock;
  if (shown.plays) {
    shown.time = Math.min(shown.to, shown.time + passed * shown.speed);
    if (shown.time >= shown.to) shown.plays = false;
  }
  drawPlayers(shown);
  const { time, players } = shown;
  page.sceneTime.value = String(time);
  setText(page.scenePlay, shown.plays ? '\u275a\u275a' : '\u25b6');
  setText(page.sceneWhen, `${Math.abs(time) < 0.005 ? '' : time < 0 ? '\u2212' : '+'}${Math.abs(time).toFixed(2)} s`);
  const onShow = new Set([...players.filter((player) => poseOf(player, time, shown.longestStep)).map((player) => player.role), ...(sceneBallAt(shown, time) ? ['ball'] : [])]);
  for (const row of page.sceneKey.querySelectorAll('li')) if (row.dataset.key) row.classList.toggle('none', !onShow.has(row.dataset.key));
}
// Draws a scene at its moment: the pitch, the ball's points, the players.
function drawPlayers(shown: PlayedScene): void {
  const canvas = clearBodyCanvas();
  if (!canvas) return;
  const { width, height } = canvas;
  const { time, players, ball } = shown;
  const focal = Math.min(height * 2.7, width * 3.4);
  const look = SCENE_LOOKS[shown.look];
  const middle = look.middle(shown);
  const metresOff = look.metresOff(shown, focal, width) * distance;
  const thickness = between(0.5, focal / metresOff / 115, 4);
  const toCanvas = canvasPlacer({ middle, metresOff, focal, centre: [width / 2, height * 0.5] });
  const disc = (place: Place, metres: number, discColour: string, leastRadius = 0, isHollow = false) => {
    const point = toCanvas(place);
    if (!point) return;
    const radius = Math.max(metres * focal / point[2], leastRadius);
    if (!isHollow) { drawDisc(point, radius, discColour); return; }
    onBody.beginPath();
    onBody.arc(point[0], point[1], radius, 0, 7);
    onBody.strokeStyle = discColour;
    onBody.lineWidth = Math.max(1.5, 1.5 * thickness);
    onBody.stroke();
  };
  drawGround(toCanvas, [middle[0], middle[1]], metresOff, GRASS_END, middle[2]);
  for (const pitchLine of [...PITCH, ...FAR_PITCH]) line(onBody, pitchLine.map(toCanvas), LINE_COLOUR, 2);
  for (const spot of SPOTS) disc(spot, 0.11, LINE_COLOUR, 1.5);
  const passer = players.find((player) => player.role === 'passer');
  if (passer) { // his path, broken where he was not measured
    const pathUntil = (count: number) => passer.track.slice(0, count).flatMap(([forward, sideways], index) => {
      const point = toCanvas([forward, sideways, 0]);
      return index && present(passer.times[index]) - present(passer.times[index - 1]) > LONGEST_STEP ? [null, point] : [point];
    });
    line(onBody, pathUntil(passer.track.length), `${PASSER_COLOUR}70`, 2);
    line(onBody, pathUntil(passer.times.findLastIndex((stored) => stored <= time) + 1), PASSER_COLOUR, 3);
  }
  // the ball's points: joined only where they follow one another; a line that touches a fitted point is dashed
  ball.forEach((point, index) => {
    const before = ball[index - 1];
    if (!before || point.t - before.t > LONGEST_STEP) return;
    const isMeasured = point.kind === 'measured' && before.kind === 'measured';
    onBody.setLineDash(isMeasured ? [] : [3, 4]);
    line(onBody, [toCanvas(before.xyz), toCanvas(point.xyz)], `${isMeasured ? '#ffffff' : TRAIL_COLOUR}${point.t <= time ? 'd0' : '60'}`, 1.2);
  });
  onBody.setLineDash([]);
  for (const point of ball) {
    if (point.kind === 'measured') disc(point.xyz, 0.03, point.t <= time ? '#ffffff' : '#ffffff80', 1.8);
    else disc(point.xyz, 0.05, TRAIL_COLOUR, 3.5, true);
  }
  const drawnPlayers = players.map((player) => ({ player, joints: poseOf(player, time, shown.longestStep) }));
  for (const { player, joints } of drawnPlayers) {
    if (joints) drawPerson(toCanvas, focal, joints, new Set(COCO_BONES), roleColour(player.role), thickness, new Set(), jointsPlacedFromBall(player, time));
  }
  // after all the bodies, so no body covers a number
  for (const { player, joints } of drawnPlayers) drawShirtNumber(toCanvas, joints, shirtOf(player, shown), roleColour(player.role));
  const ballNow = sceneBallAt(shown, time);
  if (ballNow) {
    const isMeasured = ballNow.kind === 'measured';
    const below = onGrass(ballNow.xyz);
    disc(below, 0.11, `${DARK}90`, 3);
    onBody.setLineDash([2, 5]);
    line(onBody, [toCanvas(below), toCanvas(ballNow.xyz)], '#ffffff70', 1);
    onBody.setLineDash([]);
    disc(ballNow.xyz, 0.11, isMeasured ? '#ffffff' : TRAIL_COLOUR, 5, !isMeasured);
  }
  // what is on the canvas now, in metres: for checking from the console
  Object.assign(window, { drawnScene: { t: time, ...Object.fromEntries(drawnPlayers.map(({ player, joints }) => [player.role, joints])), ball: ballNow } });
}

function drawEverything(): void {
  if (run.video) page.playhead.style.left = `${100 * Math.min(1, video.currentTime * run.video.fps / frameCount())}%`;
  moveMotion();
  drawVideo();
  draw3d();
  drawMap();
  requestAnimationFrame(drawEverything);
}

// ---- starting a run

function loadVideo(url: string): void {
  video.src = url;
  video.loop = true;
  startVideo();
}
video.onerror = () => { if (video.getAttribute('src')) fail('This browser cannot play the video'); };
video.onloadedmetadata = fitStage;
function reset(): void {
  closeScene();
  stream?.close();
  stream = null;
  if (droppedUrl) URL.revokeObjectURL(droppedUrl);
  droppedUrl = null;
  run = freshRun();
  ticket++;
  view = null;
  shownStep = null;
  queue = [];
  isPinned = isTouring = false;
  isSettled = true;
  wantedStills.clear();
  stills.clear();
  stillBeingRead = null;
  film.clear();
  for (const player of [video, stillReader]) {
    player.pause();
    player.removeAttribute('src');
    player.load();
  }
  for (const mark of timelineMarks.values()) mark.remove();
  timelineMarks.clear();
  for (const { box, canvas } of tiles.values()) { tileSizes.unobserve(canvas); box.remove(); }
  tiles.clear();
  page.flash.replaceChildren();
  page.flash.className = '';
  page.storedNote.textContent = '';
  page.motionBar.hidden = page.error.hidden = page.facts.hidden = true;
  document.body.classList.remove('stored');
  onVideo.clearRect(0, 0, stageWidth, stageHeight);
  askForVideo(false);
}
interface RunAnswer { readonly run?: string; readonly error?: string }
async function start(source: string, isStored = false): Promise<void> {
  const mine = ticket;
  try {
    const mode = isStored ? 'replay' : page.mode.value;
    const pose = CONFIG.poses && page.mode.value === 'live' ? { pose: page.pose.value } : {};
    // the server hands stored events over with their pauses: this speed makes them short
    const answer = await (await fetch('api/run', { method: 'POST', body: JSON.stringify({ source, mode, speed: 100, ...pose }) })).json() as RunAnswer;
    if (mine !== ticket) return;
    const runName = answer.run;
    if (answer.error || !runName) { fail(answer.error ?? 'No answer from the server'); paint(); return; }
    changeAddress((address) => {
      // else a reload would open the stored run named there instead of this one
      if (!source.startsWith('replay:')) for (const key of ['run', 'replay', 'scene']) address.searchParams.delete(key);
      address.hash = runName;
    });
    listenTo(runName);
  } catch { fail('No answer from the server'); paint(); }
}
// The server knows a run by its id only until it is restarted. `isFromAddress`: then the id may be that of a stored run.
function listenTo(runName: string, isFromAddress = false): void {
  const source = new EventSource(`api/events?run=${encodeURIComponent(runName)}`);
  stream = source;
  let storedEvents: RunEvent[] | null = null; // the events of a stored run, kept until the last one is in
  source.onmessage = (message: MessageEvent<string>) => {
    const event = JSON.parse(message.data) as RunEvent;
    page.error.hidden = !run.failed;
    if (event.step === 'started' && event.mode === 'replay') {
      storedEvents = [];
      document.body.classList.add('stored');
      page.storedNote.textContent = 'Opening a stored run';
    }
    if (!storedEvents) { handle(event); return; }
    storedEvents.push(event);
    if (event.step === 'end') openStored(storedEvents);
  };
  source.onerror = () => {
    if (source.readyState !== 2) return; // 2: closed for good
    if (isFromAddress && !run.video) {
      changeAddress((address) => { address.searchParams.set('run', runName); address.hash = ''; });
      void start(`replay:${runName}`, true);
      return;
    }
    history.replaceState(null, '', location.pathname);
    if (run.video) fail('Lost the server'); else { reset(); paint(); }
  };
}
interface UploadAnswer { readonly path?: string; readonly error?: string }
function readUploadAnswer(text: string): UploadAnswer {
  try { return JSON.parse(text) as UploadAnswer; } catch { return {}; }
}
function dropFile(file: File): void {
  reset();
  const mine = ticket;
  droppedUrl = URL.createObjectURL(file);
  loadVideo(droppedUrl);
  run.transfer = { name: 'Upload', percent: 0 };
  paint();
  const upload = new XMLHttpRequest();
  upload.open('POST', `api/upload?name=${encodeURIComponent(file.name)}`);
  upload.upload.onprogress = (progress) => {
    if (mine !== ticket) return;
    run.transfer = { name: 'Upload', percent: 100 * progress.loaded / progress.total };
    paint();
  };
  upload.onloadend = () => {
    if (mine !== ticket) return;
    const answer = readUploadAnswer(upload.responseText);
    if (answer.path) { void start(answer.path); return; }
    fail(answer.error ?? 'Upload failed');
    run.over = true;
    paint();
  };
  upload.send(file);
}
function askForVideo(isAsking: boolean): void {
  document.body.classList.toggle('asking', isAsking);
  page.cancel.hidden = !isAsking;
  if (isAsking) page.source.focus();
}
page.dropForm.onsubmit = (event) => {
  event.preventDefault();
  const source = page.source.value.trim();
  if (!source && page.mode.value !== 'replay') { page.source.focus(); return; }
  reset();
  paint();
  void start(source);
};
page.newVideo.onclick = () => askForVideo(true);
page.cancel.onclick = () => askForVideo(false);
const MODE_NAMES: Partial<Record<string, string>> = { replay: 'Stored run', 'cuts-live': 'Live, cuts only', live: 'Live', 'live-workflows': 'Live, Workflows' };
page.mode.append(...CONFIG.modes.map((mode) => element('option', { value: mode, textContent: MODE_NAMES[mode] ?? mode, selected: mode === CONFIG.mode })));
page.pose.append(...Object.entries(CONFIG.poses ?? {}).map(([pose, name]) => element('option', { value: pose, textContent: name, selected: pose === CONFIG.pose })));
const showPoseChoice = () => { page.pose.hidden = !CONFIG.poses || page.mode.value !== 'live'; }; // only a live run draws joints anew; a server from before this choice has no `poses`
page.mode.onchange = showPoseChoice;
showPoseChoice();

let dragDepth = 0;
const showDragging = (isDragging: boolean) => document.body.classList.toggle('dragging', isDragging);
addEventListener('dragenter', (event) => { event.preventDefault(); dragDepth++; showDragging(true); });
addEventListener('dragover', (event) => event.preventDefault());
addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; showDragging(false); } });
addEventListener('drop', (event) => {
  event.preventDefault();
  dragDepth = 0;
  showDragging(false);
  const file = event.dataTransfer?.files[0];
  const link = event.dataTransfer?.getData('text/uri-list') || event.dataTransfer?.getData('text/plain');
  if (file) dropFile(file);
  else if (link) { reset(); paint(); void start(present(link.trim().split('\n')[0])); }
});

// Lets the page choose again what it shows.
function letGo(): void {
  askForVideo(false);
  isPinned = false;
  shownStep = null;
  if (view?.frame !== undefined && view.until === null) view.until = 0;
  else if (view?.until === Infinity) view.until = 0;
  paint();
}
function playOrPause(): void {
  if (storedScene) playOrPauseScene();
  else if (wholeOnShow()) page.motionPlay.click();
  else if (view?.motionView) motionPlays = !motionPlays;
  else if (!video.paused) video.pause();
  else if (view?.frame !== undefined && view.shot !== undefined) { isPinned = true; playShot(view.shot); paint(); } else startVideo();
}
// Handles a key; returns false where it means nothing.
function pressKey(key: string): boolean {
  const kicks = kickShots();
  const index = kicks.indexOf(view?.shot ?? -1);
  const pinKick = (which: number) => pin(present(kicks[which % kicks.length]));
  if (key === 'n') askForVideo(true);
  else if (key === 'Escape' && isOnlyBody && !storedScene && !document.body.classList.contains('asking')) { showOnlyBody(false); paint(); } else if (key === 'Escape') letGo();
  else if (key === 'ArrowRight' && kicks.length) pinKick(index + 1);
  else if (key === 'ArrowLeft' && kicks.length) pinKick(Math.max(index, 0) - 1 + kicks.length);
  else if (key === ' ') playOrPause();
  else return false;
  return true;
}
addEventListener('keydown', (event) => {
  if (event.target instanceof Element && event.target.matches('input, select')) return;
  if (pressKey(event.key)) event.preventDefault();
});
new ResizeObserver(fitStage).observe(page.stage);

// live.html?run=NAME (or ?replay=NAME) opens a stored run at its end (the server's `stored`); &view=3d: only its 3D view
const opened = new URLSearchParams(location.search);
const storedName = opened.get('run') ?? opened.get('replay');
const sceneName = opened.get('scene');
if (opened.get('view') === '3d') showOnlyBody(true);
paint();
drawEverything();
setInterval(direct, 50);
if (sceneName) void openScene(sceneName); // live.html?scene=NAME: a stored scene, always in the 3D view
else if (storedName) void start(`replay:${storedName}`, true);
else if (location.hash.length > 1) listenTo(location.hash.slice(1), true);
