// What ran when, and where: the bars and the markers of the view "How it ran", from the run's own events.
// Times are seconds from the drop. Best are those of the single calls; without them, those of the steps' events.
import type { Lane, ReasonNumber } from './how_words.js';
import { MARKER_WORDS, NOT_A_WORKFLOW, START_UP } from './how_words.js';
import { byWorkflows, isKickOver, isRunOver, stepsRunning } from './run_facts.js';
import type { Run } from './run_model.js';
import type { StepName } from './step_table.js';
import { STEP_BOXES, STEP_WORKFLOWS } from './step_table.js';
import { sideOf } from './where_chips.js';
import type { WorkflowLink } from './workflow_link.js';
import { workflowLink } from './workflow_link.js';
import { isTruthy } from '../show/type_helpers.js';

export interface Bar {
  readonly key: string;
  readonly lane: Lane;
  readonly title: string;
  readonly start: number;
  readonly end: number | null; // null: still running
  readonly isStartInferred: boolean; // from what came before it
  readonly times: number; // calls of its main Workflow, one a shot; 1: not counted
  readonly reason: ReasonNumber | null;
  readonly note: string;
  readonly workflows: readonly WorkflowLink[]; // that ran in this time
  readonly isThin: boolean; // only gets something ready for a step
}
export interface Marker { readonly key: string; readonly words: string; readonly time: number }
export interface HowItRan {
  readonly bars: readonly Bar[];
  readonly markers: readonly Marker[];
  readonly end: number | null; // null: the run goes on
  readonly areTimesKnown: boolean;
}

// The bars, and the Workflows that belong to each. Which lane they go to, their events say.
interface Group {
  readonly title: string;
  readonly steps: readonly StepName[]; // whose events count where the calls are not known
  readonly workflows: readonly string[];
  readonly counted?: readonly string[]; // those called once for each shot
  readonly reason: ReasonNumber; // for its part on this laptop
}
const SHOTS_PICKED = STEP_BOXES.pick.title;
const FRAMES_FOR_PICKING = `Frames for ${SHOTS_PICKED}`;
const GROUPS: readonly Group[] = [
  { title: 'Cuts', steps: ['cuts'], workflows: ['video-to-shots', 'video-to-pieces', 'kick3d-piece-cuts', 'kick3d-join-cuts'], reason: 1 },
  { title: SHOTS_PICKED, steps: ['pick'], workflows: ['kick3d-pick'], reason: 1 },
  { title: 'Contact frame', steps: ['contact'], workflows: ['kick3d-contact', 'kick3d-contact-exact'], counted: ['kick3d-contact'], reason: 1 },
  { title: 'Camera', steps: ['camera'], workflows: ['contact-to-camera', 'follow-camera'], counted: ['contact-to-camera'], reason: 2 },
  { title: 'Joints and toes', steps: ['joints'], workflows: ['contact-joints', 'kicker-joints', 'kick3d-picture', 'kick3d-motion-joints'], counted: ['contact-joints', 'kick3d-picture'], reason: 2 },
  { title: '3D body and kick', steps: ['body3d', 'body3d_seq'], workflows: ['kick3d-body', 'kick3d-motion', 'kick3d-motion-further'], reason: 3 },
  { title: 'Body solver', steps: ['body3d_solved'], workflows: ['body-solver', 'kick3d-body-solver'], reason: 3 },
  { title: 'Ball', steps: ['ball'], workflows: ['kick3d-ball-looks', 'kick3d-ball', 'kick3d-ball-streaks'], reason: 1 },
];
// Workflows on this laptop that only cut frames for a step. The other small ones (crops, numbers) are not drawn.
const FRAME_CUTTING: readonly { readonly title: string; readonly workflows: readonly string[] }[] = [
  { title: FRAMES_FOR_PICKING, workflows: ['sheet-frames', 'kick3d-sheets'] },
  { title: 'Frames for Contact', workflows: ['contact-frames'] },
];

const laneOf = (where: string): Lane => (['hosted', 'model'].includes(sideOf(where)) ? 'roboflow' : 'laptop');

// Returns all that the view shows of a run.
export function howItRan(run: Run): HowItRan {
  const areTimesKnown = run.timing !== 'staged';
  const works = workflowTimes(run);
  const ofKick = works.length ? [startUpBar(works), ...barsOfCalls(works)] : barsOfEvents(run);
  return {
    bars: areTimesKnown ? [...ofKick, ...barsOfWhole(run)].filter(isTruthy).sort((first, second) => first.start - second.start) : [],
    markers: areTimesKnown ? markersOf(run) : [], end: isRunOver(run) ? endOf(run) : null, areTimesKnown,
  };
}
const endOf = ({ done, whole, stoppedAt }: Run) => Math.max(done?.seconds ?? 0, whole?.isMadeAfterwards ? 0 : whole?.endedAt ?? 0) || stoppedAt;

// ---- from the calls

interface WorkflowTimes { readonly name: string; readonly lane: Lane; readonly start: number; readonly end: number | null; readonly times: number }

// Returns when each Workflow ran: from the summary at the end of a run, before it from the single calls.
function workflowTimes(run: Run): WorkflowTimes[] {
  const summary = Object.entries(run.definitions).flatMap(([name, { where, times = 1, first_start: start, last_end: end }]) => (
    start == null || end == null ? [] : [{ name, lane: laneOf(where), start, end, times }]));
  if (summary.length) return summary;
  const isOver = isKickOver(run);
  return [...Map.groupBy(run.calls.values(), ({ workflow }) => workflow)].map(([name, calls]) => {
    const isOpen = !isOver && calls.some(({ seconds }) => seconds == null); // a call cut off by the end has no end of its own
    return {
      name, lane: laneOf(calls[0]?.where ?? ''), times: calls.length, start: Math.min(...calls.map(({ start }) => start)),
      end: isOpen ? null : Math.max(...calls.map(({ start, seconds }) => start + (seconds ?? 0))),
    };
  });
}
// Returns when a few Workflows ran together; null if none did.
function together(works: readonly WorkflowTimes[]): Pick<Bar, 'start' | 'end'> | null {
  if (!works.length) return null;
  const ends = works.map(({ end }) => end);
  return { start: Math.min(...works.map(({ start }) => start)), end: ends.includes(null) ? null : Math.max(...ends.filter((end) => end !== null)) };
}
function barsOfCalls(works: readonly WorkflowTimes[]): Bar[] {
  const lanes: readonly Lane[] = ['roboflow', 'laptop'];
  const main = GROUPS.flatMap((group) => lanes.flatMap((lane) => {
    const its = works.filter((work) => work.lane === lane && belongsTo(group, work));
    const span = together(its);
    const times = Math.max(1, ...its.filter(({ name }) => group.counted?.includes(name)).map((work) => work.times));
    return span ? [barOf(group.title, lane, span, { times, reason: lane === 'laptop' ? group.reason : null, workflows: linksOf(group.workflows.filter((name) => its.some((work) => work.name === name)), lane) })] : [];
  }));
  const thin = FRAME_CUTTING.flatMap(({ title, workflows }) => {
    const its = works.filter(({ name, lane }) => lane === 'laptop' && workflows.includes(name));
    const span = together(its);
    return span ? [barOf(title, 'laptop', span, { reason: 1, isThin: true, workflows: linksOf(its.map(({ name }) => name), 'laptop') })] : [];
  });
  return [...main, ...thin];
}
// The sheets for the labels are part of the labels only where Roboflow draws them.
const belongsTo = ({ title, workflows }: Group, { name, lane }: WorkflowTimes) => workflows.includes(name) || (title === SHOTS_PICKED && lane === 'roboflow' && name === 'kick3d-sheets');

const barOf = (title: string, lane: Lane, span: Pick<Bar, 'start' | 'end'>, more: Partial<Bar> = {}): Bar => (
  { key: `${title}, ${lane}`, title, lane, isStartInferred: false, times: 1, reason: null, note: '', workflows: [], isThin: false, ...span, ...more }
);
const linksOf = (names: readonly string[], lane: Lane) => names.map((name) => workflowLink(name, lane === 'laptop'));
const LONG_START_UP = 1; // seconds; a shorter one is not worth a bar
function startUpBar(works: readonly WorkflowTimes[]): Bar | null {
  const end = Math.min(...works.map(({ start }) => start));
  return end >= LONG_START_UP ? barOf(START_UP, 'laptop', { start: 0, end }) : null;
}

// ---- from the steps' events, which say when a step ended, and only some of them how long it took

function barsOfEvents(run: Run): Bar[] {
  const running = stepsRunning(run);
  const main = GROUPS.flatMap((group) => {
    const steps = group.steps.filter((step) => !run.untimed.has(step) && !(step === 'body3d_solved' && run.solved?.added_afterwards));
    const starts = steps.map((step) => run.startedAt[step]).filter((start) => start !== undefined);
    const ends = steps.map((step) => run.lastAt[step]).filter((end) => end !== undefined);
    const isRunning = steps.some((step) => running.includes(step));
    if (!starts.length || (!ends.length && !isRunning)) return [];
    const lane = laneOfGroup(run, group);
    return [barOf(group.title, lane, { start: Math.min(...starts), end: isRunning ? null : Math.max(...ends) }, {
      isStartInferred: !steps.some((step) => SAYS_ITS_SECONDS.has(step)), times: timesOf(run, group), reason: lane === 'laptop' ? group.reason : null, workflows: linksOf(saidOf(run, group, lane), lane),
    })];
  });
  return [...main, ...framesForLabels(run)];
}
const SAYS_ITS_SECONDS: ReadonlySet<StepName> = new Set(['body3d', 'body3d_seq', 'body3d_solved', 'ball']);
function laneOfGroup(run: Run, { steps, workflows }: Group): Lane {
  const places = steps.flatMap((step) => [...run.ranWhere.get(step) ?? []]);
  const said = places.find(([name]) => workflows.includes(name));
  // until its own Workflow has answered, only what gets something ready for it has said where it ran
  const isExpectedAtRoboflow = byWorkflows(run) && steps.some((step) => STEP_WORKFLOWS[step].hosted.length > 0);
  return !said && isExpectedAtRoboflow ? 'roboflow' : laneOf((said ?? places[0])?.[1] ?? '');
}
// Returns the Workflows of a bar that the steps' events name in this lane.
const saidOf = (run: Run, { steps, workflows }: Group, lane: Lane) => (
  workflows.filter((name) => steps.some((step) => { const where = run.ranWhere.get(step)?.get(name); return where !== undefined && laneOf(where) === lane; })));
const timesOf = (run: Run, { counted = [] }: Group) => Math.max(1, ...counted.map((name) => run.definitions[name]?.times ?? 1));
function framesForLabels(run: Run): Bar[] {
  const start = run.startedAt.pick;
  const end = run.lastAt.sheet;
  return byWorkflows(run) && start !== undefined && end !== undefined ? [barOf(FRAMES_FOR_PICKING, 'laptop', { start, end }, { reason: 1, isThin: true, isStartInferred: true })] : [];
}

// ---- the whole move, and what the audience saw

function barsOfWhole({ whole, over }: Run): Bar[] {
  if (!whole || whole.isMadeAfterwards) return [];
  const { atRoboflow } = whole;
  const ofWhole = [...new Set([...whole.places].flatMap(([where, names]) => (sideOf(where) === 'hosted' ? [...names] : [])))];
  const end = whole.end || over ? whole.endedAt || whole.latestAt : null;
  return [
    barOf('Whole move', 'laptop', { start: whole.since, end }, { note: NOT_A_WORKFLOW }),
    ...(atRoboflow ? [barOf('Whole move', 'roboflow', { start: atRoboflow.start, end: atRoboflow.end }, { isStartInferred: atRoboflow.isStartInferred, workflows: linksOf(ofWhole, 'roboflow') })] : []),
  ];
}
function markersOf({ firstSeen, done, whole }: Run): Marker[] {
  const isRefused = whole?.end?.step === 'whole_refused';
  return [
    firstSeen.contact !== undefined && { key: 'contact', words: MARKER_WORDS.contact, time: firstSeen.contact },
    firstSeen.body3d !== undefined && { key: 'body', words: MARKER_WORDS.body, time: firstSeen.body3d },
    done && !done.error && { key: 'kick', words: MARKER_WORDS.kick, time: done.seconds },
    whole?.end && !whole.isMadeAfterwards && { key: 'whole', words: isRefused ? MARKER_WORDS.wholeRefused : MARKER_WORDS.whole, time: whole.endedAt },
  ].filter(isTruthy).sort((first, second) => first.time - second.time);
}
