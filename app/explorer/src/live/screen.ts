// What each region of the page shows, worked out from the state alone.
import type { ReasonNumber } from './how_words.js';
import type { PageState } from './page_state.js';
import { failureNote, inputNotes, stateOf, whatItDoes, whyNoLabel, whyNothingCame } from './step_words.js';
import type { PlaceOnBar } from './bar_layout.js';
import { placesOnBar } from './bar_layout.js';
import type { PartJudged } from './how_sure.js';
import { partsJudged, startedWith } from './how_sure.js';
import type { MoveFacts } from './move_facts.js';
import { moveFacts, momentsOf } from './move_facts.js';
import { wholeMoveOf } from './scene_play.js';
import { hasScorerEyes } from './scorer_eyes.js';
import type { StageWords } from './stage_words.js';
import { stageWords } from './stage_words.js';
import { shotsOfStep } from './step_shots.js';
import type { Control } from './step_views.js';
import { hasControl, STEP_VIEWS } from './step_views.js';
import { frameCount, framesPerSecond, hasSolverSaid, isDone, isRunOver, startOf, stepsRunning, viewsUsed } from './run_facts.js';
import type { Facts } from './facts.js';
import { shotFacts, stepFacts } from './facts.js';
import { contactIn3d } from './contact_in_3d.js';
import { isLimitOff } from './footage.js';
import type { RunAgain } from './run_again.js';
import { runAgainOf } from './run_again.js';
import { jointsInBody } from './joints_in_body.js';
import type { Run } from './run_model.js';
import { trackOf } from './shot_track.js';
import type { OverviewOf, Stage } from './stage_choice.js';
import { IN_3D, isIn3d, newestStepOf, shotsWith, stageOf, hasWholeMove, isOnKickClock } from './stage_choice.js';
import type { Edge, ExplainedStep, StepName } from './step_table.js';
import { EDGES, STEPS, stepTitle } from './step_table.js';
import type { PlaceOfWork, Side } from './where_chips.js';
import { chipsOf, kindsExplained, placeInWords, placesOf } from './where_chips.js';
import { capitalised, kindOf, lateWords, minutesAndSeconds, pickReason, plural } from './wording.js';
import { isTruthy } from '../show/type_helpers.js';

export interface StepOnStrip {
  readonly step: StepName;
  readonly look: string; // '', 'running', 'done' or 'failed'
  readonly words: string;
  readonly chips: readonly Side[];
  readonly note: string;
  readonly isSelected: boolean;
  readonly canSelect: boolean;
}
export interface Explanation {
  readonly title: string;
  readonly result: string;
  readonly sentence: string;
  readonly isProblem: boolean; // the sentence says why nothing came: it stands on the line itself
  readonly look: 'waiting' | 'running' | 'done' | 'skipped' | 'failed'; // waiting: not begun, or never run
  readonly since: number | null; // seconds of the run's clock; null: no clock on it
  readonly places: readonly PlaceOfWork[];
}
export interface ShotOnBar extends PlaceOnBar {
  readonly contactFrame: number | null;
  readonly look: 'open' | 'kept' | 'skipped'; // open: still worked on, or never done
  readonly note: string;
  readonly isSelected: boolean;
  readonly isOnStage: boolean;
}
export interface OverviewTile { readonly shot: number; readonly look: ShotOnBar['look']; readonly words: string }
export interface Navigation {
  readonly isFollowing: boolean;
  readonly wayBack: string; // the words of the button that lets go of what is selected; while nothing is, what the page does
  readonly wider: string | null; // the words of the one that lets go of the shot only; null: its step has no wider view
  readonly hasNeighbours: boolean;
}

// What the "?" holds: everything that is not needed while somebody talks over the page.
export interface Help {
  readonly sentence: string; // what the step on show does
  readonly places: readonly PlaceOfWork[]; // and where
  readonly judged: readonly PartJudged[]; // how sure each part of the result is
  readonly roles: readonly string[]; // the players of the whole move, who are told apart by colour alone
  readonly startedWith: string;
  readonly kinds: string; // what the words on the chips mean
}

export interface Screen {
  readonly phase: 'empty' | 'run';
  readonly view: 'live' | 'how it ran';
  readonly reason: ReasonNumber | null; // lit in "how it ran"
  readonly isStored: boolean; // or being opened
  readonly isScanning: boolean; // the cuts are still being looked for
  readonly isFinished: boolean;
  readonly strip: readonly StepOnStrip[];
  readonly stripEdges: readonly Edge[]; // what feeds what
  readonly help: Help;
  readonly explanation: Explanation | null;
  readonly stage: Stage;
  readonly words: StageWords; // on a 3D stage
  readonly sound: SoundOnStage | null; // null: the video has none, or nothing on the stage plays
  readonly controls: ReadonlySet<Control>; // those of the step on show
  readonly isBeforeSolver: boolean; // the body on the stage is the one before the solver
  readonly isWithClips: boolean | null; // beside the whole move; null: there are none, or it is not on show
  readonly isThroughEyes: boolean | null; // the whole move is seen through the scorer's eyes; null: nobody knows where he looks, or it is not on show
  readonly isOutOfCamera: boolean; // of a clip in 3D
  readonly isStageMaximised: boolean;
  readonly shotBar: readonly ShotOnBar[];
  readonly tiles: readonly OverviewTile[]; // of the overview on the stage
  readonly barNote: string; // how many of the shots the bar shows, where it is not all
  readonly footageNote: string | null; // where the footage's credit stands
  readonly runAgain: RunAgain | null; // null: the run on show has not named its video
  readonly facts: Facts | null; // null: they stand on the stage, and there is no panel
  readonly navigation: Navigation;
  readonly problem: string | null;
}

export interface SoundOnStage { readonly isOn: boolean }
// Returns the links of the strip. A whole move that has begun without the body solver is not fed by it.
const edgesOf = ({ whole }: Run): readonly Edge[] => (whole && !whole.hasBodySolver ? EDGES_WITHOUT_SOLVED_WHOLE : EDGES);
const EDGES_WITHOUT_SOLVED_WHOLE = EDGES.filter(([from, to]) => !(from === 'body3d_solved' && to === 'whole'));
// Returns the whole screen for a state.
export function screenOf(state: PageState): Screen {
  const { run, selection } = state;
  const stage = stageOf(run, selection, state.aim);
  const isEmpty = !run.video && !run.localVideo && !run.transfer && run.clockStart === null && !state.isOpeningStored;
  const { step } = selection;
  const explanation = explanationOf(state);
  const isBeforeSolver = run.solved !== null && (step === 'body3d_seq' || (step === 'body3d_solved' && state.isBeforeSolver));
  const shotBar = shotBarOf(state, stage);
  return {
    phase: isEmpty ? 'empty' : 'run',
    view: state.isHowItRan ? 'how it ran' : 'live',
    reason: state.reason,
    isStored: run.stored || state.isOpeningStored,
    isScanning: run.clockStart !== null && !run.cutsDone && !run.stored && !run.over,
    isFinished: isRunOver(run),
    strip: STEPS.filter((step) => (step !== 'whole' || run.whole) && (step !== 'body3d_solved' || hasSolverSaid(run))).map((step) => stepOnStrip(state, step)),
    stripEdges: edgesOf(run),
    help: helpOf(run, explanation),
    explanation,
    stage,
    sound: state.soundFile !== null && (stage.kind === 'video' || isOnKickClock(stage)) && !state.isAsking ? { isOn: state.isSoundOn } : null,
    words: stageWords(run, stage, { isMetric: state.isMetric, isBeforeSolver, moveFacts: stage.kind === 'whole move in 3D' ? moveKnown(run)?.facts ?? null : null }),
    controls: new Set((['shot to shot', 'before or after', 'clock', 'size'] as const).filter((control) => hasControl(showsMove(stage) ? 'whole' : step, control))),
    isBeforeSolver,
    isWithClips: stage.kind === 'whole move in 3D' && run.whole?.scene?.views?.some(({ used }) => used) ? state.isWithClips : null,
    isThroughEyes: stage.kind === 'whole move in 3D' && moveKnown(run)?.hasEyes ? state.isThroughEyes : null,
    isOutOfCamera: state.isOutOfCamera && stage.kind === 'clip in 3D',
    isStageMaximised: state.isStageMaximised && !state.isAsking && isIn3d(stage),
    shotBar,
    footageNote: isLimitOff(run) ? null : `Footage limit: ${run.longestFootage} s of a shot`,
    runAgain: runAgainOf(run),
    barNote: shotBar.length < run.shots.length ? `${shotBar.length} of ${plural(run.shots.length, 'shot')}` : '',
    tiles: tilesOf(run, stage),
    facts: factsOf(state, stage, explanation),
    navigation: navigationOf(state),
    problem: run.problem,
  };
}

// Returns the facts for the panel; null where they stand on the stage.
function factsOf({ run, selection: { step, shot } }: PageState, stage: Stage, explanation: Explanation | null): Facts | null {
  if (isIn3d(stage) || (step && STEP_VIEWS[step].facts === 'on the stage')) return null;
  if (shot !== null && run.shots[shot]) return shotFacts(run, step, shot, shotSays(run, shot));
  const shown = step ?? newestStepOf(run) ?? (run.video ? 'video' : null);
  return shown && stepFacts(run, shown, explanation?.isProblem || shown === 'video' ? '' : whatItDoes(run, shown));
}
interface MoveKnown { readonly facts: MoveFacts; readonly hasEyes: boolean }
const knownMoves = new WeakMap<Run, MoveKnown | null>(); // a cache: the run is the same object until its next event
function moveKnown(run: Run): MoveKnown | null {
  const known = knownMoves.get(run);
  if (known !== undefined) return known;
  const shown = wholeMoveOf(run);
  const found = shown && { facts: moveFacts(shown, momentsOf(run)), hasEyes: hasScorerEyes(shown) };
  knownMoves.set(run, found);
  return found;
}
const helpOf = (run: Run, explanation: Explanation | null): Help => ({
  sentence: explanation?.sentence ?? '', places: explanation?.places ?? [], judged: partsJudged(run), roles: hasWholeMove(run) ? wholeMoveOf(run)?.players.map(({ role }) => role) ?? [] : [], startedWith: startedWith(run), kinds: kindsExplained(run),
});
// Whether the stage is the whole move's, selected or come to by itself: it looks the same both ways.
const showsMove = (stage: Stage) => stage.kind === 'whole move in 3D' || (stage.kind === 'clip in 3D' && stage.of === 'whole');
// Returns the shots of the selected step, side by side; with no step, or where that is all of them, the video's timeline.
function shotBarOf({ run, selection: { step: chosen, shot: selected } }: PageState, stage: Stage): ShotOnBar[] {
  const step = chosen ?? (showsMove(stage) ? 'whole' : null);
  const ofStep = step ? shotsOfStep(run, step).filter(({ shot }) => run.shots[shot]) : [];
  const isOfStep = step !== null && step !== 'video' && ofStep.length > 0;
  const shown = isOfStep ? ofStep : run.shots.map((_, shot) => ({ shot, isUsed: null }));
  return placesOnBar(run.shots, shown.map(({ shot }) => shot), frameCount(run)).map((place, index) => (
    shotOnBar(run, place, { isUsed: shown[index]?.isUsed ?? null, isSelected: selected === place.shot, isOnStage: 'shot' in stage && stage.shot === place.shot })
  ));
}

// Returns one box of the strip.
function stepOnStrip({ run, selection, isMetric }: PageState, step: StepName): StepOnStrip {
  const { look, words } = stateOf(run, step, isMetric);
  const places = placesOf(run, step, look === 'running' && step !== 'whole');
  return {
    step, look, words, chips: chipsOf(places), isSelected: selection.step === step, canSelect: run.video !== null,
    note: [...inputNotes(run, step), ...places.map(placeInWords), failureNote(run, step)].filter(isTruthy).join('\n'),
  };
}

// Returns what the line under the strip explains: the selected step, else the selected shot, else the furthest step that runs, else the last one done.
function explanationOf(state: PageState): Explanation | null {
  const { run, selection: { step, shot } } = state;
  if (step) return shot === null ? stepExplained(state, step) : stepOfShotExplained(state, step, shot);
  if (shot !== null) return run.shots[shot] ? shotExplained(run, shot) : null;
  const running = stepsRunning(run);
  const current = running.findLast((other) => other !== 'whole') ?? running[0] ?? finishedSteps(run).at(-1);
  return current ? stepExplained(state, current) : null;
}
function finishedSteps(run: Run): ExplainedStep[] {
  const finished: ExplainedStep[] = STEPS.filter((step) => step !== 'video' && step !== 'whole' && isDone(run, step) && stateOf(run, step).look !== '');
  if (run.hasScene) finished.push('scene');
  if (run.whole && isDone(run, 'whole')) finished.push('whole');
  return finished;
}
function stepExplained({ run, isMetric }: PageState, step: ExplainedStep): Explanation {
  const { look, words, took } = stateOf(run, step, isMetric);
  const isRunning = look === 'running' && stepsRunning(run).includes(step);
  const problem = whyNothingCame(run, step);
  return {
    title: stepTitle(step), look: look || 'waiting', result: [words, !isRunning && took].filter(isTruthy).join(', '),
    sentence: problem || whatItDoes(run, step), isProblem: problem !== '', since: isRunning && !isWaitingForLabels(run, step) ? startOf(run, step) : null, places: workingPlaces(run, step, isRunning),
  };
}
// The labels can come all at once after a minute: a time beside them would read as the time they took. It is there once they are.
const isWaitingForLabels = (run: Run, step: ExplainedStep) => step === 'pick' && !isDone(run, 'pick');
const TRACK_PLACES: Partial<Record<StepName, number>> = { pick: 0, contact: 1, camera: 2, joints: 3 }; // of a step in the way of one shot
function stepOfShotExplained(state: PageState, step: StepName, shot: number): Explanation {
  const { run } = state;
  const place = TRACK_PLACES[step];
  const in3d = step === 'contact' && !state.aim.isAsNamed ? contactIn3d(run, shot) : null;
  const result = in3d?.kind === 'moved' ? `frame ${in3d.linedUp}` : place === undefined ? wordsOfView(run, step, shot) : trackOf(run, shot).steps[place]?.words ?? 'not reached';
  return { ...stepExplained(state, step), title: `${stepTitle(step)}, shot ${shot + 1}`, result, look: run.shots[shot] ? lookOfShot(run, shot) : 'waiting', since: null };
}
// Returns what a 3D step made of one shot: used, or why not.
function wordsOfView(run: Run, step: StepName, shot: number): string {
  if (step === 'cuts' || step === 'video' || step === 'pick') return '';
  const used = shotsOfStep(run, step).find((other) => other.shot === shot)?.isUsed;
  if (used) return 'used';
  const late = run.late.get(shot);
  const why = late !== undefined ? lateWords(late) : step === 'ball' ? run.ball?.views.find((view) => view.shot === shot)?.why ?? '' : viewsUsed(run, step === 'body3d' && run.body?.joints ? run.body : undefined)?.leftOut.find((left) => left.shot === shot)?.why ?? '';
  return why ? `not used: ${why}` : 'not used';
}
const shotExplained = (run: Run, shot: number): Explanation => ({
  title: `Shot ${shot + 1}`, result: lastWords(run, shot), sentence: shotSays(run, shot), isProblem: false, look: lookOfShot(run, shot), since: null, places: [],
});
// Returns where a step works, without what only gets something ready for it.
function workingPlaces(run: Run, step: ExplainedStep, isRunning: boolean): PlaceOfWork[] {
  const places = placesOf(run, step, isRunning);
  const working = places.filter(({ isPreparation }) => !isPreparation);
  return working.length ? working : places;
}
// Whether a call failed for a shot.
const isBroken = (run: Run, shot: number) => [...run.failures.values()].some((failures) => failures.some((failure) => failure.shot === shot));
// Returns how a shot stands: where its way ended, or that it is still on it.
function lookOfShot(run: Run, shot: number): Explanation['look'] {
  const looks = trackOf(run, shot).steps.map(({ look }) => look);
  const last = looks.at(-1);
  if (last === 'stopped' || last === 'aside') return isBroken(run, shot) ? 'failed' : 'skipped';
  if (looks.includes('running')) return 'running';
  return last === 'ahead' ? 'waiting' : 'done';
}
// Returns the newest thing that is known of a shot, with the step that says it.
function lastWords(run: Run, shot: number): string {
  const { steps } = trackOf(run, shot);
  const latest = steps.findLastIndex(({ words }) => words);
  const names = ['pick', 'contact', 'camera', 'joints', '3D'];
  return latest < 0 ? 'nothing known yet' : `${names[latest] ?? ''}: ${steps[latest]?.words ?? ''}`;
}
// Returns what the model said of a shot.
function shotSays(run: Run, shot: number): string {
  const pick = run.picks.get(shot);
  if (!pick) return `${whyNoLabel(run, shot)}.`;
  const reason = pickReason(pick);
  const description = pick.description ?? '';
  const sentences = [reason, description !== reason && description].filter(isTruthy);
  return `${pick.picked ? 'Kept' : 'Skipped'}: ${sentences.map((sentence) => sentence.replace(/([^.!?])$/, '$1.')).join(' ')}`;
}

interface BarLook { readonly isUsed: boolean | null; readonly isSelected: boolean; readonly isOnStage: boolean } // isUsed: by the selected step; null: none is
function shotOnBar(run: Run, place: PlaceOnBar, { isUsed, isSelected, isOnStage }: BarLook): ShotOnBar {
  const { shot } = place;
  const look = isUsed === null ? lookOnBar(run, shot) : isUsed ? 'kept' : 'skipped';
  const description = run.picks.get(shot)?.description;
  return {
    ...place, isSelected, isOnStage, look, contactFrame: run.contacts.get(shot)?.frame ?? null,
    note: [`Shot ${shot + 1}`, look === 'skipped' && `Skipped. ${capitalised(lastWords(run, shot))}`, description].filter(isTruthy).join('\n'),
  };
}
// Returns whether a shot has its camera, fell out on the way, or is still on it.
function lookOnBar(run: Run, shot: number): ShotOnBar['look'] {
  const { steps } = trackOf(run, shot);
  if (steps.at(-1)?.look === 'stopped') return 'skipped';
  const isWorkedOn = steps.some(({ look }) => look === 'running');
  return !isWorkedOn && run.picks.get(shot)?.picked && run.cameras.get(shot)?.event.accepted ? 'kept' : 'open';
}
// Returns the pictures of an overview, each with its shot and what came of it in a word or two.
function tilesOf(run: Run, stage: Stage): OverviewTile[] {
  if (stage.kind !== 'overview') return [];
  if (stage.of === 'cuts') return stage.shots.map((shot) => ({ shot, look: 'kept', words: `cut at ${minutesAndSeconds((run.shots[shot]?.[0] ?? 0) / framesPerSecond(run))}` }));
  const isLost = (shot: number) => (stage.of === 'labels' ? run.picks.get(shot)?.picked === false : false);
  return stage.shots.map((shot) => ({ shot, look: isLost(shot) ? 'skipped' : 'kept', words: tileWords(run, stage.of, shot) }));
}

function tileWords(run: Run, of: OverviewOf, shot: number): string {
  const pick = run.picks.get(shot);
  if (of === 'labels') return pick ? kindOf(pick) : whyNoLabel(run, shot);
  if (of === 'joints' && jointsInBody(run, shot)?.isUsed === false) return 'Not used';
  return capitalised(trackOf(run, shot).steps[of === 'contact' ? 1 : 3]?.words ?? '');
}

// Returns the ways out of what is selected.
function navigationOf({ run, selection: { step, shot } }: PageState): Navigation {
  const isOver = isRunOver(run);
  if (step === null && shot === null) return { isFollowing: true, wayBack: isOver ? 'Showing the result' : 'Following the run', wider: null, hasNeighbours: false };
  return {
    isFollowing: false, wayBack: isOver ? 'Back to the result' : 'Back to following the run', hasNeighbours: hasControl(step, 'shot to shot') && shotsWith(run, step).length > 1,
    wider: step === null || shot === null || step === 'video' ? null : IN_3D.has(step) ? 'Free 3D view' : step === 'camera' ? 'All cameras' : 'All shots',
  };
}

// Returns the next or the last shot that has something to show for the selected step; null where there is none.
export function neighbouringShot({ run, selection: { step, shot } }: PageState, direction: 1 | -1): number | null {
  const shots = shotsWith(run, step);
  const next = direction > 0 ? shots.find((other) => shot === null || other > shot) : shots.findLast((other) => shot === null || other < shot);
  return next ?? (direction > 0 ? shots[0] : shots.at(-1)) ?? null;
}
