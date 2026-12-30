// Where the story is: the step, the seconds in it, and whether it runs. One state, changed by one pure function;
// the page listens to it, and the scene reads it for every picture it draws.
import type { StoryData } from './story_model.js';
import { BACK_SECONDS, stillSeconds } from './stepping_back.js';
import type { Teller } from './teller.js';
import { storyStepsOf } from './story_steps.js';
import type { Pace, StepId, StoryStep } from './story_steps.js';

export interface Playhead {
  readonly step: number; // its place in the list of steps
  readonly seconds: number; // since the step began, in its own time
  readonly isPlaying: boolean;
  readonly isAuto: boolean; // goes on to the next step by itself; else it holds on this one, which keeps moving
  readonly pace: Pace;
  readonly isWaiting: boolean; // for the pictures of the video
  readonly solverSide: SolverSide;
  readonly direction: 'forward' | 'back'; // back: somebody goes from the result to where it came from
  readonly listed: number; // the furthest step that has its line at the side
  readonly undone: UndoneStep | null; // the step that is just being taken away; `step` is then the one gone back to
  readonly hasTrail: boolean; // the kick leaves its bodies behind, as one picture
  readonly jumps: number; // so many times it went to a step that does not follow on what was shown
}
export interface UndoneStep { readonly step: number; readonly seconds: number; readonly passed: number } // seconds: where it was; passed: real ones since then
export type SolverSide = 'before' | 'after'; // of the body solver: which of the two is shown
export type PlayheadAction =
  | { readonly type: 'time passed'; readonly seconds: number; readonly isReady: boolean } // isReady: the pictures for the present step are there
  | { readonly type: 'go to step'; readonly step: number }
  | { readonly type: 'go to seconds'; readonly seconds: number }
  | { readonly type: 'play or pause' }
  | { readonly type: 'solver side'; readonly side: SolverSide }
  | { readonly type: 'trail'; readonly isOn: boolean }
  | { readonly type: 'pace'; readonly pace: Pace }
  | { readonly type: 'start again' };
export const AT_START: Playhead = { step: 0, seconds: 0, isPlaying: true, isAuto: true, pace: 'normal', isWaiting: false, solverSide: 'after', direction: 'forward', listed: 0, undone: null, hasTrail: false, jumps: 0 };
const TRAIL_STARTS = 1; // seconds of the kick: what it came from has gone
// Returns the playhead with the trail on or off; the kick starts again, so that one sees it grow.
export const withTrail = (playhead: Playhead, isOn: boolean, steps: readonly StoryStep[]): Playhead => (
  steps[playhead.step]?.id === 'kick' ? { ...playhead, hasTrail: isOn, undone: null, seconds: TRAIL_STARTS, isPlaying: true, direction: 'forward' } : { ...playhead, hasTrail: isOn }
);

const lengthOf = (steps: readonly StoryStep[], step: number) => steps[step]?.seconds ?? 0;

const settledIn = (steps: readonly StoryStep[], step: number) => steps[step]?.settled ?? 0;
// Returns the playhead at a step that is complete and is held, as one goes back from it.
export const openedAt = (steps: readonly StoryStep[], step: number): Playhead => ({ ...AT_START, step, listed: step, seconds: settledIn(steps, step), isAuto: false, direction: 'back' });

// Returns the second of the step that is on show: some that one comes back to stand still, while the time goes on.
function shownSeconds({ step, seconds, direction }: Playhead, steps: readonly StoryStep[]): number {
  const id = steps[step]?.id;
  return id && direction === 'back' ? stillSeconds(id, seconds) : seconds;
}
// Goes to a step by hand: it plays, and the story waits there, since somebody talks about it.
function goToStep(playhead: Playhead, wanted: number, steps: readonly StoryStep[]): Playhead {
  const step = Math.max(0, Math.min(steps.length - 1, wanted));
  const held: Playhead = { ...playhead, isPlaying: true, isAuto: false, isWaiting: false };
  if (step !== wanted) return held; // there is nothing before the first or after the last
  const there: Playhead = { ...held, step, solverSide: 'after', listed: Math.max(playhead.listed, playhead.step, step) };
  // one back: what the present step added goes away, or its turn comes after the one that is going
  if (step === playhead.step - 1) return { ...there, direction: 'back', undone: playhead.undone ?? { step: playhead.step, seconds: shownSeconds(playhead, steps), passed: 0 } };
  const isBack = step < playhead.step;
  return { ...there, direction: isBack ? 'back' : 'forward', seconds: isBack ? settledIn(steps, step) : 0, undone: null, jumps: playhead.jumps + 1 };
}
function takeAway(playhead: Playhead, undone: UndoneStep, seconds: number, steps: readonly StoryStep[]): Playhead {
  const before = undone.step - 1;
  const passed = undone.passed + seconds * (1 + before - playhead.step); // quicker where more wait
  const id = steps[undone.step]?.id;
  if (id && passed < BACK_SECONDS[id]) return { ...playhead, isWaiting: false, undone: { ...undone, passed } };
  if (before > playhead.step) return { ...playhead, isWaiting: false, undone: { step: before, seconds: settledIn(steps, before), passed: 0 } };
  return { ...playhead, isWaiting: false, undone: null, seconds: settledIn(steps, playhead.step) };
}
function resumed(playhead: Playhead, steps: readonly StoryStep[]): Playhead {
  return { ...playhead, isPlaying: true, isAuto: true, direction: 'forward', seconds: shownSeconds(playhead, steps) };
}

// Returns the playhead after an action.
export function movePlayhead(playhead: Playhead, action: PlayheadAction, steps: readonly StoryStep[]): Playhead {
  switch (action.type) {
    case 'time passed': {
      if (!playhead.isPlaying || !steps.length) return playhead;
      const next = (playhead.step + 1) % steps.length;
      if (!action.isReady) return playhead.isWaiting ? playhead : { ...playhead, isWaiting: true };
      if (playhead.undone) return takeAway(playhead, playhead.undone, action.seconds, steps);
      const seconds = playhead.seconds + action.seconds * (steps[playhead.step]?.rate ?? 1);
      if (!playhead.isAuto || seconds < lengthOf(steps, playhead.step)) return { ...playhead, seconds, isWaiting: false };
      if (steps[playhead.step]?.staysAtEnd) return { ...playhead, seconds, isWaiting: false, isAuto: false };
      return { ...playhead, step: next, seconds: 0, isWaiting: false, solverSide: 'after', direction: 'forward', listed: next && Math.max(playhead.listed, next) };
    }
    case 'go to step': return goToStep(playhead, action.step, steps);
    case 'trail': return withTrail(playhead, action.isOn, steps);
    case 'go to seconds': return { ...playhead, ...(playhead.hasTrail && { direction: 'forward' }), undone: null, seconds: Math.max(0, Math.min(lengthOf(steps, playhead.step) - 0.01, action.seconds)), isPlaying: false };
    case 'play or pause': {
      if (playhead.isPlaying && playhead.isAuto) return { ...playhead, isPlaying: false };
      const isOver = steps[playhead.step]?.staysAtEnd === true && playhead.seconds >= lengthOf(steps, playhead.step);
      return isOver ? movePlayhead(playhead, { type: 'start again' }, steps) : resumed(playhead, steps);
    }
    case 'pace': return { ...playhead, pace: action.pace, seconds: 0, undone: null };
    case 'solver side': return { ...playhead, solverSide: action.side };
    case 'start again': return { ...AT_START, pace: playhead.pace, hasTrail: playhead.hasTrail, jumps: playhead.jumps + 1 };
  }
}

const stepsInBothPaces = (data: StoryData, skipped: ReadonlySet<number>) => ({ normal: storyStepsOf(data, 'normal', skipped), slow: storyStepsOf(data, 'slow', skipped) });

// Keeps the playhead, and tells the page when something changed that it writes: not for every passing moment.
export class Director implements Teller {
  readonly live = null;
  data: StoryData;
  private stepsOf: Readonly<Record<Pace, readonly StoryStep[]>>;
  private current: Playhead = AT_START;
  private announced: Playhead = AT_START;
  private readonly listeners = new Set<() => void>();
  private readonly skipped: ReadonlySet<number>;
  constructor(data: StoryData, openAt: 'last' | StepId | number | null = null, hasTrail = false, skipped: ReadonlySet<number> = new Set()) {
    this.data = data;
    this.skipped = skipped;
    this.stepsOf = stepsInBothPaces(data, skipped);
    const last = this.steps.length - 1;
    const named = this.steps.findIndex(({ id }) => id === openAt);
    if (openAt !== null && last >= 0) this.current = openedAt(this.steps, typeof openAt === 'number' ? Math.min(last, openAt) : named < 0 ? last : named);
    this.current = this.announced = { ...this.current, hasTrail };
  }

  // Takes in what came after the run seemed finished. The story stays where it is.
  takeData(data: StoryData): void {
    this.data = data;
    this.stepsOf = stepsInBothPaces(data, this.skipped);
    this.announced = { ...this.current }; // a new object: the page writes the steps anew
    for (const listener of this.listeners) listener();
  }

  get steps(): readonly StoryStep[] { return this.stepsOf[this.current.pace]; }

  get playhead(): Playhead { return this.current; }
  readonly announcedPlayhead = (): Playhead => this.announced;
  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };
  readonly act = (action: PlayheadAction): void => {
    this.current = movePlayhead(this.current, action, this.steps);
    const written = ['step', 'isPlaying', 'isAuto', 'pace', 'isWaiting', 'solverSide', 'direction', 'listed', 'hasTrail'] as const;
    const isSame = written.every((name) => this.current[name] === this.announced[name]);
    if (isSame) return;
    this.announced = this.current;
    for (const listener of this.listeners) listener();
  };
}
