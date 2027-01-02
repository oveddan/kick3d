// Everything that decides what the page shows, in one object, and the one function that changes it.
import type { ReasonNumber } from './how_words.js';
import { REASON_NUMBERS } from './how_words.js';
import type { RunEvent, Run, Transfer } from './run_model.js';
import { copyOfRun, freshRun } from './run_model.js';
import { applyEvent } from './run_events.js';
import type { Selection } from './selection_url.js';
import { NOTHING_SELECTED } from './selection_url.js';
import type { StageAim } from './stage_choice.js';
import { FIRST_AIM } from './stage_choice.js';
import type { StepName } from './step_table.js';
import type { StoredScene } from './stored_scene.js';

export interface PageState {
  readonly run: Run; // what the events have said so far; its `longestFootage` is the page's own, and stays from run to run
  readonly runNumber: number; // one more for every run in this tab: what belongs to one run is made anew with it
  readonly runName: string | null; // the run in the address
  readonly selection: Selection; // nothing selected: the page follows the run
  readonly viewNumber: number; // one more each time a step's view is opened, or the result's: clocks, eyes and switches of the one before end with it
  readonly aim: StageAim; // which part of the selected shot the stage is asked for
  readonly isOpeningStored: boolean; // a stored run's events are still on their way
  readonly isReconnecting: boolean; // the server's stream broke off, and the browser tries again
  readonly isAsking: boolean; // for a new video, over a run
  readonly isStageMaximised: boolean; // a 3D view fills the window; any other view stays in the frame
  readonly isBeforeSolver: boolean; // the switch of the body solver is on "before"
  readonly isWithClips: boolean; // the whole move has the clips beside it
  readonly isThroughEyes: boolean; // the whole move is seen through the scorer's eyes
  readonly isOutOfCamera: boolean; // the clip on the stage was turned out of its camera into the 3D
  readonly isMetric: boolean;
  readonly soundFile: string | null; // the address of the run's video with its sound, where there is one
  readonly isSoundOn: boolean; // only ever turned on by the speaker itself, and then for every stage that plays, until it is turned off
  readonly isHowItRan: boolean; // the view "How it ran", in place of the live one
  readonly reason: ReasonNumber | null; // lit in that view
}

export type PageAction =
  | { readonly type: 'new run'; readonly wantedMode: string | null; readonly localVideo?: string | null; readonly soundFile?: string | null }
  | { readonly type: 'sound found'; readonly address: string }
  | { readonly type: 'sound'; readonly isOn: boolean }
  | { readonly type: 'play again' } // the excerpt on the stage
  | { readonly type: 'run named'; readonly runName: string | null }
  | { readonly type: 'opening stored run' }
  | { readonly type: 'stored events'; readonly events: readonly RunEvent[]; readonly now: number }
  | { readonly type: 'event'; readonly event: RunEvent; readonly now: number }
  | { readonly type: 'whole scene loaded'; readonly address: string; readonly scene: StoredScene }
  | { readonly type: 'transfer'; readonly transfer: Transfer }
  | { readonly type: 'problem'; readonly message: string }
  | { readonly type: 'connection'; readonly isLost: boolean }
  | { readonly type: 'step clicked'; readonly step: StepName }
  | { readonly type: 'shot clicked'; readonly shot: number; readonly isAtContact?: boolean } // in the step on show
  | { readonly type: 'shot let go' }
  | { readonly type: 'select'; readonly selection: Selection }
  | { readonly type: 'follow the run' }
  | { readonly type: 'ask for a video'; readonly isAsking: boolean }
  | { readonly type: 'maximise the stage'; readonly isMaximised: boolean }
  | { readonly type: 'how it ran'; readonly isShown: boolean }
  | { readonly type: 'next reason'; readonly direction: 1 | -1 }
  | { readonly type: 'all reasons' }
  | { readonly type: 'solver side'; readonly isBefore: boolean }
  | { readonly type: 'markings only'; readonly isOnly: boolean } // in the picture of a camera
  | { readonly type: 'contact as named'; readonly isAsNamed: boolean } // in the picture of a contact
  | { readonly type: 'out of the camera'; readonly isOut: boolean }
  | { readonly type: 'with the clips'; readonly isWith: boolean }
  | { readonly type: 'through the eyes'; readonly isThrough: boolean };
export type Dispatch = (action: PageAction) => void;

// How every view opens, from its address as from a click.
const AS_OPENED = { isStageMaximised: false, isBeforeSolver: false, isWithClips: false, isThroughEyes: false, isOutOfCamera: false } as const;
// Returns the page before anything has happened.
export const freshState = (selection: Selection, runName: string | null, isMetric: boolean, longestFootage?: number): PageState => ({
  run: freshRun(null, longestFootage), runNumber: 0, runName, selection, viewNumber: 0, aim: FIRST_AIM, isOpeningStored: false, isReconnecting: false, isAsking: false, ...AS_OPENED, isMetric, soundFile: null, isSoundOn: false, isHowItRan: false, reason: null,
});

// Returns the state after an action. Changes nothing in the state it is given.
export function reduce(state: PageState, action: PageAction): PageState {
  const { selection } = state;
  switch (action.type) {
    case 'new run':
      return { ...freshState(NOTHING_SELECTED, null, state.isMetric), runNumber: state.runNumber + 1, aim: { ...FIRST_AIM, opensAt: state.aim.opensAt }, run: { ...freshRun(action.wantedMode, state.run.longestFootage), localVideo: action.localVideo ?? null }, soundFile: action.soundFile ?? null, isSoundOn: state.isSoundOn };
    case 'sound found': return { ...state, soundFile: action.address };
    case 'sound': return { ...state, isSoundOn: action.isOn };
    case 'play again': return { ...state, aim: { ...state.aim, count: state.aim.count + 1 } };
    case 'run named': return { ...state, runName: action.runName };
    case 'opening stored run': return { ...state, isOpeningStored: true };
    case 'stored events': return { ...state, isOpeningStored: false, run: runFromStored(state.run, action.events, action.now) };
    case 'event': return { ...state, run: withEvent(state.run, action.event, action.now) };
    case 'whole scene loaded': return { ...state, run: withWholeScene(state.run, action.address, action.scene) };
    case 'transfer': return { ...state, run: { ...state.run, transfer: action.transfer } };
    case 'problem': return { ...state, isOpeningStored: false, isReconnecting: false, run: { ...state.run, problem: action.message } };
    case 'connection': return state.isReconnecting === action.isLost ? state : { ...state, isReconnecting: action.isLost };
    // a click on the selected step lets it go again; the video plays again
    case 'step clicked': return selecting(state, { step: selection.step === action.step && action.step !== 'video' ? null : action.step, shot: null });
    case 'shot clicked': return selecting(state, { ...selection, shot: action.shot }, action.isAtContact);
    case 'shot let go': return selecting(state, { ...selection, shot: null });
    case 'select': return selecting(state, action.selection);
    case 'follow the run': return { ...selecting(state, NOTHING_SELECTED), isAsking: false };
    case 'ask for a video': return { ...state, isAsking: action.isAsking };
    case 'maximise the stage': return { ...state, isStageMaximised: action.isMaximised };
    case 'how it ran': return state.isHowItRan === action.isShown ? state : { ...state, isHowItRan: action.isShown, isAsking: false, isStageMaximised: false, reason: null };
    case 'next reason': return { ...state, reason: reasonAfter(state.reason, action.direction) };
    case 'all reasons': return { ...state, reason: null };
    case 'solver side': return { ...state, isBeforeSolver: action.isBefore };
    case 'markings only': return { ...state, aim: { ...state.aim, isAtContact: true, isLinesOnly: action.isOnly, count: state.aim.count + 1 } };
    case 'contact as named': return { ...state, aim: { ...state.aim, isAtContact: true, isAsNamed: action.isAsNamed, count: state.aim.count + 1 } };
    case 'out of the camera': return { ...state, isOutOfCamera: action.isOut };
    case 'with the clips': return { ...state, isWithClips: action.isWith };
    case 'through the eyes': return { ...state, isThroughEyes: action.isThrough };
  }
}

// Returns the reason to light next: none, then one after the other, then none again.
function reasonAfter(reason: ReasonNumber | null, direction: 1 | -1): ReasonNumber | null {
  const choices = [null, ...REASON_NUMBERS];
  return choices[(choices.indexOf(reason) + direction + choices.length) % choices.length] ?? null;
}
// Returns the state with something else selected, and the stage asked for it. Another step, and the result once nothing is selected
// any more, open exactly as their address does on a fresh page. Only from shot to shot within a step do its switches stay.
function selecting(state: PageState, selection: Selection, isAtContact = false): PageState {
  const { step, shot } = state.selection;
  const isNothing = selection.step === null && selection.shot === null;
  const isNewView = selection.step !== step || (isNothing && shot !== null);
  const aim = { ...state.aim, isAtContact, count: state.aim.count + 1 };
  if (!isNewView) return { ...state, selection, isOutOfCamera: false, aim };
  return { ...state, ...AS_OPENED, selection, viewNumber: state.viewNumber + 1, aim: { ...aim, isLinesOnly: false, isAsNamed: false } };
}
// Returns the run after one more event; as it was, if the event does not fit it: one event must not stop the page.
function withEvent(run: Run, event: RunEvent, now: number): Run {
  try { return applyEvent(run, event, now); } catch (problem) {
    console.info(`Event left out: ${event.step} does not fit the run`, problem);
    return run;
  }
}
// Opens a run made earlier: straight at its end, nothing is acted out. Only the video comes before its events.
function runFromStored({ wantedMode, localVideo, video, transfer, longestFootage }: Run, events: readonly RunEvent[], now: number): Run {
  const opened: Run = { ...freshRun(wantedMode, longestFootage), localVideo, video, transfer, stored: true };
  return events.reduce((soFar, event) => withEvent(soFar, event, now), opened);
}
function withWholeScene(run: Run, address: string, scene: StoredScene): Run {
  const next = copyOfRun(run);
  if (next.whole?.address !== address) return next; // it is another run by now, or a newer scene is on its way
  next.whole.scene = scene;
  next.whole.loadedCount += 1;
  return next;
}
