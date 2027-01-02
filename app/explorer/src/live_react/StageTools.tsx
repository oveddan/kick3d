// The controls in the corner of a 3D view: the body before and after the solver, the way back from a camera, and the size.
import { useRef, useSyncExternalStore } from 'react';
import type { ReactNode, RefObject } from 'react';
import type { Dispatch } from '../live/page_state.js';
import type { SoundOnStage } from '../live/screen.js';
import { WiderButton } from './ExplanationLine.js';
import type { Player } from './playback.js';
import { showWords, useEachFrame } from './use_each_frame.js';

interface StageToolsProps {
  readonly speaker: ReactNode;
  readonly stage: RefObject<HTMLDivElement | null>;
  readonly isBeforeSolver: boolean | null; // null: nothing was solved, or it is not on show
  readonly isWithClips: boolean | null; // null: there are none to put beside it
  readonly isThroughEyes: boolean | null; // null: there are none to look through
  readonly isOutOfCamera: boolean | null; // null: there is no clip on the stage
  readonly canGrow: boolean; // larger, and full screen
  readonly isMaximised: boolean;
  readonly dispatch: Dispatch;
}
export function StageTools({ speaker, stage, isBeforeSolver, isWithClips, isThroughEyes, isOutOfCamera, canGrow, isMaximised, dispatch }: StageToolsProps) {
  return (
    <div id="stagetools">
      {speaker}
      {isBeforeSolver !== null && <SolverSwitch isBefore={isBeforeSolver} dispatch={dispatch} />}
      {isThroughEyes !== null && <button type="button" aria-pressed={isThroughEyes} onClick={() => dispatch({ type: 'through the eyes', isThrough: !isThroughEyes })}>The scorer{'\u2019'}s eyes</button>}
      {isWithClips !== null && <button type="button" aria-pressed={isWithClips} onClick={() => dispatch({ type: 'with the clips', isWith: !isWithClips })}>With the clips</button>}
      {isOutOfCamera !== null && <button type="button" aria-keyshortcuts="C" onClick={() => dispatch({ type: 'out of the camera', isOut: !isOutOfCamera })}>{isOutOfCamera ? 'Back to the clip' : 'Turn into 3D'} (C)</button>}
      {isMaximised && isOutOfCamera !== null && <WiderButton words="Free 3D view" dispatch={dispatch} />}
      {canGrow && <button type="button" aria-keyshortcuts="F" onClick={() => dispatch({ type: 'maximise the stage', isMaximised: !isMaximised })}>{isMaximised ? 'Smaller' : 'Larger'} (F)</button>}
      {canGrow && <FullScreenButton stage={stage} />}
    </div>
  );
}

// The speaker. Sound that is slowed down is no sound, so it says when the clock is too slow for it.
export function SoundButton({ sound: { isOn }, player, onSwitch }: { readonly sound: SoundOnStage; readonly player: Player | null; readonly onSwitch: () => void }) {
  const words = useRef<HTMLSpanElement>(null);
  useEachFrame(() => showWords(words.current, !isOn ? 'Sound off (M)' : player && player.slower !== 1 ? 'Sound on, at 1\u00d7 only' : 'Sound on (M)'));
  return (
    <button type="button" aria-pressed={isOn} aria-keyshortcuts="M" onClick={onSwitch}>
      <svg viewBox="0 0 24 24" width="1.1em" height="1.1em" fill="none" stroke="currentColor" strokeWidth="2.4" style={{ verticalAlign: '-.15em' }} aria-hidden="true">
        <path d="M3 9v6h4l6 5V4L7 9z" fill="currentColor" /><path d={isOn ? 'M16.5 8.5a5 5 0 0 1 0 7M19 5.5a9 9 0 0 1 0 13' : 'M16.5 9l6 6m0-6l-6 6'} />
      </svg> <span ref={words} />
    </button>
  );
}

const onFullScreenChange = (listener: () => void) => {
  document.addEventListener('fullscreenchange', listener);
  return () => document.removeEventListener('fullscreenchange', listener);
};
// The browser's own full screen. Apart from "Larger": on a Mac it moves the window to a space of its own, which can break a shared window.
function FullScreenButton({ stage }: { readonly stage: RefObject<HTMLDivElement | null> }) {
  const isFull = useSyncExternalStore(onFullScreenChange, () => document.fullscreenElement !== null);
  const toggle = () => {
    const change = isFull ? document.exitFullscreen() : stage.current?.requestFullscreen();
    change?.catch((problem: unknown) => console.info('Full screen was refused', problem));
  };
  return <button type="button" onClick={toggle}>{isFull ? 'Leave full screen' : 'Full screen'}</button>;
}

// In the picture of a solved camera: what was found in it, or the pitch that was fitted to that.
export function MarkingsSwitch({ isOnly, dispatch }: { readonly isOnly: boolean; readonly dispatch: Dispatch }) {
  const choice = (words: string, isThis: boolean) => (
    <button type="button" aria-pressed={isOnly === isThis} onClick={() => dispatch({ type: 'markings only', isOnly: isThis })}>{words}</button>
  );
  return <span role="group" aria-label="The markings found, or the pitch fitted to them">{choice('Markings found', true)}{choice('Pitch fitted', false)}</span>;
}

// In the picture of a contact that the 3D motion moved: that picture, or the one that was named.
export function ContactSwitch({ isAsNamed, namer, dispatch }: { readonly isAsNamed: boolean; readonly namer: string; readonly dispatch: Dispatch }) {
  const choice = (words: string, isThis: boolean) => (
    <button type="button" aria-pressed={isAsNamed === isThis} onClick={() => dispatch({ type: 'contact as named', isAsNamed: isThis })}>{words}</button>
  );
  return <span role="group" aria-label="The contact as it was named, or as the 3D lined it up">{choice(`${namer}\u2019s picture`, true)}{choice('Lined up by the 3D', false)}</span>;
}

function SolverSwitch({ isBefore, dispatch }: { readonly isBefore: boolean; readonly dispatch: Dispatch }) {
  const choice = (words: string, isThisBefore: boolean) => (
    <button type="button" aria-pressed={isBefore === isThisBefore} onClick={() => dispatch({ type: 'solver side', isBefore: isThisBefore })}>{words}</button>
  );
  return <span role="group" aria-label="The body before or after the solver">{choice('Before solver', true)}{choice('After', false)}</span>;
}
