// The live page: one state, one screen worked out from it, and always the same frame round the same places.
import { useEffect, useMemo, useRef } from 'react';
import type { RefObject } from 'react';
import { creditOf } from '../live/footage_credit.js';
import type { Dispatch, PageState } from '../live/page_state.js';
import { modeToRunAgain } from '../live/run_again.js';
import type { Screen } from '../live/screen.js';
import { neighbouringShot, screenOf } from '../live/screen.js';
import { isIn3d, showsFootage } from '../live/stage_choice.js';
import { isTruthy } from '../show/type_helpers.js';
import { Cameras3d } from './Cameras3d.js';
import { DropForm } from './DropForm.js';
import { ExplanationLine } from './ExplanationLine.js';
import type { PageKit } from './page_kit.js';
import type { Playback } from './playback.js';
import { newPlayback } from './playback.js';
import { HowItRan } from './HowItRan.js';
import { RunClock, RunLine } from './RunClock.js';
import type { RunView } from '../shared/ViewSwitch.js';
import { ViewSwitch } from '../shared/ViewSwitch.js';
import { ShotBar } from './ShotBar.js';
import { SidePanel } from './SidePanel.js';
import { Stage } from './Stage.js';
import { Strip } from './Strip.js';
import { useRun } from './use_run.js';
import { switchSound } from './use_sound.js';
import { isOnVideo } from './VideoStage.js';

export function LivePage({ kit }: { readonly kit: PageKit }) {
  const { state, dispatch, startFrom, dropFile } = useRun();
  const { run, runNumber, viewNumber } = state;
  const screen = useMemo(() => screenOf(state), [state]);
  const credit = showsFootage(screen.stage, screen.isWithClips === true) ? creditOf(run.video?.url) : null;
  const playback = useMemo(() => newPlayback(!kit.isCalm), [kit, runNumber, viewNumber]); // each view its own
  const video = useRef<HTMLVideoElement>(null);
  const playhead = useRef<HTMLDivElement>(null);
  const goToNeighbour = (direction: 1 | -1) => {
    const shot = neighbouringShot(state, direction);
    if (shot !== null && shot !== state.selection.shot) dispatch({ type: 'shot clicked', shot });
  };
  useKeys(screen.view === 'live' ? actionsOfKeys(state, screen, { dispatch, goToNeighbour, playback, video }) : keysOfReasons(dispatch));
  const chooseView = (view: RunView) => {
    if (view === 'build-up') return false; // another page
    dispatch({ type: 'how it ran', isShown: view === 'how it ran' });
    return true;
  };
  const viewSwitch = <ViewSwitch current={screen.view} runName={state.runName} onChoose={chooseView} />;
  if (screen.view === 'how it ran') return (
    <div id="page" data-phase="run">
      <header id="howhead"><h1>How it ran</h1><RunLine run={run} isStored={screen.isStored} />{viewSwitch}</header>
      <HowItRan run={run} reason={screen.reason} />
      {screen.problem && <div id="error" role="alert">{screen.problem}</div>}
    </div>
  );
  return (
    <div id="page" data-phase={screen.phase} className={[state.isAsking && 'asking', screen.isStored && 'stored', screen.isFinished && 'finished'].filter(isTruthy).join(' ')}>
      <header>
        {viewSwitch}
        <Strip steps={screen.strip} edges={screen.stripEdges} dispatch={dispatch} />
        <RunClock run={run} isStored={screen.isStored} isReconnecting={state.isReconnecting} help={screen.help} runAgain={screen.runAgain} onRunAgain={(source) => startFrom(source, { mode: modeToRunAgain(run, kit.config), pose: null })} onNewVideo={() => dispatch({ type: 'ask for a video', isAsking: true })} />
      </header>
      <ExplanationLine explanation={screen.explanation} clockStart={run.clockStart} navigation={screen.navigation} onNeighbour={goToNeighbour} dispatch={dispatch} />
      <div id="board" className={screen.facts ? '' : 'wide'}>
        <Stage
          key={runNumber} viewNumber={viewNumber} run={run} screen={screen} soundFile={state.soundFile} aimCount={state.aim.count} playback={playback} kit={kit}
          credit={credit} video={video} playhead={playhead} dispatch={dispatch}
        />
        {screen.facts && (
          <SidePanel facts={screen.facts}>
            {screen.stage.kind === 'picture' && screen.stage.of === 'camera' && <Cameras3d run={run} lit={screen.stage.shot} kit={kit} dispatch={dispatch} />}
          </SidePanel>
        )}
        <DropForm config={kit.config} isAsking={state.isAsking} onCancel={() => dispatch({ type: 'ask for a video', isAsking: false })} startFrom={startFrom} dropFile={dropFile} />
      </div>
      <ShotBar key={runNumber} shots={screen.shotBar} note={screen.barNote} footageNote={screen.footageNote} credit={credit} isScanning={screen.isScanning} playhead={playhead} dispatch={dispatch} />
      {screen.problem && <div id="error" role="alert">{screen.problem}</div>}
    </div>
  );
}

type KeyActions = Partial<Record<string, () => void>>;
interface KeyTargets {
  readonly dispatch: Dispatch;
  readonly goToNeighbour: (direction: 1 | -1) => void;
  readonly playback: Playback;
  readonly video: RefObject<HTMLVideoElement | null>;
}
// Space plays and pauses, the arrows go from shot to shot, F makes a 3D view larger, C goes out of a clip's camera and back into it, M turns the sound on and off, Escape lets go, N asks for a new video.
function actionsOfKeys({ isAsking }: PageState, { stage, sound, isStageMaximised, isOutOfCamera }: Screen, { dispatch, goToNeighbour, playback, video }: KeyTargets): KeyActions {
  const playOrPause = () => {
    if (stage.kind === 'whole move in 3D' || (stage.kind === 'clip in 3D' && stage.of === 'whole')) playback.whole.plays = !playback.whole.plays;
    else if (stage.kind === 'kick in 3D' || stage.kind === 'ball in the views' || stage.kind === 'clip in 3D') playback.kick.plays = !playback.kick.plays;
    else if (isOnVideo(stage) && stage.kind !== 'picture' && video.current) { if (video.current.paused) void video.current.play(); else video.current.pause(); }
  };
  const letGo = () => {
    if (isAsking) dispatch({ type: 'ask for a video', isAsking: false });
    else if (isStageMaximised) dispatch({ type: 'maximise the stage', isMaximised: false });
    else dispatch({ type: 'follow the run' });
  };
  return {
    n: () => dispatch({ type: 'ask for a video', isAsking: true }), Escape: letGo, ' ': playOrPause, ArrowRight: () => goToNeighbour(1), ArrowLeft: () => goToNeighbour(-1),
    ...(sound && { m: () => switchSound(sound.isOn, stage, video.current, dispatch) }),
    ...(stage.kind === 'clip in 3D' && { c: () => dispatch({ type: 'out of the camera', isOut: !isOutOfCamera }) }),
    ...(isIn3d(stage) && { f: () => dispatch({ type: 'maximise the stage', isMaximised: !isStageMaximised }) }),
  };
}
// In "How it ran" the arrows light one reason after the other, and Escape all of them.
const keysOfReasons = (dispatch: Dispatch): KeyActions => ({
  ArrowRight: () => dispatch({ type: 'next reason', direction: 1 }), ArrowLeft: () => dispatch({ type: 'next reason', direction: -1 }), Escape: () => dispatch({ type: 'all reasons' }),
});
function useKeys(actions: KeyActions): void {
  const latest = useRef(actions);
  useEffect(() => { latest.current = actions; });
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      const { target, key } = event;
      const isTyping = target instanceof Element && target.matches('input:not([type=range]), select');
      const movesSlider = target instanceof HTMLInputElement && key.startsWith('Arrow');
      if (movesSlider || (isTyping && key !== 'Escape')) return;
      const action = event.metaKey || event.ctrlKey || event.altKey ? undefined : latest.current[key.length === 1 ? key.toLowerCase() : key];
      if (!action) return;
      event.preventDefault();
      if (!event.repeat) action();
    };
    addEventListener('keydown', press);
    return () => removeEventListener('keydown', press);
  }, []);
}
