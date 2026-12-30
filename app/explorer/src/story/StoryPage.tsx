// The explainer: how the run on show got from a video to 3D, as one scene that plays through its steps by itself.
import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import type { PointerEvent, SyntheticEvent } from 'react';
import type { ServerConfig } from '../live/live_events.js';
import type { Run } from '../live/run_model.js';
import { nowSeconds } from '../live_react/page_kit.js';
import { DropForm } from '../live_react/DropForm.js';
import type { RunControls } from '../live_react/use_run.js';
import { useRun } from '../live_react/use_run.js';
import { creditOf } from '../live/footage_credit.js';
import { FootageCredit } from '../shared/FootageCredit.js';
import { ViewSwitch } from '../shared/ViewSwitch.js';
import { fetchBallSightings } from './ball_sightings.js';
import { isRunOver } from './run_questions.js';
import { StageList } from './StageList.js';
import { TRAIL_EVERY } from './kick_trail.js';
import { StoryControls } from './StoryControls.js';
import { StoryScene } from './story_scene.js';
import { LONGEST_FOOTAGE_SECONDS } from './story_model.js';
import type { Teller } from './teller.js';
import { useNow, WorkingPanel } from './WorkingPanel.js';
import { useClipReader, useTeller } from './use_story.js';

export function StoryPage() {
  const controls = useRun();
  const { state } = controls;
  const { teller, wasFollowed } = useTeller(state.run, state.runNumber);
  if (!teller) return <Waiting controls={controls} />;
  return <StoryStage key={state.runNumber} teller={teller} run={state.run} kind={kindOfRun(state.run, teller, wasFollowed)} runName={new URLSearchParams(location.search).get('run') ?? state.runName} />;
}
// Returns what the page says the run is. One that is played back is a stored run, however it is told.
function kindOfRun(run: Run, teller: Teller, wasFollowed: boolean): string {
  if (!wasFollowed || run.stored || run.mode?.startsWith('replay')) return 'Stored run';
  return teller.live && !isRunOver(run) ? 'Live run' : 'The run just made';
}

// What stands on the page while there is no story to tell: where to drop a video, or how far its way to the server is.
function Waiting({ controls: { state, startFrom, dropFile } }: { readonly controls: RunControls }) {
  const { run, runName, isReconnecting } = state;
  const [config, setConfig] = useState<ServerConfig | null>(null);
  const [askedAt, setAskedAt] = useState<number | null>(null); // when somebody gave a video here
  useEffect(() => {
    void fetch('api/config').then(async (answer) => { if (answer.ok) setConfig(await answer.json() as ServerConfig); }).catch(() => undefined); // a cast: the server's own answer
  }, []);
  const isIdle = runName === null && !run.transfer && !run.video && !run.localVideo && !new URLSearchParams(location.search).has('run');
  const words = run.problem ?? (isReconnecting ? 'The server is not answering. Trying again.' : run.transfer && run.transfer.percent < 100 ? `${run.transfer.name === 'Upload' ? 'Uploading' : 'Fetching'} the video, ${Math.round(run.transfer.percent)}%`
    : isIdle ? '' : askedAt === null ? 'Opening the run' : 'Reading the video');
  return <div id="waiting"><div id="views"><ViewSwitch current="build-up" runName={runName} /></div>{run.localVideo && !run.problem && <video src={run.localVideo} muted autoPlay playsInline onTimeUpdate={holdInTime} />}{words && <p>{words}{askedAt !== null && !run.problem && <WaitClock since={askedAt} />}</p>}{(isIdle || run.problem) && config && <DropForm config={config} isAsking={false} onCancel={() => undefined} startFrom={(source, choice) => { setAskedAt(nowSeconds()); startFrom(source, choice); }} dropFile={(file, choice) => { setAskedAt(nowSeconds()); dropFile(file, choice); }} />}</div>;
}

function WaitClock({ since }: { readonly since: number }) {
  return <span id="wait-clock">{Math.max(0, Math.floor(useNow() - since))} s</span>;
}

// The dropped video plays its first seconds and then stands still. It is told the time four times a second.
const holdInTime = ({ currentTarget }: SyntheticEvent<HTMLVideoElement>) => { if (currentTarget.currentTime > LONGEST_FOOTAGE_SECONDS - 0.4) currentTarget.pause(); };
const TRAIL_CAPTION = `One kick, a body every ${TRAIL_EVERY} s.`;
const useAnnounced = (teller: Teller) => useSyncExternalStore(teller.subscribe, teller.announcedPlayhead);

interface StoryStageProps { readonly teller: Teller; readonly run: Run; readonly kind: string; readonly runName: string | null }
function StoryStage({ teller, run, kind, runName }: StoryStageProps) {
  const playhead = useAnnounced(teller);
  const { reader, source, share } = useClipReader(run, teller.live !== null);
  const [isAlone, setIsAlone] = useState(false);
  const host = useRef<HTMLDivElement>(null);
  const labels = useRef<HTMLDivElement>(null);
  const clock = useRef<HTMLDivElement>(null);
  const scrubber = useRef<HTMLInputElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const [scene, setScene] = useState<StoryScene | null>(null);
  const firstTeller = useRef(teller);
  useEffect(() => { // one scene for the whole run, also when another teller takes over
    if (!host.current || !labels.current || !clock.current || !scrubber.current || !panel.current) return undefined;
    const made = new StoryScene(firstTeller.current, { host: host.current, labels: labels.current, clock: clock.current, scrubber: scrubber.current, panel: panel.current });
    setScene(made);
    Object.assign(window, { storyScene: made }); // to look at it from the console
    return () => { made.dispose(); setScene(null); };
  }, []);
  useEffect(() => { scene?.listenTo(teller); Object.assign(window, { storyDirector: teller }); }, [scene, teller]);
  useEffect(() => { if (scene && reader && source) scene.takeReader(reader, source); }, [scene, reader, source]);
  const jointsKnown = run.joints.size;
  useEffect(() => { if (scene && runName) void fetchBallSightings(runName).then((sightings) => scene.takeSightings(sightings)); }, [scene, runName, jointsKnown]);
  useStoryKeys(teller, () => setIsAlone((was) => !was));
  const step = teller.steps[playhead.step];
  const hasFootage = step?.id !== 'whole' && !(step?.id === 'kick' && playhead.direction === 'back'); // as in story_scene.ts
  const drag = ({ buttons, movementX, movementY }: PointerEvent) => { if (buttons === 1) scene?.eye.turnBy(movementX, movementY); };
  return (
    <div id="story" className={isAlone ? 'alone' : ''}>
      <aside>
        <p id="run-kind">{kind}</p>
        <StageList steps={teller.steps} current={playhead.step} listed={playhead.listed} />
        {teller.live && <WorkingPanel run={run} />}
        {hasFootage && <p id="credit"><FootageCredit credit={creditOf(run.video?.url)} /></p>}
      </aside>
      <div id="views"><ViewSwitch current="build-up" runName={runName} /></div>
      <div id="scene" ref={host} onPointerDown={({ currentTarget, pointerId }) => currentTarget.setPointerCapture(pointerId)} onPointerMove={drag}>
        <div id="labels" ref={labels} />
        <p id="caption" className={step?.isRefused ? 'refused' : ''} aria-live="polite">{step?.id === 'kick' && playhead.hasTrail && !step.isRefused ? TRAIL_CAPTION : playhead.direction === 'back' ? step?.captionBack : step?.caption}</p>
        <div id="moment" ref={clock} />
        <div id="measures" ref={panel} />
        {playhead.isWaiting && <p id="reading">Reading the clips, {Math.round(100 * share)}%</p>}
        {isAlone && <p id="run-kind-alone">{kind}</p>}
        {isAlone && hasFootage && <p id="credit-alone"><FootageCredit credit={creditOf(run.video?.url)} /></p>}
      </div>
      <StoryControls teller={teller} playhead={playhead} data={teller.data} scrubber={scrubber} isAlone={isAlone} onAlone={() => setIsAlone((was) => !was)} />
    </div>
  );
}

// T leaves the bodies of the kick behind as a trail, and takes them away again. Space plays and pauses, the arrows and the numbers go to a step and hold there, R starts again, F shows the scene alone.
function useStoryKeys(teller: Teller, toggleAlone: () => void): void {
  const latestToggle = useRef(toggleAlone);
  useEffect(() => { latestToggle.current = toggleAlone; });
  useEffect(() => {
    const actions: Partial<Record<string, () => void>> = {
      ' ': () => teller.act({ type: 'play or pause' }),
      ArrowRight: () => teller.act({ type: 'go to step', step: teller.playhead.step + 1 }),
      ArrowLeft: () => teller.act({ type: 'go to step', step: teller.playhead.step - 1 }),
      t: () => teller.act({ type: 'trail', isOn: !teller.playhead.hasTrail }),
      r: () => teller.act({ type: 'start again' }), f: () => latestToggle.current(),
    };
    const press = (event: KeyboardEvent) => {
      const isNumber = /^[1-9]$/.test(event.key) && Number(event.key) <= teller.steps.length;
      const goTo = isNumber ? () => teller.act({ type: 'go to step', step: Number(event.key) - 1 }) : undefined;
      const action = event.metaKey || event.ctrlKey || event.altKey ? undefined : goTo ?? actions[event.key.length === 1 ? event.key.toLowerCase() : event.key];
      if (!action) return;
      event.preventDefault();
      if (document.activeElement instanceof HTMLElement) document.activeElement.blur(); // else space would press the button clicked last
      action();
    };
    addEventListener('keydown', press);
    return () => removeEventListener('keydown', press);
  }, [teller]);
}
