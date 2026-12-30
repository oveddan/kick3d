// Decides who tells the story of a run: the follower while the run is being made, and the director once it is finished.
import { useEffect, useMemo, useRef, useState } from 'react';
import { isRunOver, videoSource } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import type { PlayedScene } from '../live/scene_play.js';
import { played, toStoredScene, wholeMoveOf } from '../live/scene_play.js';
import type { FormatScene, StoredScene } from '../live/stored_scene.js';
import { ClipReader } from './clip_reader.js';
import { Director } from './director.js';
import { Follower } from './follower.js';
import { storyDataOf } from './story_model.js';
import { isStepId } from './story_steps.js';
import type { StepId } from './story_steps.js';
import type { Teller } from './teller.js';

const LOOK_FIRST = 900; // milliseconds: what the server sends in them had happened before the page was opened
const WAIT_FOR_SCENE = 4000; // then the pieces of the whole move that came one by one have to do

// Loads the scene that the address names with scene=NAME: for a run that has no whole move of its own.
function useNamedScene(): { readonly scene: PlayedScene | null; readonly isLoading: boolean } {
  const name = useMemo(() => new URLSearchParams(location.search).get('scene'), []);
  const [state, setState] = useState<{ readonly scene: PlayedScene | null; readonly isLoading: boolean }>({ scene: null, isLoading: name !== null });
  useEffect(() => {
    if (name === null) return;
    void (async () => {
      try {
        const answer = await fetch(`scenes/${encodeURIComponent(name)}.json`);
        setState({ isLoading: false, scene: answer.ok ? played(toStoredScene(await answer.json() as StoredScene | FormatScene)) : null });
      } catch { setState({ scene: null, isLoading: false }); }
    })();
  }, [name]);
  return state;
}
// Whether this has been so for some time.
function useHasLasted(isSo: boolean, milliseconds: number): boolean {
  const [hasLasted, setHasLasted] = useState(false);
  useEffect(() => {
    setHasLasted(false);
    if (!isSo) return undefined;
    const timer = setTimeout(() => setHasLasted(true), milliseconds);
    return () => clearTimeout(timer);
  }, [isSo, milliseconds]);
  return hasLasted;
}

// Returns the step that the address asks for: at=last, at=N with 0 for the first, or its name, as in at=kick.
function stepToOpen(): 'last' | StepId | number | null {
  const wanted = new URLSearchParams(location.search).get('at') ?? '';
  return wanted === 'last' || isStepId(wanted) ? wanted : /^\d+$/.test(wanted) ? Number(wanted) : null;
}
// Returns the numbers of the steps that the address leaves out, as they stand on the page: skip=4 or skip=4,9.
const stepsLeftOut = (): ReadonlySet<number> => new Set((new URLSearchParams(location.search).get('skip') ?? '').split(',').filter((part) => /^\d+$/.test(part)).map(Number));
const hasTrailInAddress = () => new URLSearchParams(location.search).get('trail') === 'on';
// Hands the director a scene that was loaded after he had begun: the one with the goalkeeper can come long after the run is done.
function useLateScene(teller: Teller | null, run: Run): void {
  useEffect(() => {
    const { whole } = run;
    if (!(teller instanceof Director) || !whole?.scene) return;
    const told = teller.data.run.whole;
    if (told?.scene !== whole.scene || told.keeper !== whole.keeper) teller.takeData(storyDataOf(run, wholeMoveOf(run)));
  }, [teller, run]);
}
// Returns who tells the story of this run; null while there is none to tell. `wasFollowed`: it was made while the page looked on.
export function useTeller(run: Run, runNumber: number): { readonly teller: Teller | null; readonly wasFollowed: boolean } {
  const named = useNamedScene();
  const hasSettled = useHasLasted(run.video !== null && run.clockStart !== null && !run.stored, LOOK_FIRST);
  const hasWaited = useHasLasted(Boolean(run.whole?.address) && !run.whole?.scene, WAIT_FOR_SCENE);
  const [told, setTold] = useState<{ readonly runNumber: number; readonly teller: Teller; readonly wasFollowed: boolean } | null>(null);
  const latestRun = useRef(run);
  useEffect(() => { latestRun.current = run; });
  const current = told?.runNumber === runNumber ? told : null;
  const isFinished = run.stored || (isRunOver(run) && run.shots.length > 0);
  const isSceneMissing = Boolean(run.whole?.address) && !run.whole?.scene && !hasWaited;
  const canTell = (run.stored && run.shots.length > 0) || hasSettled;
  useEffect(() => {
    if (current || !canTell || named.isLoading) return;
    if (!isFinished) { setTold({ runNumber, teller: new Follower(run), wasFollowed: true }); return; }
    if (!isSceneMissing) setTold({ runNumber, teller: new Director(storyDataOf(run, wholeMoveOf(run) ?? named.scene), stepToOpen(), hasTrailInAddress(), stepsLeftOut()), wasFollowed: false });
  }, [current, canTell, isFinished, isSceneMissing, named, run, runNumber]);
  const follower = current?.teller instanceof Follower ? current.teller : null;
  useEffect(() => { follower?.takeRun(run); }, [follower, run]);
  useEffect(() => follower?.subscribe(() => {
    if (!follower.isFinished) return;
    const finished = latestRun.current;
    setTold({ runNumber, teller: new Director(storyDataOf(finished, wholeMoveOf(finished) ?? named.scene), null, false, stepsLeftOut()), wasFollowed: true });
  }), [follower, runNumber, named.scene]);
  useLateScene(current?.teller ?? null, run);
  return { teller: current?.teller ?? null, wasFollowed: current?.wasFollowed ?? false };
}

// Opens the video for reading, once for a run, and says how far the pictures are.
export function useClipReader(run: Run, isLive: boolean): { readonly reader: ClipReader | null; readonly source: string | null; readonly share: number } {
  const source = videoSource(run);
  const framesPerSecond = run.video?.fps ?? 50;
  const [reader, setReader] = useState<ClipReader | null>(null);
  const [share, setShare] = useState(0);
  const isLiveAtStart = useRef(isLive); // the run ends while it is on show: the pictures stay
  useEffect(() => {
    if (!source) return undefined;
    const opened = new ClipReader(source, framesPerSecond, isLiveAtStart.current);
    setReader(opened);
    const timer = setInterval(() => setShare(opened.share), 400);
    return () => { clearInterval(timer); opened.close(); setReader(null); };
  }, [source, framesPerSecond]);
  return { reader, source, share };
}
