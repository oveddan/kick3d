// The page's state, and what feeds it: runs, the address and the finished scene.
import { useCallback, useEffect, useReducer, useRef } from 'react';
import type { Dispatch, PageState } from '../live/page_state.js';
import { freshState, reduce } from '../live/page_state.js';
import { FIRST_AIM } from '../live/stage_choice.js';
import { toStoredScene } from '../live/scene_play.js';
import { readAddress, writeAddress } from '../live/selection_url.js';
import type { FormatScene, StoredScene } from '../live/stored_scene.js';
import { longestFootageIn } from '../live/footage.js';
import type { RunLink, StartChoice } from './run_link.js';
import { isSoundFile, useSoundFile } from './use_sound.js';
import { changeQuery, linkUntil, listenTo, startReplay, startRun, upload } from './run_link.js';

export interface RunControls {
  readonly state: PageState;
  readonly dispatch: Dispatch;
  readonly startFrom: (source: string, choice: StartChoice) => void; // a link, or the path of a file
  readonly dropFile: (file: File, choice: StartChoice) => void;
}

function openingState(): PageState {
  const { runName, selection } = readAddress(location.hash);
  const query = new URLSearchParams(location.search);
  const opensAt = Math.max(0, Number(query.get('open')) || 0);
  return { ...freshState(selection, runName, query.get('units') === 'metric', longestFootageIn(query.get('footage'))), aim: { ...FIRST_AIM, opensAt }, isStageMaximised: query.get('view') === '3d', isHowItRan: query.get('view') === 'how' };
}
export function useRun(): RunControls {
  const [state, dispatch] = useReducer(reduce, undefined, openingState);
  const abortCurrent = useRef<AbortController | null>(null);
  // Gives up the run on show, with all that is still on its way for it, and returns the link for the next.
  const openLink = useCallback((): RunLink => {
    abortCurrent.current?.abort();
    abortCurrent.current = new AbortController();
    return linkUntil(abortCurrent.current.signal, dispatch);
  }, []);
  const begin = useCallback((wantedMode: string, localVideo: string | null, soundFile: string | null = null): RunLink => {
    const link = openLink();
    changeQuery((query) => { for (const key of ['run', 'replay', 'scene', 'view']) query.delete(key); }); // else a reload would open the stored run named there
    dispatch({ type: 'new run', wantedMode, localVideo, soundFile });
    return link;
  }, [openLink]);
  const startFrom = useCallback((source: string, choice: StartChoice) => { void startRun(begin(choice.mode, null), source, choice); }, [begin]);
  const dropFile = useCallback((file: File, choice: StartChoice) => {
    const address = URL.createObjectURL(file);
    const link = begin(choice.mode, address, isSoundFile(file.name) ? address : null); // such a file has the sound itself
    void upload(link, file).then((path) => { if (path) void startRun(link, path, choice); });
  }, [begin]);

  useEffect(() => { // what the address names when the page opens
    const link = openLink();
    const query = new URLSearchParams(location.search);
    const storedName = query.get('run') ?? query.get('replay');
    const { runName } = readAddress(location.hash);
    if (storedName) void startReplay(link, storedName);
    else if (runName) listenTo(link, runName, true);
    return () => abortCurrent.current?.abort();
  }, [openLink]);
  useLocalVideo(state.run.localVideo);
  useSoundFile(state.run.video?.url ?? null, dispatch);
  useViewInAddress(state.isHowItRan, dispatch);
  useAddress(state, dispatch);
  useWholeScene(state, dispatch);
  return { state, dispatch, startFrom, dropFile };
}

// Lets go of a dropped file's address once the page is at another run: until then it keeps the whole file.
function useLocalVideo(localVideo: string | null): void {
  useEffect(() => (localVideo ? () => URL.revokeObjectURL(localVideo) : undefined), [localVideo]);
}

// Keeps the run and the selection in the address. A click makes a new entry, so the browser's Back undoes it.
function useAddress({ runName, selection }: PageState, dispatch: Dispatch): void {
  useEffect(() => {
    const wanted = writeAddress({ runName, selection });
    if (wanted === writeAddress(readAddress(location.hash))) return;
    const address = `${location.pathname}${location.search}${wanted}`;
    if (runName !== null && readAddress(location.hash).runName === runName) history.pushState(null, '', address);
    else history.replaceState(null, '', address);
  }, [runName, selection]);
  useEffect(() => {
    const read = () => {
      const address = readAddress(location.hash);
      if (address.runName !== runName) location.reload(); // the address of another run was put in
      else dispatch({ type: 'select', selection: address.selection });
    };
    addEventListener('popstate', read);
    return () => removeEventListener('popstate', read);
  }, [runName, dispatch]);
}

// Keeps the view "How it ran" in the address, so that the browser's Back leaves it.
function useViewInAddress(isHowItRan: boolean, dispatch: Dispatch): void {
  useEffect(() => {
    const address = new URL(location.href);
    if ((address.searchParams.get('view') === 'how') === isHowItRan) return;
    if (isHowItRan) address.searchParams.set('view', 'how'); else address.searchParams.delete('view');
    history.pushState(null, '', address);
  }, [isHowItRan]);
  useEffect(() => {
    const read = () => dispatch({ type: 'how it ran', isShown: new URLSearchParams(location.search).get('view') === 'how' });
    addEventListener('popstate', read);
    return () => removeEventListener('popstate', read);
  }, [dispatch]);
}

// Loads the finished scene of the whole move, once an event has named its file.
function useWholeScene({ run: { whole } }: PageState, dispatch: Dispatch): void {
  const address = whole?.address ?? null;
  const sceneCount = whole?.sceneCount ?? 0;
  useEffect(() => {
    const name = /^\/scenes\/([\w-]+)\.json$/.exec(address ?? '')?.[1];
    if (!address || !name) return undefined;
    let isWanted = true;
    void fetchScene(name).then((scene) => {
      if (!isWanted) return;
      if (scene && (scene.ball.length || scene.players.length)) dispatch({ type: 'whole scene loaded', address, scene });
      else console.info('The scene of the whole move could not be read', address);
    });
    return () => { isWanted = false; };
  }, [address, sceneCount, dispatch]);
}
async function fetchScene(name: string): Promise<StoredScene | null> {
  try {
    const answer = await fetch(`scenes/${encodeURIComponent(name)}.json`, { cache: 'no-cache' });
    return answer.ok ? toStoredScene(await answer.json() as StoredScene | FormatScene) : null;
  } catch { return null; }
}
