// What the page says to the server and hears from it, for one run. All of it stops when that run is given up for another.
import { readEvent } from '../live/event_reader.js';
import type { Dispatch } from '../live/page_state.js';
import type { RunEvent } from '../live/run_model.js';
import { nowSeconds } from './page_kit.js';

interface RunAnswer { readonly run?: string; readonly error?: string }
interface UploadAnswer { readonly path?: string; readonly error?: string }
export interface StartChoice { readonly mode: string; readonly pose: string | null }
export interface RunLink {
  readonly signal: AbortSignal; // aborted: the page is at another run
  readonly dispatch: Dispatch; // does nothing from then on, so that a late answer cannot reach the other run
}
export const linkUntil = (signal: AbortSignal, dispatch: Dispatch): RunLink => ({ signal, dispatch: (action) => { if (!signal.aborted) dispatch(action); } });

// Changes the address without loading the page again.
export function changeQuery(change: (query: URLSearchParams) => void): void {
  const address = new URL(location.href);
  change(address.searchParams);
  history.replaceState(null, '', address);
}

// Asks the server for a run, and listens to it.
export async function startRun(link: RunLink, source: string, { mode, pose }: StartChoice): Promise<void> {
  const { dispatch, signal } = link;
  try {
    // the server hands stored events over with their pauses: this speed makes them short
    const request = { source, mode, speed: 100, ...(pose && { pose }) };
    const answer = await (await fetch('api/run', { method: 'POST', body: JSON.stringify(request), signal })).json() as RunAnswer;
    if (signal.aborted) return;
    if (answer.error || !answer.run) { dispatch({ type: 'problem', message: answer.error ?? 'No answer from the server' }); return; }
    dispatch({ type: 'run named', runName: answer.run });
    listenTo(link, answer.run);
  } catch { dispatch({ type: 'problem', message: 'No answer from the server' }); }
}
export const startReplay = (link: RunLink, runName: string) => startRun(link, `replay:${runName}`, { mode: 'replay', pose: null });

// Listens to a run's events. After a break the browser asks again by itself and names the last event it had; the server
// (serve_live.py, `stream`) goes on with the one after it. So nothing is lost, and nothing comes twice.
export function listenTo(link: RunLink, runName: string, isFromAddress = false): void {
  const { dispatch, signal } = link;
  const source = new EventSource(`api/events?run=${encodeURIComponent(runName)}`);
  signal.addEventListener('abort', () => source.close(), { once: true });
  const take = eventTaker(dispatch);
  let hasEvents = false;
  let latestId = -1;
  source.onopen = () => dispatch({ type: 'connection', isLost: false });
  source.onmessage = ({ data, lastEventId }: MessageEvent<string>) => {
    if (signal.aborted) return;
    hasEvents = true;
    const id = lastEventId ? Number(lastEventId) : latestId + 1;
    if (id <= latestId) return; // had it already
    latestId = id;
    const event = readEvent(data);
    if (event?.step === 'end') source.close();
    if (event) take(event);
  };
  source.onerror = () => {
    if (signal.aborted) return;
    if (source.readyState !== EventSource.CLOSED) { dispatch({ type: 'connection', isLost: true }); return; }
    if (hasEvents || !isFromAddress) { dispatch({ type: 'problem', message: 'Lost the server' }); return; }
    // the server knows a run by its id only until it is restarted: then the id may be that of a stored run
    changeQuery((query) => query.set('run', runName));
    void startReplay(link, runName);
  };
}
// Hands events on one by one, but those of a stored run all at once, when the last is in or it failed.
function eventTaker(dispatch: Dispatch): (event: RunEvent) => void {
  let storedEvents: RunEvent[] | null = null;
  return (event) => {
    if (event.step === 'started' && event.mode === 'replay') {
      storedEvents = [];
      dispatch({ type: 'opening stored run' });
    }
    if (!storedEvents) { dispatch({ type: 'event', event, now: nowSeconds() }); return; }
    storedEvents.push(event);
    if (event.step !== 'end' && event.step !== 'error') return;
    dispatch({ type: 'stored events', events: storedEvents, now: nowSeconds() });
    storedEvents = null;
  };
}

// Sends a file to the server, says how far it is, and returns its path there; null if it failed or is no longer wanted.
export function upload({ dispatch, signal }: RunLink, file: File): Promise<string | null> {
  const tellPercent = (percent: number) => dispatch({ type: 'transfer', transfer: { name: 'Upload', percent } });
  tellPercent(0);
  const request = new XMLHttpRequest();
  signal.addEventListener('abort', () => request.abort(), { once: true });
  request.open('POST', `api/upload?name=${encodeURIComponent(file.name)}`);
  request.upload.onprogress = ({ loaded, total }) => tellPercent(100 * loaded / total);
  return new Promise((resolve) => {
    request.onloadend = () => {
      const { path, error } = readUploadAnswer(request.responseText);
      if (!path) dispatch({ type: 'problem', message: error ?? 'Upload failed' });
      resolve(path && !signal.aborted ? path : null);
    };
    request.send(file);
  });
}
function readUploadAnswer(text: string): UploadAnswer {
  try { return JSON.parse(text) as UploadAnswer; } catch { return {}; }
}
