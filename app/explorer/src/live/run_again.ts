// What a fresh run of the same video asks the server for: the video that this run names, and how it is to be run. Pure.
import type { ServerConfig } from './live_events.js';
import { isRunOver } from './run_facts.js';
import type { Run } from './run_model.js';

export interface RunAgain { readonly source: string; readonly whyNot: string | null } // whyNot: it has to wait, and for what

// Returns the video of the run on show, by its path on the server; null while the run has not named one.
export function runAgainOf(run: Run): RunAgain | null {
  const path = /^\/(video\/.+)$/.exec(run.video?.url ?? '')?.[1];
  if (!path) return null;
  return { source: path, whyNot: run.stored || isRunOver(run) ? null : 'This run is still going' };
}
// Returns the mode for it: that of the run on show if that was a live one, else the one the page starts with. Never a stored run.
export function modeToRunAgain({ mode }: Run, { mode: usualMode, modes }: ServerConfig): string {
  const isFresh = (candidate: string | null): candidate is string => candidate !== null && candidate !== 'replay' && modes.includes(candidate);
  return [mode, usualMode].find(isFresh) ?? 'live-workflows';
}
