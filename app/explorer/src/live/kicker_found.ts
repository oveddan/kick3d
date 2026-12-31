// Whether the joints of a picture are the kicker's: the model that draws them draws somebody in any box, also in one of empty grass.
import type { JointsEvent } from './live_events.js';

// It saw a player if it is this sure of the surest few of his joints. pipeline/workflows_run/run.py has the same numbers, and why.
export const LEAST_CONFIDENCE_OF_KICKER = 0.3;
export const SUREST_JOINTS = 5;
export const KICKER_NOT_FOUND = 'kicker not found';

export function isKickerFound({ conf }: Pick<JointsEvent, 'conf'>): boolean {
  const lastOfSurest = [...conf ?? []].sort((first, second) => second - first).slice(0, SUREST_JOINTS).at(-1);
  return lastOfSurest === undefined || lastOfSurest >= LEAST_CONFIDENCE_OF_KICKER;
}
// Returns the event without the joints when they are nobody's. Runs stored before the pipeline checked this still have them.
export function withoutUnsureJoints(event: JointsEvent): JointsEvent {
  return isKickerFound(event) ? event : { ...event, xy: null, left_toe: null, right_toe: null, why: KICKER_NOT_FOUND };
}
