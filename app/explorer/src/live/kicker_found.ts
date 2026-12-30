// Whether the joints of a picture are the kicker's: the model that draws them draws somebody in any box, also in one of empty grass.
import type { JointsEvent } from './live_events.js';

// A median confidence below this is nobody's. pipeline/workflows_run/run.py has the same number, and why.
export const LEAST_CONFIDENCE_OF_KICKER = 0.3;
export const KICKER_NOT_FOUND = 'kicker not found';

export function isKickerFound({ conf }: Pick<JointsEvent, 'conf'>): boolean {
  return !conf?.length || median(conf) >= LEAST_CONFIDENCE_OF_KICKER;
}
// Returns the event without the joints when they are nobody's. Runs stored before the pipeline checked this still have them.
export function withoutUnsureJoints(event: JointsEvent): JointsEvent {
  return isKickerFound(event) ? event : { ...event, xy: null, left_toe: null, right_toe: null, why: KICKER_NOT_FOUND };
}

function median(numbers: readonly number[]): number {
  const ordered = [...numbers].sort((first, second) => first - second);
  const middle = Math.floor(ordered.length / 2);
  const upper = ordered[middle] ?? 0;
  return ordered.length % 2 ? upper : ((ordered[middle - 1] ?? upper) + upper) / 2;
}
