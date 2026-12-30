// The motion before and after the body solver, and what the checks said of each.
import type { MotionEvent, SolvedMotionEvent } from './live_events.js';
import type { Run } from './run_model.js';
import { withToes } from './run_model.js';
import { checkReasons } from './wording.js';

export const motionWithToes = (event: MotionEvent): MotionEvent => ({
  ...event, joints: event.joints?.map((body, index) => withToes(body, event.left_toe?.[index], event.right_toe?.[index])) ?? null,
});
// Returns one side of the solver's event as a motion of its own.
export const solverSide = (event: SolvedMotionEvent, isBefore: boolean): MotionEvent => ({ ...event, ...(isBefore ? event.before : {}), step: 'body3d_seq' });
// Returns the motion as it was before the body solver; the same motion where there was no solver.
export const motionBeforeSolver = (run: Run): MotionEvent | null => (run.solved ? motionWithToes(solverSide(run.solved, true)) : run.motion);
// Whether the solved body was checked itself. In runs stored earlier the checks are those of the motion before it.
export const hasOwnChecks = ({ checks_are_of: checksAreOf }: SolvedMotionEvent) => !checksAreOf?.includes('before');

// Returns the verdict of one side with all its reasons, for the box with the switch.
export function sideVerdict(solved: SolvedMotionEvent, isBefore: boolean): { readonly verdict: string; readonly words: string } {
  if (!isBefore && !hasOwnChecks(solved)) return { verdict: '', words: 'Not checked after solving' };
  const side = solverSide(solved, isBefore);
  const reasons = side.verdict === 'good' ? '' : checkReasons(side).join(', ');
  return { verdict: side.verdict, words: `3D ${side.verdict}${reasons && `: ${reasons}`}` };
}

// Returns the joints that the solver's body put there, at one moment.
export const placedAt = (placed: readonly (readonly boolean[])[], moment: number): ReadonlySet<number> => (
  new Set((placed[moment] ?? []).flatMap((isPlaced, joint) => (isPlaced ? [joint] : [])))
);
