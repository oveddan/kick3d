// The words of the explainer: short enough to be read over a video call, and taken from what the run says of itself.
import type { Run } from '../live/run_model.js';
import type { BodyJoints } from '../live/live_events.js';
import { hasOwnChecks } from '../live/solver_sides.js';
import { checkReason, uncapitalised } from '../live/wording.js';

// The ways in which a shot drops out before the 3D, in the words that stand on its card and in the list.
export const LEAVING = { otherAction: 'not the kick', noContact: 'no contact seen', sameAngle: 'same angle', noLines: 'few pitch lines', notReached: 'not reached' } as const;
// The same on a small card among many.
export const shortReason = (words: string) => ({ [LEAVING.noContact]: 'no contact', [LEAVING.noLines]: 'few lines' })[words] ?? words;
export type Leaving = typeof LEAVING[keyof typeof LEAVING];

// Returns what the run says of the body solver, for the line of the kick; '' while a run that goes on has not said it.
// The limbs of a solved body have one length each by the way it is made; its verdict may still be that of the motion before.
export function solverWords({ solved, whyNotSolved }: Pick<Run, 'solved' | 'whyNotSolved'>, isOver: boolean): string {
  if (solved) return hasOwnChecks(solved) ? 'body solved' : 'body solved, not rechecked';
  if (whyNotSolved !== null) return /took over/.test(whyNotSolved) ? '(body solver took too long)' : /is refused/.test(whyNotSolved) ? '(solved body refused)' : '(body solver failed)';
  return isOver ? '(no body solver in this run)' : '';
}

// Returns why the 3D leaves out a view that has a camera, in two or three words.
export function leftOutWords(why: string | null | undefined): string {
  if (/agrees? with the other/.test(why ?? '')) return 'does not agree';
  if (/fit the other views/.test(why ?? '')) return 'does not fit';
  if (/pictures with a camera/.test(why ?? '')) return 'too few pictures';
  return 'left out';
}

const LEGS = [11, 12, 13, 14, 15, 16]; // the joints from the hips to the ankles
// Returns why the run refused its motion. How many views it had at each moment says more than the limbs that came out wrong.
export function whyMotionRefused(why: readonly string[], body: BodyJoints | null): string {
  if (body && why.some((reason) => /no 3D body at contact/.test(reason))) return LEGS.some((joint) => !body[joint]) ? 'one leg was not fully found at contact' : 'the body at contact has gaps'; // there is one, and it can be seen

  const views = why.map((reason) => /^views at each instant: \[([\d, ]+)/.exec(reason)?.[1]).find((list) => list !== undefined);
  if (views !== undefined) {
    const counts = views.split(',').map(Number);
    const most = Math.max(...counts);
    if (most < 3) return `only ${most} ${most === 1 ? 'view' : 'views'}`;
  }
  return uncapitalised(checkReason({ why })) || 'the checks failed';
}
