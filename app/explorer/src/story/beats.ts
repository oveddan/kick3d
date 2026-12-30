// The results of a run that is being made, one by one: which of them are still to be shown, and the run as it was when
// only the others were known. Pure. Results come in bursts and out of order; the scene takes them at its own pace.
import type { Run } from '../live/run_model.js';
import { copyOfRun } from '../live/run_model.js';

export type BeatKind = 'shots' | 'pick' | 'contact' | 'camera' | 'joints' | 'body' | 'motion' | 'ball' | 'whole';
export interface Beat {
  readonly key: string;
  readonly kind: BeatKind;
  readonly shot: number; // -1: of the whole run
  readonly mark: unknown; // another one means a newer result in the place of the one shown
  readonly value: unknown;
}
export interface ShownBeat extends Beat { readonly at: number } // seconds of the follower's clock
export type ShownBeats = ReadonlyMap<string, ShownBeat>;

const ofShots = (kind: BeatKind, results: ReadonlyMap<number, unknown>): Beat[] => (
  [...results].map(([shot, value]) => ({ key: `${kind} ${shot}`, kind, shot, mark: value, value }))
);
const ofRun = (kind: BeatKind, value: unknown, mark: unknown = value): Beat[] => (value ? [{ key: kind, kind, shot: -1, mark, value }] : []);
// How much of the whole move is there: its object is a new one for every event. A second scene, with the goalkeeper who came late, counts once it is loaded.
function wholeMark({ whole }: Run): string {
  return whole ? [whole.ball.size, ...[...whole.bodies].map(([role, { times }]) => `${role} ${times?.length ?? 0}`), whole.loadedCount, whole.keeper?.state, whole.end?.step].join() : '';
}
// Returns all results that a run has, in the order they are shown in.
export function beatsOf(run: Run): Beat[] {
  if (!run.shots.length) return [];
  return [
    ...ofRun('shots', run.shots), ...ofShots('pick', run.picks), ...ofShots('contact', run.contacts), ...ofShots('camera', run.cameras), ...ofShots('joints', run.joints),
    ...ofRun('body', run.body), ...ofRun('motion', run.motion && { motion: run.motion, solved: run.solved, whyNotSolved: run.whyNotSolved }, run.motion), ...ofRun('ball', run.ball), ...ofRun('whole', run.whole, wholeMark(run)),
  ];
}
export const waitingBeats = (run: Run, shown: ShownBeats): Beat[] => beatsOf(run).filter(({ key, mark }) => shown.get(key)?.mark !== mark || !shown.has(key));

// Returns the run with nothing in it that was not shown yet.
export function shownRun(run: Run, shown: ShownBeats): Run {
  const ofKind = <Value>(kind: BeatKind) => new Map([...shown.values()].filter((beat) => beat.kind === kind).map(({ shot, value }) => [shot, value as Value] as const)); // a cast: beatsOf put this kind's own value there
  const one = <Value>(kind: BeatKind) => (shown.get(kind)?.value ?? null) as Value | null;
  const motion = one<Pick<Run, 'motion' | 'solved' | 'whyNotSolved'>>('motion');
  return {
    ...copyOfRun(run), shots: one<Run['shots']>('shots') ?? [], picks: ofKind('pick'), contacts: ofKind('contact'), cameras: ofKind('camera'), joints: ofKind('joints'),
    body: one('body'), motion: motion?.motion ?? null, solved: motion?.solved ?? null, whyNotSolved: motion?.whyNotSolved ?? null, ball: one('ball'), whole: one('whole'),
  };
}
