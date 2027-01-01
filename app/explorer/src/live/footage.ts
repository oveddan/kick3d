// How much of the broadcast's own footage the page plays: each shot through, or no more than a run's `longestFootage` of one
// shot at a time. Every player of footage, and of its sound, asks here for its start and its end, plays once from the one to
// the other, and holds there.
import { INTO_FRAME } from '../show/constants.js';
import { foundContacts, framesPerSecond } from './run_facts.js';
import type { Run } from './run_model.js';

export const AFTER_CUT = 2; // frames: the first pictures of a shot can still show the one before
const BEFORE_KICK = 1.8; // seconds of an excerpt that lead up to the kick
const AFTER_SHOT = 2; // seconds of the whole move's sound that follow the shot: the crowd

export interface Excerpt { readonly from: number; readonly to: number } // seconds; the same twice: a still

// Returns the limit that `footage` in the page's address asks for: a number of seconds (`footage=4`). None of it, `full`, and
// what is no length of time: no limit.
export function longestFootageIn(wanted: string | null): number {
  const seconds = Number(wanted);
  return seconds > 0 ? seconds : Infinity;
}
// Whether a run's shots are played through, as they are unless the address sets a limit.
export const isLimitOff = ({ longestFootage }: Run) => longestFootage === Infinity;
// Returns an excerpt cut off where it would be too long.
export const noLonger = ({ from, to }: Excerpt, { longestFootage }: Run): Excerpt => ({ from, to: Math.max(from, Math.min(to, from + longestFootage)) });
// Returns the excerpt between two frames of the video.
export function excerptOfFrames(run: Run, first: number, last: number): Excerpt {
  const secondOf = (frame: number) => (frame + INTO_FRAME) / framesPerSecond(run);
  return noLonger({ from: secondOf(first), to: secondOf(last) }, run);
}
// Returns the excerpt of a shot that has a moment in it, or its start where no moment is given.
export function footageAround(run: Run, shot: number, moment: number | null): Excerpt {
  const [cut, last] = run.shots[shot] ?? [0, Infinity];
  const first = cut + AFTER_CUT;
  if (isLimitOff(run)) return excerptOfFrames(run, first, last - AFTER_CUT);
  const longest = run.longestFootage * framesPerSecond(run);
  const wanted = moment === null ? first : moment - BEFORE_KICK * framesPerSecond(run);
  return excerptOfFrames(run, Math.max(first, Math.min(wanted, last - AFTER_CUT - longest)), last - AFTER_CUT);
}
// Returns the excerpt that stands for the whole video: the first shot's kick. Until the run has found that it is the one the presenter
// chose to open with (`open` in the address), which is no result of the run: without a limit it plays on to the end of the video.
export function highlightOf(run: Run, opensAt: number): Excerpt {
  const kick = foundContacts(run)[0];
  return kick ? footageAround(run, kick.shot, kick.frame) : { from: opensAt, to: opensAt + run.longestFootage };
}
// Whether a video has come to the end of its excerpt. One without an end stops where the file does, and is then `ended`.
export const hasPlayedOut = ({ to }: Excerpt, { ended, paused, currentTime }: Pick<HTMLVideoElement, 'ended' | 'paused' | 'currentTime'>): boolean => ended || (paused && currentTime >= to - 0.05);
// Returns the part of a clock from contact that is heard, or seen as footage: all of a short one, else the last part up to a little after the shot.
export function playedPart([from, to]: readonly [from: number, to: number], run: Run): Excerpt {
  if (isLimitOff(run)) return { from, to };
  const end = Math.min(to, AFTER_SHOT);
  return { from: Math.max(from, end - run.longestFootage), to: end };
}
// Returns the second of the video at which the kick is heard: in the shot the motion is timed by, else in the first one; null: not known.
export function kickHeardAt(run: Run): number | null {
  const contacts = foundContacts(run);
  const kick = contacts.find(({ shot }) => shot === run.motion?.reference_shot) ?? contacts[0];
  return kick ? kick.frame / framesPerSecond(run) : null;
}
