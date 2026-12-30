// The clock of what is played on the stage: the kick in slow motion, the whole move as fast as it was.
// It changes for every frame of the screen, so it is kept outside React and outside PageState.
import type { NumberList } from '../show/space.js';
import { between } from '../live/pitch_3d.js';
import { present } from '../show/type_helpers.js';

export const KICK_SPEEDS = [4, 2, 1, 0.5] as const; // times slower than life: these can be chosen
export const WHOLE_SPEEDS = KICK_SPEEDS;
const KICK_SLOWER = 4;
const REST_AT_END = 0.8; // seconds
export interface Player {
  time: number | null; // seconds from contact; null: at the start
  plays: boolean;
  isHeld: boolean; // the slider is being dragged
  isWaiting: boolean; // for clips that are still on their way to its time
  waitsSince: number | null; // in our seconds
  rested: number;
  slower: number; // times slower than life
}
export interface Playback { readonly kick: Player; readonly whole: Player }
const newPlayer = (plays: boolean, slower: number): Player => ({ time: null, plays, isHeld: false, isWaiting: false, waitsSince: null, rested: 0, slower });
export const newPlayback = (plays: boolean): Playback => ({ kick: newPlayer(plays, KICK_SLOWER), whole: newPlayer(plays, 1) });

// Moves a player on by this many seconds of ours, slower still where `slowerAt` says so, and at its end back to the start after a short rest. Returns its time.
export function advance(player: Player, [from, to]: readonly [from: number, to: number], passed: number, slowerAt: (time: number) => number = () => 1): number {
  player.time = between(from, player.time ?? from, to);
  if (!player.plays || player.isHeld || player.isWaiting) return player.time;
  if (player.time < to) { player.time = Math.min(to, player.time + passed / player.slower / slowerAt(player.time)); return player.time; }
  player.rested += passed;
  if (player.rested > REST_AT_END) { player.time = from; player.rested = 0; }
  return player.time;
}
export function jumpTo(player: Player, time: number): void {
  player.time = time;
  player.plays = false;
  player.rested = 0;
}
// Returns the measured moment nearest to a time.
export const nearestMoment = (times: NumberList, time: number): number => times.reduce((nearest, moment, index) => (
  Math.abs(moment - time) < Math.abs(present(times[nearest]) - time) ? index : nearest), 0);
