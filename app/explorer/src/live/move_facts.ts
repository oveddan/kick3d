// The whole move in metres: how long the pass was, from how far the shot came, how far the goalkeeper went. Each is null
// where the run does not have what it takes.
import type { NumberList, Place } from '../show/space.js';
import { middleOf } from './pitch_3d.js';
import type { Run } from './run_model.js';
import type { PlayedScene } from './scene_play.js';
import { sceneBallAt } from './scene_play.js';
import type { ScenePlayer } from './stored_scene.js';

export interface MoveMoments { readonly pass: number | null; readonly touch: number | null } // seconds from the shot
export interface MoveFacts { readonly pass: number | null; readonly shot: number | null; readonly keeper: number | null } // metres

export function momentsOf({ whole }: Run): MoveMoments {
  const passer = whole?.passer;
  return { pass: passer?.verdict === 'found' ? passer.time ?? null : null, touch: passer?.scorer_touches?.map(({ time }) => time).sort((first, second) => first - second)[0] ?? null };
}
const groundBetween = (from: Place, to: Place) => Math.hypot(to[0] - from[0], to[1] - from[1]);

export function moveFacts(shown: PlayedScene, { pass, touch }: MoveMoments): MoveFacts {
  const ballAt = (time: number | null) => (time === null ? null : sceneBallAt(shown, time)?.xyz ?? null);
  const [passed, received, struck] = [ballAt(pass), ballAt(touch ?? 0), ballAt(0)];
  const keeper = shown.players.find(({ role }) => role === 'keeper');
  return {
    pass: passed && received ? groundBetween(passed, received) : null,
    shot: struck ? groundBetween(struck, [0, 0, 0]) : null, // to the middle of the goal
    keeper: keeper ? wayGone(keeper, crossesLineAt(shown) ?? shown.to) : null,
  };
}
// Returns when the ball crosses the goal line after the shot; null where it does not.
export function crossesLineAt({ ball }: PlayedScene): number | null {
  return ball.find(({ t, xyz }) => t > 0 && xyz[0] <= 0)?.t ?? null;
}
const STEP = 0.2; // seconds: shorter ones would add up the shaking of his joints
// Returns how far a player went on the ground until a time.
function wayGone({ times, track }: ScenePlayer, until: number): number | null {
  const start = times[0];
  if (start === undefined || start >= until) return null;
  const count = Math.floor((until - start) / STEP);
  const places = Array.from({ length: count + 1 }, (_, index) => placeNear(times, track, start + index * STEP));
  return places.reduce((sum, place, index) => { const before = places[index - 1]; return before ? sum + Math.hypot(place[0] - before[0], place[1] - before[1]) : sum; }, 0);
}
// Returns the middle of where he was round a time.
function placeNear(times: NumberList, track: ScenePlayer['track'], time: number): readonly [number, number] {
  const near = track.filter((_, index) => Math.abs((times[index] ?? Infinity) - time) <= STEP / 2);
  return near.length ? [middleOf(near.map((place) => place[0])), middleOf(near.map((place) => place[1]))] : track[times.findLastIndex((stored) => stored <= time)] ?? [0, 0];
}
