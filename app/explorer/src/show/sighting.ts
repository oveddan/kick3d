// How surely a view sees a player. In a crowd a pose measured by the other views also lands on this
// one's picture, where he may be hidden behind somebody: his skeleton then looks like that man's. The
// scene says in which pictures of a view he was found himself (`fit`); this file turns that into one
// answer, and every drawing on a video asks it.
import { isInPicture, toPicture } from './camera_math.js';
import { fitsPicture } from './confidence.js';
import { mix } from './interpolation.js';
import { bodyAtTime } from './scene_model.js';
import type { Angle, Body, SceneModel, Span } from './scene_model.js';
import { setting } from './settings.js';
import type { Camera } from './space.js';

const HOLD_SECONDS = 0.15; // before the first and after the last sighting that he still counts as seen
const FADE_SECONDS = 0.15; // from there until he is wholly unseen
const SHORTEST_ABSENCE = 0.2; // seconds he stays wholly unseen, or he would only blink
const LONGEST_HOLE = 2 * (HOLD_SECONDS + FADE_SECONDS) + SHORTEST_ABSENCE; // that counts as seen
const SHORTEST_STRETCH = 0.15; // seconds of sightings; a shorter flash of them is no sighting
const FEWEST_SIGHTINGS = 3; // of any one player: a view with fewer kept no record, picture by picture
const UNSEEN_OPACITY = 0.25;
const UNSEEN_THINNESS = 0.6; // of his lines, as a share of a seen player's

// By player: the stretches in which he was found.
type Stretches = Readonly<Partial<Record<string, readonly Span[]>>>;
// Returns how surely a view sees a player, by his id.
export type SightingOf = (playerId: string) => number;

const stretchesOfAngle = new WeakMap<Angle, Stretches>(); // of every angle asked about

// Returns the stretches, in seconds, in which a player was found, without the blinks.
function stretchesOf(times: readonly number[]): Span[] {
  const stretches: { start: number; end: number }[] = [];
  for (const time of times) {
    const last = stretches.at(-1);
    if (last && time - last.end <= LONGEST_HOLE) last.end = time;
    else stretches.push({ start: time, end: time });
  }
  return stretches.filter(({ start, end }) => end - start >= SHORTEST_STRETCH);
}

// Returns the stretches of an angle: empty for one that kept no record of whom it found.
function stretchesByPlayer(angle: Angle): Stretches {
  const known = stretchesOfAngle.get(angle);
  if (known) return known;
  const timesByPlayer: Record<string, number[]> = {};
  for (const { time, fit } of angle.moments) {
    for (const [playerId, pixels] of Object.entries(fit ?? {})) {
      timesByPlayer[playerId] ??= [];
      if (Number.isFinite(pixels)) timesByPlayer[playerId].push(time);
    }
  }
  const lists = Object.entries(timesByPlayer);
  const hasRecord = lists.some(([, times]) => times.length >= FEWEST_SIGHTINGS);
  const found: Stretches = Object.fromEntries(
    hasRecord ? lists.map(([playerId, times]) => [playerId, stretchesOf(times)]) : [],
  );
  stretchesOfAngle.set(angle, found);
  return found;
}

// Returns how surely a view sees a player at a time: from 1 (seen, or not known) to 0 (unseen). It
// depends on nothing else, so that it is the same however the time was reached.
export function sightingShare(angle: Angle, playerId: string, time: number): number {
  const stretches = stretchesByPlayer(angle)[playerId];
  if (!stretches) return 1;
  const secondsAway = Math.min(...stretches.map(({ start, end }) => (
    Math.max(start - time, time - end, 0)
  )));
  return 1 - Math.min(1, Math.max(0, (secondsAway - HOLD_SECONDS) / FADE_SECONDS));
}

// Whether unseen players are to be drawn faint.
export const areUnseenFaint = (): boolean => setting('unseen') === 'faint';

// Returns how surely the view sees each player, for a drawing on an angle's video. `videoOpacity` says how
// much of that video shows: with none of it there is nothing a player could be hidden behind.
export function sightingsOn(angle: Angle, time: number, videoOpacity = 1): SightingOf {
  if (!areUnseenFaint() || videoOpacity === 0) return () => 1;
  return (playerId) => mix(1, sightingShare(angle, playerId, time), videoOpacity);
}

// Returns the look of a player's lines for how surely he is seen.
export const lineOf = (share: number): { opacity: number; thinness: number } => ({
  opacity: mix(UNSEEN_OPACITY, 1, share), thinness: mix(UNSEEN_THINNESS, 1, share),
});

// Whether any joint of a player lies inside a picture.
function isBodyInPicture(camera: Camera, joints: Body): boolean {
  return joints.some((joint) => {
    const pixel = joint && toPicture(camera, joint);
    return pixel && isInPicture(pixel);
  });
}

// Returns the share, from 0 to 1, of the players drawn inside a picture who are unseen in it; or null
// where no view of the scene kept a record.
export function unseenShare(model: SceneModel): number | null {
  const FAINT_BELOW = 0.5; // nearer to unseen than to seen
  if (!model.angles.some((angle) => Object.keys(stretchesByPlayer(angle)).length)) return null;
  let drawn = 0;
  let unseen = 0;
  for (const angle of model.angles.filter(({ isInMotion }) => isInMotion)) {
    for (const { time, camera, misses } of angle.moments) {
      for (const player of model.players.filter(({ id }) => fitsPicture(misses, id))) {
        const joints = bodyAtTime(player, time);
        if (!joints || !isBodyInPicture(camera, joints)) continue;
        drawn += 1;
        if (sightingShare(angle, player.id, time) < FAINT_BELOW) unseen += 1;
      }
    }
  }
  return drawn ? unseen / drawn : 0;
}
