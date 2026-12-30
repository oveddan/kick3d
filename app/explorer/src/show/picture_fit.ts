// In which pictures a player's pose misses him. The miss is measured against his own size in the
// picture: eight pixels are nothing on a man who fills it, and a fifth of one seen from far off.
// It is judged over a few pictures at a time: by one alone, a skeleton near the limit would blink,
// and one picture can be wrong itself, where the 2D joints were found on the man beside him.
import { toPicture } from './camera_math.js';
import { bodyAtTime } from './scene_model.js';
import type { Moment, Player } from './scene_model.js';
import { numberSetting } from './settings.js';
import { isTruthy } from './type_helpers.js';

// How far a pose is off in a picture, as a share of what is allowed.
interface Miss {
  readonly time: number;
  readonly share: number;
}

const SECONDS_TO_EACH_SIDE = 0.1; // of the pictures that are judged together
const FEWEST_PICTURES = 3; // with his own 2D joints, to judge at all
const SHORTEST_STRETCH = 0.25; // seconds he is hidden, or shown in between: shorter ones only blink
const JUDGED_AT = 0.75; // of the way from the best to the worst of them: most have to fit

// Returns the longest distance between two joints of a player in a picture, in pixels, or null. For
// a man who stands that is his height, and it is a fair size for one who dives, too.
function sizeInPicture(player: Player, { time, camera }: Moment): number | null {
  const pixels = bodyAtTime(player, time)?.map((joint) => joint && toPicture(camera, joint));
  const seen = pixels?.filter(isTruthy) ?? [];
  if (seen.length < 2) return null;
  return Math.max(...seen.flatMap(([across, down]) => (
    seen.map((other) => Math.hypot(across - other[0], down - other[1]))
  )));
}

// Returns a miss as a share of what is allowed at this size (over 1 is too far), or null if unknown.
function shareOfAllowed(pixels: number | null | undefined, size: number | null): number | null {
  if (pixels === null || pixels === undefined || !Number.isFinite(pixels) || !size) return null;
  const bySize = Math.max(numberSetting('least_fit_px'), numberSetting('max_fit_share') * size);
  const cap = numberSetting('max_fit_px') || Infinity; // "none" is no number, and no cap
  return pixels / Math.min(bySize, cap);
}

// Whether too many of some misses are over what is allowed.
function isTooFar(misses: readonly number[]): boolean {
  const sorted = [...misses].sort((first, second) => first - second);
  return sorted[Math.ceil(JUDGED_AT * (sorted.length - 1))] > 1;
}

// Returns the misses that speak for a time: those of the pictures close by or, where too few of
// them are known, of the nearest ones that are.
function witnessesAt(known: readonly Miss[], time: number): number[] {
  const byDistance = known
    .map((picture) => ({ ...picture, away: Math.abs(picture.time - time) }))
    .sort((first, second) => first.away - second.away);
  const closeBy = byDistance.filter(({ away }) => away <= SECONDS_TO_EACH_SIDE);
  const chosen = closeBy.length < FEWEST_PICTURES ? byDistance.slice(0, FEWEST_PICTURES) : closeBy;
  return chosen.map(({ share }) => share);
}

// Returns some yes and no answers, with those that are `value` for too short a time turned round. A
// stretch at either end of the angle stays: there is nothing on one side of it to go along with.
function withoutBlinks(
  answers: readonly boolean[], times: readonly number[], value: boolean,
): boolean[] {
  const steady = [...answers];
  let start = 0;
  answers.forEach((answer, index) => {
    if (index > 0 && answer !== answers[index - 1]) start = index;
    const isLast = answers[index + 1] !== answer;
    const isInside = start > 0 && index < answers.length - 1;
    if (answer !== value || !isLast || !isInside) return;
    if (times[index + 1] - times[start] < SHORTEST_STRETCH) steady.fill(!value, start, index + 1);
  });
  return steady;
}

// Returns, for every moment of an angle, whether the pose of a player misses him there.
function missesOf(player: Player, moments: readonly Moment[]): boolean[] {
  const pictures = moments.map((moment) => ({
    time: moment.time,
    share: shareOfAllowed(moment.fit?.[player.id], sizeInPicture(player, moment)),
  }));
  const known = pictures.filter((picture): picture is Miss => picture.share !== null);
  if (known.length < FEWEST_PICTURES) return moments.map(() => false);
  const times = pictures.map(({ time }) => time);
  const tooFar = times.map((time) => isTooFar(witnessesAt(known, time)));
  return withoutBlinks(withoutBlinks(tooFar, times, true), times, false);
}

// Returns the moments of an angle, each with the players whose pose misses them.
export function withMisses(moments: readonly Moment[], players: readonly Player[]): Moment[] {
  const judged = players.map((player) => ({ id: player.id, misses: missesOf(player, moments) }));
  return moments.map((moment, index) => ({
    ...moment,
    misses: Object.fromEntries(
      judged.filter(({ misses }) => misses[index]).map(({ id }): [string, true] => [id, true]),
    ),
  }));
}
