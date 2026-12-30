// What a clip beside the whole move shows at a moment. No more of a shot is played than footage.ts allows, and the move is longer:
// outside its stretch a clip rests on one picture, of the pass or of the shot, and says so. Pure.
import { projectIn } from '../geometry.js';
import { PICTURE_HEIGHT, PICTURE_WIDTH } from '../show/camera_math.js';
import type { Pixel, Place } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import { between, middleOf, mix, spanOf } from './pitch_3d.js';
import type { BodyJoints, PictureJoints } from './live_events.js';
import { momentsOf } from './move_facts.js';
import type { Run } from './run_model.js';
import type { PlayedScene } from './scene_play.js';
import { poseOf, sceneBallAt, spotBetween } from './scene_play.js';
import type { SourceView } from './source_views.js';
import { coveredBy, isStill, stretchesOfMove } from './source_views.js';

// One picture that a clip rests on: a view with a single instant.
export interface RestingPicture { readonly name: string; readonly view: SourceView }
export interface ClipOfMove extends SourceView { readonly before: RestingPicture | null; readonly after: RestingPicture | null }
export const isOfMove = (view: SourceView): view is ClipOfMove => 'before' in view;

// Returns the clips beside the whole move.
export const clipsOfMove = (run: Run): ClipOfMove[] => stretchesOfMove(run).map(({ stretch, whole }) => withRests(stretch, whole, momentsOf(run).pass));
// Returns a stretch of a shot with the pictures it rests on before and after it, as far as those lie outside the stretch.
function withRests(stretch: SourceView, whole: SourceView, passAt: number | null): ClipOfMove {
  const { from, to } = coveredBy(stretch);
  return {
    ...stretch,
    before: passAt !== null && passAt < from ? restAt(whole, passAt, 'the pass') : null,
    after: to < 0 ? restAt(whole, 0, 'the shot') : null,
  };
}
const NEAR_ENOUGH = 0.05; // seconds
function restAt({ shot, times, frames, cameras }: SourceView, time: number, name: string): RestingPicture | null {
  const distanceTo = (index: number) => Math.abs((times[index] ?? Infinity) - time);
  const nearest = times.reduce((best, _, index) => (distanceTo(index) < distanceTo(best) ? index : best), 0);
  const [frame, camera] = [frames[nearest], cameras[nearest]];
  if (frame == null || !camera || distanceTo(nearest) > NEAR_ENOUGH) return null;
  return { name, view: { shot, why: null, times: [present(times[nearest])], frames: [frame], cameras: [camera] } };
}

export const AWAY = 0.05; // seconds outside what a view has pictures of
// Returns whether a moment lies outside the stretch that a clip plays.
export function isOutside(view: SourceView, time: number): boolean {
  const { from, to } = coveredBy(view);
  return !isStill(view) && (time < from - AWAY || time > to + AWAY);
}
// Returns the picture that a clip rests on at a moment; null: it plays, or it holds the first or the last picture of its stretch.
// The picture of the shot comes with the shot, not before it.
export function restingAt(view: ClipOfMove, time: number): RestingPicture | null {
  if (!isOutside(view, time)) return null;
  if (time < coveredBy(view).from) return view.before;
  return time >= present(view.after?.view.times[0] ?? 0) ? view.after : null;
}
// Returns the few words that say that a clip stands still, and on what; '' while it plays.
export function restWords(view: SourceView, time: number, resting: RestingPicture | null): string {
  if (resting) return `Still: ${resting.name}`;
  if (!isOutside(view, time)) return '';
  const { from, to } = coveredBy(view);
  const heldAt = time < from ? from : to;
  return `Still: ${heldAt < 0 ? '\u2212' : '+'}${Math.abs(heldAt).toFixed(1)} s`;
}

// The part of a picture that a clip shows at least, in pixels of 1920 x 1080.
export interface Crop { readonly centre: Pixel; readonly width: number; readonly height: number }
const PICTURE: readonly [number, number] = [PICTURE_WIDTH, PICTURE_HEIGHT];
const WHOLE_PICTURE: Crop = { centre: [PICTURE_WIDTH / 2, PICTURE_HEIGHT / 2], width: PICTURE_WIDTH, height: PICTURE_HEIGHT };
const LEAST = { width: 480, height: 210 };
const ROUND_BOTH = { width: 200, height: 130 }; // pixels round the ball and the player next to it
const FARTHEST = 480; // pixels from the ball to a player who is still brought into the crop with it
const LONGEST_HOLE = 0.4; // seconds without a measured ball that the crop glides over
const isInside = ([across, down]: Pixel) => across >= 0 && across <= PICTURE_WIDTH && down >= 0 && down <= PICTURE_HEIGHT;

// Returns a body as a view's camera sees it at one of the view's instants.
export function bodyInPicture({ cameras }: SourceView, instant: number, joints: BodyJoints | null): PictureJoints {
  const camera = cameras[instant];
  return camera && joints ? joints.map((joint) => joint && projectIn(camera, joint, PICTURE)) : [];
}
// Returns where the ball is in the picture, only where it was measured.
export function measuredBallInPicture(shown: PlayedScene, { cameras, times }: SourceView, instant: number): Pixel | null {
  const camera = cameras[instant];
  const ball = sceneBallAt(shown, present(times[instant]));
  return camera && ball?.kind === 'measured' ? projectIn(camera, ball.xyz, PICTURE) : null;
}
// Returns what a clip of the move is cropped to: the ball, with the player next to it if he is near; without a ball the passer
// until the pass and the scorer after it, or whoever else is in the picture; with nobody in it, all of the picture.
export function cropOfMove(shown: PlayedScene, view: SourceView, instant: number): Crop {
  const time = present(view.times[instant]);
  const players = playersInPicture(shown, view, instant, time);
  const ball = ballForCrop(shown, view, instant, time);
  if (!ball) {
    const wanted = time <= (shown.events.find(({ name }) => name === 'pass')?.t ?? -Infinity) ? 'passer' : 'scorer';
    const player = players.find(({ role }) => role === wanted) ?? players[0];
    return player ? { centre: player.middle, ...LEAST } : WHOLE_PICTURE;
  }
  const distances = players.map(({ middle }) => Math.hypot(middle[0] - ball[0], middle[1] - ball[1]));
  const distance = Math.min(...distances);
  const nearest = players[distances.indexOf(distance)];
  if (!nearest) return { centre: ball, ...LEAST };
  const share = between(0, 2 - distance / FARTHEST, 1); // he goes out of the crop little by little, so that it does not jump
  const reach: Pixel = [(nearest.middle[0] - ball[0]) * share, (nearest.middle[1] - ball[1]) * share];
  return {
    centre: [ball[0] + reach[0] / 2, ball[1] + reach[1] / 2],
    width: Math.max(LEAST.width, Math.abs(reach[0]) + ROUND_BOTH.width), height: Math.max(LEAST.height, Math.abs(reach[1]) + ROUND_BOTH.height),
  };
}
interface PlayerInPicture { readonly role: string; readonly middle: Pixel }
function playersInPicture(shown: PlayedScene, view: SourceView, instant: number, time: number): PlayerInPicture[] {
  return shown.players.flatMap((player) => {
    const seen = bodyInPicture(view, instant, poseOf(player, time, shown.longestStep)).filter((joint) => joint !== null);
    const middle: Pixel = [middleOf(seen.map(([across]) => across)), middleOf(seen.map(([, down]) => down))];
    return seen.length && isInside(middle) && spanOf(seen.map(([, down]) => down)) > 0 ? [{ role: player.role, middle }] : [];
  });
}
// Returns where the ball is for the crop: carried over a short hole, so that the crop does not jump; null where it is not in the picture.
function ballForCrop({ ball, ballTimes }: PlayedScene, { cameras }: SourceView, instant: number, time: number): Pixel | null {
  const camera = cameras[instant];
  const spot = spotBetween(ballTimes, time, LONGEST_HOLE);
  if (!camera || !spot) return null;
  const place: Place = mix(present(ball[spot.before]).xyz, present(ball[spot.after]).xyz, spot.share);
  const pixel = projectIn(camera, place, PICTURE);
  return pixel && isInside(pixel) ? pixel : null;
}
