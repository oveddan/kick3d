// Draws the ball on the pictures of one view: a ring round it, and the places it was found at up to this picture.
import { line } from '../geometry.js';
import { ballSeen, outlineOf } from '../live/ball_path.js';
import type { BallEvent, BallView } from '../live/live_events.js';
import { positionInPicture } from '../live/ball_sights.js';
import type { Camera, Pixel } from '../show/space.js';
import type { Sheet } from './canvas_tools.js';
import { drawDisc, drawOutline, drawRing } from './canvas_tools.js';
import { drawInset, squareRound } from './draw_inset.js';
import type { PageKit } from './page_kit.js';
import { HD } from './page_kit.js';

const LEAST_SIDE = 150; // pixels of the picture, of the enlarged part
export interface BallPicture { readonly ball: BallEvent; readonly shot: number; readonly frame: number; readonly camera: Camera | null; readonly video: HTMLVideoElement }

export function drawBallPicture(sheet: Sheet, { ball, shot, frame, camera, video }: BallPicture, kit: PageKit): void {
  const view = ball.views.find((candidate) => candidate.shot === shot);
  if (!view) return;
  const found = foundPlaces(view);
  const expected = found.length ? null : camera && positionInPicture(ball, camera);
  const around = found.length ? found.map(({ xy }) => xy) : expected ? [expected] : [];
  if (!around.length) return;
  const { scale, toInset } = drawInset(sheet, video, squareRound(around, LEAST_SIDE, HD), HD);
  const sofar = found.filter((place) => place.frame <= frame);
  line(sheet.drawing, sofar.map(({ xy }) => toInset(xy)), kit.colours.trail, 3);
  for (const { xy } of sofar) drawDisc(sheet.drawing, toInset(xy), 4, kit.colours.trail);
  const now = ballSeen(ball, shot, frame, camera) ?? null;
  const outline = outlineOf(ball, shot, frame);
  if (outline) drawOutline(sheet.drawing, outline.map(([across, down]) => toInset([across - 0.5, down - 0.5])), 3);
  else if (now) drawRing(sheet.drawing, toInset(now.centre), now.radius * scale, 3);
}
interface FoundPlace { readonly frame: number; readonly xy: Pixel }
export const foundPlaces = ({ frame, xy, at_contact: isAtContact, flight }: BallView): FoundPlace[] => [...(isAtContact && xy && frame !== null ? [{ frame, xy }] : []), ...flight];
