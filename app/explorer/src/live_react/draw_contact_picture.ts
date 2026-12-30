// Draws the contact: the kicker enlarged, with a ring round the foot that strikes and one round the ball, where they are known.
import { ballSeen } from '../live/ball_path.js';
import type { Box } from '../live/live_events.js';
import { kickerBox, markSize } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import type { Pixel } from '../show/space.js';
import type { Sheet } from './canvas_tools.js';
import { drawRing } from './canvas_tools.js';
import { drawInset, squareRound } from './draw_inset.js';
import { HD } from './page_kit.js';

const ANKLES = [15, 16]; // in COCO's list
export interface ContactMark { readonly centre: Pixel; readonly radius: number } // in pixels of the marks
export interface ContactMarks { readonly foot: ContactMark | null; readonly ball: ContactMark | null }

// Returns the foot nearest to the ball, and the ball, in a picture of a shot: that of its contact, if no other is given.
export function contactMarks(run: Run, shot: number, frame = run.contacts.get(shot)?.frame): ContactMarks {
  if (frame == null) return { foot: null, ball: null };
  const perPixel = markSize(run)[0] / HD[0];
  const seen = ballSeen(run.ball, shot, frame, run.cameras.get(shot)?.numbers ?? null);
  const ball = seen && { centre: [seen.centre[0] * perPixel, seen.centre[1] * perPixel] as const, radius: seen.radius * perPixel };
  const joints = run.joints.get(shot)?.[frame];
  const ankles = joints && joints.length >= 17 ? ANKLES.map((joint) => joints[joint] ?? null).filter((joint) => joint !== null) : [];
  const box = kickerBox(run, shot);
  const height = box ? box[3] - box[1] : markSize(run)[1] / 6;
  const away = ([across, down]: Pixel) => (ball ? Math.hypot(across - ball.centre[0], down - ball.centre[1]) : 0);
  const nearest = ball && [...ankles].sort((first, second) => away(first) - away(second))[0];
  return { ball, foot: nearest ? { centre: [nearest[0], nearest[1]], radius: height * 0.07 } : null };
}
export function drawContactInset(sheet: Sheet, run: Run, shot: number, frame: number, video: HTMLVideoElement): void {
  const box = kickerBox(run, shot);
  if (!box) return;
  const size = markSize(run);
  const marks = contactMarks(run, shot, frame);
  const { scale, toInset } = drawInset(sheet, video, roundKicker(box, marks, size), size);
  for (const mark of [marks.foot, marks.ball]) if (mark) drawRing(sheet.drawing, toInset(mark.centre), mark.radius * scale, 4);
}
function roundKicker([left, top, right, bottom]: Box, { ball }: ContactMarks, size: readonly [number, number]): Box {
  return squareRound([[left, top], [right, bottom], ...(ball ? [ball.centre] : [])], bottom - top, size);
}
