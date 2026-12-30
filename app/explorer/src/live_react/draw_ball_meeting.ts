// Draws the ball's flight so that it fills the view, with the lines of sight that placed it at contact and the kicker's body.
import { ballPoints } from '../live/ball_path.js';
import type { SightLine } from '../live/ball_sights.js';
import type { BallEvent } from '../live/live_events.js';
import type { Orbit } from '../live/pitch_3d.js';
import { between } from '../live/pitch_3d.js';
import type { Run } from '../live/run_model.js';
import { COCO_BONES } from '../live/run_model.js';
import { headingFrom } from '../live/scene_play.js';
import { present } from '../show/type_helpers.js';
import type { Sheet } from './canvas_tools.js';
import { focalOn } from './canvas_tools.js';
import { bodyAt, drawBall, openView } from './draw_kick_3d.js';
import { drawPerson } from './draw_person_3d.js';
import { drawSights } from './draw_sights.js';
import type { PageKit } from './page_kit.js';

const ROOM = 1.5; // times the length of the flight, across the view
const LEAST_ACROSS = 3; // metres

export function meetingOrbit(ball: BallEvent): Orbit {
  const points = ballPoints(ball);
  const [first, last] = [points[0], points.at(-1)];
  return { turn: first && last && points.length > 1 ? headingFrom(first.position, last.position) : -0.9, tilt: 0.22, distance: 1 };
}
export function drawBallMeeting(sheet: Sheet, run: Run, sights: readonly SightLine[], time: number, orbit: Orbit, kit: PageKit): void {
  const { ball, motion, body } = run;
  if (!ball?.contact) return;
  const points = ballPoints(ball).map(({ position }) => position);
  const [start, end] = [ball.contact.position, present(points.at(-1))];
  const metresAcross = Math.max(LEAST_ACROSS, ROOM * Math.hypot(end[0] - start[0], end[1] - start[1]));
  const { eye, toCanvas, thickness } = openView(sheet, {
    middle: [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2, 0.75], metresOff: metresAcross * focalOn(sheet) / sheet.width * orbit.distance, orbit,
  }, kit);
  const joints = motion?.joints ? bodyAt(motion, between(present(motion.times[0]), time, present(motion.times.at(-1)))) : body?.joints;
  if (joints) drawPerson(sheet.drawing, toCanvas, eye.focal, { joints, sure: new Set(COCO_BONES), colour: kit.colours.body }, 0.7 * thickness);
  drawSights(sheet, toCanvas, sights, 3, ball.views.filter((view) => view.at_contact).map(({ shot }) => shot));
  drawBall(sheet.drawing, ball, eye, toCanvas, time, thickness, kit.colours.trail);
}
