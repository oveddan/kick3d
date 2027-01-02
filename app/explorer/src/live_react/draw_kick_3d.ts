// Draws the kick in 3D: the body at contact or the whole motion, the path of his foot, the ball and its flight.
import { line } from '../geometry.js';
import { ballAt, ballPoints, flightOf, isDoubtful, viewsOff } from '../live/ball_path.js';
import type { SightLine } from '../live/ball_sights.js';
import type { BallEvent, BodyJoints, MotionEvent } from '../live/live_events.js';
import type { Eye, Orbit, ToCanvas } from '../live/pitch_3d.js';
import { between, canvasPlacer, mix, range } from '../live/pitch_3d.js';
import type { Run } from '../live/run_model.js';
import { COCO_BONES } from '../live/run_model.js';
import { headingFrom } from '../live/scene_play.js';
import type { GroundPlace, Place } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import type { Sheet } from './canvas_tools.js';
import { focalOn, placedDisc, thickLine } from './canvas_tools.js';
import { BALL_COLOUR, drawBall3d } from './draw_ball_3d.js';
import { drawSights } from './draw_sights.js';
import type { FromAmong } from './draw_person_3d.js';
import { drawGround, drawPerson } from './draw_person_3d.js';
import { sureBones } from './draw_picture.js';
import type { PageKit } from './page_kit.js';
import { LINE_COLOUR } from './page_kit.js';

const MEASURED_DOT = 0.03; // metres: always smaller than the ball
const EYE_METRES_OFF = 10;
const NEAREST_OPENING = 0.66; // of those metres: he fills most of the height
const FARTHEST_OPENING = 0.72; // however long the ball's path: the body is what has to be read

// Returns the eye square to the ball's path, so that the path is as long as it can be, and far enough off to have it all in.
export function openingOrbit(ball: BallEvent | null, size: Pick<Sheet, 'width' | 'height'>): Orbit {
  const points = ball ? ballPoints(ball) : [];
  const first = points[0]?.position;
  const last = points.at(-1)?.position;
  if (!first || !last || points.length < 2) return { turn: -0.9, tilt: 0.16, distance: NEAREST_OPENING };
  const pathLength = Math.hypot(last[0] - first[0], last[1] - first[1]);
  return { turn: headingFrom(first, last), tilt: 0.16, distance: between(NEAREST_OPENING, (pathLength + 0.8) * focalOn(size) / (size.width / 2) / EYE_METRES_OFF, FARTHEST_OPENING) };
}

const meanGround = (places: readonly (Place | GroundPlace)[]): GroundPlace => {
  const meanOn = (axis: 0 | 1) => places.reduce((sum, place) => sum + place[axis], 0) / places.length;
  return [meanOn(0), meanOn(1)];
};
// Where the eye looks through the motion: along with the body, smoothly.
interface MotionPath { readonly middles: readonly GroundPlace[]; readonly foot: readonly (Place | null)[] }
const knownPaths = new WeakMap<MotionEvent, MotionPath>(); // a cache: each is worked out once
function pathOf(motion: MotionEvent, bodies: readonly BodyJoints[]): MotionPath {
  const known = knownPaths.get(motion);
  if (known) return known;
  const middles = bodies.map((body) => meanGround(body.filter((joint) => joint !== null)));
  const foot = motion.names.indexOf(motion.kicking_foot);
  const path = { middles: middles.map((_, index) => meanGround(middles.slice(Math.max(0, index - 6), index + 7))), foot: bodies.map((body) => body[foot] ?? null) };
  knownPaths.set(motion, path);
  return path;
}

// Returns the body at a time, in proportion between its two nearest moments.
export function bodyAt(motion: MotionEvent, time: number): BodyJoints | null {
  const { moment, share } = momentAt(motion, time);
  const after = motion.joints?.[moment + 1];
  return motion.joints?.[moment]?.map((joint, which) => {
    const next = after?.[which];
    return joint && next ? mix(joint, next, share) : after ? null : joint;
  }) ?? null;
}
function momentAt({ times }: MotionEvent, time: number): { readonly moment: number; readonly share: number } {
  const moment = Math.max(0, times.findLastIndex((stored) => stored <= time));
  const start = present(times[moment]);
  const next = times[moment + 1];
  return { moment, share: next === undefined ? 0 : between(0, (time - start) / (next - start), 1) };
}
// Draws the motion at a time.
export function drawKickMotion(sheet: Sheet, run: Run, motion: MotionEvent, time: number, orbit: Orbit, placed: ReadonlySet<number>, kit: PageKit): void {
  const bodies = motion.joints;
  if (!bodies?.length) return;
  const path = pathOf(motion, bodies);
  const { moment, share } = momentAt(motion, time);
  const before = present(path.middles[moment]);
  const { eye, toCanvas, thickness } = openView(sheet, onHim(mix(before, path.middles[moment + 1] ?? before, share), orbit), kit);
  drawMotionOn(sheet.drawing, { toCanvas, focal: eye.focal, tilt: eye.tilt, thickness }, run, motion, time, placed, kit);
}
// How things are put on the canvas, whatever the eye is.
export interface Lens { readonly toCanvas: ToCanvas; readonly focal: number; readonly tilt: number; readonly thickness: number; readonly among?: FromAmong; readonly headless?: object | null } // headless: the player whose own head is not drawn
// Draws the kicker at a time, the way of his foot, and the ball.
export function drawMotionOn(drawing: CanvasRenderingContext2D, lens: Lens, run: Run, motion: MotionEvent, time: number, placed: ReadonlySet<number>, kit: PageKit): void {
  const { toCanvas, focal, thickness } = lens;
  const path = pathOf(motion, motion.joints ?? []);
  const { moment } = momentAt(motion, time);
  const joints = present(bodyAt(motion, time));
  const onCanvas = (place: Place | null) => place && toCanvas(place);
  const foot = joints[motion.names.indexOf(motion.kicking_foot)] ?? null;
  line(drawing, path.foot.map(onCanvas), `${kit.colours.trail}55`, 3 * thickness);
  line(drawing, [...path.foot.slice(0, moment + 1), foot].map(onCanvas), kit.colours.trail, 6 * thickness);
  drawPerson(drawing, toCanvas, focal, { joints, sure: new Set(COCO_BONES), placed, colour: kit.colours.body }, thickness);
  if (run.ball?.contact) drawBall(drawing, run.ball, lens, toCanvas, time, thickness, kit.colours.trail);
}
// Returns where the kick is looked at from freely: along with the body, as openView has it.
export function freeKickEye(sheet: Pick<Sheet, 'width' | 'height'>, motion: MotionEvent, time: number, orbit: Orbit): Eye {
  const { middles } = pathOf(motion, motion.joints ?? []);
  const { moment, share } = momentAt(motion, time);
  const before = present(middles[moment]);
  return eyeOn(sheet, onHim(mix(before, middles[moment + 1] ?? before, share), orbit));
}
export const freeBodyEye = (sheet: Pick<Sheet, 'width' | 'height'>, joints: BodyJoints, orbit: Orbit): Eye => eyeOn(sheet, onHim(meanGround(joints.filter((joint) => joint !== null)), orbit));
// Draws the one body at contact.
export function drawKickBody(sheet: Sheet, run: Run, joints: BodyJoints, sights: readonly SightLine[], orbit: Orbit, kit: PageKit): void {
  const { eye, toCanvas, thickness } = openView(sheet, onHim(meanGround(joints.filter((joint) => joint !== null)), orbit), kit);
  drawSights(sheet, toCanvas, sights, 2);
  drawPerson(sheet.drawing, toCanvas, eye.focal, { joints, sure: new Set(sureBones(run)), colour: kit.colours.body }, thickness);
  if (run.ball?.contact) drawBall(sheet.drawing, run.ball, eye, toCanvas, 0, thickness, kit.colours.trail);
}

export interface ViewAsked { readonly middle: Place; readonly metresOff: number; readonly orbit: Orbit }
const onHim = ([forward, sideways]: GroundPlace, orbit: Orbit): ViewAsked => ({ middle: [forward, sideways, 0.95], metresOff: EYE_METRES_OFF * orbit.distance, orbit });
const eyeOn = (sheet: Pick<Sheet, 'width' | 'height'>, { middle, metresOff, orbit }: ViewAsked): Eye => ({ ...orbit, middle, metresOff, focal: focalOn(sheet), centre: [sheet.width / 2, sheet.height * 0.52] });
// Draws the pitch as an eye on this place sees it, and returns what puts the rest on it.
export function openView(sheet: Sheet, { middle, metresOff, orbit }: ViewAsked, kit: PageKit): { readonly eye: Eye; readonly toCanvas: ToCanvas; readonly thickness: number } {
  const eye = eyeOn(sheet, { middle, metresOff, orbit });
  const toCanvas = canvasPlacer(eye);
  drawGround(sheet.drawing, eye, toCanvas);
  for (const pitchLine of kit.pitch) line(sheet.drawing, pitchLine.map(toCanvas), LINE_COLOUR, 2.5);
  return { eye, toCanvas, thickness: between(0.6, eye.focal / metresOff / 115, 4) }; // goes with the size he is drawn at
}

// Draws the measured points as marks, the one path, and the ball on it. Dashed and grey where the run does not
// trust its ball, or the path is the page's own.
export function drawBall(drawing: CanvasRenderingContext2D, ball: BallEvent, eye: Pick<Eye, 'focal' | 'tilt'>, toCanvas: ToCanvas, time: number, thickness: number, finderColour: string): void {
  const flight = flightOf(ball);
  const isSure = ball.verdict === 'good' && flight?.fittedBy !== 'page';
  const ballColour = isSure ? BALL_COLOUR : '#c3c9d6';
  const disc = placedDisc(drawing, toCanvas, eye.focal);
  if (flight) {
    const pathTo = (from: number, to: number) => range(0, 24).map((part) => toCanvas(flight.placeAt(from + (to - from) * part / 24)));
    const reached = between(0, time, flight.until);
    drawing.setLineDash(isSure ? [] : [5 * thickness, 6 * thickness]);
    line(drawing, pathTo(0, flight.until), `${ballColour}${isSure ? '80' : 'a0'}`, thickLine(2.5 * thickness));
    if (isSure && reached > 0) line(drawing, pathTo(0, reached), ballColour, thickLine(4 * thickness));
    drawing.setLineDash([]);
  }
  const off = viewsOff(ball);
  for (const point of ballPoints(ball)) disc(point.position, MEASURED_DOT, isDoubtful(point, off) ? `${ballColour}48` : point.t <= time ? ballColour : `${ballColour}90`);
  const ballNow = ballAt(ball, time);
  if (!ballNow) return;
  drawBall3d(drawing, toCanvas, eye.focal, ballNow, { colour: ballColour, finderColour, tilt: eye.tilt });
}
