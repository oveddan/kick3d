// Where the ball was: at contact, then along the flight worked out for it. Only sums, nothing is drawn here.
import { depthOf } from '../geometry.js';
import type { Camera, Pixel, Place } from '../show/space.js';
import { eachAxis, placeFrom } from '../show/space.js';
import { isTruthy, present } from '../show/type_helpers.js';
import type { BallEvent, BallPoint, BallView } from './live_events.js';
import { CLOCK_ROUNDING, meanPlace, mix } from './pitch_3d.js';

const upwards = (first: number, second: number) => first - second;
// Returns the points measured in 3D: at contact, then wherever 2 views saw it at once.
export function ballPoints(ball: BallEvent): BallPoint[] {
  if (!ball.contact) return [];
  return [{ t: 0, position: ball.contact.position }, ...(ball.track ?? []).filter((point) => point.t > 0)];
}
// The one path the ball is drawn on. Points from different views are never joined: views that miss each other
// by half a metre would make a zigzag that no ball flew.
export interface Flight {
  readonly placeAt: (time: number) => Place;
  readonly until: number; // seconds: the last measured point
  readonly fittedBy: 'run' | 'page';
}
export const GRAVITY = 9.81;
export const knownFlights = new WeakMap<BallEvent, { readonly flight: Flight | null }>(); // a cache: each is worked out once
// Returns the path of a ball, or null where there is none.
export function flightOf(ball: BallEvent): Flight | null {
  const known = knownFlights.get(ball) ?? { flight: findFlight(ball) };
  knownFlights.set(ball, known);
  return known.flight;
}
export function findFlight(ball: BallEvent): Flight | null {
  const points = ballPoints(ball).slice(1);
  const until = points.at(-1)?.t;
  if (!until) return null;
  const { start, velocity } = ball.launch ?? {};
  if (start && velocity) { // what the run fitted to all views at once, and gravity
    return { fittedBy: 'run', until, placeAt: (time) => placeFrom((axis) => start[axis] + velocity[axis] * time - (axis === 2 ? GRAVITY * time * time / 2 : 0)) };
  }
  // an older run: a straight line through the points of the views that agree best
  const ofViews = new Map<string, BallPoint[]>();
  for (const point of points) {
    const key = (point.shots ?? []).join();
    ofViews.set(key, [...ofViews.get(key) ?? [], point]);
  }
  const lines = [...ofViews.values()].filter((group) => group.length >= 3).map(straightLine);
  const best = lines.sort((first, second) => first.miss - second.miss)[0] ?? (points.length >= 2 ? straightLine(points) : null);
  return best && { fittedBy: 'page', until, placeAt: best.placeAt };
}
// Returns the line nearest to the points, by least squares over their times, and its mean miss in metres.
export function straightLine(points: readonly BallPoint[]): { readonly placeAt: (time: number) => Place; readonly miss: number } {
  const meanTime = points.reduce((sum, point) => sum + point.t, 0) / points.length;
  const middle = meanPlace(points.map((point) => point.position));
  const spread = points.reduce((sum, point) => sum + (point.t - meanTime) ** 2, 0) || 1;
  const speed = placeFrom((axis) => points.reduce((sum, point) => sum + (point.t - meanTime) * (point.position[axis] - middle[axis]), 0) / spread);
  const placeAt = (time: number) => placeFrom((axis) => middle[axis] + speed[axis] * (time - meanTime));
  const missOf = ({ t, position }: BallPoint) => Math.hypot(...eachAxis(position, (value, axis) => value - present(placeAt(t)[axis])));
  return { placeAt, miss: points.reduce((sum, point) => sum + missOf(point), 0) / points.length };
}
// Returns the ball at a moment: from where it was measured at contact it comes onto the path by the first
// measured point; null before contact and after the last point.
export function ballAt(ball: BallEvent, time: number): Place | null {
  const contact = ball.contact?.position;
  if (!contact || time < -CLOCK_ROUNDING) return null;
  const flight = flightOf(ball);
  if (!flight) return time <= CLOCK_ROUNDING ? contact : null;
  if (time > flight.until + CLOCK_ROUNDING) return null;
  const first = present(ballPoints(ball)[1]).t;
  return time >= first ? flight.placeAt(time) : mix(contact, flight.placeAt(first), Math.max(0, time) / first);
}
export const FAR_OFF = 3; // times as far from the flight as the middle one of the other views
// Returns the views that miss the flight by far more than the others do.
export function viewsOff(ball: BallEvent): { readonly shot: number; readonly miss: number }[] {
  const misses = ball.views.flatMap(({ shot, flight_miss_cm: miss }) => (miss == null ? [] : [{ shot, miss }]));
  return misses.filter(({ shot, miss }) => {
    const others = misses.filter((other) => other.shot !== shot).map((other) => other.miss).sort(upwards);
    const middle = others.length ? (present(others[(others.length - 1) >> 1]) + present(others[others.length >> 1])) / 2 : Infinity;
    return miss > FAR_OFF * middle;
  });
}
// Whether one of only two views of a point is such a view: with more of them it does not decide where the point is.
export const isDoubtful = (point: BallPoint, off: readonly { readonly shot: number }[]) => (
  point.shots?.length === 2 && off.some(({ shot }) => point.shots?.includes(shot))
);
const lookAt = ({ looks }: BallEvent, shot: number, frame: number) => looks?.find((look) => look.shot === shot && look.frame === frame);
// Returns the outline that SAM 3 gave of the ball in a picture, or the detector's box; null: neither found it there, or the run does not say.
export function outlineOf(ball: BallEvent, shot: number, frame: number): readonly Pixel[] | null {
  const look = lookAt(ball, shot, frame);
  const isBySam3 = look?.centre_from === 'sam3' || !look?.detector;
  if (isBySam3 && look?.sam3?.outline?.length) return look.sam3.outline;
  const box = (isBySam3 ? look?.sam3 : look.detector)?.box;
  return box ? [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]] : null;
}
// Returns who found the ball in the pictures of a view that the 3D used; '' in runs that do not say.
export function findersOf(ball: BallEvent, { shot, frame, flight }: BallView): string {
  if (!ball.looks) return '';
  const frames = [frame, ...(ball.launch?.use ? flight.map((sighting) => sighting.frame) : [])].filter((used) => used !== null);
  const finders = new Set(frames.map((used) => lookAt(ball, shot, used)?.centre_from ?? 'streak'));
  return [finders.has('detector') && 'detector', finders.has('sam3') && 'SAM 3', finders.has('streak') && 'movement'].filter(isTruthy).join(' + ');
}
// The ball in one picture of a shot, or null where it was not seen there.
export interface BallInPicture { readonly centre: Pixel; readonly radius: number } // in 1920x1080 pixels; the radius is the ball's true one there
export function ballSeen(ball: BallEvent | null, shot: number, frame: number, camera: Camera | null): BallInPicture | null {
  const ballView = ball?.contact ? ball.views.find((candidate) => candidate.shot === shot) : undefined;
  if (!ball?.contact || !ballView || !camera) return null;
  const isAtContact = ballView.at_contact && ballView.frame === frame;
  const inFlight = ball.launch?.use ? ballView.flight.find((sighting) => sighting.frame === frame)?.xy : null;
  const centre = isAtContact ? ballView.xy : inFlight;
  return centre ? { centre, radius: ball.radius * camera[12] / depthOf(camera, ball.contact.position) } : null;
}
