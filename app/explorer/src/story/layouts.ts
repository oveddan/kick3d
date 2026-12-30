// Where every card stands in each step, and from where the scene is seen. Pure: it only works out places.
import { Matrix4, Quaternion, Vector3 } from 'three';
import { flightOf } from '../live/ball_path.js';
import { aimAlong, headingFrom } from '../live/scene_play.js';
import { directionOfPixel, focalOf, PICTURE_WIDTH, positionOf, rowsOf } from '../show/camera_math.js';
import type { Camera, Pixel, Place } from '../show/space.js';
import type { CardPose, EyePose } from './motion_math.js';
import { eased, eyeAxes, eyePlace, mixNumbers, mixPoses, vectorOf, withinHalfTurn } from './motion_math.js';
import type { Clip, Stand, StoryData } from './story_model.js';
import { closeUpClipsOf } from './story_model.js';
import type { StepId } from './story_steps.js';
import type { Leaving } from './story_words.js';
import { trailPoints } from './kick_trail.js';
import { LEAVING } from './story_words.js';

export const FIELD_OF_VIEW = 36; // degrees, from the top of the scene to its bottom
const ASPECT = 16 / 9; // of the pictures

// ---- the wall: the cards side by side, facing the eye, above the pitch

const WALL = { width: 73, height: 43.5, above: 19, distance: 78, elevation: 0.2 }; // metres
const WALL_ROOM = { width: 80, height: 53 }; // metres that the eye has to see: the caption is above the cards
const WIDEST = 44;
const GAP = 1.2; // between two cards
const LABEL_ROOM = 3.1; // under each card, for its name
const LINEUP_LOWER = 0.6; // the wall's middle is this far under the middle of the view: the caption is above it

// Returns the best number of columns for so many cards, and how wide they then are.
function gridOf(count: number): { readonly columns: number; readonly rows: number; readonly width: number } {
  let best = { columns: 1, rows: count, width: 0 };
  for (let columns = 1; columns <= Math.max(1, count); columns++) {
    const rows = Math.ceil(count / columns);
    const width = Math.min(WALL.width / columns - GAP, (WALL.height / rows - LABEL_ROOM) * ASPECT, WIDEST);
    if (width > best.width) best = { columns, rows, width };
  }
  return best;
}

// Returns the side from which the scene is seen: from behind the cameras, so that their pictures are the right way round.
function sideOf(stands: readonly Stand[], kickPlace: Place): number {
  if (!stands.length) return -Math.PI / 2;
  const headings = stands.map(({ place }) => headingFrom(kickPlace, place));
  const across = headings.reduce((sum, heading) => sum + Math.cos(heading), 0);
  const along = headings.reduce((sum, heading) => sum + Math.sin(heading), 0);
  return Math.hypot(across, along) < 0.2 ? -Math.PI / 2 : Math.atan2(along, across);
}

// ---- the pictures of a camera

const PICTURE_METRES = 26; // how wide a picture stands in front of its camera, if there is room
const MOST_OF_THE_WAY = 0.62; // to the kick: no picture stands nearer to it than this

export function turnOfCamera(camera: Camera): Quaternion {
  const [right, down, forward] = rowsOf(camera);
  return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(vectorOf(right), vectorOf(down).negate(), vectorOf(forward).negate()));
}
// Returns where a camera's picture stands: on its lines of sight, at true proportions.
export function framePose(camera: Camera, kickPlace: Place): CardPose {
  const place = vectorOf(positionOf(camera));
  const forward = vectorOf(rowsOf(camera)[2]);
  const toKick = vectorOf(kickPlace).sub(place).length();
  const [, down] = rowsOf(camera);
  // its lower edge must not sink into the ground
  const fall = -(forward.z + down[2] * PICTURE_WIDTH / ASPECT / 2 / focalOf(camera));
  const toGround = fall > 0 ? 0.96 * place.z / fall : Infinity;
  const depth = Math.min(PICTURE_METRES * focalOf(camera) / PICTURE_WIDTH, toKick * MOST_OF_THE_WAY, toGround);
  const width = depth * PICTURE_WIDTH / focalOf(camera);
  return { centre: place.addScaledVector(forward, depth), turn: turnOfCamera(camera), width, height: width / ASPECT, opacity: 1 };
}

// The part of a picture round the kicker: a square, in its pixels.
export interface Crop { readonly left: number; readonly top: number; readonly side: number }
export function cropOf(joints: readonly (Pixel | null)[]): Crop {
  const found = joints.filter((joint) => joint !== null);
  const across = found.map((joint) => joint[0]);
  const down = found.map((joint) => joint[1]);
  const [left, right, top, bottom] = [Math.min(...across), Math.max(...across), Math.min(...down), Math.max(...down)];
  const side = Math.max(right - left, bottom - top) * 1.4;
  return { left: (left + right - side) / 2, top: (top + bottom - side) / 2, side };
}
const WINDOW_OFF = 3; // metres from the kick: there the kicker in the picture is almost as large as in life
// Returns where the enlarged kicker stands near the kick: every joint in it is on its own line of sight.
export function windowPose(camera: Camera, crop: Crop, kickPlace: Place): CardPose {
  const direction = vectorOf(directionOfPixel(camera, [crop.left + crop.side / 2, crop.top + crop.side / 2]));
  const place = vectorOf(positionOf(camera));
  const depth = vectorOf(kickPlace).add(new Vector3(0, 0, 0.9)).sub(place).length() - WINDOW_OFF;
  const side = depth * crop.side / focalOf(camera);
  return { centre: place.addScaledVector(direction, depth), turn: turnOfCamera(camera), width: side, height: side, opacity: 1 };
}

// ---- everything for one run

export interface CloseUpPlan { readonly clip: Clip; readonly crop: Crop; readonly window: CardPose; readonly inRow: CardPose }
export interface Layouts {
  readonly cardAt: (clip: Clip, step: StepId, seconds: number) => CardPose;
  readonly eyeAt: (step: StepId, seconds: number, moment: number, aspect: number) => EyePose; // moment: of the kick's or the move's own clock
  readonly trailEyeAt: (seconds: number, aspect: number) => EyePose; // aspect: of the part that no sheet covers
  readonly closeUps: readonly CloseUpPlan[];
  readonly setAsideAt: (reason: Leaving) => number; // the second of the filter at which this group steps back
  readonly cellOf: (index: number, count: number) => CardPose; // on the wall
  readonly steppedBack: (pose: CardPose, metres: number, scale: number, opacity: number) => CardPose;
}

export const CARD_STAGGER = 0.12; // seconds between two cards that arrive
export const FLY_SECONDS = 1;
export const FLY_STAGGER = 0.55;
// The shots that drop out step back one group after the other, each with its reason; then all of them leave.
export const FILTER_TIMES = { first: 0.3, between: 0.9, leave: 3.7 };
export const CLOSE_UP_TIMES = { appear: 0.3, toWindows: 4.2, fly: 1.2 };

const FIXED_WALL: Place = [11, 0, 0];
// `isLive`: the run is being made. Then the wall stays where it is, whatever becomes known of the kick and the cameras.
export function layoutsOf(data: StoryData, isLive = false): Layouts {
  const { clips, views, leaving, stands, kickPlace } = data;
  const side = isLive ? -Math.PI / 2 : sideOf(stands, kickPlace);
  const wallEye: EyePose = { target: vectorOf(isLive ? FIXED_WALL : kickPlace).setZ(WALL.above), azimuth: side, elevation: WALL.elevation, distance: WALL.distance };
  const wallAxes = eyeAxes(wallEye);
  const wallTurn = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(wallAxes.right, wallAxes.up, wallAxes.back));
  const onWall = (across: number, up: number, back: number) => (
    wallEye.target.clone().addScaledVector(wallAxes.right, across).addScaledVector(wallAxes.up, up).addScaledVector(wallAxes.back, back)
  );
  const cellOf = (index: number, count: number): CardPose => {
    const { columns, rows, width } = gridOf(count);
    const height = width / ASPECT;
    const row = Math.floor(index / columns);
    const inThisRow = Math.min(columns, count - row * columns);
    const across = (index % columns - (inThisRow - 1) / 2) * (width + GAP);
    const up = ((rows - 1) / 2 - row) * (height + LABEL_ROOM) - LINEUP_LOWER;
    // a shallow arc, so that the cards at the ends turn towards the eye
    const bend = across / 260;
    const turn = new Quaternion().setFromAxisAngle(wallAxes.up, -bend * 1.6).multiply(wallTurn);
    return { centre: onWall(across, up, Math.abs(across) * Math.abs(bend)), turn, width, height, opacity: 1 };
  };
  const steppedBack = (pose: CardPose, metres: number, scale: number, opacity: number): CardPose => (
    { ...pose, centre: pose.centre.clone().addScaledVector(wallAxes.back, -metres), width: pose.width * scale, height: pose.height * scale, opacity }
  );
  const standOf = new Map(stands.flatMap((stand) => stand.clips.map((clip) => [clip.shot, stand] as const)));
  const reasons = Object.values(LEAVING).filter((words) => [...leaving.values()].includes(words));
  const setAsideAt = (reason: Leaving) => FILTER_TIMES.first + FILTER_TIMES.between * reasons.indexOf(reason);
  const viewIndex = new Map(views.map(({ shot }, index) => [shot, index]));

  // Returns a card where it comes to rest in a step. After the filter only the views are left.
  const restOf = (clip: Clip, step: StepId): CardPose => {
    const first = cellOf(clip.shot, clips.length);
    if (step === 'shots') return first;
    const index = viewIndex.get(clip.shot);
    const stand = standOf.get(clip.shot);
    if (index === undefined || !stand) return steppedBack(first, 30, 0.8, 0);
    if (step === 'filter' || step === 'kicks' || step === 'together' || step === 'lines') return cellOf(index, views.length);
    const frame = framePose(stand.camera, kickPlace);
    return step === 'cameras' ? frame : { ...frame, opacity: 0 };
  };
  const cardAt = (clip: Clip, step: StepId, seconds: number): CardPose => {
    const rest = restOf(clip, step);
    if (step === 'shots') return mixPoses(steppedBack(rest, 14, 0.9, 0), rest, eased(seconds, clip.shot * CARD_STAGGER, 0.7));
    if (step === 'filter') {
      const first = restOf(clip, 'shots');
      const reason = leaving.get(clip.shot);
      if (!reason) return mixPoses(first, rest, eased(seconds, FILTER_TIMES.leave + 0.3, 1.3));
      const aside = mixPoses(first, steppedBack(first, 3, 0.86, 0.38), eased(seconds, setAsideAt(reason), 0.6));
      return mixPoses(aside, rest, eased(seconds, FILTER_TIMES.leave, 0.9));
    }
    if (step === 'cameras') return mixPoses(restOf(clip, 'lines'), rest, eased(seconds, 0.5 + (viewIndex.get(clip.shot) ?? 0) * FLY_STAGGER, FLY_SECONDS));
    if (step === 'pose') return mixPoses(restOf(clip, 'cameras'), rest, eased(seconds, 0, 0.9));
    return rest;
  };

  const poseEye = poseEyeOf(stands, kickPlace, side);
  const closeUps = closeUpsOf(data, poseEye);
  const eyeAt = (step: StepId, seconds: number, moment: number, aspect: number): EyePose => {
    const narrow = Math.max(1, 1.78 / aspect); // a narrow scene is seen from further off
    switch (step) {
      case 'shots': case 'filter': case 'kicks': case 'together': case 'lines': return { ...wallEye, distance: Math.max(WALL_ROOM.width / aspect, WALL_ROOM.height) / 2 / Math.tan(FIELD_OF_VIEW * Math.PI / 360), azimuth: side + 0.05 * Math.sin(seconds / 2.6) };
      case 'cameras': return camerasEyeOf(stands, kickPlace, aspect, seconds, isLive);
      case 'pose': return { ...poseEye, distance: mixNumbers(poseEye.distance, 7.2, eased(seconds, 12.2, 2)) * narrow, azimuth: poseEye.azimuth + 0.1 * Math.sin(Math.max(0, seconds - 6) / 3.2) };
      case 'kick': return kickEyeOf(data, seconds, moment, narrow);
      case 'whole': return wholeEyeOf(data, kickEyeOf(data, 0, 0, narrow).azimuth, seconds, moment, narrow);
    }
  };
  const points = trailPoints(data);
  const trailEyeAt = (seconds: number, aspect: number) => trailEyeOf(points, kickEyeOf(data, 0, 0, 1).azimuth, seconds, aspect);
  return { cardAt, eyeAt, trailEyeAt, closeUps, setAsideAt, cellOf, steppedBack };
}

// Returns an eye that has all cameras, their pictures and the kick in view, from where no picture is seen edge on.
function camerasEyeOf(stands: readonly Stand[], kickPlace: Place, aspect: number, seconds: number, hasTray: boolean): EyePose {
  const turns = stands.map(({ camera }) => { const [, , forward] = rowsOf(camera); return Math.atan2(-forward[1], -forward[0]); });
  // a picture seen from behind counts for less: it is the wrong way round
  const facing = (off: number) => (Math.cos(off) > 0 ? Math.cos(off) : -0.7 * Math.cos(off));
  const worstOf = (azimuth: number) => Math.min(...turns.map((turn) => facing(azimuth - turn))) + 0.1 * turns.reduce((sum, turn) => sum + Math.cos(azimuth - turn), 0);
  let best = turns[0] ?? -Math.PI / 2;
  for (let azimuth = -Math.PI; azimuth < Math.PI; azimuth += 0.05) if (worstOf(azimuth) > worstOf(best)) best = azimuth;
  const points = [vectorOf(kickPlace), ...stands.flatMap(({ camera, place }) => {
    const { centre, turn, width, height } = framePose(camera, kickPlace);
    const corners = [[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([across = 0, up = 0]) => new Vector3(across * width / 2, up * height / 2, 0).applyQuaternion(turn).add(centre));
    return [vectorOf(place), ...corners];
  })];
  return fittedEye(points, best - 0.1 + (hasTray ? 0.18 * (1 - Math.cos(seconds / 12)) : 0.025 * Math.min(seconds, 14)), 0.78, aspect, hasTray ? ROOM_OVER_TRAY : ROOM);
}
const ROOM = { sides: 0.86, top: 0.66, bottom: 0.84 }; // shares of half the view: the caption is at the top
const ROOM_OVER_TRAY = { sides: 0.86, top: 0.66, bottom: 0.3 }; // the clips that wait are at the bottom
// Returns the eye from which the points just fill the view.
function fittedEye(points: readonly Vector3[], azimuth: number, elevation: number, aspect: number, room: typeof ROOM, nearest = 45): EyePose {
  const { right, up, back } = eyeAxes({ azimuth, elevation });
  const slope = Math.tan(FIELD_OF_VIEW * Math.PI / 360);
  const target = points.reduce((sum, point) => sum.add(point), new Vector3()).divideScalar(points.length);
  let distance = 100;
  for (let round = 0; round < 25; round++) {
    const seen = points.map((point) => {
      const off = point.clone().sub(target);
      const depth = Math.max(Math.min(5, nearest), distance - off.dot(back)) * slope;
      return [off.dot(right) / depth / aspect, off.dot(up) / depth] as const;
    });
    const across = seen.map(([value]) => value);
    const upwards = seen.map(([, value]) => value);
    const [left, end, low, high] = [Math.min(...across), Math.max(...across), Math.min(...upwards), Math.max(...upwards)];
    target.addScaledVector(right, (left + end) / 2 * distance * slope * aspect).addScaledVector(up, ((low + high) / 2 - (room.top - room.bottom) / 2) * distance * slope);
    distance *= Math.max((end - left) / 2 / room.sides, (high - low) / (room.top + room.bottom)) ** 0.7;
  }
  return { target, azimuth, elevation, distance: Math.max(nearest, distance) };
}

// Returns an eye near the kick, from where no picture stands in front of the kicker and most of them face it.
function poseEyeOf(stands: readonly Stand[], kickPlace: Place, side: number): EyePose {
  const used = stands.filter(({ shown }) => shown.isInBody);
  const sides = (used.length ? used : stands).map(({ place }) => headingFrom(kickPlace, place));
  const scoreOf = (azimuth: number) => {
    const offs = sides.map((heading) => Math.abs(withinHalfTurn(azimuth - heading)));
    const isSeen = offs.map((off) => Math.abs(Math.cos(off))); // 0: edge on
    return offs.reduce((sum, off) => sum + 0.5 * Math.cos(off) - (off < 0.55 ? 3 : 0), 0.3 * Math.cos(azimuth - side) + 2 * Math.min(1, ...isSeen));
  };
  let best = side;
  for (let azimuth = -Math.PI; azimuth < Math.PI; azimuth += 0.05) if (scoreOf(azimuth) > scoreOf(best)) best = azimuth;
  return { target: vectorOf(kickPlace).setZ(1.1), azimuth: best, elevation: 0.24, distance: 9 };
}
// Two clips from one camera would hang in the same place: the second goes next to the first.
function besideShown(pose: CardPose, isSecond: boolean): CardPose {
  return isSecond ? { ...pose, centre: pose.centre.clone().addScaledVector(new Vector3(1, 0, 0).applyQuaternion(pose.turn), 1.06 * pose.width) } : pose;
}
function closeUpsOf({ stands, kickPlace }: StoryData, eye: EyePose): CloseUpPlan[] {
  const seen = stands.flatMap((stand) => closeUpClipsOf(stand).flatMap((clip) => (clip.joints && clip.camera ? [{ stand, clip, camera: clip.camera, crop: cropOf(clip.joints) }] : [])));
  const axes = eyeAxes(eye);
  const turn = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(axes.right, axes.up, axes.back));
  const middle = eyePlace(eye).addScaledVector(axes.back, -6);
  const width = Math.min(2, 5.9 / Math.max(1, seen.length) - 0.15);
  // from left to right as the cameras stand round the kick, so that their ways to their places do not cross
  const rank = ({ place }: Stand) => vectorOf(place).sub(vectorOf(kickPlace)).normalize().dot(axes.right);
  const inOrder = [...seen].sort((first, second) => rank(first.stand) - rank(second.stand));
  return inOrder.map(({ stand, clip, camera, crop }, index) => ({
    clip, crop, window: besideShown(windowPose(camera, crop, kickPlace), clip !== stand.shown),
    inRow: { centre: middle.clone().addScaledVector(axes.right, (index - (seen.length - 1) / 2) * (width + 0.15)).addScaledVector(axes.up, -0.1), turn, width, height: width, opacity: 1 },
  }));
}

const TRAIL_ROOM = { sides: 0.8, top: 0.56, bottom: 0.7 }; // the caption is at the top, the clock at the bottom
// Returns the eye that has the whole trail before it, broad side on: across the way along which the kick spreads most.
function trailEyeOf(points: readonly Vector3[], before: number, seconds: number, aspect: number): EyePose {
  const middle = points.reduce((sum, point) => sum.add(point), new Vector3()).divideScalar(Math.max(1, points.length));
  let [along, across, both] = [0, 0, 0];
  for (const { x, y } of points) { along += (x - middle.x) ** 2; across += (y - middle.y) ** 2; both += (x - middle.x) * (y - middle.y); }
  const spread = Math.atan2(2 * both, along - across) / 2; // the longer axis of the points, seen from above
  const ground = points.map((point) => point.clone().setZ(0));
  return fittedEye([...points, ...ground], nearerSide(spread, Math.PI / 2, before) + 0.05 * Math.sin(seconds / 5), 0.13, aspect, TRAIL_ROOM, 3.5);
}

const SWAY = 0.22; // radians to each side: it never stands still, and what is measured stays in view
// Returns the side to see the kick from: the goal is to the left, clear of the sheet at the right, and the ball leaves
// across the view and not along it.
const GOAL_TO_LEFT = { least: 0.6, most: 1.65 }; // radians
const ACROSS = 1.4;
function kickSide(heading: number): number {
  const flightOff = (view: number) => Math.abs(Math.abs(withinHalfTurn(heading - view)) - ACROSS);
  let best = Math.PI - GOAL_TO_LEFT.least; // the goal is in the direction of half a turn
  for (let off = GOAL_TO_LEFT.least; off <= GOAL_TO_LEFT.most; off += 0.05) if (flightOff(Math.PI - off) < flightOff(best)) best = Math.PI - off;
  return best + Math.PI; // the eye stands on the other side of what it looks at
}
const FOLLOWED = 0.55; // of his way: the eye goes with him only in part, so that he is in the picture as each round starts
// Returns an eye beside and behind the way the ball leaves, swaying slowly.
function kickEyeOf({ ball, motion, kickPlace }: StoryData, seconds: number, moment: number, narrow: number): EyePose {
  const flight = ball && flightOf(ball);
  const heading = flight ? headingFrom(flight.placeAt(0), flight.placeAt(flight.until)) : Math.PI;
  const bodies = motion?.joints ?? [];
  const times = motion?.times ?? [];
  const middles = bodies.map((joints): Place => {
    const found = joints.filter((joint) => joint !== null);
    return found.length ? [found.reduce((sum, joint) => sum + joint[0], 0) / found.length, found.reduce((sum, joint) => sum + joint[1], 0) / found.length, 0] : kickPlace;
  });
  const runner = middles.length ? aimAlong(times, middles, moment) : kickPlace;
  const at: Place = [kickPlace[0] + FOLLOWED * (runner[0] - kickPlace[0]), kickPlace[1] + FOLLOWED * (runner[1] - kickPlace[1]), 0];
  return { target: vectorOf(at).setZ(0.85), azimuth: kickSide(heading) + SWAY * Math.sin(seconds / 6), elevation: 0.25, distance: 6.4 * narrow };
}
// Returns the direction this far off a heading, to its left or right: the one with less of a turn from where the eye was.
function nearerSide(heading: number, off: number, before: number): number {
  const [left, right] = [heading + off, heading - off];
  return Math.abs(withinHalfTurn(left - before)) < Math.abs(withinHalfTurn(right - before)) ? left : right;
}
// Returns an eye that takes in the whole move first and then goes along with the ball.
function wholeEyeOf({ whole, kickPlace }: StoryData, before: number, seconds: number, moment: number, narrow: number): EyePose {
  if (!whole) return { target: vectorOf(kickPlace), azimuth: -Math.PI / 2, elevation: 0.3, distance: 40 };
  const ball = aimAlong(whole.leadTimes, whole.leadPlaces, moment); // or the scorer, where there is no path of the ball
  const share = eased(seconds, 1.2, 1.8);
  const middle = vectorOf(whole.middle).setZ(1);
  return {
    target: middle.lerp(vectorOf([ball[0], ball[1], 1.4]), share), elevation: mixNumbers(0.42, 0.27, share),
    azimuth: nearerSide(whole.heading, Math.PI / 2 + 0.25, before), distance: mixNumbers(Math.max(60, whole.width * 1.1), 25, share) * narrow,
  };
}
