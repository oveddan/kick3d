// How well the drawing fits the pictures: the 3D joints and the 3D ball, projected as the page projects
// them, against the 2D joints and the 2D ball that the run found in the same pictures.
import { pixelsPerMetre, toPicture } from './camera_math.js';
import {
  ballAtTime, bodyAtTime, kickerOf, middleValue, momentAtFrame,
} from './scene_model.js';
import type { Angle, Joint, SceneModel } from './scene_model.js';
import type { Camera, Pixel } from './space.js';
import { isTruthy, present } from './type_helpers.js';

interface Distance {
  readonly pixels: number;
  readonly metres: number;
}

// How well one thing fits, over all its distances.
export interface FitSummary {
  readonly middlePixels: number;
  readonly worstPixels: number;
  readonly middleMetres: number;
  readonly count: number;
  readonly isGood: boolean;
}

// How well the pose and the ball fit an angle, null where there is nothing to compare.
export interface AngleFit {
  readonly pose: FitSummary | null;
  readonly ball: FitSummary | null;
}

// A middle distance above this shows: it is a limb's width beside the player, or most of a ball.
const WORST_FIT_METRES = 0.15;

// Returns the distance between a 3D point and its 2D one in a list, which is empty without either.
function distanceBetween(point: Joint, position: Pixel | null, camera: Camera): Distance[] {
  const pixel = point && position && toPicture(camera, point);
  if (!point || !position || !pixel) return [];
  const pixels = Math.hypot(pixel[0] - position[0], pixel[1] - position[1]);
  return [{ pixels, metres: pixels / pixelsPerMetre(camera, point) }];
}

// Returns the summary of some distances, or null.
function summaryOf(distances: readonly Distance[]): FitSummary | null {
  if (!distances.length) return null;
  const middleMetres = present(middleValue(distances.map((distance) => distance.metres)));
  return {
    middlePixels: present(middleValue(distances.map((distance) => distance.pixels))),
    worstPixels: Math.max(...distances.map((distance) => distance.pixels)),
    middleMetres,
    count: distances.length,
    isGood: middleMetres <= WORST_FIT_METRES,
  };
}

// Returns the distances of the joints, in the one picture the run found them in.
function jointDistances(angle: Angle, model: SceneModel): Distance[] {
  const found = angle.foundJoints;
  const moment = found && momentAtFrame(angle, found.frame);
  const kicker = kickerOf(model);
  const joints = moment && kicker && bodyAtTime(kicker, moment.time);
  if (!joints) return [];
  return found.positions.flatMap((position, index) => (
    distanceBetween(joints[index], position, moment.camera)
  ));
}

// Returns the distances of the ball, in every picture of the angle the run found it in.
function ballDistances(angle: Angle, model: SceneModel): Distance[] {
  return angle.foundBalls.flatMap(({ frame, position }) => {
    const moment = momentAtFrame(angle, frame);
    const ball = moment && model.ball && ballAtTime(model.ball.points, moment.time);
    return ball ? distanceBetween(ball, position, moment.camera) : [];
  });
}

// Returns how well the pose and the ball fit an angle.
export function fitOfAngle(angle: Angle, model: SceneModel): AngleFit {
  return {
    pose: summaryOf(jointDistances(angle, model)),
    ball: summaryOf(ballDistances(angle, model)),
  };
}

// Returns the remark for an angle that the pose or the ball does not fit well, or ''.
export function looseText({ pose, ball }: AngleFit): string {
  const isOff = (part: FitSummary | null) => part && !part.isGood;
  const loose = [
    isOff(ball) && 'Ball position is approximate', isOff(pose) && 'Pose is approximate',
  ].filter(isTruthy);
  const text = loose.length === 2 ? 'Ball and pose are approximate' : loose.at(0);
  return text ? `${text} in this angle` : '';
}
