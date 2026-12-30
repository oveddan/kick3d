// The one eye of a clip in 3D: at first it is the shot's own camera, picture by picture; drawn away it goes over into a free
// eye round the same players, and back. The two are mixed as rigs round one target, so that nothing jumps. Pure.
import { depthOf, projectIn } from '../geometry.js';
import { cameraOfRig, focalOf, mixRigs, PICTURE_CORNERS, PICTURE_HEIGHT, PICTURE_WIDTH, pointAtPixel, rigOfCamera } from '../show/camera_math.js';
import type { Camera, GroundPlace, Pixel, Place } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import type { PictureFit } from './clip_views.js';
import type { ViewSize } from './fit_eye.js';
import type { Eye, Orbit, ToCanvas } from './pitch_3d.js';
import { mix } from './pitch_3d.js';

const HD: readonly [number, number] = [PICTURE_WIDTH, PICTURE_HEIGHT];
const STRAIGHT: Place = [0, 0, 0]; // it looks exactly at its target
const NEAREST_DEPTH = 0.5; // metres in front of the eye
export interface ClipEye {
  readonly toCanvas: ToCanvas;
  readonly focal: number; // CSS pixels
  readonly tilt: number;
  readonly metresOff: number; // to what the free eye goes round
  readonly camera: Camera;
  readonly card: readonly Pixel[] | null; // the corners of the video's picture, where it stands in the 3D; null: out of sight
}
// Returns the turn and the tilt of a shot's camera round a place, as a free eye would have them.
export function orbitOfCamera(camera: Camera, middle: Place): Pick<Orbit, 'turn' | 'tilt'> {
  const { azimuth, elevation } = rigOfCamera(camera, middle);
  return { turn: azimuth + Math.PI / 2, tilt: elevation };
}
// Returns the eye at a share of the way from the shot's camera, 0, to the free eye, 1.
export function clipEye(shotCamera: Camera, free: Eye, { scale, shift }: PictureFit, share: number, { width, height }: ViewSize): ClipEye {
  const freeRig = { target: free.middle, azimuth: free.turn - Math.PI / 2, elevation: free.tilt, distance: free.metresOff, focal: free.focal / scale, edgeBend: 0, offAim: STRAIGHT };
  const shotRig = rigOfCamera(shotCamera, free.middle);
  const camera = share === 0 ? shotCamera : cameraOfRig(mixRigs(shotRig, freeRig, share));
  const [shiftAcross, shiftDown] = mix(shift, [free.centre[0] - width / 2, free.centre[1] - height / 2], share);
  const onStage = ([across, down]: Pixel): Pixel => [width / 2 + shiftAcross + (across - PICTURE_WIDTH / 2) * scale, height / 2 + shiftDown + (down - PICTURE_HEIGHT / 2) * scale];
  const toCanvas: ToCanvas = (place) => {
    const depth = depthOf(camera, place);
    const pixel = depth < NEAREST_DEPTH ? null : projectIn(camera, place, HD);
    return pixel && [...onStage(pixel), depth];
  };
  return {
    toCanvas, camera, focal: focalOf(camera) * scale, tilt: shotRig.elevation + (free.tilt - shotRig.elevation) * share,
    metresOff: depthOf(camera, free.middle), card: cardOf(shotCamera, depthOf(shotCamera, free.middle), toCanvas),
  };
}
// Returns where the corners of the shot's picture are, as a card that stands in the 3D at a depth.
function cardOf(shotCamera: Camera, depth: number, toCanvas: ToCanvas): Pixel[] | null {
  const corners = PICTURE_CORNERS.map((corner) => toCanvas(pointAtPixel(shotCamera, corner, depth))).filter((corner) => corner !== null);
  return corners.length === PICTURE_CORNERS.length ? corners.map(([across, down]): Pixel => [across, down]) : null;
}
// Returns the corners of the drawn grass that are in front of a camera, cut off just before it.
export function groundBefore(camera: Camera, farEnd: number): Place[] {
  const corners: readonly GroundPlace[] = [[-4, -38], [farEnd, -38], [farEnd, 38], [-4, 38]];
  const depthAt = ([forward, sideways]: GroundPlace) => depthOf(camera, [forward, sideways, 0]) - NEAREST_DEPTH - 0.1;
  return corners.flatMap((corner, index): Place[] => {
    const next = present(corners[(index + 1) % corners.length]);
    const [depth, nextDepth] = [depthAt(corner), depthAt(next)];
    const crossing = depth > 0 !== nextDepth > 0 ? [mix(corner, next, depth / (depth - nextDepth))] : [];
    return [...(depth > 0 ? [corner] : []), ...crossing].map(([forward, sideways]): Place => [forward, sideways, 0]);
  });
}
