// Draws what a world holds at one moment, as one camera sees it: on a video, or as a 3D scene.
import { PICTURE_HEIGHT, PICTURE_WIDTH, positionOf } from './camera_math.js';
import { clearForPicture } from './close_up.js';
import type { Stand } from './camera_stands.js';
import type { Zoom } from './close_up.js';
import {
  drawBall, drawBallTrack, drawCameraStand, drawFootPath, drawFootprint, drawGrass,
  drawPitchLines, drawPlayer, drawShadow,
} from './drawing.js';
import { WEAK_OPACITY } from './placed_from_ball.js';
import { lengthOf, minus } from './kick_numbers.js';
import type { Angle, SeenMoment } from './scene_model.js';
import type { DrawnPlayer, SceneWorld, ThingsToDraw } from './scene_world.js';
import { lineOf, sightingsOn } from './sighting.js';
import type { Camera } from './space.js';
import { isTruthy } from './type_helpers.js';

const SMALLEST_BALL_ON_VIDEO = 3; // pixels of the picture
const LINES_ON_VIDEO = 0.8; // their opacity

// Returns the players with the furthest from the camera first.
function farFirst(players: readonly DrawnPlayer[], camera: Camera): DrawnPlayer[] {
  const eye = positionOf(camera);
  const distanceOf = ({ joints }: DrawnPlayer) => lengthOf(minus(joints.find(isTruthy) ?? eye, eye));
  return [...players].sort((first, second) => distanceOf(second) - distanceOf(first));
}

// Draws the ground: the grass as far as the scene is solid, the lines also on a video if asked for.
export function drawGround(
  context: CanvasRenderingContext2D, camera: Camera,
  { solidity, showsLines }: { readonly solidity: number; readonly showsLines: boolean },
): void {
  if (solidity > 0) drawGrass(context, camera, solidity);
  const lineOpacity = Math.max(solidity, showsLines ? LINES_ON_VIDEO : 0);
  if (lineOpacity > 0) drawPitchLines(context, camera, lineOpacity);
}

// Draws the replay cameras (camera_stands.ts), and on the grass what the chosen ones see.
export function drawStands(
  context: CanvasRenderingContext2D, camera: Camera, stands: readonly Stand[],
  { showsNames }: { readonly showsNames: boolean },
): void {
  stands.forEach((stand) => drawFootprint(context, camera, stand));
  stands.forEach((stand) => drawCameraStand(context, camera, stand, { showsNames }));
}

// Draws the players, the ball and their paths. `solidity` goes from 0 on a video to 1 in the 3D.
export function drawAction(
  context: CanvasRenderingContext2D, camera: Camera,
  things: ThingsToDraw,
  { solidity, smallestBall = SMALLEST_BALL_ON_VIDEO }: {
    readonly solidity: number; readonly smallestBall?: number;
  },
): void {
  const { players, weakPlayers, ball, ballTrack, footPath } = things;
  if (solidity > 0) {
    players.forEach((player) => drawShadow(context, camera, player.joints, solidity));
  }
  drawBallTrack(context, camera, ballTrack);
  drawFootPath(context, camera, footPath);
  context.globalAlpha = WEAK_OPACITY;
  weakPlayers.forEach((player) => drawPlayer(context, camera, player, solidity));
  context.globalAlpha = 1;
  for (const player of farFirst(players, camera)) {
    const { opacity, thinness } = lineOf(player.sighting);
    context.globalAlpha = opacity;
    drawPlayer(context, camera, { ...player, thinness }, solidity);
  }
  context.globalAlpha = 1;
  const smallest = solidity === 0 ? SMALLEST_BALL_ON_VIDEO : smallestBall;
  if (ball) drawBall(context, camera, ball, solidity, smallest);
}

// What is wanted on a picture.
export interface PictureLook {
  readonly showsPose: boolean;
  readonly showsLines: boolean;
}

// Draws one picture of an angle with what belongs on it. Without `video` it is only the drawing.
export function drawPicture(
  context: CanvasRenderingContext2D,
  { angle, moment, video = null, world, look, zoom }: {
    angle: Angle;
    moment: SeenMoment | null;
    video?: HTMLVideoElement | null;
    world: SceneWorld;
    look: PictureLook;
    zoom: Zoom;
  },
): void {
  clearForPicture(context, zoom);
  if (video) context.drawImage(video, 0, 0, PICTURE_WIDTH, PICTURE_HEIGHT);
  if (!moment) return;
  drawGround(context, moment.camera, { solidity: 0, showsLines: look.showsLines });
  if (!look.showsPose || !angle.isInMotion) return;
  const { time, camera, misses } = moment;
  drawAction(context, camera, world.at(time, misses, sightingsOn(angle, time)), { solidity: 0 });
}
