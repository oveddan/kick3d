// Where the drawn players are on the picture, and which of them is under the pointer.
import { depthOf } from '../geometry.js';
import { pixelsPerMetre, toPicture } from './camera_math.js';
import { zoomedPoint } from './close_up.js';
import type { Zoom } from './close_up.js';
import { HEAD_RADIUS } from './drawing.js';
import type { PlayerBox } from './name_places.js';
import { HEAD } from './scene_model.js';
import type { Body, Joint } from './scene_model.js';
import { eachAxis } from './space.js';
import type { Camera, Pixel } from './space.js';
import { isTruthy, present } from './type_helpers.js';

// The players as they were drawn last.
export interface DrawnPicture {
  readonly camera: Camera;
  readonly zoom: Zoom;
  readonly players: readonly { readonly id: string; readonly joints: Body }[];
}

const REACH_PIXELS = 14; // of the 1920 wide picture, round the box of a player's joints

// Returns the boxes round the players as drawn, in pixels of the picture:
// round all the joints and the whole head.
export function boxesOfPlayers({ camera, zoom, players }: DrawnPicture): PlayerBox[] {
  return players.flatMap(({ id, joints }) => {
    const pixels = [...pixelsOf(joints, camera, zoom), ...cornersOfHead(joints[HEAD.centre], camera, zoom)];
    if (!pixels.length) return [];
    const [across, down] = [0, 1].map((axis) => pixels.map((pixel) => pixel[axis]));
    const [left, top] = [Math.min(...across), Math.min(...down)];
    const [width, height] = [Math.max(...across) - left, Math.max(...down) - top];
    return [{ id, left, top, width, height }];
  });
}

// Returns two opposite corners of the box round a head, none where it is not seen.
function cornersOfHead(centre: Joint, camera: Camera, zoom: Zoom): Pixel[] {
  const pixel = centre && depthOf(camera, centre) > 0 && toPicture(camera, centre);
  if (!pixel) return [];
  const radius = HEAD_RADIUS * pixelsPerMetre(camera, centre);
  return [-radius, radius].map((away) => zoomedPoint(zoom, eachAxis(pixel, (value) => value + away)));
}

// Returns where the joints that are before the camera are seen.
function pixelsOf(joints: Body, camera: Camera, zoom: Zoom): Pixel[] {
  const seen = joints.filter(isTruthy).filter((joint) => depthOf(camera, joint) > 0);
  return seen.map((joint) => toPicture(camera, joint)).filter(isTruthy)
    .map((pixel) => zoomedPoint(zoom, pixel));
}

// Returns the id of the player whose joints are round a pixel of the picture, or null; of several, the
// one nearest to the camera.
export function playerAtPixel(
  { camera, zoom, players }: DrawnPicture, [across, down]: Pixel,
): string | null {
  const reached = players.flatMap(({ id, joints }) => {
    const pixels = pixelsOf(joints, camera, zoom);
    if (!pixels.length) return [];
    const isWithin = (value: number, values: readonly number[]) => (
      value >= Math.min(...values) - REACH_PIXELS && value <= Math.max(...values) + REACH_PIXELS
    );
    const isOnHim = isWithin(across, pixels.map((pixel) => pixel[0]))
      && isWithin(down, pixels.map((pixel) => pixel[1]));
    return isOnHim ? [{ id, depth: depthOf(camera, present(joints.find(isTruthy))) }] : [];
  });
  reached.sort((first, second) => first.depth - second.depth);
  return reached.at(0)?.id ?? null;
}
