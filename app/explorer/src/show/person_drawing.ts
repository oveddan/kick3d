// Draws a player in the 3D of the live page (live.ts): his shadow, his limbs and his head.
import type { Bone } from '../geometry.js';
import { line } from '../geometry.js';
import type { BodyJoints } from '../live/live_events.js';
import type { CanvasPoint, ToCanvas } from '../live/pitch_3d.js';
import type { ScenePlayer } from '../live/stored_scene.js';
import { jointsPlacedFromBall, WEAK_OPACITY } from './placed_from_ball.js';
import type { Pixel, Place } from './space.js';
import { placeFrom } from './space.js';

const DARK = '#0c0e12';
export const COCO_BONES: readonly Bone[] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [11, 12], [5, 11], [6, 12], [11, 13], [13, 15], [12, 14], [14, 16], [15, 17], [16, 18],
];
export const FACE_JOINTS = 5; // the first joints are the nose, the eyes and the ears

export interface DrawnPerson {
  readonly joints: BodyJoints;
  readonly sure: ReadonlySet<Bone>; // the others are dashed
  readonly placed?: ReadonlySet<number>; // put there by the solver's body: hollow, on a fainter limb
  readonly faint?: ReadonlySet<number>; // placed by the ball: the limbs to them are faint, as on the page of the scenes
  readonly colour: string;
}
interface PlayerNow { readonly player: ScenePlayer; readonly joints: BodyJoints | null; readonly colour: string }

// Draws the players of the whole move as they are at a time, the limbs that the ball placed faint.
export function drawPlayersOfMove(drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, focal: number, players: readonly PlayerNow[], time: number, thickness: number): void {
  for (const { player, joints, colour } of players) {
    if (joints) drawPerson(drawing, toCanvas, focal, { joints, sure: new Set(COCO_BONES), faint: jointsPlacedFromBall(player, time), colour }, thickness);
  }
}

// Draws his shadow, the limbs and the head.
export function drawPerson(drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, focal: number, person: DrawnPerson, thickness: number): void {
  const { joints, sure, placed = new Set<number>(), faint = new Set<number>(), colour } = person;
  const limbs = COCO_BONES.flatMap((bone) => {
    const from = joints[bone[0]];
    const to = joints[bone[1]];
    return from && to ? [{ from, to, isSure: sure.has(bone), isPlaced: placed.has(bone[0]) || placed.has(bone[1]), isFaint: faint.has(bone[0]) || faint.has(bone[1]) }] : [];
  });
  for (const { from, to } of limbs) line(drawing, [toCanvas(onGrass(from)), toCanvas(onGrass(to))], `${DARK}70`, 6 * thickness);
  for (const { from, to, isSure, isPlaced, isFaint } of limbs) {
    drawing.globalAlpha = isFaint ? WEAK_OPACITY : 1;
    drawing.setLineDash(isSure ? [] : [4 * thickness, 9 * thickness]);
    line(drawing, [toCanvas(from), toCanvas(to)], isPlaced ? `${colour}80` : isSure ? colour : `${colour}aa`, (isSure ? 7 : 4) * thickness);
  }
  drawing.globalAlpha = 1;
  drawing.setLineDash([]);
  for (const which of placed) {
    const joint = joints[which];
    if (which >= FACE_JOINTS && joint) drawPlacedJoint(drawing, toCanvas(joint), 7 * thickness, colour);
  }
  const [leftShoulder, rightShoulder] = joints.slice(5, 7);
  const face = faceOf(joints);
  if (!face.length) return;
  const head = toCanvas(meanPlace(face));
  if (leftShoulder && rightShoulder) line(drawing, [toCanvas(meanPlace([leftShoulder, rightShoulder])), head], colour, 7 * thickness);
  if (head) drawDisc(drawing, head, 0.11 * focal / head[2], colour);
}
const onGrass = (place: Place): Place => [place[0], place[1], 0];
const meanPlace = (places: readonly Place[]): Place => placeFrom((axis) => places.reduce((sum, place) => sum + place[axis], 0) / places.length);
export const faceOf = (joints: BodyJoints) => joints.slice(0, FACE_JOINTS).filter((joint) => joint !== null);

export function drawDisc(drawing: CanvasRenderingContext2D, centre: Pixel | CanvasPoint, radius: number, fill: string): void {
  drawing.beginPath();
  drawing.arc(centre[0], centre[1], radius, 0, 7);
  drawing.fillStyle = fill;
  drawing.fill();
}
// Draws a joint that the solver's body put there: hollow.
export function drawPlacedJoint(drawing: CanvasRenderingContext2D, centre: Pixel | CanvasPoint | null, radius: number, colour: string): void {
  if (!centre) return;
  drawDisc(drawing, centre, radius, DARK);
  drawing.strokeStyle = colour;
  drawing.lineWidth = radius * 0.45;
  drawing.stroke();
}
