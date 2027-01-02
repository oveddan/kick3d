// Draws in 3D: the grass, a player with his shadow, his shirt number.
import type { Bone } from '../geometry.js';
import { line } from '../geometry.js';
import type { BodyJoints } from '../live/live_events.js';
import type { CanvasPoint, Eye, ToCanvas } from '../live/pitch_3d.js';
import { meanPlace, range, visibleGround } from '../live/pitch_3d.js';
import type { Place } from '../show/space.js';
import { COCO_BONES, FACE_JOINTS } from '../live/run_model.js';
import { WEAK_OPACITY } from '../show/placed_from_ball.js';
import { drawDisc, drawPlacedJoint, thickLine } from './canvas_tools.js';
import { DARK, GRASS } from './page_kit.js';

const SHADOW_RADIUS = 0.45; // metres
const faceOf = (joints: BodyJoints) => joints.slice(0, FACE_JOINTS).filter((joint) => joint !== null);

// Draws our half of the pitch as one green field.
export function drawGround(drawing: CanvasRenderingContext2D, eye: Eye, toCanvas: ToCanvas, farEnd = 56): void {
  drawing.beginPath();
  for (const [forward, sideways] of visibleGround(eye, farEnd)) {
    const point = toCanvas([forward, sideways, 0]);
    if (point) drawing.lineTo(point[0], point[1]);
  }
  drawing.fillStyle = GRASS;
  drawing.fill();
}

export interface Person {
  readonly joints: BodyJoints;
  readonly sure: ReadonlySet<Bone>; // the others are dashed
  readonly placed?: ReadonlySet<number>; // put there by the solver's body: hollow, on a fainter limb
  readonly faint?: ReadonlySet<number>; // placed by the ball: the limbs to them are faint, as on the page of the scenes
  readonly colour: string;
}
// For an eye that stands among the players: lines are cut where they go behind it, and a limb is as thick as it is near.
export interface FromAmong { readonly pathToCanvas: (places: readonly Place[]) => (CanvasPoint | null)[]; readonly thicknessAt: (place: Place) => number }
// Draws his shadow, the limbs and the head.
export function drawPerson(drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, focal: number, person: Person, thickness: number, among?: FromAmong): void {
  const { joints, sure, placed = new Set<number>(), faint = new Set<number>(), colour } = person;
  const limbs = COCO_BONES.flatMap((bone) => {
    const from = joints[bone[0]];
    const to = joints[bone[1]];
    return from && to ? [{ from, to, isSure: sure.has(bone), isPlaced: placed.has(bone[0]) || placed.has(bone[1]), isFaint: faint.has(bone[0]) || faint.has(bone[1]) }] : [];
  });
  drawShadow(drawing, toCanvas, joints);
  const strength = drawing.globalAlpha;
  for (const { from, to, isSure, isPlaced, isFaint } of limbs) {
    drawing.globalAlpha = isFaint ? strength * WEAK_OPACITY : strength;
    drawing.setLineDash(isSure ? [] : [4 * thickness, 9 * thickness]);
    const width = among ? among.thicknessAt(meanPlace([from, to])) : thickness;
    line(drawing, among ? among.pathToCanvas([from, to]) : [toCanvas(from), toCanvas(to)], isPlaced ? `${colour}80` : isSure ? colour : `${colour}aa`, thickLine((isSure ? 7 : 4) * width));
  }
  drawing.globalAlpha = strength;
  drawing.setLineDash([]);
  for (const which of placed) {
    const joint = joints[which];
    if (which >= FACE_JOINTS && joint) drawPlacedJoint(drawing, toCanvas(joint), 7 * thickness, colour);
  }
  const [leftShoulder, rightShoulder] = joints.slice(5, 7);
  const face = faceOf(joints);
  if (!face.length) return;
  const head = toCanvas(meanPlace(face));
  if (leftShoulder && rightShoulder) line(drawing, [toCanvas(meanPlace([leftShoulder, rightShoulder])), head], colour, 7 * (among ? among.thicknessAt(meanPlace(face)) : thickness));
  if (head) drawDisc(drawing, head, 0.11 * focal / head[2], colour);
}
// Draws one plain shadow on the grass below him: the shape of his limbs there would read as a second body.
function drawShadow(drawing: CanvasRenderingContext2D, toCanvas: ToCanvas, joints: BodyJoints): void {
  const seen = joints.filter((joint) => joint !== null);
  if (!seen.length) return;
  const [forward, sideways] = meanPlace(seen);
  const round = range(0, 24).map((part) => toCanvas([forward + SHADOW_RADIUS * Math.cos(part * Math.PI / 12), sideways + SHADOW_RADIUS * Math.sin(part * Math.PI / 12), 0]));
  drawing.beginPath();
  for (const point of round) if (point) drawing.lineTo(point[0], point[1]);
  drawing.fillStyle = `${DARK}80`;
  drawing.fill();
}
