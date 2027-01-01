// Draws the pitch, the players and the ball through a camera, in pixels of the 1920 x 1080 picture.
// `solidity` goes from 0 (on the video: thin lines, no grass) to 1 (the free 3D view: full bodies).
import { depthOf } from '../geometry.js';
import {
  PICTURE_HEIGHT, PICTURE_WIDTH, directionOfPixel, isInPicture, pixelsPerMetre, positionOf, toPicture,
} from './camera_math.js';
import type { BallKind } from './ball_kind.js';
import { coneOf } from './camera_stands.js';
import type { Stand } from './camera_stands.js';
import { lengthOf, middleOf, minus } from './kick_numbers.js';
import { PITCH } from './pitch.js';
import { mix } from './interpolation.js';
import { HEAD, JOINT } from './scene_model.js';
import type { Body, Joint } from './scene_model.js';
import { eachAxis } from './space.js';
import type { Camera, Pixel, Place } from './space.js';
import { THEME } from './theme.js';
import type { Surround } from './theme.js';
import { isTruthy } from './type_helpers.js';

const FULL_TURN = 2 * Math.PI;
const NEAREST_DEPTH = 0.3; // metres: what is closer to the camera is cut off

const SHADOW_COLOUR = '#06120b';
const OUTLINE_COLOUR = '#0c0e12';
const OUTLINE_PIXELS = 1.5;

// Limbs as [first joint, second joint, radius at the first, radius at the second], radii in metres.
// The thickness is drawn by hand for a grown player: the runs measure joints, not flesh.
const LIMBS: readonly (readonly [
  first: number, second: number, firstRadius: number, secondRadius: number,
])[] = [
  [JOINT.leftShoulder, JOINT.leftElbow, 0.055, 0.042], [JOINT.leftElbow, JOINT.leftWrist, 0.042, 0.03],
  [JOINT.rightShoulder, JOINT.rightElbow, 0.055, 0.042], [JOINT.rightElbow, JOINT.rightWrist, 0.042, 0.03],
  [JOINT.leftHip, JOINT.leftKnee, 0.088, 0.06], [JOINT.leftKnee, JOINT.leftAnkle, 0.058, 0.04],
  [JOINT.rightHip, JOINT.rightKnee, 0.088, 0.06], [JOINT.rightKnee, JOINT.rightAnkle, 0.058, 0.04],
  [JOINT.leftAnkle, JOINT.leftToe, 0.042, 0.032], [JOINT.rightAnkle, JOINT.rightToe, 0.042, 0.032],
  [JOINT.leftShoulder, JOINT.leftHip, 0.085, 0.085], [JOINT.rightShoulder, JOINT.rightHip, 0.085, 0.085],
  [JOINT.leftShoulder, JOINT.rightShoulder, 0.07, 0.07], [JOINT.leftHip, JOINT.rightHip, 0.09, 0.09],
];
const NECK_RADIUS = 0.05;
export const HEAD_RADIUS = 0.115;
const POINTER_RADIUS = { start: 0.03, end: 0.008 }; // of the pointer that shows where he faces
const POINTER_THINNESS = 0.6; // over the video, as a share of a limb's
const THIN_RADIUS = 0.016; // of every limb when drawn over the video
const THINNEST_PIXELS = 1.4;

// ---- colours

// Returns a colour "#rrggbb" moved part of the way to another.
export function mixColours(from: string, to: string, share: number): string {
  const channels = (colour: string) => [1, 3, 5].map((start) => parseInt(colour.slice(start, start + 2), 16));
  const mixed = mix(channels(from), channels(to), share);
  return `#${mixed.map((value) => Math.round(value).toString(16).padStart(2, '0')).join('')}`;
}

// ---- the pitch

// Returns a flat shape without the part that is behind the camera.
function cutAtCamera(corners: readonly Place[], camera: Camera): Place[] {
  const kept: Place[] = [];
  corners.forEach((corner, index) => {
    const next = corners[(index + 1) % corners.length];
    const depth = depthOf(camera, corner) - NEAREST_DEPTH;
    const nextDepth = depthOf(camera, next) - NEAREST_DEPTH;
    if (depth > 0) kept.push(corner);
    if ((depth > 0) !== (nextDepth > 0)) kept.push(mix(corner, next, depth / (depth - nextDepth)));
  });
  return kept;
}

// Fills a flat shape on the pitch.
function fillShape(
  context: CanvasRenderingContext2D,
  corners: readonly Place[],
  camera: Camera,
  colour: string | CanvasGradient,
): void {
  const points = cutAtCamera(corners, camera).map((corner) => toPicture(camera, corner));
  if (points.length < 3 || !points.every(isTruthy)) return;
  context.beginPath();
  points.forEach((point) => context.lineTo(...point));
  context.fillStyle = colour;
  context.fill();
}

// The part of a straight piece that is before the camera. The shares say where on the piece it starts and
// ends, from 0 to 1.
interface CutPiece {
  readonly start: Place;
  readonly end: Place;
  readonly startShare: number;
  readonly endShare: number;
}

// Returns a straight piece without what is behind the camera or too close to it, or null where all of it is.
export function cutPiece(camera: Camera, start: Place, end: Place): CutPiece | null {
  const [startDepth, endDepth] = [start, end].map((point) => depthOf(camera, point) - NEAREST_DEPTH);
  if (startDepth < 0 && endDepth < 0) return null;
  const crossing = startDepth / (startDepth - endDepth);
  const startShare = startDepth < 0 ? crossing : 0;
  const endShare = endDepth < 0 ? crossing : 1;
  return {
    start: startShare ? mix(start, end, startShare) : start,
    end: endShare < 1 ? mix(start, end, endShare) : end,
    startShare,
    endShare,
  };
}

// Draws a line piece by piece, each as wide as it looks from the camera.
function strokePieces(
  context: CanvasRenderingContext2D,
  points: readonly Place[],
  camera: Camera,
  colour: string,
  metresWide: number,
): void {
  context.strokeStyle = colour;
  for (let index = 1; index < points.length; index += 1) {
    const piece = cutPiece(camera, points[index - 1], points[index]);
    if (!piece) continue;
    const { start, end } = piece;
    const from = toPicture(camera, start);
    const to = toPicture(camera, end);
    if (!from || !to) continue;
    const width = metresWide * pixelsPerMetre(camera, middleOf(start, end));
    context.lineWidth = Math.max(THINNEST_PIXELS, width);
    context.beginPath();
    context.moveTo(...from);
    context.lineTo(...to);
    context.stroke();
  }
}

// Returns the corners of the ground some metres further out than the mown grass.
function surroundCorners(metres: number): Place[] {
  const { start, end, side } = PITCH.grass;
  const [left, right, far] = [start - metres, end + metres, side + metres];
  return [[left, -far, 0], [right, -far, 0], [right, far, 0], [left, far, 0]];
}

// Returns the colour of the ground as a fade: whole up to some way ahead of the camera, and nothing at the
// horizon, so that no edge shows there. Null where the camera looks too steeply to have a horizon.
function horizonFade(
  context: CanvasRenderingContext2D, camera: Camera, { colour, fadeFrom, metres }: Surround,
): CanvasGradient | null {
  const LEAST_LEVEL = 0.2; // the share of the look that goes along the ground
  const eye = positionOf(camera);
  const [across, along] = directionOfPixel(camera, [PICTURE_WIDTH / 2, PICTURE_HEIGHT / 2]);
  const level = Math.hypot(across, along);
  if (level < LEAST_LEVEL) return null;
  const heightAt = (away: number) => (
    toPicture(camera, [eye[0] + (across / level) * away, eye[1] + (along / level) * away, 0])?.[1]
  );
  const [end, start] = [heightAt(metres), heightAt(fadeFrom)];
  if (end === undefined || start === undefined) return null;
  if (!Number.isFinite(end) || !Number.isFinite(start) || start <= end) return null;
  const fade = context.createLinearGradient(0, end, 0, start);
  fade.addColorStop(0, `${colour}00`);
  fade.addColorStop(1, colour);
  return fade;
}

// Draws the mown grass, and in the new look the ground round it.
export function drawGrass(context: CanvasRenderingContext2D, camera: Camera, opacity: number): void {
  context.globalAlpha = opacity;
  const { surround } = THEME;
  if (surround) {
    const colour = horizonFade(context, camera, surround) ?? surround.colour;
    fillShape(context, surroundCorners(surround.metres), camera, colour);
  }
  PITCH.stripes.forEach((corners, index) => {
    fillShape(context, corners, camera, THEME.grass[index % THEME.grass.length]);
  });
  context.globalAlpha = 1;
}

// Fills all painted lines as one shape, so that nothing shows where their pieces meet.
function fillPaintedLines(context: CanvasRenderingContext2D, camera: Camera): void {
  context.beginPath();
  for (const points of PITCH.lines) {
    for (let index = 1; index < points.length; index += 1) {
      traceGroundPiece(context, points[index - 1], points[index], camera);
    }
  }
  context.fillStyle = THEME.line;
  context.fill();
  context.strokeStyle = THEME.line;
  context.lineWidth = THINNEST_PIXELS / 2; // or lines far off would be too thin to see
  context.stroke();
}

// Adds the strip of paint between two points on the grass to the path.
function traceGroundPiece(
  context: CanvasRenderingContext2D, start: Place, end: Place, camera: Camera,
): void {
  const depths = [start, end].map((point) => depthOf(camera, point));
  if (Math.min(...depths) < NEAREST_DEPTH) return;
  const along = minus(end, start);
  const half = PITCH.lineWidth / 2;
  const across: Place = [-along[1], along[0], 0];
  const aside = eachAxis(across, (value) => (value * half) / lengthOf(along));
  const corners = [
    minus(start, aside), minus(end, aside),
    eachAxis(end, (value, axis) => value + aside[axis]),
    eachAxis(start, (value, axis) => value + aside[axis]),
  ].map((corner) => toPicture(camera, corner));
  if (!corners.every(isTruthy)) return;
  corners.forEach((corner, index) => (index ? context.lineTo(...corner) : context.moveTo(...corner)));
  context.closePath();
}

// Draws the painted lines, the net and the goal.
export function drawPitchLines(
  context: CanvasRenderingContext2D, camera: Camera, opacity: number,
): void {
  const POST_METRES = 0.12;
  const THREAD_METRES = 0.012;
  const NET_OPACITY = 0.25;
  context.lineCap = 'butt'; // round ends would show as dots where see-through pieces meet
  context.globalAlpha = opacity * THEME.linePaint;
  fillPaintedLines(context, camera);
  context.globalAlpha = opacity * NET_OPACITY;
  PITCH.net.forEach((points) => strokePieces(context, points, camera, THEME.line, THREAD_METRES));
  context.globalAlpha = opacity;
  if (opacity === 1) context.lineCap = 'round'; // closes the seams between the pieces
  PITCH.goalFrame.forEach((points) => strokePieces(context, points, camera, THEME.line, POST_METRES));
  context.globalAlpha = 1;
}

// Draws where a replay camera stands and looks: the edges of what it sees, a few metres long, and, if
// wanted, its name. The longer its lens, the narrower they are.
export function drawCameraStand(
  context: CanvasRenderingContext2D, camera: Camera, stand: Stand,
  { showsNames }: { readonly showsNames: boolean },
): void {
  const NAME_GAP_PIXELS = 16;
  const LINE_PIXELS = stand.isChosen ? THEME.stand.chosenLine : THEME.stand.line;
  const place = positionOf(stand.camera);
  const corners = coneOf(stand.camera);
  if ([place, ...corners].some((point) => depthOf(camera, point) < NEAREST_DEPTH)) return;
  const lens = toPicture(camera, place);
  const seenCorners = corners.map((corner) => toPicture(camera, corner));
  if (!lens || !seenCorners.every(isTruthy)) return;
  if (!isInPicture(lens)) return; // half a camera at the edge tells nobody what it is
  context.globalAlpha = stand.opacity;
  context.strokeStyle = stand.colour;
  context.lineWidth = LINE_PIXELS;
  context.beginPath();
  seenCorners.forEach((corner, index) => {
    context.moveTo(...lens);
    context.lineTo(...corner);
    context.lineTo(...seenCorners[(index + 1) % seenCorners.length]);
  });
  context.stroke();
  if (showsNames) {
    context.fillStyle = stand.colour;
    context.font = THEME.stand.font;
    context.textAlign = 'center';
    context.fillText(stand.name, lens[0], lens[1] - NAME_GAP_PIXELS);
  }
  context.globalAlpha = 1;
}

// Draws what a replay camera sees of the grass, if it is chosen: a thin outline with a trace of its
// colour inside.
export function drawFootprint(
  context: CanvasRenderingContext2D, camera: Camera, { footprint, colour, opacity }: Stand,
): void {
  const { edgeMetres, fill, edge } = THEME.footprint;
  if (!footprint || footprint.length < 3) return;
  context.globalAlpha = opacity * fill;
  fillShape(context, footprint, camera, colour);
  context.globalAlpha = opacity * edge;
  strokePieces(context, [...footprint, footprint[0]], camera, colour, edgeMetres);
  context.globalAlpha = 1;
}

// ---- a player

// A limb, the head or another part that is drawn as one piece. The radii are in metres.
interface BodyPart {
  readonly start: Place;
  readonly end: Place;
  readonly startRadius: number;
  readonly endRadius: number;
  readonly joints: readonly number[]; // those it needs
  readonly isHead?: boolean;
  readonly thinness?: number; // over the video, as a share of the usual width
}

// A player as he is to be drawn.
interface PlayerToDraw {
  readonly joints: Body;
  readonly colour: string;
  readonly kickingJoints?: readonly number[]; // of the leg to pick out in `kickingColour`
  readonly kickingColour: string;
  readonly sureJoints?: Body; // the same body as it is drawn already
  readonly thinness?: number; // a share of the usual width of the lines over a video
}

// Returns the pointer from the edge of the head to where he faces.
function pointerFrom(head: Place, tip: Place): BodyPart {
  const start = mix(head, tip, HEAD_RADIUS / lengthOf(minus(tip, head)));
  return {
    start, end: tip, startRadius: POINTER_RADIUS.start, endRadius: POINTER_RADIUS.end,
    joints: [HEAD.pointer], thinness: POINTER_THINNESS,
  };
}

// Returns the neck, the head and the pointer of a body, those of them that are known.
function neckAndHead(joints: Body): BodyPart[] {
  const head = joints[HEAD.centre];
  const tip = joints[HEAD.pointer];
  const [left, right] = [joints[JOINT.leftShoulder], joints[JOINT.rightShoulder]];
  if (!head) return [];
  const shared = { end: head, joints: [HEAD.centre] };
  const neck = left && right && {
    ...shared, start: middleOf(left, right), startRadius: NECK_RADIUS, endRadius: NECK_RADIUS,
  };
  const ball = {
    ...shared, start: head, startRadius: HEAD_RADIUS, endRadius: HEAD_RADIUS, isHead: true,
  };
  return [neck, ball, tip && pointerFrom(head, tip)].filter(isTruthy);
}

// Returns the parts of a body that were measured.
function partsOfBody(joints: Body): BodyPart[] {
  const parts = LIMBS.flatMap(([first, second, startRadius, endRadius]) => {
    const [start, end] = [joints[first], joints[second]];
    return start && end ? [{ start, end, startRadius, endRadius, joints: [first, second] }] : [];
  });
  return [...parts, ...neckAndHead(joints)];
}

// Adds a limb to the path: two round ends and the straight sides between them.
function traceLimb(
  context: CanvasRenderingContext2D, from: Pixel, to: Pixel, fromRadius: number, toRadius: number,
): void {
  const heading = Math.atan2(to[1] - from[1], to[0] - from[0]);
  // both ends start a new outline, so that several limbs can be filled as one shape
  context.moveTo(from[0] - Math.sin(heading) * fromRadius, from[1] + Math.cos(heading) * fromRadius);
  context.arc(...from, fromRadius, heading + FULL_TURN / 4, heading - FULL_TURN / 4);
  context.arc(...to, toRadius, heading - FULL_TURN / 4, heading + FULL_TURN / 4);
  context.closePath();
}

// Returns a fill that is light on the upper side and dark on the lower one, so a limb looks round.
function roundShade(
  context: CanvasRenderingContext2D,
  from: Pixel,
  to: Pixel,
  radius: number,
  colour: string,
  solidity: number,
): string | CanvasGradient {
  const LIGHT_SHARE = 0.45;
  const DARK_SHARE = 0.6;
  if (solidity === 0 || THEME.limbRadius) return colour;
  const middle = middleOf(from, to);
  const heading = Math.atan2(to[1] - from[1], to[0] - from[0]);
  let side: Pixel = [-Math.sin(heading) * radius, Math.cos(heading) * radius];
  if (side[1] < 0) side = eachAxis(side, (value) => -value);
  const shade = context.createLinearGradient(
    middle[0] - side[0], middle[1] - side[1], middle[0] + side[0], middle[1] + side[1],
  );
  shade.addColorStop(0, mixColours(colour, '#ffffff', LIGHT_SHARE * solidity));
  shade.addColorStop(LIGHT_SHARE, colour);
  shade.addColorStop(1, mixColours(colour, '#1a0f2a', DARK_SHARE * solidity));
  return shade;
}

// Returns a part of the body without what is behind the camera or too close to it; null where all of it is.
function cutPart(camera: Camera, part: BodyPart): BodyPart | null {
  const piece = cutPiece(camera, part.start, part.end);
  if (!piece) return null;
  const radiusAt = (share: number) => mix(part.startRadius, part.endRadius, share);
  return {
    ...part, start: piece.start, end: piece.end,
    startRadius: radiusAt(piece.startShare), endRadius: radiusAt(piece.endShare),
  };
}

// Returns the radius in pixels of a part of the body at a point.
function radiusInPicture(
  camera: Camera, point: Place, metres: number, solidity: number, { isHead, thinness = 1 }: BodyPart,
): number {
  // over the video the head keeps its size, as a ring round his own
  const solid = Math.min(metres, THEME.limbRadius ?? metres);
  const drawn = isHead ? metres : mix(THIN_RADIUS * thinness, solid, solidity);
  return Math.max(THINNEST_PIXELS * thinness, drawn * pixelsPerMetre(camera, point));
}

// Draws one limb or the head.
function drawPart(
  context: CanvasRenderingContext2D, camera: Camera, part: BodyPart, colour: string, solidity: number,
): void {
  const from = toPicture(camera, part.start);
  const to = toPicture(camera, part.end);
  if (!from || !to) return;
  const fromRadius = radiusInPicture(camera, part.start, part.startRadius, solidity, part);
  const toRadius = radiusInPicture(camera, part.end, part.endRadius, solidity, part);
  context.beginPath();
  traceLimb(context, from, to, fromRadius, toRadius);
  context.lineWidth = OUTLINE_PIXELS * 2;
  context.strokeStyle = `${OUTLINE_COLOUR}90`;
  context.stroke();
  const isRing = part.isHead && solidity < 0.5;
  if (isRing) {
    context.lineWidth = OUTLINE_PIXELS;
    context.strokeStyle = colour;
    context.stroke();
    return;
  }
  context.fillStyle = roundShade(context, from, to, fromRadius, colour, solidity);
  context.fill();
}

// Draws a player's shadow, straight below him on the grass.
export function drawShadow(
  context: CanvasRenderingContext2D, camera: Camera, joints: Body, opacity: number,
): void {
  context.globalAlpha = THEME.shadowOpacity * opacity;
  context.fillStyle = SHADOW_COLOUR;
  context.beginPath();
  for (const part of partsOfBody(joints)) {
    const start: Place = [part.start[0], part.start[1], 0];
    const end: Place = [part.end[0], part.end[1], 0];
    if (depthOf(camera, start) < NEAREST_DEPTH || depthOf(camera, end) < NEAREST_DEPTH) continue;
    const from = toPicture(camera, start);
    const to = toPicture(camera, end);
    if (!from || !to) continue;
    const scale = pixelsPerMetre(camera, start);
    traceLimb(context, from, to, part.startRadius * scale, part.endRadius * scale);
  }
  context.fill();
  context.globalAlpha = 1;
}

// Draws a player.
export function drawPlayer(
  context: CanvasRenderingContext2D, camera: Camera, player: PlayerToDraw, solidity: number,
): void {
  const { joints, colour, kickingJoints = [], kickingColour, sureJoints, thinness = 1 } = player;
  const depthOfPart = (part: BodyPart) => depthOf(camera, middleOf(part.start, part.end));
  const isDrawn = (part: BodyPart) => sureJoints && part.joints.every((joint) => sureJoints[joint]);
  const parts = partsOfBody(joints).filter((part) => !isDrawn(part))
    .map((part) => cutPart(camera, part)).filter(isTruthy);
  parts.sort((first, second) => depthOfPart(second) - depthOfPart(first));
  for (const part of parts) {
    const isKickingLeg = part.joints.length === 2
      && part.joints.every((joint) => kickingJoints.includes(joint));
    const drawnPart = { ...part, thinness: thinness * (part.thinness ?? 1) };
    drawPart(context, camera, drawnPart, isKickingLeg ? kickingColour : colour, solidity);
  }
}

// ---- the ball and the path of the foot

const DOUBTFUL_OPACITY = 0.3; // of a ball that jumps off its own path

export interface BallToDraw {
  readonly position: Place;
  readonly radius: number; // metres
  readonly colour: string;
  readonly isDoubtful: boolean;
  readonly isFitted: boolean; // worked out from its flight, not measured
}
const FITTED_DASH = [6, 5]; // pixels of the picture

// Draws a ball of its true size, never smaller than `smallestPixels`, with its shadow. Over the video
// it is a ring, so that the real ball can be seen in it; one that was not measured is always hollow, and there dashed.
export function drawBall(
  context: CanvasRenderingContext2D,
  camera: Camera,
  ball: BallToDraw,
  solidity: number,
  smallestPixels: number,
): void {
  const { position, radius, colour, isDoubtful, isFitted } = ball;
  if (depthOf(camera, position) < NEAREST_DEPTH) return;
  const centre = toPicture(camera, position);
  if (!centre) return;
  const size = Math.max(smallestPixels, radius * pixelsPerMetre(camera, position));
  drawBallShadow(context, camera, position, size, solidity);
  context.globalAlpha = isDoubtful ? DOUBTFUL_OPACITY : 1;
  context.beginPath();
  context.arc(...centre, size, 0, FULL_TURN);
  context.setLineDash(isFitted && solidity === 0 ? FITTED_DASH : []);
  context.lineWidth = OUTLINE_PIXELS * 2;
  context.strokeStyle = OUTLINE_COLOUR;
  context.stroke();
  if (solidity === 0 || isFitted) {
    context.lineWidth = OUTLINE_PIXELS;
    context.strokeStyle = colour;
    context.stroke();
  } else {
    context.fillStyle = roundShade(context, centre, centre, size, colour, 1);
    context.fill();
  }
  context.setLineDash([]);
  context.globalAlpha = 1;
}

// Draws the ball's shadow, straight below it on the grass.
function drawBallShadow(
  context: CanvasRenderingContext2D, camera: Camera, position: Place, size: number, solidity: number,
): void {
  const SHADOW_OPACITY = 0.45;
  const FLATNESS = 0.4; // how much lower than wide a round shadow looks from a usual height
  const ground = toPicture(camera, [position[0], position[1], 0]);
  if (!ground || solidity === 0) return;
  context.globalAlpha = SHADOW_OPACITY * solidity;
  context.fillStyle = SHADOW_COLOUR;
  context.beginPath();
  context.ellipse(...ground, size, size * FLATNESS, 0, 0, FULL_TURN);
  context.fill();
  context.globalAlpha = 1;
}

export interface BallTrack {
  readonly ways: readonly { readonly kind: BallKind; readonly points: readonly Place[] }[];
  readonly doubtfulPoints: readonly Place[];
  readonly colour: string;
}

// Draws the measured points of the ball, joined by a thin line, dashed where it was not measured; doubtful points faint and not joined.
export function drawBallTrack(
  context: CanvasRenderingContext2D, camera: Camera, { ways, doubtfulPoints, colour }: BallTrack,
): void {
  const { lineMetres, opacity } = THEME.ballTrack;
  context.globalAlpha = opacity;
  for (const { kind, points } of ways) {
    context.setLineDash(kind === 'fitted' ? FITTED_DASH : []);
    strokePieces(context, points, camera, colour, lineMetres);
  }
  context.setLineDash([]);
  context.fillStyle = colour;
  for (const { kind, points } of ways) if (kind === 'measured') drawDots(context, camera, points);
  context.globalAlpha = opacity * DOUBTFUL_OPACITY;
  drawDots(context, camera, doubtfulPoints);
  context.globalAlpha = 1;
}

// Draws a dot at every point, in the present colour.
function drawDots(
  context: CanvasRenderingContext2D, camera: Camera, points: readonly Place[],
): void {
  const { dotMetres, smallestDot } = THEME.ballTrack;
  if (!dotMetres) return;
  for (const point of points) {
    const centre = depthOf(camera, point) > NEAREST_DEPTH && toPicture(camera, point);
    if (!centre) continue;
    const radius = Math.max(smallestDot, dotMetres * pixelsPerMetre(camera, point));
    context.beginPath();
    context.arc(...centre, radius, 0, FULL_TURN);
    context.fill();
  }
}

// The foot at one instant of its path.
export interface FootPathPoint {
  readonly position: Joint;
  readonly colour: string;
  readonly isPast: boolean;
}

// Draws the path of the foot: bright where it has been, faint ahead.
export function drawFootPath(
  context: CanvasRenderingContext2D, camera: Camera, path: readonly FootPathPoint[],
): void {
  const PATH_METRES = 0.03;
  const PAST_OPACITY = 0.95;
  const AHEAD_OPACITY = 0.22;
  context.lineCap = 'round';
  for (let index = 1; index < path.length; index += 1) {
    const before = path[index - 1].position;
    const after = path[index].position;
    if (!before || !after) continue;
    context.globalAlpha = path[index].isPast ? PAST_OPACITY : AHEAD_OPACITY;
    strokePieces(context, [before, after], camera, path[index].colour, PATH_METRES);
  }
  context.globalAlpha = 1;
}
