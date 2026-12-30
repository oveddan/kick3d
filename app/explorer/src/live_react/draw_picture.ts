// Draws on a held picture of the video: the pitch as the solved camera sees it, the joints, the ball.
import type { Bone } from '../geometry.js';
import { line, projectIn, skeleton } from '../geometry.js';
import { ballSeen } from '../live/ball_path.js';
import type { Box, Marking, PictureJoints } from '../live/live_events.js';
import { middleOf, spanOf } from '../live/pitch_3d.js';
import { markSize } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import { COCO_BONES } from '../live/run_model.js';
import type { PictureOf } from '../live/stage_choice.js';
import type { Camera, Pixel } from '../show/space.js';
import type { Sheet } from './canvas_tools.js';
import { jointsInBody } from '../live/joints_in_body.js';
import { bonesFor, drawDisc, drawRing, nameInset, rootFontSize, thickLine, withoutFace } from './canvas_tools.js';
import type { PageKit } from './page_kit.js';
import { DARK } from './page_kit.js';
import { HD } from './page_kit.js';

const MARKING_COLOUR = '#ff7a1a';
export interface HeldPicture {
  readonly of: PictureOf;
  readonly shot: number;
  readonly frame: number;
  readonly isLinesOnly?: boolean; // what was found in it, without the pitch
  readonly shownFor: number; // seconds: the pitch lines draw themselves as they arrive
}
// Returns where the pixels of a picture of this size are on the sheet.
export const toSheet = ({ width, height }: Sheet, size: readonly [number, number]) => (point: Pixel | null): Pixel | null => (
  point && [(point[0] + 0.5) * width / size[0], (point[1] + 0.5) * height / size[1]]
);
// Returns the bones between the joints of the 3D body that the run is sure of.
export function sureBones({ body }: Run): readonly Bone[] {
  const doubtful = new Set(body?.doubtful.map((name) => body.names.indexOf(name)));
  return COCO_BONES.filter(([from, to]) => !doubtful.has(from) && !doubtful.has(to));
}

export function drawHeldPicture(sheet: Sheet, run: Run, held: HeldPicture, video: HTMLVideoElement, kit: PageKit): void {
  const { of, shot, frame } = held;
  const { drawing, width } = sheet;
  const camera = run.cameras.get(shot);
  const numbers = camera?.numbers ?? null;
  const size = camera?.event.camera?.size ?? markSize(run);
  const isAtCamera = numbers !== null && camera?.event.frame === frame;
  const hasFound = (of === 'camera' || of === 'missed') && markingsIn(run, shot, frame) !== null;
  const isAlone = of === 'missed' || held.isLinesOnly === true || held.shownFor < LINES_ALONE; // the pitch comes over them after that
  if (hasFound) drawMarkings(sheet, run, shot, frame, isAlone);
  if (isAtCamera && !(hasFound && isAlone) && !held.isLinesOnly && of === 'camera') drawPitchLines(sheet, numbers, size, held.shownFor - (hasFound ? LINES_ALONE : 0), kit);
  const joints = of === 'joints' ? run.joints.get(shot)?.[frame] : null;
  const crop = run.crops.get(shot); // with one he is drawn enlarged, and small he would only be covered up
  if (joints && !crop) skeleton(drawing, joints.map(toSheet(sheet, markSize(run))), bonesFor(joints, kit), kit.colours.joints, thickLine(width / 180));
  const ball = of === 'ball' ? ballSeen(run.ball, shot, frame, numbers) : null;
  if (ball) drawRing(drawing, toSheet(sheet, HD)(ball.centre), ball.radius * width / HD[0], thickLine(width / 550));
  if (joints && crop) drawCloseUp(sheet, run, { title: jointsInBody(run, shot)?.isUsed === false ? 'Enlarged' : 'The kicker, enlarged', crop, joints, video, kit });
}

const LINES_ALONE = 1.2; // seconds that the markings are shown before the pitch comes over them, in a run that is live
// Returns the markings that were found in this very picture.
function markingsIn(run: Run, shot: number, frame: number): readonly Marking[] | null {
  const event = run.cameras.get(shot)?.event;
  return event?.markings?.length && (event.markings_frame ?? event.frame) === frame ? event.markings : null;
}
// Draws them for the solved pitch to lie over, with their names while nothing does.
function drawMarkings(sheet: Sheet, run: Run, shot: number, frame: number, areNamed: boolean): void {
  const place = toSheet(sheet, markSize(run));
  const markings = (markingsIn(run, shot, frame) ?? []).map(({ name, points }) => ({ name, placed: points.map(place).filter((point) => point !== null) }));
  for (const { placed } of markings) {
    line(sheet.drawing, placed, MARKING_COLOUR, 9);
    if (placed[0] && placed.length === 1) drawDisc(sheet.drawing, placed[0], 7, MARKING_COLOUR);
  }
  if (areNamed) nameMarkings(sheet, markings);
}
// Writes each name once, inside the picture, and leaves out one that would stand on another. The longest lines go first.
function nameMarkings({ drawing, width }: Sheet, markings: readonly { readonly name: string; readonly placed: readonly Pixel[] }[]): void {
  const size = 1.1 * rootFontSize();
  drawing.font = `600 ${size}px system-ui, sans-serif`;
  drawing.textAlign = 'left';
  drawing.textBaseline = 'bottom';
  drawing.lineWidth = 4;
  drawing.strokeStyle = DARK;
  drawing.fillStyle = '#fff';
  const taken: { readonly name: string; readonly left: number; readonly right: number; readonly bottom: number }[] = [];
  for (const { name, placed } of [...markings].sort((first, second) => second.placed.length - first.placed.length)) {
    const middle = placed[placed.length >> 1];
    if (!middle) continue;
    const long = drawing.measureText(name).width;
    const left = Math.max(6, Math.min(middle[0] + 6, width - long - 6));
    const bottom = middle[1] - 6;
    if (taken.some((other) => other.name === name || (left < other.right + 6 && left + long > other.left - 6 && Math.abs(bottom - other.bottom) < size * 1.2))) continue;
    taken.push({ name, left, right: left + long, bottom });
    drawing.strokeText(name, left, bottom);
    drawing.fillText(name, left, bottom);
  }
}
function drawPitchLines(sheet: Sheet, numbers: Camera, size: readonly [number, number], shownFor: number, { pitch, colours, isCalm }: PageKit): void {
  const shownPart = isCalm ? 1 : Math.min(1, shownFor / 1.1);
  const place = toSheet(sheet, size);
  const unit = sheet.width / 1000;
  for (const [lineColour, lineWidth] of [[`${DARK}99`, 2 * thickLine(3 * unit)], [colours.pitch, thickLine(3 * unit)]] as const) {
    for (const pitchLine of pitch) {
      const drawnPart = pitchLine.slice(0, Math.max(2, Math.ceil(pitchLine.length * shownPart)));
      line(sheet.drawing, drawnPart.map((point) => place(projectIn(numbers, point, size))), lineColour, lineWidth);
    }
  }
}
function drawBox({ drawing, width, height }: Sheet, [left, top, right, bottom]: Box, [videoWidth, videoHeight]: readonly [number, number]): void {
  drawing.strokeStyle = '#fff';
  drawing.lineWidth = thickLine(width / 400);
  drawing.strokeRect(left * width / videoWidth, top * height / videoHeight, (right - left) * width / videoWidth, (bottom - top) * height / videoHeight);
}

interface CloseUp {
  readonly title: string;
  readonly crop: Box;
  readonly joints: PictureJoints;
  readonly video: HTMLVideoElement;
  readonly kit: PageKit;
}
// Returns the square round the kicker, inside the crop.
function closeUpBox(crop: Box, joints: PictureJoints): Box {
  const seen = joints.filter((joint) => joint !== null);
  const across = seen.map((joint) => joint[0]);
  const down = seen.map((joint) => joint[1]);
  const half = Math.max(spanOf(across), spanOf(down)) * 0.75;
  return [
    Math.max(crop[0], middleOf(across) - half), Math.max(crop[1], middleOf(down) - half),
    Math.min(crop[2], middleOf(across) + half), Math.min(crop[3], middleOf(down) + half),
  ];
}
// Draws the kicker enlarged in the corner away from him, with the same joints.
function drawCloseUp(sheet: Sheet, run: Run, { title, crop, joints, video, kit }: CloseUp): void {
  const { drawing } = sheet;
  const [width, height] = markSize(run);
  const box = closeUpBox(crop, joints);
  const [left, top, right, bottom] = box;
  const edge = sheet.height * 0.62;
  const scale = Math.min(edge / (right - left), edge / (bottom - top));
  const insetWidth = (right - left) * scale;
  const insetHeight = (bottom - top) * scale;
  const insetLeft = (left + right) / 2 > width / 2 ? sheet.width * 0.012 : sheet.width * 0.988 - insetWidth;
  const insetTop = sheet.height * 0.98 - insetHeight;
  drawBox(sheet, box, [width, height]);
  drawing.save();
  drawing.beginPath();
  drawing.rect(insetLeft, insetTop, insetWidth, insetHeight);
  drawing.clip();
  drawing.imageSmoothingQuality = 'high';
  const perPixel = video.videoWidth / width;
  drawing.drawImage(video, left * perPixel, top * perPixel, (right - left) * perPixel, (bottom - top) * perPixel, insetLeft, insetTop, insetWidth, insetHeight);
  const toInset = (point: Pixel | null): Pixel | null => point && [insetLeft + (point[0] + 0.5 - left) * scale, insetTop + (point[1] + 0.5 - top) * scale];
  const inInset = joints.map(toInset);
  skeleton(drawing, joints.length >= 17 ? withoutFace(inInset) : inInset, bonesFor(joints, kit), kit.colours.joints, Math.max(5, edge / 50));
  drawing.restore();
  drawing.strokeStyle = '#fff';
  drawing.lineWidth = 2.5;
  drawing.strokeRect(insetLeft, insetTop, insetWidth, insetHeight);
  nameInset(drawing, title, insetLeft, insetTop);
}
