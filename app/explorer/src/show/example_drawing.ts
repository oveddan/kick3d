// Draws one picture of a comparison, enlarged round the man: the joints a single model found in it, those
// of the body from several cameras, and the marks made by hand. Nothing here remembers anything.
import type { PictureExample, PictureJoints, PicturePoint } from './scene_model.js';

// Sizes are in the page's pixels, whatever the enlargement: they are to be read over a video call.
export const COLOUR = { onePicture: '#ff9330', severalViews: '#43d0ff', mark: '#ffffff' };
const EDGE_COLOUR = '#0b0d0e';
const EDGE_WIDTH = 4; // of the dark line round everything, on both sides together
const LINE_WIDTH = { onePicture: 9, severalViews: 5 }; // the wider one shows on both sides of the other
const RING = { radius: 21, width: 5 };
const CROSS = { arm: 12, width: 5 };
const LABEL = { font: '700 21px "Barlow Condensed", "Arial Narrow", "Helvetica Neue", Arial, sans-serif', height: 30, padding: 8 };
const MAN_SHARE = 0.72; // of the drawing's height or width, at most, that the joints take up

const LIMBS: readonly (readonly [from: string, to: string])[] = [
  ['left_shoulder', 'right_shoulder'], ['left_hip', 'right_hip'],
  ...['left', 'right'].flatMap((side): [string, string][] => [
    [`${side}_shoulder`, `${side}_elbow`], [`${side}_elbow`, `${side}_wrist`],
    [`${side}_shoulder`, `${side}_hip`], [`${side}_hip`, `${side}_knee`], [`${side}_knee`, `${side}_ankle`],
  ]),
];

interface Size { readonly width: number; readonly height: number }
type ToPage = (point: PicturePoint) => PicturePoint;

// Returns the part of the video's picture to show: all the joints in the middle, in the drawing's shape.
function partToShow(example: PictureExample, drawing: Size): Size & PicturePoint {
  const points = [example.onePicture.joints, example.severalViews.joints, example.handMarks]
    .flatMap((joints) => [...joints.values()]);
  const across = points.map(({ x }) => x);
  const down = points.map(({ y }) => y);
  const [left, right] = [Math.min(...across), Math.max(...across)];
  const [top, bottom] = [Math.min(...down), Math.max(...down)];
  const shape = drawing.width / drawing.height;
  const height = Math.max(bottom - top, (right - left) / shape) / MAN_SHARE;
  const width = height * shape;
  return { x: (left + right - width) / 2, y: (top + bottom - height) / 2, width, height };
}

// Draws a path twice: dark and a little wider, then in its colour.
function strokeWithEdge(
  context: CanvasRenderingContext2D, path: Path2D, { colour, width }: { colour: string; width: number },
): void {
  context.lineCap = 'round';
  context.lineJoin = 'round';
  context.strokeStyle = EDGE_COLOUR;
  context.lineWidth = width + EDGE_WIDTH;
  context.stroke(path);
  context.strokeStyle = colour;
  context.lineWidth = width;
  context.stroke(path);
}

// Draws the arms, the legs and the trunk, as far as their joints are known.
function drawBody(
  context: CanvasRenderingContext2D, joints: PictureJoints, toPage: ToPage,
  look: { colour: string; width: number },
): void {
  const path = new Path2D();
  for (const [from, to] of LIMBS) {
    const [start, end] = [joints.get(from), joints.get(to)];
    if (!start || !end) continue;
    path.moveTo(toPage(start).x, toPage(start).y);
    path.lineTo(toPage(end).x, toPage(end).y);
  }
  strokeWithEdge(context, path, look);
}

// Draws a mark made by hand.
function drawCross(context: CanvasRenderingContext2D, { x, y }: PicturePoint): void {
  const { arm, width } = CROSS;
  const path = new Path2D(`M${x - arm} ${y - arm}L${x + arm} ${y + arm}M${x - arm} ${y + arm}L${x + arm} ${y - arm}`);
  strokeWithEdge(context, path, { colour: COLOUR.mark, width });
}

// Writes a label beside a ring, on the side where there is room for it.
function drawLabel(
  context: CanvasRenderingContext2D, text: string, { x, y }: PicturePoint, drawing: Size,
): void {
  const { font, height, padding } = LABEL;
  context.font = font;
  const width = context.measureText(text).width + 2 * padding;
  const distance = RING.radius + 8;
  const left = x + distance + width < drawing.width ? x + distance : x - distance - width;
  context.fillStyle = EDGE_COLOUR;
  context.fillRect(left, y - height / 2, width, height);
  context.fillStyle = COLOUR.onePicture;
  context.textBaseline = 'middle';
  context.fillText(text, left + padding, y + 1);
}

// Rings a joint the single model put in the wrong place, with a dashed line to where it is.
function drawWrongJoint(
  context: CanvasRenderingContext2D, found: PicturePoint, mark: PicturePoint, toPage: ToPage,
): void {
  const [centre, target] = [toPage(found), toPage(mark)];
  context.save();
  context.setLineDash([10, 14]);
  const way = new Path2D(`M${centre.x} ${centre.y}L${target.x} ${target.y}`);
  strokeWithEdge(context, way, { colour: COLOUR.mark, width: 3 });
  context.restore();
  const ring = new Path2D();
  ring.arc(centre.x, centre.y, RING.radius, 0, 2 * Math.PI);
  strokeWithEdge(context, ring, { colour: COLOUR.onePicture, width: RING.width });
}

// Draws an example on a canvas of this size in the page's pixels.
export function drawExample(
  context: CanvasRenderingContext2D, picture: CanvasImageSource, example: PictureExample, drawing: Size,
): void {
  const part = partToShow(example, drawing);
  const scale = drawing.width / part.width;
  // a joint at a whole number is in the middle of that pixel of the picture
  const toPage: ToPage = ({ x, y }) => ({ x: (x + 0.5 - part.x) * scale, y: (y + 0.5 - part.y) * scale });
  context.imageSmoothingQuality = 'high';
  context.fillStyle = EDGE_COLOUR;
  context.fillRect(0, 0, drawing.width, drawing.height);
  context.drawImage(picture, part.x, part.y, part.width, part.height, 0, 0, drawing.width, drawing.height);

  const { onePicture, severalViews, handMarks, wrongJoints } = example;
  drawBody(context, onePicture.joints, toPage, { colour: COLOUR.onePicture, width: LINE_WIDTH.onePicture });
  drawBody(context, severalViews.joints, toPage, { colour: COLOUR.severalViews, width: LINE_WIDTH.severalViews });
  const wrong = wrongJoints.flatMap((name) => {
    const [found, mark] = [onePicture.joints.get(name), handMarks.get(name)];
    return found && mark ? [{ name: name.replace('_', ' '), found, mark }] : [];
  });
  for (const { found, mark } of wrong) drawWrongJoint(context, found, mark, toPage);
  for (const mark of handMarks.values()) drawCross(context, toPage(mark));
  for (const { name, found, mark } of wrong) {
    const pixels = Math.round(Math.hypot(found.x - mark.x, found.y - mark.y));
    drawLabel(context, `\u201c${name}\u201d, ${pixels} px off`, toPage(found), drawing);
  }
}
