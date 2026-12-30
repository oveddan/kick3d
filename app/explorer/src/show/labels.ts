// The labels on the stage: always the same size on the screen, and never one on top of another.
import {
  doOverlap, glidingBox, placeOfDistance, placeOfName, placeOfSpeed,
} from './name_places.js';
import type { Bar, Box, PlayerBox } from './name_places.js';
import type { NumberList, Pixel } from './space.js';
import { THEME } from './theme.js';

// A label, with its points in metres as the world has them, or in pixels of the canvas as it is drawn.
export type Label<Point extends NumberList> = NameLabel<Point> | ReadingLabel<Point>
  | DistanceLabel<Point>;

interface LabelBasis<Point extends NumberList> {
  readonly point: Point;
  readonly text: string;
  readonly side: -1 | 0 | 1; // of the point: to the left, above it, to the right
}

// The name of a player over his head.
export interface NameLabel<Point extends NumberList> extends LabelBasis<Point> {
  readonly tone: 'name';
  readonly id: string; // of the player
  readonly colour: string;
  readonly sighting: number; // how surely this view sees him, from 0 to 1
  readonly isMain: boolean; // his name is always shown
  readonly isScorer: boolean;
  readonly ends?: undefined;
}

// A speed that goes along with the foot or the ball.
export interface ReadingLabel<Point extends NumberList> extends LabelBasis<Point> {
  readonly tone: 'kick' | 'ball' | 'untrusted';
  readonly isQuiet: boolean; // a little smaller, in a whole move
  readonly ownBody?: string; // the id of the player whose foot it is at: it may cover him
  readonly ends?: undefined;
}

// The distance between two players.
export interface DistanceLabel<Point extends NumberList> extends LabelBasis<Point> {
  readonly tone: 'ball';
  readonly isQuiet: boolean;
  readonly ends: readonly [Point, Point];
  readonly pair: readonly [string, string]; // their ids
  readonly ownBody?: undefined;
}

type CanvasLabel = Label<Pixel>;
type CanvasName = NameLabel<Pixel>;
interface Size {
  readonly width: number;
  readonly height: number;
}

const GAP_REMS = { name: 1, speed: 1.6 }; // between a point and its label
const LARGE_REMS = 1.15; // the size of the text of a speed
const QUIET_REMS = 0.95; // the same in a whole move, where the players are small
const BAR_REMS = 0.12; // the thickness of the bar between two players
const FAINT = 0.7; // the opacity of the other names while one player is chosen
const HEIGHT_IN_TEXT_SIZES = 1.55;
const MOST_MOVES = 8; // times a label is moved up to get clear of the others
const COLOURS = {
  kick: THEME.footColour, ball: '#ffffff', name: '#e9edf3', untrusted: '#a3acbb', onColour: '#1b1e20',
};

// Returns the box of a label: beside its point (side -1 or 1) or above it (0), and on the canvas.
function boxOf(
  { point: [across, down], side }: { readonly point: Pixel; readonly side: number },
  { width, height }: Size,
  canvasWidth: number,
  gap: number,
): Box {
  const besideLeft = side < 0 ? across - gap - width : across + gap;
  const wantedLeft = side === 0 ? across - width / 2 : besideLeft;
  return {
    left: Math.min(canvasWidth - width, Math.max(0, wantedLeft)),
    top: down - height / 2 - (side === 0 ? gap : 0),
    width,
    height,
  };
}

// Returns the box moved up until it is clear of the ones already placed.
function clearOf(box: Box, placed: readonly Box[]): Box {
  let moved = box;
  for (let move = 0; move < MOST_MOVES; move += 1) {
    if (!placed.some((other) => doOverlap(moved, other))) return moved;
    moved = { ...moved, top: moved.top - moved.height };
  }
  return moved;
}

// Draws the dark box behind a label.
function drawBackground(context: CanvasRenderingContext2D, box: Box, colour: string): void {
  context.fillStyle = colour;
  context.beginPath();
  context.roundRect(box.left, box.top, box.width, box.height, box.height * THEME.labels.corner);
  context.fill();
}

// Draws a line from a player's name down to him, where the name had to move up.
function drawLeader(
  context: CanvasRenderingContext2D, box: Box, { colour, point: [across, down] }: CanvasName,
): void {
  const WIDTH = 0.06; // of the height of the name's plate
  const bottom = box.top + box.height;
  const isOver = across >= box.left && across <= box.left + box.width;
  if (!isOver || down - bottom <= box.height) return;
  context.fillStyle = colour;
  context.fillRect(across, bottom, box.height * WIDTH, down - bottom - box.height / 2);
}

// Draws the bar between two players whose distance is written beside it, with a tick at each of them.
function drawBar(
  context: CanvasRenderingContext2D, { start, end, at, tick }: Bar, thickness: number,
): void {
  context.strokeStyle = COLOURS.ball;
  context.lineWidth = thickness;
  context.beginPath();
  context.moveTo(start, at + tick);
  context.lineTo(start, at);
  context.lineTo(end, at);
  context.lineTo(end, at + tick);
  context.stroke();
}

// Draws the plate behind a player's name, with his colour along its foot; the scorer's is all colour.
function drawNamePlate(
  context: CanvasRenderingContext2D, box: Box, { colour, isScorer }: CanvasName,
): void {
  if (isScorer) {
    drawBackground(context, box, colour);
    return;
  }
  const FOOT = 0.1; // of the plate's height
  if (THEME.labels.namePlate) drawBackground(context, box, THEME.labels.namePlate);
  context.fillStyle = colour;
  context.fillRect(box.left, box.top + box.height * (1 - FOOT), box.width, box.height * FOOT);
}

// Returns the colour of the letters of a name on its plate.
const nameColourOf = ({ isScorer }: CanvasName) => (isScorer ? COLOURS.onColour : COLOURS.name);

// Returns the opacity of a label.
function opacityOf(label: CanvasLabel, chosenPlayer: string): number {
  if (label.tone !== 'name') return 1;
  const { id, sighting } = label;
  return sighting * THEME.labels.nameOpacity * (chosenPlayer && id !== chosenPlayer ? FAINT : 1);
}

// Returns the text of a label as it is written, and its size on the canvas.
function textOf(label: CanvasLabel, unit: number): { text: string; textSize: number } {
  const { text } = label;
  if (label.tone !== 'name') {
    return { text, textSize: (label.isQuiet ? QUIET_REMS : LARGE_REMS) * unit };
  }
  return {
    text: THEME.labels.isUppercase ? text.toUpperCase() : text,
    textSize: THEME.labels.nameRems * unit,
  };
}

// Where a label goes.
interface LabelPlace {
  readonly box: Box;
  readonly shownBox?: Box; // where it is drawn, while it is still on its way there
  readonly bar?: Bar; // of a distance
}

// Returns where a label goes, or null for one that is left out. `placed` are the labels that have their
// place already, `bodies` the boxes of the players.
function placeOf(label: CanvasLabel, size: Size, { gap, room, bodies, placed }: {
  gap: number; room: Size; bodies: readonly PlayerBox[]; placed: readonly Box[];
}): LabelPlace | null {
  if (label.ends && THEME.labels.hasNamePlates) {
    const pair = bodies.filter(({ id }) => label.pair.includes(id));
    return placeOfDistance({ ends: label.ends, pair, size, obstacles: [...bodies, ...placed] });
  }
  const usual = boxOf(label, size, room.width, gap);
  if (label.tone !== 'name' || !THEME.labels.hasNamePlates) {
    const ownBody = label.tone === 'name' ? undefined : label.ownBody;
    const others = [...bodies.filter(({ id }) => id !== ownBody), ...placed];
    const otherSide = boxOf({ ...label, side: -label.side }, size, room.width, gap);
    if (!THEME.labels.hasNamePlates) return { box: clearOf(usual, others) };
    return { box: placeOfSpeed({ usual, mirrored: otherSide, obstacles: others }) };
  }
  const { point, id } = label;
  const body = bodies.find((other) => other.id === id);
  const others = bodies.filter((other) => other !== body);
  const place = placeOfName({ usual, point, body, id, others, labels: placed, room });
  return { box: place, shownBox: glidingBox(place, usual, id) };
}

// Draws the labels; they keep clear of the `bodies` of the players, but for the one whose foot a label is
// at. Returns the boxes of the names.
export function drawLabels(
  context: CanvasRenderingContext2D,
  labels: readonly CanvasLabel[],
  { chosenPlayer = '', bodies = [] }: {
    readonly chosenPlayer?: string; readonly bodies?: readonly PlayerBox[];
  } = {},
): PlayerBox[] {
  const { weight, family, background, hasNamePlates } = THEME.labels;
  const pixelsPerRem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  const unit = pixelsPerRem * devicePixelRatio;
  const placed: Box[] = [];
  const names: PlayerBox[] = [];
  context.save();
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.textBaseline = 'middle';
  context.textAlign = 'left';
  const drawn = labels.flatMap((label) => {
    const isName = label.tone === 'name';
    const { text, textSize } = textOf(label, unit);
    context.font = `${weight} ${textSize}px ${family}`;
    const size = {
      width: context.measureText(text).width + textSize,
      height: textSize * HEIGHT_IN_TEXT_SIZES,
    };
    const gap = (isName ? GAP_REMS.name : GAP_REMS.speed) * unit;
    const place = placeOf(label, size, { gap, room: context.canvas, bodies, placed });
    if (!place) return [];
    placed.push(place.box);
    if (label.tone === 'name') names.push({ ...place.box, id: label.id });
    const box = place.shownBox ?? place.box;
    return [{ label, box, bar: place.bar, text, textSize }];
  });
  for (const { bar } of drawn) if (bar) drawBar(context, bar, unit * BAR_REMS);
  for (const { label, box } of drawn) {
    context.globalAlpha = opacityOf(label, chosenPlayer);
    if (label.tone === 'name' && hasNamePlates) drawLeader(context, box, label);
  }
  for (const { label, box, text, textSize } of drawn) {
    context.globalAlpha = opacityOf(label, chosenPlayer);
    context.font = `${weight} ${textSize}px ${family}`;
    if (label.tone !== 'name') {
      drawBackground(context, box, background);
      context.fillStyle = COLOURS[label.tone];
    } else if (hasNamePlates) {
      drawNamePlate(context, box, label);
      context.fillStyle = nameColourOf(label);
    } else {
      context.fillStyle = label.colour;
    }
    context.fillText(text, box.left + textSize / 2, box.top + box.height / 2);
  }
  context.restore();
  return names;
}
