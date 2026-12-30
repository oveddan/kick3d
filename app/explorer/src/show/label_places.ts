// Finds places for the labels of the chart, where they cover neither one another nor, if it can be
// helped, a curve. A text is measured in the font it is really drawn in.
import { mix } from './interpolation.js';
import { drawingOn, element } from './page_parts.js';
import type { Pixel } from './space.js';

// A box on the chart, in its pixels.
export interface LabelBox {
  readonly left: number;
  readonly right: number;
  readonly top: number;
  readonly bottom: number;
}
// On which side of its point a label is wanted: to the left, on either side, to the right.
export type Side = -1 | 0 | 1;

// Where a label may go, in text heights from its point.
const SPOTS: readonly (readonly [across: number, up: number])[] = [
  [0.6, 0.5], [-0.6, 0.5], [0, 1.1], [0.8, 0], [-0.8, 0], [0.6, -0.6], [-0.6, -0.6], [0, -1.1],
  [0.8, -0.3], [-0.8, -0.3], [0.8, -1], [-0.8, -1], [0.8, 1], [-0.8, 1],
  [1, 1.5], [-1, 1.5], [0, 2.2], [1.6, 0], [-1.6, 0], [1, -1.5], [-1, -1.5],
  [1.2, -1.7], [-1.2, -1.7],
  [1.9, -2.35], [-1.9, -2.35],
];
const PADDING = 0.3; // text heights on either side of a text
const HALF_HEIGHT = 0.62; // of a label's box, in text heights
const MARK_REACH = 0.3; // text heights round the middle of a mark
const COST_OF_INK = 6; // for every point of a curve under a label, against 1 for a lesser spot
const COST_OF_MIDDLE = 12; // above or below, where a side was asked for
const COST_OF_WRONG_SIDE = 16;

// Returns what a spot costs for lying on another side of the point than the wanted one.
const costOfSide = (across: number, side: Side) => (
  side === 0 || Math.sign(across) === side ? 0 : across === 0 ? COST_OF_MIDDLE : COST_OF_WRONG_SIDE
);

// Returns the points of a curve with more in between, so that no stretch of its line goes unnoticed.
export function closerPoints(points: readonly Pixel[], spacing: number): Pixel[] {
  return points.flatMap((point, index) => {
    const next = points.at(index + 1);
    if (!next) return [point];
    const steps = Math.max(1, Math.ceil(Math.hypot(next[0] - point[0], next[1] - point[1]) / spacing));
    return Array.from({ length: steps }, (_, step) => mix(point, next, step / steps));
  });
}

// Whether two boxes cover each other in part.
const doOverlap = (first: LabelBox, second: LabelBox) => (
  first.left < second.right && second.left < first.right
  && first.top < second.bottom && second.top < first.bottom
);

const BELOW = 0.3; // text heights a label may reach below the plot, over the row of the seconds

export class LabelPlaces {
  readonly #taken: LabelBox[] = [];
  readonly inked: readonly Pixel[];
  readonly limits: LabelBox;
  readonly size: number;
  readonly context: CanvasRenderingContext2D;

  // `inked` are the points of all curves, `limits` the box the labels stay in, `size` a text's height
  // and `font` the one it is drawn in, as a canvas wants it.
  constructor({ inked, limits, size, font }: {
    inked: readonly Pixel[]; limits: LabelBox; size: number; font: string;
  }) {
    this.inked = inked;
    this.limits = limits;
    this.size = size;
    this.context = drawingOn(element('canvas'));
    this.context.font = font;
  }

  // Keeps the labels off a point that has a mark of its own.
  keepClear([x, y]: Pixel): void {
    const reach = MARK_REACH * this.size;
    this.#taken.push({ left: x - reach, right: x + reach, top: y - reach, bottom: y + reach });
  }

  // Keeps the labels out of a box.
  block(box: LabelBox): void {
    this.#taken.push(box);
  }

  // Returns the width of a text in pixels.
  widthOf(text: string): number {
    return this.context.measureText(text).width;
  }

  // Returns the box for a text near a point, preferably on `side` of it; null where there is no room.
  find(text: string, [x, y]: Pixel, side: Side = 0): LabelBox | null {
    const { size } = this;
    const width = this.widthOf(text) + 2 * PADDING * size;
    const spots = SPOTS.map(([across, up], rank) => {
      const centre = x + across * size + (Math.sign(across) * width) / 2;
      const middle = y - up * size;
      const box = {
        left: centre - width / 2, right: centre + width / 2,
        top: middle - HALF_HEIGHT * size, bottom: middle + HALF_HEIGHT * size,
      };
      const cost = rank + this.#inkUnder(box) * COST_OF_INK + costOfSide(across, side);
      return { box, cost };
    }).filter(({ box }) => this.#isFree(box));
    spots.sort((first, second) => first.cost - second.cost);
    if (!spots.length) return null;
    this.#taken.push(spots[0].box);
    return spots[0].box;
  }

  #inkUnder({ left, right, top, bottom }: LabelBox): number {
    return this.inked.filter(([x, y]) => x > left && x < right && y > top && y < bottom).length;
  }

  #isFree(box: LabelBox): boolean {
    const { left, right, top, bottom } = this.limits;
    const lowest = bottom + BELOW * this.size;
    const isInside = box.left >= left && box.right <= right && box.top >= top && box.bottom <= lowest;
    return isInside && !this.#taken.some((other) => doOverlap(box, other));
  }
}
