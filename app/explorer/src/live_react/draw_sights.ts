// Draws lines of sight in 3D: one colour and one number for each camera. A view that was not used is dashed and grey.
import { line } from '../geometry.js';
import type { SightLine } from '../live/ball_sights.js';
import type { CanvasPoint, ToCanvas } from '../live/pitch_3d.js';
import { mix, range } from '../live/pitch_3d.js';
import { present } from '../show/type_helpers.js';
import type { Sheet } from './canvas_tools.js';
import { rootFontSize } from './canvas_tools.js';
import { DARK } from './page_kit.js';

export const SIGHT_COLOURS = ['#39c2f2', '#ffb52e', '#6ff0a4', '#c9a4ff', '#ff8a7a', '#f2f2f2'] as const;
const UNUSED = '#a9a3b8';
const NEAREST_STEPS = 60;
const NAME_ROOM = [74, 30] as const; // CSS pixels between two names, across and down
const WORDS_ROOM = [29, 7.5] as const; // rem: the corner where the words of the stage stand (StageWords.tsx)
const FARTHEST = 30; // metres from the point that a line is drawn
export const sightColour = (shot: number, shots: readonly number[]) => present(SIGHT_COLOURS[Math.max(0, shots.indexOf(shot)) % SIGHT_COLOURS.length]);

// Returns the shots in the order that their colours go by.
export const shotsOfSights = (sights: readonly SightLine[]) => [...new Set(sights.map(({ shot }) => shot))];

export function drawSights(sheet: Sheet, toCanvas: ToCanvas, sights: readonly SightLine[], width: number, shots: readonly number[] = shotsOfSights(sights)): void {
  const { drawing } = sheet;
  const ends = new Map<number, CanvasPoint>(); // where the name of each camera stands on its first line
  for (const { shot, from, to, isUsed } of sights) {
    const length = Math.hypot(from[0] - to[0], from[1] - to[1], from[2] - to[2]);
    const points: CanvasPoint[] = [];
    for (const step of range(0, NEAREST_STEPS)) { // outwards, until it is behind the eye
      const point = toCanvas(mix(to, from, Math.min(1, step * FARTHEST / NEAREST_STEPS / length)));
      if (!point) break;
      points.push(point);
    }
    drawing.setLineDash(isUsed ? [] : [6, 7]);
    line(drawing, points, isUsed ? sightColour(shot, shots) : UNUSED, isUsed ? width : 2);
    const isClear = ([across, down]: CanvasPoint) => [...ends.values()].every((other) => Math.abs(other[0] - across) > NAME_ROOM[0] || Math.abs(other[1] - down) > NAME_ROOM[1]);
    const rem = rootFontSize();
    const isUnderWords = ([across, down]: CanvasPoint) => across < WORDS_ROOM[0] * rem && down < WORDS_ROOM[1] * rem;
    const last = points.findLast((point) => !isUnderWords(point) && point[0] > 40 && point[0] < sheet.width - 40 && point[1] > 60 && point[1] < sheet.height - 24 && isClear(point));
    if (last && !ends.has(shot)) ends.set(shot, last);
  }
  drawing.setLineDash([]);
  for (const [shot, end] of ends) nameSight(drawing, `Shot ${shot + 1}`, end, sights.some((sight) => sight.shot === shot && sight.isUsed) ? sightColour(shot, shots) : UNUSED);
}
function nameSight(drawing: CanvasRenderingContext2D, words: string, [across, down]: CanvasPoint, colour: string): void {
  const size = 1.2 * rootFontSize();
  drawing.font = `700 ${size}px system-ui, sans-serif`;
  drawing.textAlign = 'center';
  drawing.textBaseline = 'middle';
  const width = drawing.measureText(words).width + size;
  drawing.fillStyle = colour;
  drawing.fillRect(across - width / 2, down - 0.8 * size, width, 1.6 * size);
  drawing.fillStyle = DARK;
  drawing.fillText(words, across, down + 1);
}
