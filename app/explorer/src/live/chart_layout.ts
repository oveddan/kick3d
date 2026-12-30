// Where everything stands in the chart of "How it ran": along the time axis, and in which row of its lane. Lengths are in rem.
import type { Bar, HowItRan, Marker } from './how_it_ran.js';
import { shortName } from './workflow_link.js';
import type { Lane } from './how_words.js';

export const PLOT_WIDTH = 86;
const SHORTEST_BAR = 0.9;
const GAP = 0.25; // a label brings its own space
export const LABEL_SIZE = 1.5; // of the letters
export const SMALL_LABEL_SIZE = 1.2;
const LETTER_WIDTH = 0.44; // of the letters' size, for the condensed letters of the page
const NAME_SIZE = 1.35; // of a Workflow's name; its letters are wider than the others
const TAG_WIDTH = 2.1; // the number of a reason
const STRIPES_WIDTH = 2.6; // at the start of a bar whose start is not known

export interface PlacedBar {
  readonly bar: Bar;
  readonly left: number;
  readonly width: number;
  readonly row: number;
  readonly seconds: string;
  readonly labelAt: 'inside' | 'right' | 'left';
  readonly areNamesToTheLeft: boolean; // the Workflows under it end where the bar ends
}
export interface PlacedMarker { readonly marker: Marker; readonly left: number; readonly row: number; readonly isToTheLeft: boolean; readonly seconds: string }
export interface PlacedLane { readonly lane: Lane; readonly bars: readonly PlacedBar[]; readonly rows: number; readonly thinBars: readonly PlacedBar[]; readonly thinRows: number }
export interface ChartLayout {
  readonly lanes: readonly PlacedLane[];
  readonly markers: readonly PlacedMarker[];
  readonly markerRows: number;
  readonly ticks: readonly { readonly words: string; readonly left: number }[];
  readonly end: number; // where the run ends, or is now
}

// Returns the layout for a run at this moment of its own clock.
export function layOut({ bars, markers, end }: HowItRan, now: number): ChartLayout {
  const last = end ?? now;
  const longest = Math.max(last, ...bars.map((bar) => bar.end ?? now), 1);
  // while it runs, the axis grows in steps, so that the bars do not shrink all the time
  const span = end === null ? stepAbove(longest) : longest * 1.01;
  const toLeft = (time: number) => PLOT_WIDTH * time / span;
  const placed = bars.map((bar) => placeAlong(bar, toLeft, now));
  const placedMarkers = placeMarkers(markers, toLeft);
  return {
    lanes: (['roboflow', 'laptop'] as const).map((lane) => {
      const thick = inRows(placed.filter(({ bar }) => bar.lane === lane && !bar.isThin));
      const thin = inRows(placed.filter(({ bar }) => bar.lane === lane && bar.isThin));
      return { lane, bars: thick, rows: Math.max(1, rowCount(thick)), thinBars: thin, thinRows: rowCount(thin) };
    }),
    markers: placedMarkers, markerRows: rowCount(placedMarkers), ticks: ticksOf(span).map((time) => ({ words: `${time} s`, left: toLeft(time) })), end: toLeft(last),
  };
}
const rowCount = (placed: readonly { readonly row: number }[]) => Math.max(0, ...placed.map(({ row }) => row + 1));
const stepAbove = (seconds: number) => (Math.floor(seconds / 30) + 1) * 30;

const TICK_STEPS = [5, 10, 15, 30, 60, 120, 300, 600];
const MOST_TICKS = 11;
function ticksOf(span: number): number[] {
  const step = TICK_STEPS.find((candidate) => span / candidate <= MOST_TICKS) ?? 1200;
  return Array.from({ length: Math.floor(span / step) + 1 }, (_, index) => index * step);
}

// Returns a length of time as the bar says it: a tenth counts only where it is short.
const inSeconds = (seconds: number) => `${seconds < 9.95 ? seconds.toFixed(1) : Math.round(seconds)} s`;
function secondsWords({ start, end, isStartInferred }: Bar, now: number): string {
  const words = inSeconds(Math.max(0, (end ?? now) - start));
  return isStartInferred ? `up to ${words}` : words;
}
const textWidth = (text: string, size: number) => text.length * size * LETTER_WIDTH;
function labelWidth({ title, times, reason, note, isThin, workflows }: Bar, seconds: string): number {
  const size = isThin ? SMALL_LABEL_SIZE : LABEL_SIZE;
  return textWidth(`${title} ${seconds}`, size) + textWidth(times > 1 ? ` x${times}` : '', SMALL_LABEL_SIZE) + (reason ? TAG_WIDTH : 0) + (note ? textWidth(note, SMALL_LABEL_SIZE) + 1 : 0) + (isThin ? namesWidth(workflows) : 0) + 1;
}
const namesWidth = (links: Bar['workflows']) => links.reduce((sum, { name }) => sum + textWidth(`${shortName(name)} x`, NAME_SIZE) + 0.9, 0);

interface AlongAxis extends Omit<PlacedBar, 'row'> { readonly from: number; readonly to: number } // from and to: with its label
function placeAlong(bar: Bar, toLeft: (time: number) => number, now: number): AlongAxis {
  const seconds = secondsWords(bar, now);
  const left = Math.min(toLeft(bar.start), PLOT_WIDTH - SHORTEST_BAR);
  const width = Math.max(SHORTEST_BAR, toLeft(bar.end ?? now) - left);
  const label = labelWidth(bar, seconds);
  const labelAt = !bar.isThin && label + (bar.isStartInferred ? STRIPES_WIDTH : 0) <= width ? 'inside' : left + width + label <= PLOT_WIDTH ? 'right' : 'left';
  const names = bar.isThin ? 0 : namesWidth(bar.workflows);
  const areNamesToTheLeft = left + names > PLOT_WIDTH;
  const from = Math.min(labelAt === 'left' ? left - label : left, areNamesToTheLeft ? left + width - names : left);
  const to = Math.max(labelAt === 'right' ? left + width + label : left + width, areNamesToTheLeft ? 0 : left + names);
  return { bar, left, width, seconds, labelAt, areNamesToTheLeft, from, to };
}
// Puts each bar into the first row where it does not touch another one.
function inRows(placed: readonly AlongAxis[]): PlacedBar[] {
  const rows: AlongAxis[][] = [];
  return [...placed].sort((first, second) => first.left - second.left).map((next) => {
    const free = rows.findIndex((others) => others.every(({ from, to }) => next.from >= to + GAP || next.to + GAP <= from));
    const row = free < 0 ? rows.length : free;
    rows[row] = [...rows[row] ?? [], next];
    const { from: _from, to: _to, ...placedBar } = next;
    return { ...placedBar, row };
  });
}
function placeMarkers(markers: readonly Marker[], toLeft: (time: number) => number): PlacedMarker[] {
  const rows: { from: number; to: number }[][] = [];
  return markers.map((marker) => {
    const left = toLeft(marker.time);
    const seconds = `${Math.round(marker.time)} s`;
    const width = textWidth(`${marker.words} ${seconds}`, LABEL_SIZE) + 1;
    const isToTheLeft = left + width > PLOT_WIDTH;
    const taken = isToTheLeft ? { from: left - width, to: left } : { from: left, to: left + width };
    const free = rows.findIndex((others) => others.every(({ from, to }) => taken.from >= to + GAP || taken.to + GAP <= from));
    const row = free < 0 ? rows.length : free;
    rows[row] = [...rows[row] ?? [], taken];
    return { marker, left, seconds, row, isToTheLeft };
  });
}
