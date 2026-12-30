// The foot's speed through the swing, as a curve over time that can be scrubbed.
import { valueAt } from './interpolation.js';
import type { FootCurves, FootPeak, SceneNumbers, Speeds } from './kick_numbers.js';
import { byId } from './page_parts.js';
import { SPEED_UNITS_WORDS, swingLevels } from './speed_text.js';
import type { SpeedLevel } from './speed_text.js';

// The chart's own units; the page scales it to the panel's width.
const CHART = { width: 400, height: 172, left: 30, right: 372, top: 18, bottom: 146 };
const SECONDS_PER_TICK = 0.1;
const LABEL_GAP = 5; // between an axis and its numbers

// Where the times and the speeds are on the chart.
interface ChartScales {
  readonly levels: readonly SpeedLevel[]; // the lines across; the last one is the top of the chart
  readonly start: number;
  readonly end: number;
  readonly x: (time: number) => number;
  readonly y: (speed: number) => number;
  readonly timeAt: (position: number) => number;
}

let drawn: { readonly scales: ChartScales; readonly curves: FootCurves } | null = null;

// Returns the functions that place a time and a speed on the chart.
function scalesFor({ times, ankle, toe }: FootCurves): ChartScales {
  const known = [...ankle, ...toe].filter((speed) => speed !== null);
  const levels = swingLevels(Math.max(0, ...known));
  const topSpeed = levels[levels.length - 1].speed;
  const start = times[0];
  const span = times[times.length - 1] - start;
  return {
    levels,
    start,
    end: start + span,
    x: (time) => CHART.left + ((time - start) / span) * (CHART.right - CHART.left),
    y: (speed) => CHART.bottom - (speed / topSpeed) * (CHART.bottom - CHART.top),
    timeAt: (position) => start + ((position - CHART.left) / (CHART.right - CHART.left)) * span,
  };
}

// Returns the SVG path of a curve, broken where the speed is not known.
function pathOf(scales: ChartScales, times: readonly number[], speeds: Speeds): string {
  let isPenDown = false;
  const steps = times.map((time, instant) => {
    const speed = speeds[instant];
    if (speed === null) {
      isPenDown = false;
      return '';
    }
    const command = isPenDown ? 'L' : 'M';
    isPenDown = true;
    return `${command}${scales.x(time).toFixed(1)} ${scales.y(speed).toFixed(1)}`;
  });
  return steps.join('');
}

// Returns the level lines with their speeds; km/h, where the page shows it, is on the right.
function speedLevels(scales: ChartScales): string {
  let markup = '';
  for (const { speed, text, kmh } of scales.levels) {
    const height = scales.y(speed);
    markup += `<line class="level" x1="${CHART.left}" x2="${CHART.right}" y1="${height}" y2="${height}"/>`;
    markup += `<text class="axis end" x="${CHART.left - LABEL_GAP}" y="${height}" dy=".32em">${text}</text>`;
    if (kmh) markup += `<text class="axis" x="${CHART.right + LABEL_GAP}" y="${height}" dy=".32em">${kmh}</text>`;
  }
  return markup;
}

// Returns the times under the chart, in seconds from contact.
function timeTicks(scales: ChartScales): string {
  let markup = '';
  const firstTick = Math.ceil(scales.start / SECONDS_PER_TICK);
  const lastTick = Math.floor(scales.end / SECONDS_PER_TICK);
  for (let tick = firstTick; tick <= lastTick; tick += 1) {
    const text = tick === 0 ? 'contact' : (tick * SECONDS_PER_TICK).toFixed(1).replace('-', '\u2212');
    const place = scales.x(tick * SECONDS_PER_TICK);
    markup += `<text class="axis middle" x="${place}" y="${CHART.bottom + 16}">${text}</text>`;
  }
  return markup;
}

// Returns the mark at the foot's highest speed.
function peakMark(scales: ChartScales, footPeak: FootPeak): string {
  if (footPeak.value === null) return '';
  const [across, up] = [scales.x(footPeak.time), scales.y(footPeak.value)];
  return `<circle class="peak" cx="${across}" cy="${up}" r="4.5"/>`;
}

// Draws the chart of a kick, and calls `onScrub` with a time when the reader drags along it.
export function drawSpeedChart(numbers: SceneNumbers, onScrub: (time: number) => void): void {
  const chart = byId('speed-chart');
  const { curves } = numbers;
  chart.setAttribute('aria-label', `Foot speed over time, in ${SPEED_UNITS_WORDS}`);
  chart.toggleAttribute('hidden', !curves);
  byId('chart-legend').hidden = !curves;
  if (!curves) return;
  byId('toe-legend').hidden = curves.toe.every((speed) => speed === null);
  const scales = scalesFor(curves);
  drawn = { scales, curves };
  const contactLine = scales.x(0);
  chart.setAttribute('viewBox', `0 0 ${CHART.width} ${CHART.height}`);
  chart.innerHTML = `${speedLevels(scales)}${timeTicks(scales)}
    <line class="contact" x1="${contactLine}" x2="${contactLine}" y1="${CHART.top}" y2="${CHART.bottom}"/>
    <path class="toe" d="${pathOf(scales, curves.times, curves.toe)}"/>
    <path class="ankle" d="${pathOf(scales, curves.times, curves.ankle)}"/>
    ${peakMark(scales, numbers.footPeak)}
    <line id="chart-now" y1="${CHART.top}" y2="${CHART.bottom}"/><circle id="chart-dot" r="4"/>`;
  listenForScrubbing(chart, scales, onScrub);
}

// Calls `onScrub` with the time under the pointer while it is held down on the chart.
function listenForScrubbing(
  chart: SVGSVGElement, scales: ChartScales, onScrub: (time: number) => void,
): void {
  const scrub = (event: PointerEvent) => {
    const box = chart.getBoundingClientRect();
    const position = ((event.clientX - box.left) / box.width) * CHART.width;
    onScrub(Math.min(scales.end, Math.max(scales.start, scales.timeAt(position))));
  };
  chart.onpointerdown = (event) => {
    chart.setPointerCapture(event.pointerId);
    scrub(event);
  };
  chart.onpointermove = (event) => {
    if (event.buttons) scrub(event);
  };
}

// Moves the line of the present moment, and hides it outside the 3D motion.
export function moveChartCursor(time: number): void {
  if (!drawn) return;
  const { scales, curves } = drawn;
  const line = byId('chart-now');
  const dot = byId('chart-dot');
  const isInside = time >= scales.start && time <= scales.end;
  const speed = isInside ? valueAt(curves.times, curves.ankle, time) : null;
  line.style.display = isInside ? '' : 'none';
  dot.style.display = speed === null ? 'none' : '';
  if (!isInside) return;
  line.setAttribute('x1', String(scales.x(time)));
  line.setAttribute('x2', String(scales.x(time)));
  if (speed === null) return;
  dot.setAttribute('cx', String(scales.x(time)));
  dot.setAttribute('cy', String(scales.y(speed)));
}
