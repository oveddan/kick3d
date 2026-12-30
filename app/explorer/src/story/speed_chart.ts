// The chart of the kicking leg: how fast hip, knee, ankle and toe go through the kick, with a marker that goes along with it.
import { COLOURS } from './colours.js';
import type { LegJoint, LegSpeeds, SpeedCurve } from './measurements.js';
import { speedAt } from './measurements.js';

const SIZE = { width: 330, height: 206, left: 34, right: 12, top: 14, bottom: 30 }; // in px at 1280 x 720
const JOINT_COLOURS: Readonly<Record<LegJoint, string>> = { Hip: '#1d2b4f', Knee: '#7b4bc4', Ankle: '#0b8a7a', Toe: '#e0431f' };
const LABEL = { width: 26, height: 17 };
const SVG = 'http://www.w3.org/2000/svg';
type Attributes = Readonly<Record<string, string | number>>;
function add(parent: Element, name: string, attributes: Attributes, words = ''): SVGElement {
  const element = document.createElementNS(SVG, name);
  for (const [attribute, value] of Object.entries(attributes)) element.setAttribute(attribute, String(value));
  if (words) element.textContent = words;
  parent.append(element);
  return element;
}
function cell(row: HTMLElement, words: string, isHeading = false): HTMLElement {
  const element = document.createElement(isHeading ? 'th' : 'td');
  element.textContent = words;
  row.append(element);
  return element;
}
interface Follower { readonly curve: SpeedCurve; readonly dot: SVGElement; readonly now: HTMLElement }

export class SpeedChart {
  readonly element = document.createElement('figure');
  private readonly speeds: LegSpeeds;
  private readonly from: number;
  private readonly to: number;
  private readonly most: number; // mph, at the top
  private readonly marker: SVGElement;
  private readonly followers: readonly Follower[];
  constructor(speeds: LegSpeeds) {
    this.speeds = speeds;
    [this.from, this.to] = [speeds.times[0] ?? 0, speeds.times.at(-1) ?? 1];
    this.most = Math.max(20, Math.ceil(Math.max(...speeds.curves.map(({ peak }) => peak?.speed ?? 0)) / 10 + 0.3) * 10);
    this.element.className = 'speeds';
    const title = document.createElement('h2');
    title.textContent = 'Speed, from hip to toe';
    const drawing = document.createElementNS(SVG, 'svg');
    drawing.setAttribute('viewBox', `0 0 ${SIZE.width} ${SIZE.height}`);
    drawing.setAttribute('role', 'img');
    drawing.setAttribute('aria-label', 'Speed of the joints of the kicking leg, in miles an hour');
    this.drawAxes(drawing);
    for (const curve of speeds.curves) this.drawCurve(drawing, curve);
    this.markPeaks(drawing);
    this.marker = add(drawing, 'line', { y1: SIZE.top - 4, y2: SIZE.height - SIZE.bottom, stroke: COLOURS.ink, 'stroke-width': 2.5 });
    const dots = speeds.curves.map((curve) => ({ curve, dot: add(drawing, 'circle', { r: 5.5, fill: JOINT_COLOURS[curve.name], stroke: '#f5f2eb', 'stroke-width': 2 }) }));
    const table = document.createElement('table');
    this.followers = dots.map(({ curve, dot }) => ({ curve, dot, now: this.addRow(table, curve) }));
    this.element.append(title, drawing, table);
    if (this.note) { const note = document.createElement('p'); note.textContent = this.note; this.element.append(note); }
  }
  // Moves the marker to a moment of the kick.
  show(time: number): void {
    const isOnChart = time >= this.from - 1e-6 && time <= this.to + 0.03;
    const across = this.across(Math.min(this.to, time));
    this.marker.setAttribute('x1', String(across));
    this.marker.setAttribute('x2', String(across));
    this.marker.style.opacity = isOnChart ? '1' : '0';
    for (const { curve, dot, now } of this.followers) {
      const speed = isOnChart ? speedAt(this.speeds, curve, time) : null;
      dot.style.opacity = speed === null ? '0' : '1';
      if (speed !== null) { dot.setAttribute('cx', String(across)); dot.setAttribute('cy', String(this.down(speed))); }
      const words = speed === null ? '\u2013' : String(Math.round(speed));
      if (now.textContent !== words) now.textContent = words;
    }
  }
  private get note(): string {
    const { missing, curves } = this.speeds;
    const isFilledIn = curves.some((curve) => curve.isFilledIn.some(Boolean));
    const broken = curves.filter(({ name, speeds }) => !missing.includes(name) && speeds.includes(null)).map(({ name }) => name);
    return [missing.length ? `${missing.join(' and ')} not found in this run.` : '', broken.length ? `${broken.join(' and ')}: not seen where the line stops.` : '', isFilledIn ? 'Dashed: filled in by the solved body.' : ''].filter(Boolean).join(' ');
  }
  private readonly across = (time: number) => SIZE.left + (time - this.from) / (this.to - this.from) * (SIZE.width - SIZE.left - SIZE.right);
  private readonly down = (speed: number) => SIZE.height - SIZE.bottom - speed / this.most * (SIZE.height - SIZE.top - SIZE.bottom);
  private drawAxes(drawing: SVGElement): void {
    for (let speed = 0; speed <= this.most; speed += this.most > 30 ? 20 : 10) {
      add(drawing, 'line', { x1: SIZE.left, x2: SIZE.width - SIZE.right, y1: this.down(speed), y2: this.down(speed), stroke: '#d3ccbc', 'stroke-width': 1.5 });
      add(drawing, 'text', { x: SIZE.left - 7, y: this.down(speed) + 5, 'text-anchor': 'end' }, String(speed));
    }
    const contact = this.across(0);
    add(drawing, 'line', { x1: contact, x2: contact, y1: SIZE.top - 4, y2: SIZE.height - SIZE.bottom + 6, stroke: COLOURS.sight, 'stroke-width': 2, 'stroke-dasharray': '5 4' });
    const foot = SIZE.height - 7;
    add(drawing, 'text', { x: contact, y: foot, 'text-anchor': 'middle', class: 'contact' }, 'contact');
    add(drawing, 'text', { x: SIZE.left, y: foot }, `${this.from.toFixed(1).replace('-', '\u2212')} s`);
    if (this.across(this.to) - contact > 85) add(drawing, 'text', { x: SIZE.width - SIZE.right, y: foot, 'text-anchor': 'end' }, `+${this.to.toFixed(1)}`);
  }
  // Draws each step between two moments: dashed where a joint was filled in, and nothing where it is missing.
  private drawCurve(drawing: SVGElement, { name, speeds, isFilledIn }: SpeedCurve): void {
    const paths = { sure: '', filledIn: '' };
    speeds.forEach((speed, index) => {
      const before = speeds[index - 1];
      if (speed === null || before == null) return;
      const isDashed = isFilledIn[index] === true || isFilledIn[index - 1] === true;
      paths[isDashed ? 'filledIn' : 'sure'] += `M${this.pointAt(index - 1, before)}L${this.pointAt(index, speed)}`;
    });
    const look = { fill: 'none', stroke: JOINT_COLOURS[name], 'stroke-width': 3.5, 'stroke-linecap': 'round' } as const;
    add(drawing, 'path', { ...look, d: paths.sure });
    add(drawing, 'path', { ...look, d: paths.filledIn, 'stroke-dasharray': '3 6' });
  }
  private readonly pointAt = (index: number, speed: number) => `${this.across(this.speeds.times[index] ?? 0).toFixed(1)} ${this.down(speed).toFixed(1)}`;
  // Writes the highest speed of each joint at its peak; where two would lie on each other, the lower one goes under its curve.
  private markPeaks(drawing: SVGElement): void {
    const taken: (readonly [across: number, down: number])[] = [];
    const isFree = (across: number, down: number) => taken.every(([left, top]) => Math.abs(left - across) > LABEL.width || Math.abs(top - down) > LABEL.height) && across > SIZE.left + LABEL.width / 2;
    const peaks = this.speeds.curves.flatMap(({ name, peak }) => (peak ? [{ name, ...peak }] : [])).sort((first, second) => second.speed - first.speed);
    for (const { name, time, speed } of peaks) {
      const [across, down] = [this.across(time), this.down(speed)];
      const spots = [[across, down - 9], [across - 20, down - 5], [across + 20, down - 5], [across, down + 21], [across - 22, down + 14], [across + 22, down + 14]] as const;
      const [labelAcross, labelDown] = spots.find((spot) => isFree(...spot)) ?? spots[0];
      taken.push([labelAcross, labelDown]);
      add(drawing, 'circle', { cx: across, cy: down, r: 4, fill: '#f5f2eb', stroke: JOINT_COLOURS[name], 'stroke-width': 2.5 });
      add(drawing, 'text', { x: labelAcross, y: labelDown, 'text-anchor': 'middle', class: 'peak', style: `--joint: ${JOINT_COLOURS[name]}` }, String(Math.round(speed)));
    }
  }
  private addRow(table: HTMLTableElement, { name, peak }: SpeedCurve): HTMLElement {
    if (!table.rows.length) { const head = table.insertRow(); for (const words of ['mph', 'now', 'fastest']) cell(head, words, true); }
    const row = table.insertRow();
    cell(row, name).style.setProperty('--joint', JOINT_COLOURS[name]);
    const now = cell(row, '\u2013');
    cell(row, peak ? String(Math.round(peak.speed)) : '\u2013');
    return now;
  }
}
