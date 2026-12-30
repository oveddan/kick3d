// The sheet of paper over the right of the scene: the big numbers of a step, and the chart of the kicking leg.
import type { LegSpeeds, Measure } from './measurements.js';
import { SpeedChart } from './speed_chart.js';

export interface BigNumber {
  readonly label: string;
  readonly unit: string;
  readonly digits: number;
  readonly total: Measure;
  readonly now: number | null; // what it shows at this moment: some count up; null: not reached yet
}
export interface PanelContent { readonly numbers: readonly BigNumber[]; readonly speeds: LegSpeeds | null; readonly time: number }
interface NumberElements { readonly box: HTMLElement; readonly value: HTMLElement }

export class MeasurePanel {
  private readonly host: HTMLElement;
  private builtFor = '';
  private speeds: LegSpeeds | null = null;
  private chart: SpeedChart | null = null;
  private numbers: readonly NumberElements[] = [];
  constructor(host: HTMLElement) { this.host = host; }
  // Shows this content, or with null goes away. Returns how wide the sheet is, in pixels.
  show(content: PanelContent | null, opacity: number): number {
    const isShown = content !== null && (content.numbers.length > 0 || content.speeds !== null);
    this.host.style.opacity = isShown ? opacity.toFixed(2) : '0';
    if (!isShown) return 0;
    this.build(content);
    content.numbers.forEach(({ now, digits }, index) => {
      const parts = this.numbers[index];
      if (!parts) return;
      parts.box.classList.toggle('waits', now === null);
      const words = now === null ? '\u2013' : now.toFixed(digits);
      if (parts.value.textContent !== words) parts.value.textContent = words;
    });
    this.chart?.show(content.time);
    return this.host.offsetWidth;
  }
  // Makes the elements anew only where there are other numbers or another chart.
  private build({ numbers, speeds }: PanelContent): void {
    const name = numbers.map(({ label, unit, total }) => `${label} ${unit} ${total.isRough}`).join();
    if (name === this.builtFor && speeds === this.speeds) return;
    this.builtFor = name;
    this.speeds = speeds;
    this.chart = speeds && new SpeedChart(speeds);
    const made = numbers.map(makeNumber);
    this.numbers = made;
    const row = document.createElement('div');
    row.className = 'numbers';
    row.append(...made.map(({ box }) => box));
    this.host.classList.toggle('narrow', !this.chart);
    row.classList.toggle('three', numbers.length > 2);
    this.host.replaceChildren(row, ...this.chart ? [this.chart.element] : []);
  }
}
function makeNumber({ label, unit, total }: BigNumber): NumberElements {
  const box = document.createElement('div');
  const add = (parent: HTMLElement, tag: string, words: string) => { const element = document.createElement(tag); element.textContent = words; parent.append(element); return element; };
  add(box, 'span', label);
  const line = add(box, 'p', '');
  const value = add(line, 'b', '');
  add(line, 'i', unit);
  if (total.isRough) add(box, 'em', 'about, rough');
  return { box, value };
}
