// Words that stand at places of the scene, as elements over it: sharp at any distance.
import type { PerspectiveCamera, Vector3 } from 'three';

export interface Label { readonly words: string; readonly place: Vector3; readonly opacity: number; readonly look: string; readonly colour?: string }
const EDGE = 8; // pixels
const BETWEEN = 4; // pixels, from one box to the next
const STAYS = 24; // pixels a length goes further for, so that it does not jump from one side to the other
const NEAR_VIEW = 1.5; // of half the view: what is further out stays there
interface Size { readonly width: number; readonly height: number; readonly below: number } // below: how far the box starts under its place
interface Box { readonly across: number; readonly top: number; readonly half: number; readonly height: number }
const isOver = (one: Box, other: Box) => Math.abs(one.across - other.across) < one.half + other.half && one.top < other.top + other.height + BETWEEN && other.top < one.top + one.height + BETWEEN;
// Returns how far up or down a box goes, at least, to stand clear of the others.
function wayClear(box: Box, others: readonly Box[], before: number): number {
  const ways = [0, ...others.flatMap(({ top, height }) => [top - box.height - BETWEEN - box.top, top + height + BETWEEN - box.top])];
  const cost = (way: number) => Math.abs(way) - (way * before > 0 ? STAYS : 0);
  return ways.filter((way) => !others.some((other) => isOver({ ...box, top: box.top + way }, other))).sort((one, other) => cost(one) - cost(other))[0] ?? 0;
}
export class LabelLayer {
  private readonly host: HTMLElement;
  private readonly elements = new Map<string, HTMLElement>();
  private readonly sizes = new Map<string, Size>(); // in pixels, by the words
  private readonly moved = new Map<HTMLElement, number>(); // pixels a length stands below its place
  private boxes: Box[] = []; // of the words that have a ground of their own
  constructor(host: HTMLElement) { this.host = host; }
  // Shows these labels, by their names, and hides all others. `taken`: pixels at the right edge where something else stands.
  show(labels: ReadonlyMap<string, Label>, camera: PerspectiveCamera, width: number, height: number, taken = 0): void {
    for (const [name, element] of this.elements) if (!labels.has(name)) element.style.opacity = '0';
    this.boxes = [];
    // the lengths come last and stand clear of the names; the scale is not shown where there is no room for it
    const order = ({ look }: Label) => (look.startsWith('ruler') ? 2 : look.startsWith('measure') ? 1 : 0);
    for (const [name, label] of [...labels].sort(([, one], [, other]) => order(one) - order(other))) this.put(this.elementOf(name), label, camera, width, height, taken);
  }
  clear(): void { this.host.replaceChildren(); this.elements.clear(); }
  private sizeOf(element: HTMLElement, words: string): Size {
    const shape = words.replace(/\d/g, '0'); // all digits are as wide
    const size = this.sizes.get(shape) ?? { width: element.offsetWidth, height: element.offsetHeight, below: parseFloat(getComputedStyle(element).marginTop) || 0 };
    this.sizes.set(shape, size);
    return size;
  }
  private elementOf(name: string): HTMLElement {
    const known = this.elements.get(name);
    if (known) return known;
    const element = document.createElement('span');
    this.elements.set(name, element);
    this.host.append(element);
    return element;
  }
  private put(element: HTMLElement, { words, place, opacity, look, colour }: Label, camera: PerspectiveCamera, width: number, height: number, taken: number): void {
    const point = place.clone().project(camera);
    const isInFront = point.z < 1;
    element.style.opacity = isInFront ? opacity.toFixed(2) : '0';
    if (!isInFront || opacity <= 0.01) return;
    if (element.textContent !== words) element.textContent = words;
    if (element.className !== look) element.className = look;
    element.style.backgroundColor = colour ?? '';
    const across = (point.x + 1) * width / 2;
    // No word is cut off by the edge, or by what stands there: it moves in. A length may move far, since its number has to
    // be read; other words by half their width, and those whose place is out of sight are not shown.
    const size = this.sizeOf(element, `${look} ${words}`);
    const half = size.width / 2 + EDGE;
    const inside = Math.max(half, Math.min(width - taken - half, across));
    const isLength = look.startsWith('measure') && Math.abs(point.x) < NEAR_VIEW;
    const shown = isLength || Math.abs(inside - across) <= half ? inside : across;
    if (shown === across && inside !== across) { element.style.opacity = '0'; return; }
    const down = (1 - point.y) * height / 2;
    const box = { across: shown, top: down + size.below - (look.includes('above') ? size.height : 0), half: size.width / 2, height: size.height };
    if (look.startsWith('ruler') && this.boxes.some((other) => isOver(box, other))) element.style.opacity = '0';
    let way = 0;
    if (look.startsWith('measure')) {
      const before = this.moved.get(element) ?? 0;
      way = before + (wayClear(box, this.boxes, before) - before) * 0.2;
      this.moved.set(element, way);
    }
    if (opacity > 0.3 && /camera|kick|player|^measure/.test(look)) this.boxes.push({ ...box, top: box.top + way });
    element.style.transform = `translate(${shown.toFixed(1)}px, ${(down + way).toFixed(1)}px) translate(-50%, ${look.includes('above') ? '-100%' : '0'})`;
  }
}
