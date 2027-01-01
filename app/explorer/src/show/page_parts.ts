// Small helpers for the page's elements.
import type { SwitchName } from './settings.js';

// The elements of show.html that the code reaches for, by their ids, and the two that speed_chart.ts puts
// into its own chart. An element that is renamed or replaced there is changed here.
interface PageElements extends Record<`switch-${SwitchButtonName}`, HTMLButtonElement> {
  'title': HTMLHeadingElement;
  'clip-menu': HTMLSelectElement;
  'run-menu': HTMLSelectElement;
  'views': HTMLDivElement;
  'stored': HTMLParagraphElement;
  'style-switch': HTMLButtonElement;

  'stage': HTMLElement;
  'video': HTMLVideoElement;
  'drawing': HTMLCanvasElement;
  'sound': HTMLAudioElement;
  'stage-mark': HTMLDivElement;
  'display-note': HTMLDivElement;
  'viewpoints': HTMLDivElement;
  'eyes': HTMLDivElement;
  'free-camera': HTMLButtonElement;
  'through-eyes': HTMLButtonElement;
  'eyes-of': HTMLSelectElement;
  'fly': HTMLButtonElement;
  'problem': HTMLDivElement;

  'wall': HTMLElement;
  'shots-shown': HTMLDivElement;
  'tile-choices': HTMLDivElement;
  'tile-remark': HTMLSpanElement;
  'tile-room': HTMLDivElement;

  'panel': HTMLElement;
  'speeds': HTMLDivElement;
  'chart-title': HTMLDivElement;
  'chart-legend': HTMLSpanElement;
  'toe-legend': HTMLSpanElement;
  'speed-chart': SVGSVGElement;
  'chart-now': SVGLineElement;
  'chart-dot': SVGCircleElement;
  'tiles': HTMLDivElement;
  'players': HTMLDivElement;
  'story-hint': HTMLParagraphElement;
  'about': HTMLButtonElement;
  'notes': HTMLDivElement;
  'note': HTMLParagraphElement;
  'story-note': HTMLParagraphElement;

  'story-head': HTMLElement;
  'story-title': HTMLHeadingElement;
  'story-back': HTMLButtonElement;
  'story-legend': HTMLDivElement;
  'story-chart': SVGSVGElement;

  'play': HTMLButtonElement;
  'now': HTMLOutputElement;
  'track': HTMLDivElement;
  'marks': HTMLDivElement;
  'coverage': HTMLDivElement;
  'timeline': HTMLInputElement;
  'rates': HTMLDivElement;
  'more': HTMLButtonElement;
  'more-switches': HTMLDivElement;
  'angles': HTMLDivElement;
}

// The switches that have a button of their own in show.html.
export type SwitchButtonName = Exclude<SwitchName, 'video' | 'no_camera'> | 'unseen';

// Returns the element with this id.
export function byId<Id extends keyof PageElements>(id: Id): PageElements[Id] {
  // a cast: which kind of element it is stands in show.html, where the compiler cannot look
  const found = document.getElementById(id) as Element | null as PageElements[Id] | null;
  if (!found) throw new Error(`The page has no element "${id}"`);
  return found;
}

// Returns a new element with these properties and children.
export function element<Tag extends keyof HTMLElementTagNameMap>(
  tag: Tag, properties: Partial<HTMLElementTagNameMap[Tag]> = {}, ...children: (Node | string)[]
): HTMLElementTagNameMap[Tag] {
  const created = Object.assign(document.createElement(tag), properties);
  created.append(...children);
  return created;
}

// Returns what draws on a canvas.
export function drawingOn(
  canvas: HTMLCanvasElement, options?: CanvasRenderingContext2DSettings,
): CanvasRenderingContext2D {
  const context = canvas.getContext('2d', options);
  if (!context) throw new Error('This browser cannot draw on a canvas');
  return context;
}

// Says of a button whether it is pressed.
export function markPressed(button: Element, isPressed: boolean): void {
  button.setAttribute('aria-pressed', String(isPressed));
}

// Returns a colour of the page's style sheet by its name, for drawing on a canvas.
export function pageColour(name: string): string {
  return getComputedStyle(document.body).getPropertyValue(`--${name}`).trim();
}

// Returns a time from contact as text, "-0.12 s".
export function secondsText(seconds: number): string {
  const sign = seconds < 0 ? '\u2212' : '+';
  return `${sign}${Math.abs(seconds).toFixed(2)} s`;
}
