// Lays the picture the scene showed last over it and lets that fade: for a jump to a step that does not follow on it.
import { drawingOn } from '../show/page_parts.js';

const FADE = 350; // milliseconds
export class PictureFade {
  readonly element = document.createElement('canvas');
  constructor() { Object.assign(this.element.style, { position: 'absolute', inset: '0', opacity: '0', pointerEvents: 'none' }); }
  // To be called in the same turn as the drawing of that picture: after it the browser clears it.
  start(picture: HTMLCanvasElement): void {
    Object.assign(this.element, { width: picture.width, height: picture.height });
    drawingOn(this.element).drawImage(picture, 0, 0);
    this.element.animate([{ opacity: 1 }, { opacity: 0 }], { duration: FADE, easing: 'ease-in-out' });
  }
}
