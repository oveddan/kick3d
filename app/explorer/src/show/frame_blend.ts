// Fades from each picture of the video to the next in slow motion. Only the video's real pictures are
// used. The next picture is not known before it is there, so the stage runs one picture behind.
import { drawingOn, element } from './page_parts.js';
import type { ShownFrame } from './shown_frame.js';

const SLOWEST_WITHOUT = 30; // pictures a second: with this many or more, nothing is blended

// A picture of the video that is kept, with the number of its frame.
interface KeptPicture {
  readonly canvas: HTMLCanvasElement;
  number: number;
}

// Two pictures, and how far the fade from one to the other has gone.
export interface Blend {
  readonly before: KeptPicture;
  readonly after: KeptPicture;
  readonly share: number;
}

const noPicture = (): KeptPicture => ({ canvas: element('canvas'), number: NaN });

export class FrameBlend {
  #count: number | null = null;
  #arrivedAt = 0;
  readonly video: HTMLVideoElement;
  readonly pictures: [before: KeptPicture, after: KeptPicture] = [noPicture(), noPicture()];

  constructor(video: HTMLVideoElement) {
    this.video = video;
  }

  // Notes the picture on screen. Returns what to blend, or null where nothing is.
  update(shown: ShownFrame, picturesPerSecond: number): Blend | null {
    if (picturesPerSecond >= SLOWEST_WITHOUT) {
      this.#count = null;
      return null;
    }
    const now = performance.now();
    if (shown.count !== this.#count) {
      this.#take(shown.number);
      this.#count = shown.count;
      this.#arrivedAt = now;
    }
    const [before, after] = this.pictures;
    if (after.number !== before.number + 1) return null; // the first one, or a jump
    const share = Math.min(1, ((now - this.#arrivedAt) / 1000) * picturesPerSecond);
    return { before, after, share };
  }

  // Keeps the picture on screen, and the one before it.
  #take(number: number): void {
    this.pictures.reverse();
    const { canvas } = this.pictures[1];
    canvas.width = this.video.videoWidth;
    canvas.height = this.video.videoHeight;
    drawingOn(canvas).drawImage(this.video, 0, 0);
    this.pictures[1].number = number;
  }
}
