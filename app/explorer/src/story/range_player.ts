// Goes through stretches of the video by playing them on a copy that is never shown, and hands over each frame as it
// comes. Playing decodes every frame once; looking each one up decodes from the last key frame every time.
import { INTO_FRAME, MILLISECONDS } from '../show/constants.js';

const MOST_TRIES = 3; // for a stretch of which too little came
const ENOUGH = 0.7; // of its wanted frames: the rest is shown as the frame next to it
const LONGEST_WAIT = 6 * MILLISECONDS; // for the next frame
const LEAD = 2; // frames: it starts a little earlier, since the first ones after a seek may be left out

export interface Stretch { readonly frames: readonly number[] } // the wanted ones, in order
export class RangePlayer {
  private readonly video = document.createElement('video');
  private readonly framesPerSecond: number;
  private readonly take: (frame: number, video: HTMLVideoElement) => void;
  private readonly onStretchDone: (stretch: Stretch) => void;
  private waiting: { readonly stretch: Stretch; readonly tries: number }[] = [];
  private missing = new Set<number>();
  private timer: ReturnType<typeof setTimeout> | undefined;
  private isClosed = false;
  constructor(url: string, framesPerSecond: number, take: RangePlayer['take'], onStretchDone: RangePlayer['onStretchDone']) {
    this.framesPerSecond = framesPerSecond;
    this.take = take;
    this.onStretchDone = onStretchDone;
    Object.assign(this.video, { muted: true, preload: 'auto', playsInline: true, src: url });
  }
  get load(): number { return this.waiting.length; }
  add(stretch: Stretch): void {
    this.waiting.push({ stretch, tries: 1 });
    if (this.waiting.length > 1) return; // it goes on by itself
    if (this.video.readyState >= 1) this.playNext(); else this.video.onloadedmetadata = () => this.playNext();
  }
  close(): void {
    this.isClosed = true;
    clearTimeout(this.timer);
    this.waiting = [];
    this.video.onloadedmetadata = this.video.onseeked = null;
    this.video.removeAttribute('src');
    this.video.load();
  }
  private playNext(): void {
    const next = this.waiting[0];
    const first = next?.stretch.frames[0];
    if (!next || first === undefined || this.isClosed) return;
    this.missing = new Set(next.stretch.frames);
    this.video.onseeked = () => { this.video.onseeked = null; void this.video.play().catch(() => this.finish()); };
    this.watch();
    this.video.currentTime = Math.max(0, (first - LEAD + INTO_FRAME) / this.framesPerSecond);
  }
  // Waits for the next frame, and not for ever.
  private watch(): void {
    const stretch = this.waiting[0]?.stretch;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => { if (document.hidden) this.watch(); else this.finish(); }, LONGEST_WAIT);
    this.video.requestVideoFrameCallback((_now, { mediaTime }) => {
      if (this.isClosed || !stretch || this.waiting[0]?.stretch !== stretch) return;
      const frame = Math.round(mediaTime * this.framesPerSecond);
      if (this.missing.delete(frame)) this.take(frame, this.video);
      if (frame >= (stretch.frames.at(-1) ?? 0) || !this.missing.size) this.finish(); else this.watch();
    });
  }
  private finish(): void {
    clearTimeout(this.timer);
    this.video.pause();
    const done = this.waiting.shift();
    if (!done) return;
    if (this.missing.size > (1 - ENOUGH) * done.stretch.frames.length && done.tries < MOST_TRIES) this.waiting.unshift({ stretch: { ...done.stretch }, tries: done.tries + 1 });
    else this.onStretchDone(done.stretch);
    this.playNext();
  }
}
