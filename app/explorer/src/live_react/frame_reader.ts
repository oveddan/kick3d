// Reads single pictures out of the video, one after another, with a copy of it that is never shown.
import { INTO_FRAME, MILLISECONDS } from '../show/constants.js';

const LONGEST_SEEK = 4 * MILLISECONDS; // then the picture is asked for once more, and after that left out
const MOST_TRIES = 2;
const MOST_RELOADS = 5;
const RELOAD_AFTER = 0.5 * MILLISECONDS;

export interface FrameJob {
  readonly key: string; // a new job takes the place of a waiting one with the same key
  readonly frame: number;
  readonly rank: number; // the lowest is read first
  readonly take: (reader: HTMLVideoElement) => void; // draws the picture somewhere
  readonly skip?: () => void; // called in place of `take` where the picture cannot be read
}

export class FrameReader {
  private readonly reader = document.createElement('video');
  private readonly framesPerSecond: number;
  private waiting: readonly FrameJob[] = [];
  private current: FrameJob | null = null;
  private tries = 0; // for the current one
  private reloads = 0;
  private timer: ReturnType<typeof setTimeout> | undefined;
  constructor(url: string, framesPerSecond: number) {
    this.framesPerSecond = framesPerSecond;
    Object.assign(this.reader, { muted: true, preload: 'auto', playsInline: true, src: url });
    this.reader.onloadedmetadata = () => { if (this.current) this.seek(this.current); else this.readNext(); };
    this.reader.onseeked = () => this.finish();
    this.reader.onerror = () => this.tryAgain();
  }
  want(job: FrameJob): void {
    this.waiting = [...this.waiting.filter(({ key }) => key !== job.key), job].sort((first, second) => first.rank - second.rank);
    this.readNext();
  }
  // Takes these jobs in place of all that wait. The one being read goes on.
  wantOnly(jobs: readonly FrameJob[]): void {
    this.waiting = jobs.filter(({ key }) => key !== this.current?.key);
    this.readNext();
  }
  close(): void {
    clearTimeout(this.timer);
    this.waiting = [];
    this.current = null;
    this.reader.onseeked = this.reader.onloadedmetadata = this.reader.onerror = null;
    this.reader.removeAttribute('src');
    this.reader.load();
  }
  private readNext(): void {
    if (this.current || this.reader.readyState < 1) return;
    const [next, ...rest] = this.waiting;
    if (!next) return;
    this.waiting = rest;
    this.current = next;
    this.tries = 0;
    this.seek(next);
  }
  private seek({ frame }: FrameJob): void {
    this.tries++;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.tryAgain(), LONGEST_SEEK);
    this.reader.currentTime = (frame + INTO_FRAME) / this.framesPerSecond;
  }
  private finish(): void {
    const job = this.current;
    if (!job) return;
    clearTimeout(this.timer);
    this.current = null;
    try { job.take(this.reader); } catch (problem) { console.info(`Picture ${job.frame} could not be drawn`, problem); }
    this.readNext();
  }
  // After a seek that failed or took too long: once more, then without this picture.
  private tryAgain(): void {
    clearTimeout(this.timer);
    if (this.current && this.tries >= MOST_TRIES) {
      console.info(`Picture ${this.current.frame} could not be read`);
      this.current.skip?.();
      this.current = null;
    }
    if (this.reader.error) this.reload();
    else if (this.current) this.seek(this.current);
    else this.readNext();
  }
  // A video that broke has to be opened again; it goes on once its length is known.
  private reload(): void {
    if (this.reloads++ < MOST_RELOADS) this.timer = setTimeout(() => this.reader.load(), RELOAD_AFTER);
  }
}
