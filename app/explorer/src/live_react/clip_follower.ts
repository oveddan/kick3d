// One clip of the video that keeps to a clock of ours. It is never on the page itself: its picture is drawn where it is wanted,
// with the marks of the very frame that it shows.
import { between } from '../live/pitch_3d.js';
import { FASTEST_PLAYBACK, SLOWEST_PLAYBACK } from '../show/constants.js';

const ROUNDING = 0.3; // of a frame
const LARGEST_DRIFT = 0.1; // seconds of the video, before it is set right by a seek
const NUDGE = 3; // a smaller drift is made up in about a third of a second
const LARGEST_NUDGE = 0.3; // of its speed
const LONGEST_AIM = 0.5; // seconds: how far ahead of the clock a seek aims at most

export interface ClipMoment { readonly second: number; readonly plays: boolean; readonly rate: number } // rate: seconds of the video in one of ours

export class ClipFollower {
  readonly video = document.createElement('video');
  private readonly fps: number;
  private shownAt: number | null = null; // the second of the picture that it shows
  private seekLasts = 0.05; // seconds, as the last one did
  private seekSince = 0;
  constructor(url: string, fps: number) {
    this.fps = fps;
    Object.assign(this.video, { muted: true, preload: 'auto', playsInline: true, src: url });
    this.video.addEventListener('seeked', () => {
      this.seekLasts = Math.min(LONGEST_AIM, (performance.now() - this.seekSince) / 1000);
      this.shownAt = this.video.currentTime;
    });
    this.watch();
  }
  get isSeeking(): boolean { return this.video.seeking; }
  // Returns the frame that it shows; null before its first.
  frameShown(): number | null { return this.shownAt === null || this.video.readyState < 2 ? null : Math.floor(this.shownAt * this.fps + ROUNDING); }

  // Brings it to a moment: called for every frame of the screen.
  follow({ second, plays, rate }: ClipMoment): void {
    const { video, fps } = this;
    if (video.readyState < 1) return;
    if (!plays && !video.paused) video.pause();
    if (video.seeking) return;
    if (!plays) {
      const isThere = Math.floor(second * fps + 0.01) === Math.floor(video.currentTime * fps + 0.01);
      if (!isThere) this.seek(second);
      return;
    }
    const drift = second - video.currentTime;
    if (Math.abs(drift) > LARGEST_DRIFT * Math.max(1, rate)) { this.seek(second + this.seekLasts * rate); return; }
    const nudge = between(-LARGEST_NUDGE, drift * NUDGE / Math.max(0.25, rate), LARGEST_NUDGE);
    video.playbackRate = between(SLOWEST_PLAYBACK, rate * (1 + nudge), FASTEST_PLAYBACK);
    if (video.paused) video.play().catch(() => undefined); // paused again before it began
  }
  close(): void {
    this.video.pause();
    this.video.removeAttribute('src');
    this.video.load();
  }
  private seek(second: number): void {
    this.seekSince = performance.now();
    this.video.currentTime = Math.max(0, second);
  }
  // Notes the time of each picture as it is put on show: `currentTime` runs ahead of it.
  private watch(): void {
    this.video.requestVideoFrameCallback((_, { mediaTime }) => { this.shownAt = mediaTime; this.watch(); });
  }
}
