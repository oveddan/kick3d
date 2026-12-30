// The video itself on one large card, while nothing is known of it yet: its first seconds play, and then stills from all
// through it follow one another. More of it is not played: see LONGEST_FOOTAGE_SECONDS.
import { COLOURS } from './colours.js';
import { Panel } from './clip_card.js';
import type { CardPose } from './motion_math.js';
import { LONGEST_FOOTAGE_SECONDS } from './story_model.js';

const STILL_SECONDS = 2.5; // each
const STILLS = 12; // then the first comes again
export class OpeningFilm extends Panel {
  private readonly video = document.createElement('video');
  private share = 0; // how far it has come up
  private stillFor = 0; // seconds that the present still has been on show
  private stillsShown = -1; // -1: it still plays
  constructor(url: string) {
    super(960, 540);
    Object.assign(this.video, { muted: true, playsInline: true, preload: 'auto', src: url });
  }
  show(isWanted: boolean, pose: CardPose, seconds: number): void {
    this.share = Math.max(0, Math.min(1, this.share + (isWanted ? seconds : -seconds) * 2));
    this.place({ ...pose, opacity: this.share });
    if (isWanted) this.goOn(seconds); else if (!this.video.paused) this.video.pause();
    if (this.video.readyState < 2) return;
    this.redraw(String(this.video.currentTime), () => {
      this.drawing.drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
      this.drawEdge(COLOURS.ink, 4);
    });
  }
  private goOn(seconds: number): void {
    const { video } = this;
    if (this.stillsShown < 0) {
      if (video.currentTime < LONGEST_FOOTAGE_SECONDS - 0.1 && !video.ended) { if (video.paused) void video.play().catch(() => undefined); return; }
      video.pause();
      this.stillsShown = 0;
    }
    this.stillFor += seconds;
    if (this.stillFor < STILL_SECONDS || video.seeking || !Number.isFinite(video.duration)) return;
    this.stillFor = 0;
    this.stillsShown++;
    video.currentTime = video.duration * ((this.stillsShown % STILLS) + 0.5) / STILLS;
  }
  override dispose(): void { this.video.pause(); this.video.removeAttribute('src'); this.video.load(); super.dispose(); }
}
