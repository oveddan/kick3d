// Counts the pictures the tiles really show while they play, to find out whether they stutter.
import type { ShotTile } from './shot_tile.js';

// The page's clock at one moment.
interface ClockState {
  readonly isPlaying: boolean;
  readonly rate: number;
  readonly time: number;
}

const CHECK_EVERY = 1500; // milliseconds of playing over which the pictures are counted
const SETTLING = 1500; // milliseconds after a start or a jump in which the videos find their place
const FEWEST_PICTURES = 0.6; // share of the pictures a tile should show, or it counts as stuttering
const FAILURES_IN_A_ROW = 2; // checks after which the tiles are called stuttering
const SCREEN_RATE = 60; // pictures a second that are taken as smooth
const MILLISECONDS = 1000;

export class SmoothnessCheck {
  isStuttering = false;
  lowestShare: number | null = null; // of the last check: pictures shown over pictures due, in the worst tile
  #startedAt: number | null = null; // null while nothing is counted
  #settledAt = 0;
  #lastTime = -Infinity;
  #atStart: readonly { readonly count: number; readonly isCovered: boolean }[] = [];
  #failures = 0;

  // Starts counting anew, once the videos have found their place.
  restart(): void {
    this.#startedAt = null;
    this.#settledAt = performance.now() + SETTLING;
  }

  // Notes the present counts; after a while of playing, compares them with what they should be.
  update(tiles: readonly ShotTile[], { isPlaying, rate, time }: ClockState): void {
    const now = performance.now();
    const hasJumped = time < this.#lastTime;
    this.#lastTime = time;
    if (!isPlaying || hasJumped) {
      this.restart();
      return;
    }
    if (now < this.#settledAt) return;
    if (this.#startedAt === null) {
      this.#startedAt = now;
      this.#atStart = tiles.map((tile) => ({
        count: tile.shown.count, isCovered: tile.follower.covers(time),
      }));
      return;
    }
    if (now - this.#startedAt < CHECK_EVERY) return;
    this.#judge(tiles, { rate, time, seconds: (now - this.#startedAt) / MILLISECONDS });
    this.#startedAt = null;
  }

  #judge(tiles: readonly ShotTile[], { rate, time, seconds }: {
    rate: number; time: number; seconds: number;
  }): void {
    const shares = tiles.flatMap((tile, index) => {
      const { count, isCovered } = this.#atStart[index];
      if (!isCovered || !tile.follower.covers(time)) return [];
      const videoRate = (tile.clock.framesPerSecond * rate) / tile.angle.replaySpeed;
      const due = Math.min(SCREEN_RATE, videoRate) * seconds;
      return [(tile.shown.count - count) / due];
    });
    if (!shares.length) return;
    this.lowestShare = Math.min(...shares);
    this.#failures = this.lowestShare < FEWEST_PICTURES ? this.#failures + 1 : 0;
    if (this.#failures >= FAILURES_IN_A_ROW) this.isStuttering = true;
  }
}
