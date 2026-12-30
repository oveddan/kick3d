// Keeps one more video, or the sound, at the same moment of the kick as the page's clock.
import {
  FASTEST_PLAYBACK, INTO_FRAME, MILLISECONDS, SLOWEST_PLAYBACK,
} from './constants.js';
import { frameOfTime, timeOfFrame } from './scene_model.js';
import type { Angle } from './scene_model.js';

const FRAME_ROUNDING = 0.01; // of a frame
const LARGEST_DRIFT = 0.12; // seconds it may be off while playing before it is set right by a seek
const LONGEST_SEEK = 1; // second: a longer wait was the first load, not a seek
const NUDGE_PER_SECOND = 1; // a video that is off plays faster or slower by its drift times this
const LARGEST_NUDGE = 0.1; // but no more than a tenth

// Returns a value held between two others.
const held = (lowest: number, value: number, highest: number) => Math.min(highest, Math.max(lowest, value));

// What it follows: the page's clock at one moment.
interface ClockState {
  readonly time: number;
  readonly isPlaying: boolean;
  readonly rate: number;
}

export class MediaFollower {
  #seekSeconds = 0; // how long the last seek took
  readonly media: HTMLMediaElement;
  readonly angle: Angle;
  readonly framesPerSecond: number;
  readonly isVideo: boolean;
  readonly start: number; // of its shot, in seconds from contact
  readonly end: number;

  // `isVideo`: it is set to the exact frame at rest, and may be nudged; a sound would change its tone.
  constructor({ media, angle, framesPerSecond, isVideo }: {
    media: HTMLMediaElement; angle: Angle; framesPerSecond: number; isVideo: boolean;
  }) {
    this.media = media;
    this.angle = angle;
    this.framesPerSecond = framesPerSecond;
    this.isVideo = isVideo;
    this.start = timeOfFrame(angle, angle.firstFrame, framesPerSecond);
    this.end = timeOfFrame(angle, angle.lastFrame, framesPerSecond);
  }

  // Whether its shot has a picture, or sound, of this time.
  covers(time: number): boolean {
    return time >= this.start && time < this.end;
  }

  // Brings it to the clock's moment. To be called for every picture the page draws.
  follow({ time, isPlaying, rate }: ClockState): void {
    const { media } = this;
    if (!isPlaying || !this.covers(time)) media.pause();
    if (!this.covers(time) || media.seeking || !media.duration) return;
    if (isPlaying) this.#playAt(time, rate);
    else this.#restAt(time);
  }

  #playAt(time: number, rate: number): void {
    const MIDDLE_OF_FRAME = 0.5;
    const { media } = this;
    const playbackRate = rate / this.angle.replaySpeed;
    const frame = frameOfTime(this.angle, time, this.framesPerSecond) + MIDDLE_OF_FRAME;
    const drift = frame / this.framesPerSecond - media.currentTime;
    if (Math.abs(drift) > LARGEST_DRIFT * Math.max(1, playbackRate)) {
      // a seek takes a while, in which the clock goes on: aim ahead by what the last one took
      this.#seek(frame / this.framesPerSecond + this.#seekSeconds * playbackRate);
      return;
    }
    const nudge = this.isVideo ? held(-LARGEST_NUDGE, drift * NUDGE_PER_SECOND, LARGEST_NUDGE) : 0;
    media.playbackRate = held(SLOWEST_PLAYBACK, playbackRate * (1 + nudge), FASTEST_PLAYBACK);
    if (media.paused) media.play().catch(() => {}); // refused before the first click
  }

  // Goes to the exact picture of a time; a sound only waits near it, so that it starts at once.
  #restAt(time: number): void {
    const { media, framesPerSecond } = this;
    const frame = Math.round(frameOfTime(this.angle, time, framesPerSecond));
    const seconds = (frame + INTO_FRAME) / framesPerSecond;
    const frameNow = Math.floor(media.currentTime * framesPerSecond + FRAME_ROUNDING);
    const isThere = this.isVideo
      ? frameNow === frame : Math.abs(media.currentTime - seconds) < LARGEST_DRIFT;
    if (!isThere) this.#seek(seconds);
  }

  // Shows single pictures instead of playing: goes to the clock's moment whenever it is free to.
  step(time: number): void {
    this.media.pause();
    if (this.covers(time) && !this.media.seeking && this.media.duration) this.#restAt(time);
  }

  // Goes to a place, and notes how long that took.
  #seek(seconds: number): void {
    const startedAt = performance.now();
    this.media.addEventListener('seeked', () => {
      const took = (performance.now() - startedAt) / MILLISECONDS;
      this.#seekSeconds = Math.min(LONGEST_SEEK, took);
    }, { once: true });
    this.media.currentTime = seconds;
  }
}
