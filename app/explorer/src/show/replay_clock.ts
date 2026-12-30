// The page's clock: seconds of the kick, from contact. The video on screen follows it at the rate of
// its own replay (a slow-motion replay runs faster, to stay in step), and the sound is always that of
// the first kick shot, at the same moment. The sound only follows: nothing is ever timed by it.
import {
  FASTEST_PLAYBACK, INTO_FRAME, MILLISECONDS, SLOWEST_PLAYBACK,
} from './constants.js';
import { MediaFollower } from './media_follower.js';
import { watchShownFrame } from './shown_frame.js';
import type { ShownFrame } from './shown_frame.js';
import { frameOfTime, momentAtFrame, timeOfFrame } from './scene_model.js';
import type { SeenMoment, ShownAngle, Span } from './scene_model.js';

// The stretch round contact the page plays and shows on its timeline, in seconds.
const KICK_AXIS: Span = { start: -3, end: 4 };
const FREE_RATE = 0.25; // speed of the free view: the 3D of a kick lasts under a second

export class ReplayClock {
  isPlaying = false;
  // in the free view no video is seen, and the time runs by itself: it can go where no shot does
  isFree = false;
  #lastTick = 0;
  rate = 1;
  #wantedTime = 0;
  #waitingSeek: number | null = null;
  #soundIsOn = false;
  readonly video: HTMLVideoElement;
  readonly sound: HTMLAudioElement;
  readonly framesPerSecond: number;
  readonly angles: readonly ShownAngle[];
  angle: ShownAngle; // the one on screen
  readonly axis: Span; // what the timeline shows
  loop: Span; // what is played over and over
  readonly freeRate: number;
  readonly shown: ShownFrame;
  readonly soundFollower: MediaFollower;

  constructor({
    video, sound, framesPerSecond, angles, soundAngle, axis = KICK_AXIS, freeRate = FREE_RATE,
  }: {
    video: HTMLVideoElement;
    sound: HTMLAudioElement;
    framesPerSecond: number;
    angles: readonly ShownAngle[];
    soundAngle: ShownAngle;
    axis?: Span;
    freeRate?: number;
  }) {
    this.video = video;
    this.sound = sound;
    this.framesPerSecond = framesPerSecond;
    this.angles = angles;
    this.axis = axis;
    this.loop = axis;
    this.freeRate = freeRate;
    this.angle = angles.find((angle) => angle.isInMotion) ?? angles[0];
    this.shown = watchShownFrame(video, framesPerSecond);
    this.soundFollower = new MediaFollower({
      media: sound, angle: soundAngle, framesPerSecond, isVideo: false,
    });
    video.addEventListener('seeked', () => this.#afterSeek());
    this.seek(0);
  }

  // Starts the seek that was asked for while another one was under way.
  #afterSeek(): void {
    if (this.#waitingSeek === null) return;
    const seconds = this.#waitingSeek;
    this.#waitingSeek = null;
    this.video.currentTime = seconds;
  }

  // The present moment, in seconds from contact.
  get time(): number {
    if (this.isFree || !this.isPlaying || this.video.seeking) return this.#wantedTime;
    const middleOfFrame = 0.5;
    const frame = this.video.currentTime * this.framesPerSecond - middleOfFrame;
    return timeOfFrame(this.angle, frame, this.framesPerSecond);
  }

  // The frame of the video that is on screen.
  get shownFrame(): number {
    return this.shown.number;
  }

  // Returns the moment of the picture on screen, or null where the run has no camera for it.
  momentOnScreen(): SeenMoment | null {
    return momentAtFrame(this.angle, this.shownFrame);
  }

  // Returns the moment of the present time, between two pictures of the video if need be, or null.
  // For the 3D without the video: it can move at every drawing, the video only at its own pictures.
  momentBetweenPictures(): SeenMoment | null {
    if (!this.isPlaying || this.video.seeking) return this.momentOnScreen();
    return momentAtFrame(this.angle, frameOfTime(this.angle, this.time, this.framesPerSecond));
  }

  // How many pictures of the video pass in a second at the present speed.
  get picturesPerSecond(): number {
    return (this.framesPerSecond * this.rate) / this.angle.replaySpeed;
  }

  // Returns the moment an angle would show at a time, or null.
  momentOf(angle: ShownAngle, time: number): SeenMoment | null {
    return momentAtFrame(angle, Math.round(frameOfTime(angle, time, this.framesPerSecond)));
  }

  // Whether the picture on screen belongs to the angle that was asked for.
  isPictureReady(): boolean {
    const { firstFrame, lastFrame } = this.angle;
    return !this.video.seeking && this.shownFrame >= firstFrame && this.shownFrame <= lastFrame;
  }

  // Returns the span of an angle's shot in seconds from contact.
  spanOf(angle: ShownAngle): Span {
    return {
      start: timeOfFrame(angle, angle.firstFrame, this.framesPerSecond),
      end: timeOfFrame(angle, angle.lastFrame, this.framesPerSecond),
    };
  }

  // Leaves the video for the free view, at the same moment.
  enterFreeView(): void {
    if (this.isPlaying) this.pause();
    this.isFree = true;
  }

  // Goes to a time, as near as the angle's shot allows.
  seek(time: number): void {
    if (this.isFree) {
      this.#wantedTime = Math.min(this.axis.end, Math.max(this.axis.start, time));
      return;
    }
    const { firstFrame, lastFrame } = this.angle;
    const frame = Math.round(frameOfTime(this.angle, time, this.framesPerSecond));
    const shownFrame = Math.min(lastFrame, Math.max(firstFrame, frame));
    this.#wantedTime = frame === shownFrame
      ? time : timeOfFrame(this.angle, shownFrame, this.framesPerSecond);
    const seconds = (shownFrame + INTO_FRAME) / this.framesPerSecond;
    // one seek at a time, or dragging the timeline would show nothing until it stops
    if (this.video.seeking) this.#waitingSeek = seconds;
    else this.video.currentTime = seconds;
  }

  // Shows another replay angle at a time.
  showAngle(angle: ShownAngle, time: number): void {
    this.isFree = false;
    this.angle = angle;
    this.seek(time);
    this.#setPlaybackRate();
  }

  setRate(rate: number): void {
    this.rate = rate;
    this.#setPlaybackRate();
  }

  #setPlaybackRate(): void {
    const rate = this.rate / this.angle.replaySpeed;
    this.video.playbackRate = Math.min(FASTEST_PLAYBACK, Math.max(SLOWEST_PLAYBACK, rate));
  }

  play(): void {
    if (!this.#isInsideLoop(this.#wantedTime)) this.seek(this.#loopStart());
    this.#setPlaybackRate();
    this.isPlaying = true;
    this.#lastTick = performance.now();
    if (this.isFree) return;
    this.video.play().catch(() => this.pause());
  }

  pause(): void {
    this.#wantedTime = this.time;
    this.isPlaying = false;
    this.video.pause();
    this.sound.pause();
  }

  setSound(isOn: boolean): void {
    this.#soundIsOn = isOn;
    if (!isOn) this.sound.pause();
  }

  // Keeps the loop and the sound; to be called for every picture the page draws.
  tick(): void {
    if (this.isFree && this.isPlaying) this.#runOn();
    if (this.isPlaying && (this.isFree || !this.video.seeking) && !this.#isInsideLoop(this.time)) {
      this.seek(this.#loopStart());
    }
    if (!this.#soundIsOn) return;
    const isPlaying = this.isPlaying && (this.isFree || !this.video.seeking);
    this.soundFollower.follow({ time: this.time, isPlaying, rate: this.rate });
  }

  // Moves the free view's time on by what has passed since the last picture.
  #runOn(): void {
    const now = performance.now();
    this.#wantedTime += ((now - this.#lastTick) / MILLISECONDS) * this.rate;
    this.#lastTick = now;
  }

  #loopStart(): number {
    if (this.isFree) return this.loop.start;
    return Math.max(this.loop.start, this.spanOf(this.angle).start);
  }

  #isInsideLoop(time: number): boolean {
    if (this.isFree) return time >= this.loop.start && time < this.loop.end;
    const span = this.spanOf(this.angle);
    const lastFrameSeconds = this.angle.replaySpeed / this.framesPerSecond;
    const end = Math.min(this.loop.end, span.end - lastFrameSeconds);
    return time >= this.#loopStart() - lastFrameSeconds && time < end;
  }
}
