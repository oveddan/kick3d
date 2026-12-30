// One tile: a shot's video, drawn on a canvas together with the pose of the very same picture.
import { speedNote } from './angle_strip.js';
import { CloseUp, NO_ZOOM, wantedZoom } from './close_up.js';
import { looseText } from './fit_check.js';
import { MediaFollower } from './media_follower.js';
import { drawingOn, element, markPressed } from './page_parts.js';
import type { ReplayClock } from './replay_clock.js';
import { watchShownFrame } from './shown_frame.js';
import type { ShownFrame } from './shown_frame.js';
import { momentAtFrame } from './scene_model.js';
import type { SeenMoment, ShownAngle } from './scene_model.js';
import type { SceneWorld } from './scene_world.js';
import { isClassic } from './theme.js';
import { NO_CAMERA_TEXT, plainReason } from './verdict_words.js';
import { drawPicture } from './world_drawing.js';
import type { PictureLook } from './world_drawing.js';

const STEP_EVERY = 250; // milliseconds between two pictures of a tile that no longer plays

// What is wanted on the tiles.
export interface TileLook extends PictureLook {
  readonly isCloseUp: boolean;
}

// Returns what the run has for a shot, in a few words.
function stateOf(angle: ShownAngle): string {
  if (angle.isInMotion) return 'camera solved, pose in 3D';
  const camera = angle.moments.length ? 'camera solved, not used in the 3D' : 'no camera';
  return `${camera}${speedNote(angle)}`;
}

export class ShotTile {
  #closeUp = new CloseUp();
  #lastStep = 0;
  readonly angle: ShownAngle;
  readonly clock: ReplayClock;
  readonly world: SceneWorld;
  readonly isMain: boolean;
  readonly video: HTMLVideoElement;
  readonly shown: ShownFrame;
  readonly follower: MediaFollower;
  readonly canvas = element('canvas');
  readonly mark = element('i');
  readonly element: HTMLButtonElement;

  // The tile of the main shot shows the page's own video instead of loading one more copy.
  constructor({ angle, clock, world, videoAddress, onPick }: {
    angle: ShownAngle;
    clock: ReplayClock;
    world: SceneWorld;
    videoAddress: string;
    onPick: (angle: ShownAngle) => void;
  }) {
    const isMain = angle === clock.angle;
    this.angle = angle;
    this.clock = clock;
    this.world = world;
    this.isMain = isMain;
    this.video = isMain ? clock.video : element('video', {
      src: videoAddress, muted: true, playsInline: true, preload: 'auto',
    });
    this.shown = isMain ? clock.shown : watchShownFrame(this.video, clock.framesPerSecond);
    this.follower = new MediaFollower({
      media: this.video, angle, framesPerSecond: clock.framesPerSecond, isVideo: true,
    });
    // the first seek need not wait for the next drawing
    if (!isMain) this.video.addEventListener('loadedmetadata', () => this.#followClock(false));
    this.element = this.#makeElement(onPick);
  }

  #makeElement(onPick: (angle: ShownAngle) => void): HTMLButtonElement {
    const { angle, isMain } = this;
    const description = [angle.kind || angle.description, stateOf(angle)].filter(Boolean).join(', ');
    const title = element(
      'span',
      { className: 'title' },
      element('b', { textContent: angle.name }),
      isClassic ? ` ${description}` : '',
    );
    const ownVideo = isMain ? [] : [this.video];
    const created = element(
      'button',
      {
        type: 'button',
        title: isClassic ? description : `${angle.videoShot}: ${description}`,
        onclick: () => onPick(angle),
      },
      ...ownVideo, this.canvas, title, this.mark,
    );
    markPressed(created, isMain);
    return created;
  }

  // Brings the tile to the clock's moment and draws it.
  update({ look, elapsed, isStepping }: {
    look: TileLook; elapsed: number; isStepping: boolean;
  }): void {
    const { angle, clock, world } = this;
    if (!this.isMain) this.#followClock(isStepping);
    const moment = momentAtFrame(angle, this.shown.number);
    const wanted = look.isCloseUp
      ? wantedZoom({ angle, moment, time: clock.time, world, present: this.#closeUp.zoom }) : NO_ZOOM;
    this.#closeUp.follow(wanted, { elapsed, picture: this.shown.count, clock });
    this.#draw(moment, look);
    this.mark.textContent = this.#remark(moment, look);
  }

  #followClock(isStepping: boolean): void {
    const { time, isPlaying, rate } = this.clock;
    if (!isStepping) {
      this.follower.follow({ time, isPlaying, rate });
      return;
    }
    const now = performance.now();
    if (isPlaying && now - this.#lastStep < STEP_EVERY) return;
    this.#lastStep = now;
    this.follower.step(time);
  }

  #draw(moment: SeenMoment | null, look: TileLook): void {
    const hasPicture = this.#hasPicture();
    drawPicture(drawingOn(this.canvas), {
      angle: this.angle,
      moment: hasPicture ? moment : null,
      video: hasPicture ? this.video : null,
      world: this.world,
      look,
      zoom: this.#closeUp.zoom,
    });
  }

  // Whether the video shows a picture of this shot: while it loads, it stands at the clip's start.
  #hasPicture(): boolean {
    const { firstFrame, lastFrame } = this.angle;
    return this.video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA
      && this.shown.number >= firstFrame && this.shown.number <= lastFrame;
  }

  // Returns why the tile shows no pose just now, or ''.
  #remark(moment: SeenMoment | null, look: TileLook): string {
    if (!this.follower.covers(this.clock.time)) return 'This angle does not cover this moment';
    if (!this.#hasPicture()) return 'Loading';
    if (!look.showsPose) return '';
    if (!this.angle.isInMotion) return `No pose: ${plainReason(this.angle.whyNoPose ?? '')}`;
    return moment ? looseText(this.angle.fit) : NO_CAMERA_TEXT;
  }

  // Lets the browser drop the tile's copy of the video.
  close(): void {
    this.element.remove();
    if (this.isMain) return;
    this.video.removeAttribute('src');
    this.video.load();
  }
}
