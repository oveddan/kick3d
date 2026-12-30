// The close-up: enlarges a picture round the kicker, or the ball in a whole move, for as long
// as the scene knows where that is.
import { PICTURE_HEIGHT, PICTURE_WIDTH, pixelsPerMetre, toPicture } from './camera_math.js';
import type { ShownFrame } from './shown_frame.js';
import type { Angle, SeenMoment } from './scene_model.js';
import type { SceneWorld } from './scene_world.js';
import type { Pixel, Place } from './space.js';

// Where the picture's own pixels go, in units of the same pixels.
export interface Zoom {
  readonly scale: number;
  readonly left: number;
  readonly top: number;
}

const PLAYER_SHARE = 0.5; // of the picture's height, for a player of
const PLAYER_METRES = 1.9;
const LEAD = 0.4; // seconds before and after the 3D in which the close-up is held
const EASE_MILLISECONDS = 180; // in which it gets most of the way
export const NO_ZOOM: Zoom = { scale: 1, left: 0, top: 0 };

// Returns the moment on screen; just before or after the 3D, its first or last one; else null.
function momentToAimAt({ angle, moment, time }: {
  angle: Angle; moment: SeenMoment | null; time: number;
}): SeenMoment | null {
  if (!angle.isInMotion) return null;
  if (moment) return moment;
  const first = angle.moments[0];
  const last = angle.moments[angle.moments.length - 1];
  if (time < first.time && time > first.time - LEAD) return first;
  if (time > last.time && time < last.time + LEAD) return last;
  return null;
}

// Returns the zoom that has the player fill half the height, or none away from the 3D. `present` is
// kept where the world has lost its subject for a moment.
export function wantedZoom({ angle, moment, time, world, present }: {
  angle: Angle; moment: SeenMoment | null; time: number; world: SceneWorld; present: Zoom;
}): Zoom {
  const aim = momentToAimAt({ angle, moment, time });
  if (!aim) return NO_ZOOM;
  const subject: Place | null = world.subjectAt(aim.time);
  const pixel = subject && toPicture(aim.camera, subject);
  if (!pixel) return present;
  const [across, down] = pixel;
  const playerPixels = PLAYER_METRES * pixelsPerMetre(aim.camera, subject);
  const fitting = (PLAYER_SHARE * PICTURE_HEIGHT) / playerPixels;
  const scale = Math.min(world.largestZoom, Math.max(1, fitting));
  // never past the picture's edge
  const offset = (size: number, centre: number) => (
    Math.min(0, Math.max(size - size * scale, size / 2 - centre * scale))
  );
  return { scale, left: offset(PICTURE_WIDTH, across), top: offset(PICTURE_HEIGHT, down) };
}

// Returns a zoom part of the way to another one, by the milliseconds that have passed.
function easedZoom(zoom: Zoom, wanted: Zoom, elapsed: number): Zoom {
  return mixedZoom(zoom, wanted, 1 - Math.exp(-elapsed / EASE_MILLISECONDS));
}

// Returns the zoom that is a share of the way from one to another.
export function mixedZoom(from: Zoom, to: Zoom, share: number): Zoom {
  const step = (key: keyof Zoom) => from[key] + (to[key] - from[key]) * share;
  return { scale: step('scale'), left: step('left'), top: step('top') };
}

// The close-up as it moves. Over a video it moves only when the video shows its next picture: if it
// moved in between, the player would slide back and forth on the screen in slow motion.
export class CloseUp {
  zoom = NO_ZOOM;
  #waited = 0; // milliseconds not yet used
  #picture: ShownFrame['count'] | null = null;

  // Moves towards a zoom. `picture` counts the video's pictures; null where there is no video.
  follow(wanted: Zoom, { elapsed, picture, clock }: {
    elapsed: number;
    picture: ShownFrame['count'] | null;
    clock: { readonly isPlaying: boolean; readonly rate: number };
  }): void {
    // while playing, its time is the play's own: the way it moves is the same at every speed
    this.#waited += clock.isPlaying ? elapsed * clock.rate : elapsed;
    if (clock.isPlaying && picture !== null && picture === this.#picture) return;
    this.zoom = easedZoom(this.zoom, wanted, this.#waited);
    this.#waited = 0;
    this.#picture = picture;
  }
}

// Returns where a pixel of the picture goes.
export function zoomedPoint({ scale, left, top }: Zoom, [across, down]: Pixel): Pixel {
  return [across * scale + left, down * scale + top];
}

// Empties a canvas, fits it to its size on the screen, and has it drawn on in pixels of the picture.
export function clearForPicture(context: CanvasRenderingContext2D, zoom: Zoom): void {
  const { canvas } = context;
  const width = Math.round(canvas.clientWidth * devicePixelRatio);
  const height = Math.round(canvas.clientHeight * devicePixelRatio);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.clearRect(0, 0, width, height);
  const unit = width / PICTURE_WIDTH;
  const scale = unit * zoom.scale;
  context.setTransform(scale, 0, 0, scale, unit * zoom.left, unit * zoom.top);
}
