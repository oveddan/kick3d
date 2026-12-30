// The pictures of one view through the kick, with the kicker near by: read a little ahead of the clock when that view is
// on show, and let go of again beyond a budget. A picture of 1280 x 720 takes 3.5 MB, and a run has a few hundred.
import type { Pixel } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import { drawingOn } from '../show/page_parts.js';
import { PICTURE_HEIGHT, PICTURE_WIDTH } from '../show/camera_math.js';
import { pictureOf } from './canvas_tools.js';
import { FrameReader } from './frame_reader.js';

const LOOK_AHEAD = 12; // pictures
const MOST_BYTES = 240 * 2 ** 20;
const NEAR_AT_MOST = 900; // pixels

export interface FilmPicture {
  readonly whole: HTMLCanvasElement;
  readonly near: HTMLCanvasElement; // a square round the kicker
  readonly centre: Pixel; // of that square, and its side, in pixels of 1920 x 1080
  readonly side: number;
}
export type FilmPictures = ReadonlyMap<number, FilmPicture>; // by frame
// Where the kicker is in one picture.
export interface CloseUp { readonly frame: number; readonly centre: Pixel; readonly side: number }

const bytesOf = ({ whole, near }: FilmPicture) => 4 * (whole.width * whole.height + near.width * near.height);
// A canvas gives its memory back at once when it has no size.
function letGo({ whole, near }: FilmPicture): void {
  for (const canvas of [whole, near]) canvas.width = canvas.height = 0;
}
// Whether a picture taken earlier still shows the kicker: a later motion can put him somewhere else.
const isFramed = (picture: FilmPicture, { centre, side }: CloseUp) => (
  Math.hypot(picture.centre[0] - centre[0], picture.centre[1] - centre[1]) < 0.1 * side && Math.abs(picture.side - side) < 0.2 * side
);

export class Film {
  private readonly url: string;
  private readonly framesPerSecond: number;
  private readonly videoSize: readonly [number, number];
  private reader: FrameReader | null = null; // opened with the first view that is on show
  private readonly views = new Map<number, Map<number, FilmPicture>>(); // by shot
  private readonly unreadable = new Set<number>(); // frames
  private bytes = 0;
  private asked = '';
  private ahead: readonly CloseUp[] = [];
  constructor(url: string, framesPerSecond: number, videoSize: readonly [number, number]) {
    this.url = url;
    this.framesPerSecond = framesPerSecond;
    this.videoSize = videoSize;
  }
  picturesOf(shot: number): FilmPictures { return this.views.get(shot) ?? new Map(); }

  // Reads what comes next in a view: called for every frame of the screen, with the moment its clock stands at.
  follow(shot: number, closeUps: readonly (CloseUp | null)[], moment: number): void {
    this.ahead = [...closeUps.slice(moment), ...closeUps.slice(0, moment)].slice(0, LOOK_AHEAD).filter((closeUp) => closeUp !== null);
    const known = this.views.get(shot);
    const missing = this.ahead.filter((closeUp) => {
      const picture = known?.get(closeUp.frame);
      return !this.unreadable.has(closeUp.frame) && !(picture && isFramed(picture, closeUp));
    });
    const asked = `${shot}: ${missing.map(({ frame }) => frame).join()}`;
    if (asked === this.asked) return;
    this.asked = asked;
    if (missing.length) this.reader ??= new FrameReader(this.url, this.framesPerSecond);
    this.reader?.wantOnly(missing.map((closeUp, rank) => ({
      key: `${shot} ${closeUp.frame}`, frame: closeUp.frame, rank,
      take: (video) => this.keep(shot, closeUp.frame, this.pictureFrom(video, closeUp)),
      skip: () => this.unreadable.add(closeUp.frame),
    })));
  }
  close(): void {
    this.reader?.close();
    for (const pictures of this.views.values()) for (const picture of pictures.values()) letGo(picture);
    this.views.clear();
  }

  private pictureFrom(video: HTMLVideoElement, { centre, side }: CloseUp): FilmPicture {
    const across = this.videoSize[0] / PICTURE_WIDTH;
    const down = this.videoSize[1] / PICTURE_HEIGHT;
    const whole = pictureOf(1280, 720);
    drawingOn(whole).drawImage(video, 0, 0, whole.width, whole.height);
    const nearSide = Math.max(1, Math.min(NEAR_AT_MOST, side * across));
    const near = pictureOf(nearSide, nearSide);
    drawingOn(near).drawImage(video, (centre[0] - side / 2) * across, (centre[1] - side / 2) * down, side * across, side * down, 0, 0, near.width, near.height);
    return { whole, near, centre, side };
  }
  private keep(shot: number, frame: number, picture: FilmPicture): void {
    const pictures = this.views.get(shot) ?? new Map<number, FilmPicture>();
    this.views.set(shot, pictures);
    this.drop(pictures, frame);
    pictures.set(frame, picture);
    this.bytes += bytesOf(picture);
    this.makeRoom(shot);
  }
  private drop(pictures: Map<number, FilmPicture>, frame: number): void {
    const picture = pictures.get(frame);
    if (!picture) return;
    this.bytes -= bytesOf(picture);
    pictures.delete(frame);
    letGo(picture);
  }
  // Lets go of other views first, then of what this one read longest ago.
  private makeRoom(shotOnShow: number): void {
    const needed = new Set(this.ahead.map(({ frame }) => frame));
    const shots = [...this.views.keys()].sort((first, second) => Number(first === shotOnShow) - Number(second === shotOnShow));
    for (const shot of shots) {
      const pictures = present(this.views.get(shot));
      for (const frame of [...pictures.keys()]) {
        if (this.bytes <= MOST_BYTES) return;
        if (shot !== shotOnShow || !needed.has(frame)) this.drop(pictures, frame);
      }
    }
  }
}
