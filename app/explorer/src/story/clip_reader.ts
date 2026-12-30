// Reads the pictures of the clips out of the video, once, into small bitmaps: with them in memory many clips play in
// step, with nothing to decode while the scene runs. Copies of the video that are never shown do the reading:
// one looks up the single pictures, the others play through the clips.
import type { Area, ContactViews } from './contact_views.js';
import type { FrameJob } from '../live_react/frame_reader.js';
import { FrameReader } from '../live_react/frame_reader.js';
import { RangePlayer } from './range_player.js';
import type { Crop } from './layouts.js';
import type { Clip } from './story_model.js';
import { LONGEST_FOOTAGE_SECONDS, PREVIEW_SECONDS, LEAD_FROM, TOGETHER_FROM, TOGETHER_TO } from './story_model.js';

// All pictures of whole frames have one width: a card that goes from a still to the playing clip must not change its sharpness.
const PICTURE_WIDTHS = { finished: 640, live: 512 }; // live: many more clips are kept
const CLOSE_UP_SIDE = 448;
const PLAYERS = 5; // clips that are read side by side
const LIVE_FRAMES_EACH_SECOND = 25; // of a clip; for a finished run every frame is read
const CLOSE_UP_WIDTH = 640;

const INTO_STEP = 0.25;
const FOOT_WIDTH = 224;
const nameOf = ({ left, top, width }: Area) => [left, top, width].map(Math.round).join();

export interface CloseUpWanted { readonly clip: Clip; readonly crop: Crop }
export class ClipReader {
  private readonly reader: FrameReader;
  private readonly players: readonly RangePlayer[];
  private readonly framesPerSecond: number;
  private readonly frames = new Map<number, ImageBitmap>(); // by frame of the video
  private readonly feet = new Map<number, ImageBitmap>(); // the foot and the ball, by frame of the video
  private readonly footAreas = new Map<number, { readonly clip: Clip; readonly area: Area }>(); // by shot
  private readonly contacts = new Map<number, ImageBitmap>(); // the kicker with the ball at contact, by shot
  private readonly stills = new Map<number, ImageBitmap>(); // by shot
  private readonly closeUps = new Map<number, ImageBitmap>(); // by shot
  private readonly asked = new Set<number>(); // frames of clips
  private readonly known = new Map<string, string>(); // what each single picture was last asked as
  private readonly open = new Set<string>(); // single pictures asked for and not here yet
  private wanted = 0;
  private answered = 0;
  private isClosed = false;
  private readonly isLive: boolean;
  private readonly pictureWidth: number;
  private readonly step: number; // from one frame that is read to the next
  constructor(url: string, framesPerSecond: number, isLive: boolean) {
    this.isLive = isLive;
    this.pictureWidth = isLive ? PICTURE_WIDTHS.live : PICTURE_WIDTHS.finished;
    this.step = isLive ? Math.max(1, Math.round(framesPerSecond / LIVE_FRAMES_EACH_SECOND)) : 1;
    this.framesPerSecond = framesPerSecond;
    this.reader = new FrameReader(url, framesPerSecond);
    const take = (frame: number, video: HTMLVideoElement) => {
      this.keep(video, this.frames, frame, this.pictureWidth);
      const area = [...this.footAreas.values()].find(({ clip }) => frame >= clip.firstFrame && frame <= clip.lastFrame)?.area;
      if (area) this.keep(video, this.feet, frame, FOOT_WIDTH, area);
    };
    this.players = Array.from({ length: PLAYERS }, () => new RangePlayer(url, framesPerSecond, take, ({ frames }) => { this.answered += frames.length; }));
  }
  // Asks for the pictures of these clips that it was not asked for before: the stills first, then the kicker enlarged (at once
  // while a run is being made: the scene stands at him by then),
  // and beside them the clips. While a run is being made it is asked again with every result.
  want(clips: readonly Clip[], playing: readonly Clip[], closeUps: readonly CloseUpWanted[], views: ContactViews, previews: readonly Clip[] = []): void {
    this.forgetAllBut([...playing.flatMap((clip) => this.framesOf(clip)), ...previews.flatMap((clip) => this.previewFramesOf(clip))]);
    for (const clip of clips) {
      if (this.isNew(`still ${clip.shot}`, String(clip.stillFrame))) this.ask(this.job(`still ${clip.shot}`, clip.stillFrame, clip.contactFrame === null ? 1 : 0, this.stills, clip.shot, this.pictureWidth));
    }
    for (const { clip, crop } of closeUps) {
      if (this.isNew(`close-up ${clip.shot}`, [clip.stillFrame, ...[crop.left, crop.top, crop.side].map(Math.round)].join())) this.ask(this.job(`close-up ${clip.shot}`, clip.stillFrame, this.isLive ? 0 : 2, this.closeUps, clip.shot, CLOSE_UP_SIDE, { left: crop.left, top: crop.top, width: crop.side, height: crop.side }));
    }
    for (const clip of playing) {
      const view = views.get(clip.shot);
      if (!view) continue;
      if (this.isNew(`contact ${clip.shot}`, `${clip.stillFrame} ${nameOf(view.wide)}`)) this.ask(this.job(`contact ${clip.shot}`, clip.stillFrame, 0, this.contacts, clip.shot, CLOSE_UP_WIDTH, view.wide));
      if (!view.foot || !this.isNew(`foot ${clip.shot}`, nameOf(view.foot))) continue;
      this.footAreas.set(clip.shot, { clip, area: view.foot });
      for (const frame of this.framesOf(clip)) this.asked.delete(frame); // read again, now with the foot
    }
    for (const wantedFrames of [...playing.map((clip) => this.framesOf(clip)), ...previews.map((clip) => this.previewFramesOf(clip))]) {
      const frames = wantedFrames.filter((frame) => !this.asked.has(frame));
      if (!frames.length) continue;
      for (const frame of frames) this.asked.add(frame);
      this.wanted += frames.length;
      this.players.reduce((least, player) => (player.load < least.load ? player : least)).add({ frames });
    }
  }
  private isNew(name: string, what: string): boolean {
    if (this.known.get(name) === what) return false;
    this.known.set(name, what);
    return true;
  }
  private ask(job: FrameJob): void {
    if (this.open.has(job.key)) this.answered++; // the reader drops the older one with the same key
    this.open.add(job.key);
    this.wanted++;
    this.reader.want(job);
  }
  get share(): number { return this.wanted ? this.answered / this.wanted : 1; }
  hasStills(clips: readonly Clip[]): boolean { return clips.every(({ shot }) => this.stills.has(shot) || !this.open.has(`still ${shot}`) && this.known.has(`still ${shot}`)); }
  get isReady(): boolean { return this.answered >= this.wanted && this.wanted > 0; }
  footAt(frame: number): ImageBitmap | null { return this.feet.get(frame) ?? null; }
  contactOf(shot: number): ImageBitmap | null { return this.contacts.get(shot) ?? null; }
  stillOf(shot: number): ImageBitmap | null { return this.stills.get(shot) ?? null; }
  closeUpOf(shot: number): ImageBitmap | null { return this.closeUps.get(shot) ?? null; }
  // Returns the frame that a clip shows at a time from the contact, and its picture; if it is missing, the one next to it.
  // Every frame that was read stays equally long: the times fall into its middle, not onto the change to the next.
  playingAt(clip: Clip, time: number, zeroFrame = clip.zeroFrame): { readonly frame: number; readonly picture: ImageBitmap } | null {
    const wanted = zeroFrame + Math.floor(time * this.framesPerSecond / this.step + INTO_STEP) * this.step;
    const frame = Math.max(clip.firstFrame, Math.min(clip.lastFrame, wanted));
    for (let off = 0; off < 6; off++) for (const candidate of off ? [frame - off, frame + off] : [frame]) {
      const picture = this.frames.get(candidate);
      if (picture && candidate >= clip.firstFrame && candidate <= clip.lastFrame) return { frame: candidate, picture };
    }
    return null;
  }
  // Returns the picture of a stretch from the middle of a shot, for as long as nothing better is known of it.
  previewAt(clip: Clip, time: number): { readonly frame: number; readonly picture: ImageBitmap } | null {
    const frames = this.previewFramesOf(clip);
    const at = Math.min(frames.length - 1, Math.floor(time * this.framesPerSecond / this.step + INTO_STEP));
    for (let off = 0; off < 6; off++) for (const index of off ? [at - off, at + off] : [at]) {
      const frame = frames[index];
      const picture = frame === undefined ? undefined : this.frames.get(frame);
      if (frame !== undefined && picture) return { frame, picture };
    }
    return null;
  }
  hasClip(clip: Clip): boolean {
    const frames = this.framesOf(clip);
    return frames.length > 0 && frames.filter((frame) => this.frames.has(frame)).length > frames.length * 0.7;
  }
  close(): void {
    this.isClosed = true;
    for (const reader of [this.reader, ...this.players]) reader.close();
    for (const pictures of [this.frames, this.feet, this.contacts, this.stills, this.closeUps]) { for (const picture of pictures.values()) picture.close(); pictures.clear(); }
  }

  private framesOf(clip: Clip): number[] {
    if (clip.contactFrame === null) return [];
    const [first, last] = [this.isLive ? TOGETHER_FROM : LEAD_FROM, TOGETHER_TO].map((time) => Math.round(time * this.framesPerSecond / this.step)) as [number, number];
    return Array.from({ length: last - first + 1 }, (_, index) => clip.zeroFrame + (first + index) * this.step).filter((frame) => frame >= clip.firstFrame && frame <= clip.lastFrame).slice(0, this.mostFrames);
  }
  // No clip can play for longer than allowed: more of it is never read.
  private get mostFrames(): number { return Math.floor(LONGEST_FOOTAGE_SECONDS * this.framesPerSecond / this.step); }
  private previewFramesOf({ firstFrame, lastFrame }: Clip): number[] {
    const count = Math.min(this.mostFrames, Math.round(PREVIEW_SECONDS * this.framesPerSecond / this.step));
    const first = Math.max(firstFrame, ((firstFrame + lastFrame) >> 1) - (count * this.step >> 1));
    return Array.from({ length: count }, (_, index) => first + index * this.step).filter((frame) => frame <= lastFrame);
  }
  // Lets go of the frames that are played no more. One that is wanted again later is read again.
  private forgetAllBut(frames: readonly number[]): void {
    const wanted = new Set(frames);
    const isWanted = (frame: number) => wanted.has(frame);
    for (const pictures of [this.frames, this.feet]) for (const [frame, picture] of pictures) if (!isWanted(frame)) { picture.close(); pictures.delete(frame); this.asked.delete(frame); }
  }
  private job(key: string, frame: number, rank: number, into: Map<number, ImageBitmap>, name: number, width: number, crop?: Area): FrameJob {
    return { key, frame, rank, skip: () => this.settle(key), take: (video) => { this.keep(video, into, name, width, crop); this.settle(key); } };
  }
  private settle(key: string): void { this.answered++; this.open.delete(key); }
  // Keeps the picture that the video shows now, or a part of it, made small.
  private keep(video: HTMLVideoElement, into: Map<number, ImageBitmap>, name: number, width: number, crop?: Area): void {
    if (this.isClosed) return;
    const scale = video.videoWidth / 1920; // the run's pixels are those of a picture 1920 wide
    const height = crop ? Math.round(width * crop.height / crop.width) : Math.round(width * video.videoHeight / video.videoWidth);
    const canvas = new OffscreenCanvas(width, height);
    const drawing = canvas.getContext('2d');
    if (crop) drawing?.drawImage(video, crop.left * scale, crop.top * scale, crop.width * scale, crop.height * scale, 0, 0, width, height);
    else drawing?.drawImage(video, 0, 0, width, height);
    into.get(name)?.close();
    into.set(name, canvas.transferToImageBitmap());
  }
}
