// The clips that a 3D result was made from, beside it and in step with it: one clock, the same instant in every picture.
import { useEffect, useRef } from 'react';
import type { CSSProperties, RefObject } from 'react';
import type { Dispatch } from '../live/page_state.js';
import { framesPerSecond, videoSource } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import type { SourceView } from '../live/source_views.js';
import { coveredBy, footageRate, instantOfFrame, isStill, videoSecondAt } from '../live/source_views.js';
import type { RestingPicture } from '../live/clip_at_time.js';
import { isOfMove, isOutside, restingAt, restWords } from '../live/clip_at_time.js';
import { drawingOn } from '../show/page_parts.js';
import { clearedSheet, pictureOf } from './canvas_tools.js';
import { ClipFollower } from './clip_follower.js';
import type { PictureShown } from './draw_source.js';
import { drawSource } from './draw_source.js';
import { FrameReader } from './frame_reader.js';
import { nowSeconds } from './page_kit.js';
import type { Player } from './playback.js';
import type { SourceMarks } from './source_marks.js';
import { showWords, useEachFrame } from './use_each_frame.js';

interface SourcesProps {
  readonly run: Run;
  readonly views: readonly SourceView[]; // those that were left out last
  readonly marks: SourceMarks;
  readonly player: Player | null; // null: one instant, the contact
  readonly startsAt: number; // the first second of its clock
  readonly slowerAt?: (time: number) => number;
  readonly colourOf: (shot: number) => string;
  readonly dispatch: Dispatch;
}
export function Sources({ run, views, marks, player, startsAt, slowerAt, colourOf, dispatch }: SourcesProps) {
  const tiles = useRef(new Map<number, HTMLButtonElement>());
  const clips = useClips(run, views);
  const rests = useRestingPictures(run, views);
  const fps = framesPerSecond(run);
  useEachFrame(() => {
    const time = player ? player.time ?? startsAt : 0;
    const plays = player !== null && player.plays && !player.isHeld && !player.isWaiting && player.rested === 0;
    const speed = player ? 1 / player.slower / (slowerAt?.(time) ?? 1) : 1;
    for (const view of views) {
      const [tile, clip] = [tiles.current.get(view.shot), clips.current.get(view.shot)];
      if (!tile || !clip) continue;
      const { from, to } = coveredBy(view);
      const second = videoSecondAt(view, time, fps);
      if (second !== null) clip.follow({ second, plays: plays && !isStill(view) && time >= from && time < to, rate: speed * footageRate(view, fps) });
      const wanted = isOfMove(view) ? restingAt(view, time) : null;
      const picture = wanted && rests.current.get(nameOf(wanted));
      const resting = picture ? wanted : null; // until it is read the clip holds its own picture
      const canvas = tile.querySelector('canvas');
      if (picture && resting) drawInstant(canvas, { picture, pictureWidth: picture.width }, resting.view, 0, marks, false);
      else drawClip(canvas, clip, view, marks, view.why !== null || (!isOfMove(view) && isOutside(view, time)));
      if (isOfMove(view)) showWords(tile.querySelector<HTMLElement>('.rest'), restWords(view, time, resting));
    }
    if (player) player.isWaiting = hasToWait([...clips.current.values()], player);
  });
  useEffect(() => () => { if (player) player.isWaiting = false; }, [player]);
  const tileOf = (view: SourceView) => {
    const { shot, why } = view;
    return <button
      key={shot} type="button" ref={(element) => { if (element) tiles.current.set(shot, element); else tiles.current.delete(shot); }}
      onClick={() => dispatch({ type: 'shot clicked', shot })}
    >
      <canvas />
      <span><b style={why === null ? { background: colourOf(shot) } : undefined}>Shot {shot + 1}</b>{why !== null && ` ${marks.shape === 'wide' ? 'Not used: ' : ''}${why}`}{why === null && marks.noteOf?.(shot) && <i>{marks.noteOf(shot)}</i>}{isOfMove(view) && <i className="rest" />}</span>
    </button>;
  };
  const row = (name: string, shown: readonly SourceView[], columns: number) => shown.length > 0 && (
    <div className={name} style={{ '--columns': columns } as CSSProperties /* a cast: as in VideoStage */}>{shown.map(tileOf)}</div>
  );
  const used = views.filter(({ why }) => why === null);
  const leftOut = views.filter(({ why }) => why !== null);
  return (
    <div id="sources">
      {marks.shape === 'wide' ? row('used', views, Math.min(2, views.length)) : <>{row('used', used, Math.min(4, used.length))}{leftOut.length > 0 && <p>Not used in the 3D</p>}{row('left', leftOut, Math.max(2, leftOut.length))}</>}
    </div>
  );
}

const LONGEST_WAIT = 0.7; // seconds
// Whether the clock has to stand still for clips that are still on their way to its time: at the start, and after a jump.
export function hasToWait(clips: readonly ClipFollower[], player: Player): boolean {
  if (!clips.some((clip) => clip.isSeeking)) { player.waitsSince = null; return false; }
  player.waitsSince ??= nowSeconds();
  return nowSeconds() - player.waitsSince < LONGEST_WAIT;
}
// Draws the picture that a clip shows, with the marks of that very picture. Where there is none, the last one stays.
function drawClip(canvas: HTMLCanvasElement | null, clip: ClipFollower, view: SourceView, marks: SourceMarks, isGreyed: boolean): void {
  const frame = clip.frameShown();
  const instant = frame === null ? null : instantOfFrame(view, frame);
  if (instant !== null) drawInstant(canvas, { picture: clip.video, pictureWidth: clip.video.videoWidth }, view, instant, marks, isGreyed, frame);
}
function drawInstant(canvas: HTMLCanvasElement | null, picture: PictureShown, view: SourceView, instant: number, marks: SourceMarks, isGreyed: boolean, frame = view.frames[instant] ?? null): void {
  const crop = marks.cropAt(view, instant);
  if (frame === null || !crop) return;
  const sheet = clearedSheet(canvas);
  if (sheet) drawSource(sheet, picture, crop, marks.marksAt(view, instant, frame), isGreyed);
}
const nameOf = ({ view }: RestingPicture) => String(view.frames[0]); // the frames of the video: no two shots share one
// Reads the pictures that the clips rest on, each once.
function useRestingPictures(run: Run, views: readonly SourceView[]): RefObject<ReadonlyMap<string, HTMLCanvasElement>> {
  const pictures = useRef(new Map<string, HTMLCanvasElement>());
  const source = videoSource(run);
  const fps = framesPerSecond(run);
  const frames = views.flatMap((view) => (isOfMove(view) ? [view.before, view.after] : [])).filter((rest) => rest !== null).map(nameOf).join();
  useEffect(() => {
    if (!source || !frames) return undefined;
    const reader = new FrameReader(source, fps);
    for (const name of frames.split(',')) reader.want({ key: name, frame: Number(name), rank: 0, take: (video) => { pictures.current.set(name, copyOf(video)); } });
    return () => { reader.close(); pictures.current = new Map(); };
  }, [source, fps, frames]);
  return pictures;
}
function copyOf(video: HTMLVideoElement): HTMLCanvasElement {
  const copy = pictureOf(video.videoWidth, video.videoHeight);
  drawingOn(copy).drawImage(video, 0, 0);
  return copy;
}
// Opens one clip for each view, and closes them with the stage.
function useClips(run: Run, views: readonly SourceView[]): RefObject<ReadonlyMap<number, ClipFollower>> {
  const clips = useRef<ReadonlyMap<number, ClipFollower>>(new Map());
  const source = videoSource(run);
  const fps = framesPerSecond(run);
  const shots = views.map(({ shot }) => shot).join();
  useEffect(() => {
    if (!source || !shots) return undefined;
    const opened = new Map(shots.split(',').map((shot) => [Number(shot), new ClipFollower(source, fps)]));
    clips.current = opened;
    return () => { for (const clip of opened.values()) clip.close(); clips.current = new Map(); };
  }, [source, fps, shots]);
  return clips;
}
