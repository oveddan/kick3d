// The video on the stage: a shot, or an excerpt of it, that plays once and holds, or one picture held with what was found drawn on it.
import { useEffect, useRef } from 'react';
import type { CSSProperties, RefObject } from 'react';
import type { PlaceOnBar } from '../live/bar_layout.js';
import { frameOnBar } from '../live/bar_layout.js';
import { videoSize } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import type { Stage } from '../live/stage_choice.js';
import type { Excerpt } from '../live/footage.js';
import { excerptOfFrames, footageAround } from '../live/footage.js';
import { INTO_FRAME } from '../show/constants.js';
import { clearedSheet } from './canvas_tools.js';
import { drawHeldPicture } from './draw_picture.js';
import { drawBallPicture } from './draw_ball_picture.js';
import { drawContactInset } from './draw_contact_picture.js';
import type { PageKit } from './page_kit.js';
import { nowSeconds } from './page_kit.js';
import { StageLabel } from './StageLabel.js';
import { useEachFrame } from './use_each_frame.js';

// Whether a stage is shown with the video; the others are drawn beside it.
export const isOnVideo = (stage: Stage) => stage.kind === 'video' || stage.kind === 'picture'
  || (stage.kind === 'nothing' && stage.shot !== null);

export interface VideoStageProps {
  readonly run: Run;
  readonly stage: Stage;
  readonly aimCount: number;
  readonly kit: PageKit;
  readonly video: RefObject<HTMLVideoElement | null>;
  readonly playhead: RefObject<HTMLDivElement | null>;
  readonly onPlayAgain: () => void;
  readonly places: readonly PlaceOnBar[]; // of the shots on the bar, which the playhead goes over
}
export function VideoStage({ run, stage, aimCount, kit, video, playhead, places, onPlayAgain }: VideoStageProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const label = useRef<HTMLDivElement>(null);
  const arrivedAt = useRef<number | null>(null); // when the held picture was there
  const source = run.localVideo ?? run.video?.url; // not videoSource: a dropped file plays before its `video` event is in
  const isShown = isOnVideo(stage);
  const excerpt = excerptOf(run, stage);
  useVideoSource(video, source);
  useVideoPosition(video, { source, isShown, aimCount, ...excerpt, rate: stage.kind === 'picture' && stage.of === 'ball' ? BALL_RATE : 1 }, () => { arrivedAt.current = null; });

  useEachFrame(() => {
    const player = video.current;
    if (!player || !run.video) return;
    const frame = player.currentTime * run.video.fps;
    if (label.current) label.current.hidden = !isInShot(run, stage, frame);
    movePlayhead(playhead.current, isShown ? frame : null, places);
    const sheet = clearedSheet(canvas.current);
    if (!sheet) return;
    if (stage.kind === 'picture' && stage.of === 'ball' && run.ball && player.readyState >= 2) {
      const camera = run.cameras.get(stage.shot)?.numbers ?? null;
      drawHeldPicture(sheet, run, { of: 'ball', shot: stage.shot, frame: Math.floor(frame), shownFor: Infinity }, player, kit);
      drawBallPicture(sheet, { ball: run.ball, shot: stage.shot, frame: Math.floor(frame), camera, video: player }, kit);
    } else if (stage.kind === 'picture' && isAtFrame(player, stage.frame, run.video.fps)) {
      arrivedAt.current ??= nowSeconds();
      const shownFor = run.stored ? Infinity : nowSeconds() - arrivedAt.current;
      drawHeldPicture(sheet, run, { of: stage.of, shot: stage.shot, frame: stage.frame, isLinesOnly: stage.isLinesOnly === true, shownFor }, player, kit);
      if (stage.of === 'contact') drawContactInset(sheet, run, stage.shot, stage.frame, player);
    }
  });
  const [width, height] = videoSize(run);
  return (
    <section id="stage" hidden={!isShown} onClick={stage.kind === 'video' ? onPlayAgain : undefined}>
      <div id="frame" style={{ '--shape': width / height } as CSSProperties /* a cast: React's type has no names for custom properties */}>
        <video id="video" ref={video} muted playsInline preload="auto" />
        <canvas id="draw" ref={canvas} />
        <StageLabel stage={stage} label={label} />
      </div>
    </section>
  );
}

// Returns the excerpt that a stage plays: up to the held picture, or of a shot behind the words that it has no result.
function excerptOf(run: Run, stage: Stage): Excerpt {
  if (stage.kind === 'video') return stage.excerpt;
  if (stage.kind === 'picture') return excerptOfFrames(run, stage.playsFrom ?? stage.frame, stage.frame);
  return footageAround(run, 'shot' in stage ? stage.shot ?? 0 : 0, null);
}
// Whether the video is still in the shot that its label names: it plays on into the next one.
function isInShot(run: Run, stage: Stage, frame: number): boolean {
  const frames = stage.kind === 'video' && stage.shot !== null ? run.shots[stage.shot] : undefined;
  return !frames || (frame >= frames[0] - 1 && frame <= frames[1] + 1);
}
// Moves the mark on the shot bar to a frame; null: no picture of the video is on show; there is no mark then, nor where the frame's shot is not on the bar.
function movePlayhead(playhead: HTMLDivElement | null, frame: number | null, places: readonly PlaceOnBar[]): void {
  if (!playhead) return;
  const share = frame === null ? null : frameOnBar(places, frame);
  playhead.hidden = share === null;
  if (share !== null) playhead.style.left = `${100 * Math.min(1, share)}%`;
}
const isAtFrame = (player: HTMLVideoElement, frame: number, fps: number) => player.paused && !player.seeking && player.readyState >= 2 && Math.abs(player.currentTime * fps - frame - INTO_FRAME) < 0.6;

// Opens the video, and lets go of it when another one takes its place or the stage goes away.
function useVideoSource(video: RefObject<HTMLVideoElement | null>, source: string | undefined): void {
  useEffect(() => {
    const player = video.current;
    if (!player || !source) return undefined;
    player.src = source;
    return () => {
      player.pause();
      player.removeAttribute('src');
      player.load();
    };
  }, [video, source]);
}
const BALL_RATE = 0.25; // the flight lasts a fifth of a second
const END_ROUNDING = 0.02; // seconds
interface VideoPosition extends Excerpt {
  readonly source: string | undefined;
  readonly isShown: boolean;
  readonly aimCount: number;
  readonly rate: number;
}
// Plays the excerpt that the stage wants, and holds at its end; played on from there, it starts anew.
function useVideoPosition(video: RefObject<HTMLVideoElement | null>, position: VideoPosition, onMove: () => void): void {
  const { source, isShown, from, to, rate, aimCount } = position;
  const latest = useRef({ from, to });
  useEffect(() => {
    const player = video.current;
    if (!player || !source) return;
    latest.current = { from, to };
    onMove();
    player.playbackRate = rate;
    if (!isShown) { player.pause(); return; }
    player.currentTime = from;
    if (from === to) player.pause();
    else player.play().catch(() => undefined); // asked to stop meanwhile: the picture stays
  }, [video, source, isShown, from, to, rate, aimCount]);
  useEffect(() => {
    const player = video.current;
    if (!player) return undefined;
    const startAnew = () => { if (player.currentTime >= latest.current.to - END_ROUNDING) player.currentTime = latest.current.from; };
    const holdAtEnd = () => {
      if (player.paused || player.seeking || player.currentTime < latest.current.to) return;
      player.pause();
      player.currentTime = latest.current.to; // the very picture
    };
    player.addEventListener('play', startAnew);
    player.addEventListener('timeupdate', holdAtEnd); // also while the page is hidden, when timers are slow
    const watch = setInterval(holdAtEnd, 15);
    return () => { player.removeEventListener('play', startAnew); player.removeEventListener('timeupdate', holdAtEnd); clearInterval(watch); };
  }, [video]);
}
