// A shot's own clip with the 3D on it, seen by the shot's camera. A drag takes the eye out of that camera: the picture goes and
// the 3D stays, plays on and turns; C, or the button, brings the eye back into the camera and the picture with it.
import { useEffect, useMemo, useRef } from 'react';
import type { PointerEvent, RefObject } from 'react';
import type { ClipEye } from '../live/clip_eye.js';
import { clipEye, orbitOfCamera } from '../live/clip_eye.js';
import { boundsThrough, fitPicture } from '../live/clip_views.js';
import type { Dispatch } from '../live/page_state.js';
import type { Orbit } from '../live/pitch_3d.js';
import { between } from '../live/pitch_3d.js';
import { framesPerSecond, videoSource } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import type { SourceView } from '../live/source_views.js';
import { coveredBy, footageRate, instantOfFrame, isStill, videoSecondAt } from '../live/source_views.js';
import { PICTURE_HEIGHT, PICTURE_WIDTH, transformOntoCorners } from '../show/camera_math.js';
import type { Pixel } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import { clearedSheet } from './canvas_tools.js';
import { ClipFollower } from './clip_follower.js';
import type { ClipContent } from './draw_clip_3d.js';
import { drawClip } from './draw_clip_3d.js';
import type { PageKit } from './page_kit.js';
import { nowSeconds } from './page_kit.js';
import type { Player } from './playback.js';
import { nearestMoment } from './playback.js';
import { hasToWait } from './Sources.js';
import { useEachFrame } from './use_each_frame.js';

interface ClipIn3dProps {
  readonly run: Run;
  readonly view: SourceView;
  readonly content: ClipContent;
  readonly player: Player; // of the clock; a view with one picture only stays at contact
  readonly slowerAt: (time: number) => number;
  readonly isOut: boolean; // of the shot's camera
  readonly kit: PageKit;
  readonly dispatch: Dispatch;
}
const WAY_LASTS = 0.8; // seconds, out of the camera or back into it
const PICTURE_GOES_BY = 0.7; // of that way
const smooth = (share: number) => share * share * (3 - 2 * share);

export function ClipIn3d({ run, view, content, player, slowerAt, isOut, kit, dispatch }: ClipIn3dProps) {
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const clip = useClip(host, run);
  const way = useRef({ share: 0, clock: nowSeconds() }); // 0: in the camera, 1: free of it
  const free = useRef<Orbit | null>(null); // null: in the camera
  const bounds = useMemo(() => boundsThrough(view, content.placesAt), [view, content]);
  const fps = framesPerSecond(run);
  const still = isStill(view);
  const { from, to } = coveredBy(view);

  useEachFrame(() => {
    const follower = clip.current;
    const sheet = clearedSheet(canvas.current);
    if (!sheet || !follower) return;
    const now = nowSeconds();
    const step = kit.isCalm ? 1 : Math.min(0.1, now - way.current.clock) / WAY_LASTS;
    way.current = { clock: now, share: between(0, way.current.share + (isOut ? step : -step), 1) };
    const time = still ? 0 : between(from, player.time ?? from, to);
    const plays = !still && player.plays && !player.isHeld && !player.isWaiting && player.rested === 0 && time < to;
    const second = videoSecondAt(view, time, fps);
    if (second !== null) follower.follow({ second, plays, rate: footageRate(view, fps) / player.slower / slowerAt(time) });
    if (!still) player.isWaiting = hasToWait([follower], player);
    const share = smooth(way.current.share);
    const frame = follower.frameShown();
    const shown = frame === null ? null : instantOfFrame(view, frame); // the instant of the very picture that is on show
    const instant = shown ?? nearestMoment(view.times, time);
    const camera = view.cameras[instant] ?? view.cameras.find((other) => other !== null);
    if (!camera) return;
    const drawnAt = shown === null ? time : present(view.times[shown]) * (1 - share) + time * share;
    const middle = content.freeEye(sheet, drawnAt, free.current ?? { turn: 0, tilt: 0.2, distance: content.opensAt }).middle;
    if (way.current.share === 0 && !isOut) free.current = null; else free.current ??= { ...orbitOfCamera(camera, middle), distance: content.opensAt };
    const orbit = free.current ?? { ...orbitOfCamera(camera, middle), distance: content.opensAt };
    const eye = clipEye(camera, content.freeEye(sheet, drawnAt, orbit), fitPicture(bounds, sheet), share, sheet);
    placePicture(follower.video, eye, shown === null ? 0 : 1 - way.current.share / PICTURE_GOES_BY);
    if (shown !== null || share > 0) drawClip(sheet, content, eye, drawnAt, share, kit);
  });
  useEffect(() => () => { player.isWaiting = false; }, [player]);
  const drag = useDrag(host, free, isOut, () => dispatch({ type: 'out of the camera', isOut: true }));
  return (
    <div id="clip3d" ref={host} className={isOut ? 'out' : ''} {...drag}>
      <canvas ref={canvas} />
      <div id="flash">Shot {view.shot + 1}{view.why !== null && <small>Left out of the 3D: {view.why}</small>}<small>{isOut ? 'The 3D alone. C: back into the camera' : 'Drag to turn it into 3D'}</small></div>
    </div>
  );
}

// Puts the video where the shot's picture stands in the 3D, this visible.
function placePicture(video: HTMLVideoElement, { card }: ClipEye, strength: number): void {
  const isSeen = card !== null && strength > 0;
  video.style.visibility = isSeen ? 'visible' : 'hidden';
  if (!isSeen) return;
  video.style.opacity = String(Math.min(1, strength));
  video.style.transform = transformOntoCorners(PICTURE_WIDTH, PICTURE_HEIGHT, card);
}
// Opens the clip, under the canvas, and closes it with the stage.
function useClip(host: RefObject<HTMLDivElement | null>, run: Run): RefObject<ClipFollower | null> {
  const clip = useRef<ClipFollower | null>(null);
  const source = videoSource(run);
  const fps = framesPerSecond(run);
  useEffect(() => {
    if (!source || !host.current) return undefined;
    const opened = new ClipFollower(source, fps);
    opened.video.style.visibility = 'hidden';
    host.current.prepend(opened.video);
    clip.current = opened;
    return () => { opened.close(); opened.video.remove(); clip.current = null; };
  }, [host, source, fps]);
  return clip;
}

const STARTS_AFTER = 4; // CSS pixels: less is a click
const LOWEST = 0.02; // radians
const HIGHEST = 1.45;
// Lets a drag take the eye out of the camera and turn it, and the wheel bring it nearer once it is out.
function useDrag(host: RefObject<HTMLDivElement | null>, free: RefObject<Orbit | null>, isOut: boolean, onLeave: () => void) {
  const heldAt = useRef<Pixel | null>(null);
  const isDragging = useRef(false);
  useEffect(() => {
    const element = host.current;
    const zoom = (event: WheelEvent) => {
      event.preventDefault();
      if (free.current) free.current = { ...free.current, distance: between(0.3, free.current.distance * Math.exp(event.deltaY * 0.0008), 3) };
    };
    element?.addEventListener('wheel', zoom, { passive: false });
    return () => element?.removeEventListener('wheel', zoom);
  }, [host, free]);
  const letGo = () => { heldAt.current = null; isDragging.current = false; };
  return {
    onPointerDown: (event: PointerEvent<HTMLDivElement>) => { heldAt.current = [event.clientX, event.clientY]; event.currentTarget.setPointerCapture(event.pointerId); },
    onPointerMove: ({ clientX, clientY }: PointerEvent<HTMLDivElement>) => {
      if (!heldAt.current) return;
      const [across, down] = [clientX - heldAt.current[0], clientY - heldAt.current[1]];
      if (!isDragging.current && Math.hypot(across, down) < STARTS_AFTER) return;
      isDragging.current = true;
      if (!isOut) onLeave();
      if (!free.current) return; // it is there with the next frame
      const { turn, tilt } = free.current;
      free.current = { ...free.current, turn: turn - across * 0.01, tilt: between(LOWEST, tilt + down * 0.008, HIGHEST) };
      heldAt.current = [clientX, clientY];
    },
    onPointerUp: letGo, onPointerCancel: letGo,
  };
}
