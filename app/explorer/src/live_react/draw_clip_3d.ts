// Draws a 3D result over a shot's clip, or free of it: who is drawn depends on the step, the eye on how far it was turned away.
import type { ClipEye } from '../live/clip_eye.js';
import { groundBefore } from '../live/clip_eye.js';
import type { BodyJoints, MotionEvent } from '../live/live_events.js';
import type { MoveMoments } from '../live/move_facts.js';
import { moveEye } from '../live/move_framing.js';
import type { Eye, Orbit } from '../live/pitch_3d.js';
import { between } from '../live/pitch_3d.js';
import type { Run } from '../live/run_model.js';
import type { PlayedScene } from '../live/scene_play.js';
import { poseOf, sceneBallAt } from '../live/scene_play.js';
import { placedAt } from '../live/solver_sides.js';
import type { ViewSize } from '../live/fit_eye.js';
import { ballAt } from '../live/ball_path.js';
import type { Place } from '../show/space.js';
import type { Sheet } from './canvas_tools.js';
import { focalOn } from './canvas_tools.js';
import type { Lens } from './draw_kick_3d.js';
import { bodyAt, drawBall, drawMotionOn, freeBodyEye, freeKickEye } from './draw_kick_3d.js';
import { drawMoveOn, drawPitch, GRASS_END } from './draw_move_3d.js';
import { drawPerson } from './draw_person_3d.js';
import { sureBones } from './draw_picture.js';
import type { PageKit } from './page_kit.js';
import { GRASS } from './page_kit.js';
import { nearestMoment } from './playback.js';

// What is put onto the clip, and turned with it.
export interface ClipContent {
  readonly placesAt: (time: number) => readonly (Place | null)[]; // what has to be seen in the picture
  readonly freeEye: (size: ViewSize, time: number, orbit: Orbit) => Eye;
  readonly opensAt: number; // how far off the free eye is at first, as Orbit.distance
  readonly draw: (drawing: CanvasRenderingContext2D, lens: Lens, time: number) => void;
}
const KICK_DISTANCE = 0.72; // as the free view of the kick opens
export function motionContent(run: Run, motion: MotionEvent, placed: readonly (readonly boolean[])[], kit: PageKit): ClipContent {
  return {
    placesAt: (time) => [...bodyAt(motion, time) ?? [], run.ball ? ballAt(run.ball, time) : null], opensAt: KICK_DISTANCE,
    freeEye: (size, time, orbit) => freeKickEye(size, motion, time, orbit),
    draw: (drawing, lens, time) => drawMotionOn(drawing, lens, run, motion, time, placedAt(placed, nearestMoment(motion.times, time)), kit),
  };
}
export function bodyContent(run: Run, joints: BodyJoints, kit: PageKit): ClipContent {
  return {
    placesAt: () => joints, opensAt: KICK_DISTANCE, freeEye: (size, _, orbit) => freeBodyEye(size, joints, orbit),
    draw: (drawing, lens) => {
      drawPerson(drawing, lens.toCanvas, lens.focal, { joints, sure: new Set(sureBones(run)), colour: kit.colours.body }, lens.thickness);
      if (run.ball?.contact) drawBall(drawing, run.ball, lens, lens.toCanvas, 0, lens.thickness, kit.colours.trail);
    },
  };
}
export function moveContent(shown: PlayedScene, moments: MoveMoments, kit: PageKit): ClipContent {
  return {
    placesAt: (time) => [sceneBallAt(shown, time)?.xyz ?? null, ...(shown.scorer ? poseOf(shown.scorer, time, shown.longestStep) ?? [] : [])], opensAt: 1,
    freeEye: (size, time, orbit) => moveEye(shown, moments, time, size, focalOn(size), orbit),
    draw: (drawing, lens, time) => drawMoveOn(drawing, lens, shown, time, kit),
  };
}

// Draws one moment. The grass and the pitch come as the video goes: over the picture only the players and the ball are drawn.
export function drawClip({ drawing }: Sheet, content: ClipContent, eye: ClipEye, time: number, share: number, kit: PageKit): void {
  const { toCanvas, focal, tilt, metresOff } = eye;
  if (share > 0) {
    drawing.globalAlpha = share;
    drawing.beginPath();
    for (const corner of groundBefore(eye.camera, GRASS_END)) {
      const point = toCanvas(corner);
      if (point) drawing.lineTo(point[0], point[1]);
    }
    drawing.fillStyle = GRASS;
    drawing.fill();
    drawPitch(drawing, toCanvas, focal, kit);
    drawing.globalAlpha = 1;
  }
  content.draw(drawing, { toCanvas, focal, tilt, thickness: between(0.5, focal / metresOff / 115, 4) }, time);
}
