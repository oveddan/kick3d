// The kick in 3D on the stage: the motion with its slider, or the one body at contact.
import { useMemo, useRef } from 'react';
import { at, scene as drawOldScene } from '../geometry.js';
import { bodySights } from '../live/ball_sights.js';
import type { MotionEvent } from '../live/live_events.js';
import type { Orbit } from '../live/pitch_3d.js';
import { framesPerSecond } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import { placedAt } from '../live/solver_sides.js';
import { present } from '../show/type_helpers.js';
import type { Sheet } from './canvas_tools.js';
import { clearedSheet } from './canvas_tools.js';
import { drawKickBody, drawKickMotion, openingOrbit } from './draw_kick_3d.js';
import type { PageKit } from './page_kit.js';
import { nowSeconds } from './page_kit.js';
import type { Playback } from './playback.js';
import { nearestMoment } from './playback.js';
import { useEachFrame } from './use_each_frame.js';
import { useOrbit } from './use_orbit.js';

export interface Kick3dProps {
  readonly run: Run;
  readonly motion: MotionEvent | null; // null: the body at contact is asked for
  readonly placed: readonly (readonly boolean[])[];
  readonly playback: Playback;
  readonly kit: PageKit;
}
export function Kick3d({ run, motion, placed, playback, kit }: Kick3dProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { orbit, ...pointer } = useOrbit(canvas, String(Boolean(run.ball?.contact)), { nearest: 0.3, farthest: 1.8 });
  const sights = useMemo(() => bodySights(run), [run.body, run.cameras]);
  useEachFrame(() => {
    const sheet = clearedSheet(canvas.current);
    if (!sheet) return;
    orbit.current ??= openingOrbit(run.ball, sheet);
    if (motion?.joints) {
      const time = playback.kick.time ?? present(motion.times[0]);
      drawKickMotion(sheet, run, motion, time, orbit.current, placedAt(placed, nearestMoment(motion.times, time)), kit);
    } else if (run.body?.joints) drawKickBody(sheet, run, run.body.joints, sights, orbit.current, kit);
    else drawTrack(sheet, run, orbit.current, kit);
  });
  return (
    <div id="solid">
      <canvas id="three" ref={canvas} {...pointer} onPointerCancel={pointer.onPointerUp} />
    </div>
  );
}

// Draws the body of the project's older runs, in its own loop at quarter speed.
function drawTrack({ drawing }: Sheet, run: Run, { turn, tilt }: Orbit, kit: PageKit): void {
  const track = run.tracks.get(run.lastTrack ?? -1);
  if (!track) return;
  const firstFrame = present(track.t[0]);
  const frameSpan = Math.max(1, present(track.t.at(-1)) - firstFrame);
  const frame = firstFrame + (nowSeconds() * framesPerSecond(run) / 4) % frameSpan;
  drawOldScene(drawing.canvas, {
    pitch: kit.pitch, bones: kit.projectBones, body: at(track, frame, 1e9), ball: track.ball && at(track.ball, frame, 1e9), turn, tilt, colour: kit.colours.track,
  });
}
