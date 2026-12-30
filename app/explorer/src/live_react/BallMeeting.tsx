// Where the views meet: a line of sight from each camera to the ball, moving with it along its flight.
import { useRef } from 'react';
import { flightOf } from '../live/ball_path.js';
import type { BallView3d } from '../live/moving_sights.js';
import { sightsAt } from '../live/moving_sights.js';
import type { Run } from '../live/run_model.js';
import { clearedSheet } from './canvas_tools.js';
import { drawBallMeeting, meetingOrbit } from './draw_ball_meeting.js';
import type { PageKit } from './page_kit.js';
import type { Playback } from './playback.js';
import { useEachFrame } from './use_each_frame.js';
import { useOrbit } from './use_orbit.js';

export const FLIGHT_FROM = -0.1; // seconds
export const flightSpan = ({ ball }: Run): readonly [number, number] => [FLIGHT_FROM, (ball && flightOf(ball)?.until) || 0.1];

export function BallMeeting({ run, sightings, playback, kit }: { readonly run: Run; readonly sightings: readonly BallView3d[]; readonly playback: Playback; readonly kit: PageKit }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { orbit, ...pointer } = useOrbit(canvas, 'ball', { nearest: 0.35, farthest: 2 });
  useEachFrame(() => {
    const sheet = clearedSheet(canvas.current);
    if (!sheet || !run.ball) return;
    orbit.current ??= meetingOrbit(run.ball);
    const time = playback.kick.time ?? FLIGHT_FROM;
    drawBallMeeting(sheet, run, sightsAt(sightings, time), time, orbit.current, kit);
  });
  return <div id="solid"><canvas id="three" ref={canvas} {...pointer} onPointerCancel={pointer.onPointerUp} /></div>;
}
