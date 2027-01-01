// The whole move in 3D on the stage: from the pass to the goal, as fast as it was.
import { useRef } from 'react';
import type { MoveMoments } from '../live/move_facts.js';
import type { PlayedScene } from '../live/scene_play.js';
import { sceneBallAt } from '../live/scene_play.js';
import { scorerEyes } from '../live/scorer_eyes.js';
import { FITTED_WORDS } from '../show/ball_kind.js';
import { clearedSheet } from './canvas_tools.js';
import type { TimelineMark } from './Timeline.js';
import { drawMove, drawMoveThroughEyes, openingOrbitOf } from './draw_move_3d.js';
import type { PageKit } from './page_kit.js';
import type { Playback } from './playback.js';
import { showWords, useEachFrame } from './use_each_frame.js';
import { useOrbit } from './use_orbit.js';

const NOT_MEASURED = 'The scorer is not measured now: his nearest view is held';
const CAPTION_LASTS = 0.6; // seconds of the move
export interface Move3dProps { readonly shown: PlayedScene; readonly moments: MoveMoments; readonly events: readonly TimelineMark[]; readonly isFinished: boolean; readonly isThroughEyes: boolean; readonly playback: Playback; readonly kit: PageKit }
export function Move3d({ shown, moments, events, isFinished, isThroughEyes, playback, kit }: Move3dProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const caption = useRef<HTMLParagraphElement>(null);
  const ballWords = useRef<HTMLParagraphElement>(null);
  const { orbit, ...pointer } = useOrbit(canvas, String(isFinished), { nearest: 0.3, farthest: 3.5, isFixed: isThroughEyes });
  useEachFrame(() => {
    const sheet = clearedSheet(canvas.current);
    if (!sheet) return;
    orbit.current ??= openingOrbitOf(shown);
    const time = playback.whole.time ?? shown.from;
    const eyes = isThroughEyes ? scorerEyes(shown, time, sheet) : null;
    if (eyes) drawMoveThroughEyes(sheet, shown, time, eyes, kit);
    else drawMove(sheet, { shown, moments }, time, orbit.current, kit);
    const isNow = events.findLast((event) => time >= event.time && time - event.time < CAPTION_LASTS);
    showWords(caption.current, isNow?.name ?? '');
    showWords(ballWords.current, eyes && !eyes.isMeasured ? NOT_MEASURED : sceneBallAt(shown, time)?.kind === 'fitted' ? FITTED_WORDS : '');
  });
  return (
    <div id="solid">
      <canvas id="three" ref={canvas} {...pointer} onPointerCancel={pointer.onPointerUp} />
      <p id="happens" ref={caption} />
      <p id="ballwords" ref={ballWords} />
    </div>
  );
}
