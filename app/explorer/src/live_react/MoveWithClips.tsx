// The whole move in 3D beside the clips it was made from, with everybody and the ball put back onto them.
import { useMemo } from 'react';
import type { Dispatch } from '../live/page_state.js';
import type { Run } from '../live/run_model.js';
import { clipsOfMove } from '../live/clip_at_time.js';
import { sightColour } from './draw_sights.js';
import type { Move3dProps } from './Move3d.js';
import { Move3d } from './Move3d.js';
import { moveMarks } from './source_marks.js';
import { Sources } from './Sources.js';

interface MoveWithClipsProps extends Move3dProps { readonly run: Run; readonly slowerAt: (time: number) => number; readonly dispatch: Dispatch }
export function MoveWithClips({ run, slowerAt, dispatch, ...move }: MoveWithClipsProps) {
  const { shown, playback, kit } = move;
  const views = useMemo(() => clipsOfMove(run), [run]);
  const marks = useMemo(() => moveMarks(shown, kit), [shown, kit]);
  const shots = views.map(({ shot }) => shot);
  return (
    <div id="withclips">
      <div className="solidside"><Move3d {...move} /></div>
      <Sources run={run} views={views} marks={marks} player={playback.whole} startsAt={shown.from} slowerAt={slowerAt} colourOf={(shot) => sightColour(shot, shots)} dispatch={dispatch} />
    </div>
  );
}
