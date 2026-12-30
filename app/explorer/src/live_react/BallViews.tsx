// The Ball step: the ball's flight in 3D, with the lines of sight that meet in it, beside the clips that saw it, all on one clock.
import { useMemo } from 'react';
import { flightOf } from '../live/ball_path.js';
import type { BallEvent } from '../live/live_events.js';
import { sightingsOf } from '../live/moving_sights.js';
import type { Dispatch } from '../live/page_state.js';
import type { Run } from '../live/run_model.js';
import { sourcesOfBall } from '../live/source_views.js';
import { hasWholeMove } from '../live/stage_choice.js';
import { BallMeeting, FLIGHT_FROM } from './BallMeeting.js';
import { sightColour } from './draw_sights.js';
import type { PageKit } from './page_kit.js';
import type { Playback } from './playback.js';
import { ballMarks } from './source_marks.js';
import { Sources } from './Sources.js';

interface BallViewsProps { readonly run: Run; readonly ball: BallEvent; readonly playback: Playback; readonly kit: PageKit; readonly dispatch: Dispatch }
export function BallViews({ run, ball, playback, kit, dispatch }: BallViewsProps) {
  const { views, sightings, marks } = useMemo(() => {
    const sources = sourcesOfBall(run);
    const found = sightingsOf(run, sources);
    return { views: sources, sightings: found, marks: ballMarks(ball) };
  }, [run, ball]);
  const shots = sightings.map(({ shot }) => shot);
  return (
    <div id="withclips">
      <div className="solidside">
        <BallMeeting run={run} sightings={sightings} playback={playback} kit={kit} />
        <BallExplained until={flightOf(ball)?.until ?? 0} hasWhole={hasWholeMove(run)} dispatch={dispatch} />
      </div>
      <Sources run={run} views={views} marks={marks} player={playback.kick} startsAt={FLIGHT_FROM} colourOf={(shot) => sightColour(shot, shots)} dispatch={dispatch} />
    </div>
  );
}
// Says why the path is so short, and where the rest of it is.
function BallExplained({ until, hasWhole, dispatch }: { readonly until: number; readonly hasWhole: boolean; readonly dispatch: Dispatch }) {
  if (!until) return null;
  const length = until > 0.2 && until < 0.3 ? 'quarter-second' : `${until.toFixed(2)} s`;
  return (
    <p id="ballexplained">
      The first {length} after the kick, for speed and direction.
      {hasWhole && <> The whole path is in the <button type="button" onClick={() => dispatch({ type: 'select', selection: { step: 'whole', shot: null } })}>Whole move</button></>}
    </p>
  );
}
