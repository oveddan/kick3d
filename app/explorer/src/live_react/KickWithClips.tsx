// The kick in 3D beside the clips it was made from, each with that 3D body put back onto it.
import { useMemo } from 'react';
import { bodySights } from '../live/ball_sights.js';
import type { Dispatch } from '../live/page_state.js';
import { sourcesOfBody, sourcesOfMotion } from '../live/source_views.js';
import { present } from '../show/type_helpers.js';
import { bodyAt } from './draw_kick_3d.js';
import { shotsOfSights, sightColour } from './draw_sights.js';
import type { Kick3dProps } from './Kick3d.js';
import { Kick3d } from './Kick3d.js';
import { bodyMarks } from './source_marks.js';
import { Sources } from './Sources.js';

export function KickWithClips({ dispatch, ...kick }: Kick3dProps & { readonly dispatch: Dispatch }) {
  const { run, motion, playback, kit } = kick;
  const { views, marks, shots } = useMemo(() => {
    const colour = kit.colours.body;
    if (motion?.joints) return { views: sourcesOfMotion(run, motion), marks: bodyMarks(run, (time) => bodyAt(motion, time), colour), shots: motion.views.filter(({ used }) => used).map(({ shot }) => shot) };
    const { body } = run;
    return body?.joints ? { views: sourcesOfBody(run, body), marks: bodyMarks(run, () => body.joints, colour), shots: shotsOfSights(bodySights(run)) } : { views: [], marks: null, shots: [] };
  }, [run, motion, kit]);
  if (!views.length || !marks) return <Kick3d {...kick} />; // the project's older runs have no views
  return (
    <div id="withclips">
      <div className="solidside"><Kick3d {...kick} /></div>
      <Sources
        run={run} views={views} marks={marks} player={motion ? playback.kick : null} startsAt={motion ? present(motion.times[0]) : 0}
        colourOf={(shot) => sightColour(shot, shots)} dispatch={dispatch}
      />
    </div>
  );
}
