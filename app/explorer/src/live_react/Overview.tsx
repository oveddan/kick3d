// A step over all its shots: a picture of each with what came of it. A click on one selects the shot.
import { useLayoutEffect, useRef } from 'react';
import type { CSSProperties } from 'react';
import type { Dispatch } from '../live/page_state.js';
import type { Run } from '../live/run_model.js';
import type { OverviewOf } from '../live/stage_choice.js';
import type { OverviewTile } from '../live/screen.js';
import { clearedSheet } from './canvas_tools.js';
import { drawCardPicture } from './draw_card.js';
import type { PageKit } from './page_kit.js';
import type { Still, Stills } from './use_stills.js';

const STAGE_SHAPE = 2.4; // the stage's width over its height, about
const TILE_SHAPE = 1.6;

interface OverviewProps {
  readonly of: OverviewOf;
  readonly tiles: readonly OverviewTile[];
  readonly run: Run;
  readonly stills: Stills;
  readonly kit: PageKit;
  readonly dispatch: Dispatch;
}
export function Overview({ of, tiles, run, stills, kit, dispatch }: OverviewProps) {
  const columns = Math.min(tiles.length, Math.ceil(Math.sqrt(tiles.length * STAGE_SHAPE / TILE_SHAPE)));
  return (
    <div id="overview" style={{ '--columns': columns } as CSSProperties /* a cast: React's type has no names for custom properties */}>
      {tiles.map(({ shot, look, words }) => (
        <button key={shot} type="button" className={look} onClick={() => dispatch({ type: 'shot clicked', shot })}>
          <TilePicture of={of} run={run} shot={shot} still={stills.get(shot)} kit={kit} />
          <span><b>{shot + 1}</b>{words}</span>
        </button>
      ))}
    </div>
  );
}

function TilePicture({ of, run, shot, still, kit }: { readonly of: OverviewOf; readonly run: Run; readonly shot: number; readonly still: Still | undefined; readonly kit: PageKit }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    const element = canvas.current;
    if (!element || !still) return undefined;
    const draw = () => { const sheet = clearedSheet(element); if (sheet) drawCardPicture(sheet, run, { shot, of, still }, kit); };
    draw();
    const sizes = new ResizeObserver(draw);
    sizes.observe(element);
    return () => sizes.disconnect();
    // of the run only what is drawn: most events are about other shots
  }, [run.contacts.get(shot), run.cameras.get(shot), run.joints.get(shot), run.ball, run.video, of, shot, still, kit]);
  return <canvas ref={canvas} />;
}
