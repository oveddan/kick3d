// The view "How it ran": what of a run ran at Roboflow and what on this laptop, along one time axis, and why.
import { useMemo } from 'react';
import type { CSSProperties } from 'react';
import type { ChartLayout, PlacedBar, PlacedLane, PlacedMarker } from '../live/chart_layout.js';
import { layOut, PLOT_WIDTH } from '../live/chart_layout.js';
import { howItRan } from '../live/how_it_ran.js';
import type { ReasonNumber } from '../live/how_words.js';
import { CONDUCTOR, LANE_WORDS, NOTHING_YET, REASON_NUMBERS, REASONS, START_UNKNOWN, TIMES_UNKNOWN } from '../live/how_words.js';
import { isRunOver } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import { madeAfterwards } from '../live/wording.js';
import { WorkflowName } from './WorkflowName.js';
import { useSecondsNow } from './use_clock.js';

interface HowItRanProps { readonly run: Run; readonly reason: ReasonNumber | null } // reason: the one that is lit
export function HowItRan({ run, reason }: HowItRanProps) {
  const isGoing = run.clockStart !== null && !isRunOver(run);
  const now = useSecondsNow(isGoing);
  const ran = useMemo(() => howItRan(run), [run]);
  const layout = layOut(ran, isGoing ? Math.floor(now - (run.clockStart ?? now)) : ran.end ?? 0); // whole seconds: calmer to look at
  return (
    <section id="how" className={reason === null ? '' : 'reasoned'}>
      {ran.bars.length ? <TimeChart layout={layout} reason={reason} /> : <p id="nochart">{ran.areTimesKnown ? NOTHING_YET : TIMES_UNKNOWN}</p>}
      <Reasons reason={reason} />
      {run.whole?.isMadeAfterwards && <p id="afterwards">{madeAfterwards(run.whole.hasBodySolver)}</p>}
      <p id="inferred">{ran.bars.some((bar) => bar.isStartInferred) && START_UNKNOWN}</p>
    </section>
  );
}

const rem = (length: number) => `${length}rem`;
// The chart itself. Another layout of the same bars can take its place.
function TimeChart({ layout, reason }: { readonly layout: ChartLayout; readonly reason: ReasonNumber | null }) {
  return (
    <div id="timechart" style={{ '--plot': rem(PLOT_WIDTH) } as CSSProperties}>{/* a cast: React's type knows no variables */}
      <div className="markers" style={{ height: rem(layout.markerRows * 2 + 0.3) }}>
        {layout.markers.map((placed) => <MarkerFlag key={placed.marker.key} placed={placed} />)}
      </div>
      <div className="lanes">
        {layout.markers.map(({ marker, left }) => <i key={marker.key} className="markerline" style={{ left: rem(left) }} />)}
        {layout.lanes.map((lane) => <LaneRows key={lane.lane} placed={lane} reason={reason} end={layout.end} />)}
      </div>
      <div className="axis">{layout.ticks.map(({ words, left }) => <span key={words} style={{ left: rem(left) }}>{words}</span>)}</div>
    </div>
  );
}
function MarkerFlag({ placed: { marker, left, row, seconds, isToTheLeft } }: { readonly placed: PlacedMarker }) {
  return <span className={isToTheLeft ? 'toleft' : ''} style={{ left: rem(left), top: rem(row * 2) }}>{marker.words} <b>{seconds}</b></span>;
}

interface LaneRowsProps { readonly placed: PlacedLane; readonly reason: ReasonNumber | null; readonly end: number }
function LaneRows({ placed: { lane, bars, rows, thinBars, thinRows }, reason, end }: LaneRowsProps) {
  const look = (bar: PlacedBar) => <TimeBar key={bar.bar.key} placed={bar} isDim={reason !== null && bar.bar.reason !== reason} />;
  return (
    <div className={`lane ${lane}`} style={{ flexGrow: rows + thinRows / 2 }}>
      <h3>{LANE_WORDS[lane]}</h3>
      <div className="rows" style={{ '--rows': rows, flexGrow: rows } as CSSProperties}>{bars.map(look)}</div>
      {thinRows > 0 && <div className="rows thin" style={{ '--rows': thinRows } as CSSProperties}>{thinBars.map(look)}</div>}
      {lane === 'laptop' && <div className={`conductor ${reason === null ? '' : 'dim'}`} style={{ width: rem(end) }}><span>{CONDUCTOR}</span></div>}
    </div>
  );
}
function TimeBar({ placed: { bar, left, width, row, seconds, labelAt, areNamesToTheLeft }, isDim }: { readonly placed: PlacedBar; readonly isDim: boolean }) {
  const names = bar.workflows.map((link) => <WorkflowName key={link.name} link={link} />);
  return (
    <div className={`timebar ${labelAt} ${isDim ? 'dim' : ''} ${bar.isStartInferred ? 'inferred' : ''}`} style={{ '--row': row, left: rem(left), width: rem(width) } as CSSProperties}>
      <span>
        {bar.reason && <i className="number">{bar.reason}</i>}<b>{bar.title}</b> {seconds}
        {bar.times > 1 && <small> {'\u00d7'}{bar.times}</small>}{bar.note && <em>{bar.note}</em>}
        {bar.isThin && names}
      </span>
      {!bar.isThin && names.length > 0 && <div className={`names ${areNamesToTheLeft ? 'toleft' : ''}`}>{names}</div>}
    </div>
  );
}

function Reasons({ reason }: { readonly reason: ReasonNumber | null }) {
  return (
    <ol id="reasons">
      {REASON_NUMBERS.map((number) => (
        <li key={number} className={reason === null ? '' : number === reason ? 'lit' : 'dim'}>
          <i className="number">{number}</i><p><b>{REASONS[number].title}</b> {REASONS[number].sentence}</p>
        </li>
      ))}
    </ol>
  );
}
