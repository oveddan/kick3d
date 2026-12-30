// The corner beside the strip: how long the kick took and how long the whole move took, as two numbers, or that the run is a stored one.
import { isRunOver, kickSeconds, wholeSeconds } from '../live/run_facts.js';
import type { Help as HelpWords } from '../live/screen.js';
import type { RunAgain } from '../live/run_again.js';
import type { Run } from '../live/run_model.js';
import { isTruthy } from '../show/type_helpers.js';
import { Help } from './Help.js';
import { useSecondsNow } from './use_clock.js';

interface RunClockProps {
  readonly run: Run;
  readonly isStored: boolean; // or being opened
  readonly isReconnecting: boolean;
  readonly help: HelpWords;
  readonly runAgain: RunAgain | null;
  readonly onRunAgain: (source: string) => void;
  readonly onNewVideo: () => void;
}
// The same in one line, for the view "How it ran".
export function RunLine({ run, isStored }: Pick<RunClockProps, 'run' | 'isStored'>) {
  const now = useSecondsNow(run.clockStart !== null && !isRunOver(run));
  if (isStored) return <span>{run.stored ? ['Stored run', ...storedNotes(run, wholeSeconds(run, now))].join(', ') : 'Opening a stored run'}</span>;
  return run.clockStart === null ? null : <span>{isRunOver(run) ? 'Finished' : `Running, ${Math.floor(now - run.clockStart)} s`}</span>;
}
export function RunClock({ run, isStored, isReconnecting, help, runAgain, onRunAgain, onNewVideo }: RunClockProps) {
  const now = useSecondsNow(run.clockStart !== null && !isRunOver(run));
  const wholeTime = wholeSeconds(run, now);
  return (
    <div id="time">
      {isStored
        ? <div id="stored">{run.stored ? <><b>Stored run</b>{storedNotes(run, wholeTime).map((note) => <span key={note}>{note}</span>)}{run.solved?.added_afterwards && <span className="added">body solver added afterwards</span>}{run.whole?.isMadeAfterwards && <span className="added">whole move added afterwards</span>}</> : 'Opening a stored run'}</div>
        : <>
          <output id="clock">{kickSeconds(run, now).toFixed(1)}</output>
          {wholeTime !== null && <output id="wholeclock"><span>the kick</span><b>{wholeTime.toFixed(1)}</b><span>the whole move</span></output>}
        </>}
      {isReconnecting && <span id="reconnecting" role="status">Reconnecting</span>}
      {runAgain && <button id="again" type="button" disabled={runAgain.whyNot !== null} title={runAgain.whyNot ?? 'A fresh run of the same video'} onClick={() => onRunAgain(runAgain.source)}>Run again</button>}
      <div><button id="new" type="button" title="New video (N)" onClick={onNewVideo}>New video</button><Help help={help} /></div>
    </div>
  );
}
function storedNotes(run: Run, wholeTime: number | null): string[] {
  const day = run.recorded && new Date(run.recorded * 1000).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });
  return [day && `recorded ${day}`, howLongItTook(run), wholeTime !== null && run.whole?.end && `whole move ${Math.round(wholeTime)} s`].filter(isTruthy);
}
function howLongItTook(run: Run): string {
  if (run.done?.error) return `failed after ${Math.round(run.done.seconds)} s`;
  if (run.timing === 'staged') return 'step times not recorded';
  if (run.untimed.size || run.done?.from_run) return 'some steps redone later';
  return run.done ? `${run.whole ? 'kick' : 'took'} ${Math.round(run.done.seconds)} s` : '';
}
