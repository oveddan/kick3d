// At the foot of the list while a run is being made: its clock, and what it is working on.
import { useEffect, useRef, useState } from 'react';
import type { Run } from '../live/run_model.js';
import { nowSeconds } from '../live_react/page_kit.js';
import { isRunOver } from './run_questions.js';
import type { Job } from './working_on.js';
import { hasWorkBegun, JOBS, jobsNow, jobWords } from './working_on.js';

const TICK = 250; // milliseconds
const STAYS = 1.5; // seconds: some calls are over in a fifth of one, and a line that flashes cannot be read
const MOST_LINES = 3;
const minutes = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;

// Returns the page's own clock, anew a few times a second.
export function useNow(): number {
  const [now, setNow] = useState(nowSeconds);
  useEffect(() => {
    const timer = setInterval(() => setNow(nowSeconds()), TICK);
    return () => clearInterval(timer);
  }, []);
  return now;
}
export function WorkingPanel({ run }: { readonly run: Run }) {
  const now = useNow();
  const seenAt = useRef(new Map<Job, number>());
  const isOver = isRunOver(run);
  for (const job of jobsNow(run)) seenAt.current.set(job, now);
  if (run.clockStart === null) return null;
  const jobs = isOver ? [] : JOBS.filter((job) => now - (seenAt.current.get(job) ?? -Infinity) < STAYS);
  const lines = jobs.map((job) => ({ job, words: jobWords(run, job) })).slice(-MOST_LINES);
  const isStarting = !isOver && !hasWorkBegun(run);
  return (
    <div id="working" className={isOver ? 'over' : ''}>
      <p>{isOver ? `${run.problem ? 'Run stopped after' : 'Run done in'} ${minutes(run.stoppedAt || now - run.clockStart)}` : <><i aria-hidden="true" />{minutes(Math.max(0, now - run.clockStart))}<span>{lines.length || isStarting ? 'working on' : 'working'}</span></>}</p>
      <ul>{isStarting ? <li>Starting the run</li> : lines.map(({ job, words }) => <li key={job}>{words}</li>)}</ul>
    </div>
  );
}
