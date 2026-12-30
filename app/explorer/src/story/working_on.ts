// What a run is working on right now, in its own evidence: a call of a Workflow that has begun and has not ended, or, in
// runs that do not tell their calls, a step whose results are still coming. Each line counts what has really come. Pure.
import { foundContacts, isDone, isRunOver, shotsWorkedOn, stepsRunning } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import type { ExplainedStep } from '../live/step_table.js';
import { wholeWords } from '../live/step_words.js';

export const JOBS = ['cuts', 'sheets', 'pick', 'first look', 'contact', 'camera', 'joints', 'body', 'motion', 'solver', 'ball', 'whole'] as const; // in the order of the run
export type Job = typeof JOBS[number];
const JOB_OF_WORKFLOW: Readonly<Partial<Record<string, Job>>> = {
  'video-to-shots': 'cuts', 'sheet-frames': 'sheets', 'kick3d-sheets': 'sheets', 'kick3d-pick': 'pick', 'kick3d-contact': 'first look',
  'contact-frames': 'contact', 'kick3d-contact-exact': 'contact', 'contact-to-camera': 'camera',
  'contact-joints': 'joints', 'kick3d-joints': 'joints', 'follow-camera': 'joints', 'kicker-joints': 'joints', 'view-to-numbers': 'joints',
  'kick3d-body': 'body', 'kick3d-motion': 'motion', 'kick3d-motion-further': 'motion', 'body-solver': 'solver', 'kick3d-body-solver': 'solver',
  'ball-crops': 'ball', 'kick3d-ball': 'ball', 'kick3d-ball-looks': 'ball', 'kick3d-ball-streaks': 'ball',
};
const JOB_OF_STEP: Readonly<Partial<Record<ExplainedStep, Job>>> = {
  cuts: 'cuts', pick: 'pick', contact: 'contact', camera: 'camera', joints: 'joints', body3d: 'body', body3d_seq: 'motion', body3d_solved: 'solver', ball: 'ball', whole: 'whole',
};

// Whether the first piece of work has begun: until then the run only starts up. Older runs do not say.
export const hasWorkBegun = (run: Run): boolean => run.calls.size > 0 || run.shots.length > 0 || run.settings === null;
// Returns the jobs that run now, in the order of the run.
export function jobsNow(run: Run): Job[] {
  if (isRunOver(run)) return [];
  const open = [...run.calls.values()].filter(({ seconds }) => seconds == null).map(({ workflow }) => JOB_OF_WORKFLOW[workflow]);
  const jobs = new Set(run.calls.size ? open : hasWorkBegun(run) ? stepsRunning(run).map((step) => JOB_OF_STEP[step]) : []);
  if (run.whole && !run.whole.end) jobs.add('whole');
  return JOBS.filter((job) => jobs.has(job));
}
// Returns the line of one job: its name, and how far it is where that can be counted.
export function jobWords(run: Run, job: Job): string {
  const shots = run.shots.length;
  switch (job) {
    case 'cuts': return 'Finding the shots';
    case 'sheets': return `Shot pictures: ${run.sheets.size} of ${shots}`;
    case 'pick': return 'Which shots show the kick';
    case 'first look': return `Contact, first look: ${run.roughContacts.size} of ${shots}`;
    case 'contact': {
      const wanted = new Set([...shotsWorkedOn(run), ...run.contacts.keys()]);
      return `Contact frames: ${run.contacts.size} of ${wanted.size}`;
    }
    case 'camera': {
      const found = foundContacts(run);
      const done = found.filter(({ shot }) => run.cameras.has(shot)).length;
      return isDone(run, 'contact') ? `Cameras: ${done} of ${found.length}` : `Cameras: ${done} so far`; // more may come
    }
    case 'joints': return `Body joints: ${run.jointsFound.size} ${run.jointsFound.size === 1 ? 'view' : 'views'} so far`;
    case 'body': return '3D body';
    case 'motion': return 'The kick, moment by moment';
    case 'solver': return 'Body solver';
    case 'ball': return 'The ball';
    case 'whole': return run.whole ? `Whole move: ${wholeWords(run.whole)}` : 'Whole move';
  }
}
