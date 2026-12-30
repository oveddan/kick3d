// Where each step's work is done, and whether it is a Workflow, from the names and places in the run's events.
import { byWorkflows, isKickOver } from './run_facts.js';
import type { Run } from './run_model.js';
import type { ExplainedStep } from './step_table.js';
import { STEP_WORKFLOWS } from './step_table.js';
import type { WorkflowLink } from './workflow_link.js';
import { workflowLink } from './workflow_link.js';
import { entriesOf, isTruthy } from '../show/type_helpers.js';

// hosted and local are Workflows, model and laptop are not.
export type Side = 'hosted' | 'model' | 'local' | 'laptop';
export const SIDE_WORDS: Readonly<Record<Side, { readonly place: string; readonly kind: string }>> = {
  hosted: { place: 'Roboflow', kind: 'Workflow' },
  model: { place: 'Roboflow', kind: 'model' },
  local: { place: 'Laptop', kind: 'Workflow' },
  laptop: { place: 'Laptop', kind: 'code' },
};
export const chipWords = (side: Side) => `${SIDE_WORDS[side].place} \u00b7 ${SIDE_WORDS[side].kind}`;

// Workflows that, on this laptop, only get something ready for a step, and what that is. The page names them with
// these words, but they earn no chip: a chip says where the real work of a step is done.
export const PREPARATION: Partial<Record<string, string>> = {
  'video-to-pieces': 'video cut into pieces',
  'sheet-frames': 'frames read from the video',
  'kick3d-sheets': 'frames laid out on a sheet',
  'contact-frames': 'frames read from the video',
  'follow-camera': 'camera followed', // the camera step's kind of work, done again for the motion
  'kicker-crops': 'crops cut from the video',
  'view-to-numbers': 'numbers prepared',
  'ball-crops': 'crops cut from the video',
};
export const PREPARED_BY = 'Also, by Workflows on this laptop';

export interface PlaceOfWork {
  readonly side: Side;
  readonly names: readonly string[];
  readonly isPreparation?: boolean;
}
// Returns the Workflows of a step's places, each with its link. What is called there and is no Workflow has none.
export const workflowsOf = (places: readonly PlaceOfWork[]): WorkflowLink[] => places.flatMap(({ side, names }) => (
  side === 'hosted' || side === 'local' ? names.map((name) => workflowLink(name, side === 'local')) : []));

// Returns the side of an event's `where`: 'workflow, hosted', 'Roboflow, hosted model', 'This laptop, local code', ...
export function sideOf(where: string): Side {
  const isWorkflow = /workflow/i.test(where);
  if (/hosted/i.test(where)) return isWorkflow ? 'hosted' : 'model';
  return isWorkflow ? 'local' : 'laptop';
}
// Returns a place as one sentence, for the note on a box of the strip.
export const placeInWords = ({ side, names, isPreparation }: PlaceOfWork) => (isPreparation
  ? `${PREPARED_BY}: ${names.map((name) => `${PREPARATION[name] ?? ''} (${name})`).join(', ')}.`
  : `${chipWords(side)}${names.length ? `: ${names.join(', ')}` : ''}.`);
// Returns the sides that get a chip: those of the real work, or if there is none, of what there is.
export function chipsOf(places: readonly PlaceOfWork[]): Side[] {
  const working = places.filter(({ isPreparation }) => !isPreparation);
  return [...new Set((working.length ? working : places).map(({ side }) => side))];
}
// Returns the line that explains the kinds.
export function kindsExplained(run: Run): string {
  const callsModel = [...(run.whole?.places.keys() ?? [])].some((where) => sideOf(where) === 'model');
  return `Workflow: a Roboflow Workflow, run on Roboflow or by the same engine on this laptop. Code: plain Python.${callsModel ? ' Model: called directly.' : ''}`;
}

// Returns where a step runs or ran, and the Workflows it calls there. While it runs, that is also what
// STEP_WORKFLOWS says of it; once it is over, only what the run itself has said.
export function placesOf(run: Run, step: ExplainedStep, isRunning: boolean): PlaceOfWork[] {
  if (step === 'whole') return placesOfWhole(run, isRunning);
  const { hosted, local } = STEP_WORKFLOWS[step];
  const said = run.ranWhere.get(step);
  const names: Record<Side, Set<string>> = { hosted: new Set(), model: new Set(), local: new Set(), laptop: new Set() };
  // the motion's event names its last Workflows only, and the others come at the end of the run
  if ((isRunning || (step === 'body3d_seq' && said && !isKickOver(run))) && byWorkflows(run)) {
    for (const name of hosted) if (!said?.has(name)) names.hosted.add(name);
    for (const name of local) if (!said?.has(name)) names.local.add(name);
  }
  for (const [name, where] of said ?? []) names[sideOf(where)].add(name);
  const order = [...hosted, ...local];
  const placeInOrder = (name: string) => (order.includes(name) ? order.indexOf(name) : order.length);
  return entriesOf(names).flatMap(([side, found]) => (
    splitByWork(side, [...found].sort((first, second) => placeInOrder(first) - placeInOrder(second)))
  ));
}
// The newest event of the whole move says where it is now, all of them where it was.
function placesOfWhole({ whole }: Run, isRunning: boolean): PlaceOfWork[] {
  return [...whole?.places ?? []].filter(([where]) => !isRunning || where === whole?.latest.where)
    .map(([where, names]) => ({ side: sideOf(where), names: [...names] }));
}
// Returns the Workflows of one side as two places: the real work, and what only prepares it.
function splitByWork(side: Side, names: readonly string[]): PlaceOfWork[] {
  const isPreparation = (name: string) => side === 'local' && PREPARATION[name] !== undefined;
  const working = names.filter((name) => !isPreparation(name));
  const preparing = names.filter(isPreparation);
  return [
    ...(working.length ? [{ side, names: working.filter(isTruthy) }] : []),
    ...(preparing.length ? [{ side, names: preparing, isPreparation: true }] : []),
  ];
}
