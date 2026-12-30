// What the page says of each step: how far it is, and what it does. The strip and the explanation line both use it.
import type { BodyEvent, MotionEvent } from './live_events.js';
import type { Count } from './run_facts.js';
import { byWorkflows, countOf, hasBegun, isDone, isDropped, isKickOver, isRunOver, isWholeRefused } from './run_facts.js';
import type { Run, WholeMove } from './run_model.js';
import type { ExplainedStep, StepName } from './step_table.js';
import { STEP_BOXES } from './step_table.js';
import { motionBeforeSolver } from './solver_sides.js';
import { checkInShort, checkReasons, minutesAndSeconds, plural, roboflowRefusal, solverFailureWords, speedWords } from './wording.js';
import { isTruthy, present } from '../show/type_helpers.js';

export interface StepState { readonly look: '' | 'running' | 'done' | 'failed'; readonly words: string; readonly took?: string }
const COUNTED_AS: Partial<Record<StepName, string>> = { pick: 'kept', contact: 'found', camera: 'solved', joints: 'found' };

// Returns what a 3D that is not the last one is made from so far.
export const fromViews = ({ from_shots: fromShots, views = [] }: BodyEvent | MotionEvent) => (
  `${plural(views.filter(({ used }) => used).length || (fromShots?.length ?? 0), 'view')}, not final`
);

// Returns how a step stands, in a few words.
export function stateOf(run: Run, step: ExplainedStep, isMetric = false): StepState {
  if (step === 'scene') return run.hasScene || isRunOver(run) ? { look: 'done', words: 'done' } : { look: 'running', words: 'running' };
  if (step === 'video') return stateOfVideo(run);
  if (step === 'whole') return stateOfWhole(run);
  const count = countOf(run, step);
  if (isDone(run, step)) return stateOnceDone(run, step, count, isMetric);
  if (run.over || run.done) return run.problem !== null && hasBegun(run, step) ? { look: 'failed', words: 'stopped' } : { look: '', words: 'not run' };
  if (!hasBegun(run, step)) return { look: '', words: 'waiting' };
  if (count) return { look: 'running', words: firstSigns(run, step, count) ?? `${count.answered} of ${count.of} ${step === 'pick' ? 'looked at' : 'done'}` };
  const soFar = step === 'body3d' ? run.body : step === 'body3d_seq' ? run.motion : null;
  if (soFar?.joints) return { look: 'running', words: fromViews(soFar) };
  if (step === 'ball' && run.ball?.contact) return { look: 'running', words: run.ball.launch?.use ? `${resultOf(run, step, isMetric)}, not final` : 'found, not final' };
  return { look: 'running', words: step === 'cuts' && run.shots.length ? `${plural(run.shots.length, 'shot')} so far` : 'running' };
}
function stateOfVideo(run: Run): StepState {
  if (run.video) return { look: 'done', words: minutesAndSeconds(run.video.frames / run.video.fps) };
  if (run.problem !== null) return { look: 'failed', words: 'stopped' };
  return run.transfer ? { look: 'running', words: `${run.transfer.name} ${Math.round(run.transfer.percent)}%` } : { look: '', words: 'waiting' };
}
function stateOfWhole(run: Run): StepState {
  if (!run.whole) return { look: '', words: 'waiting' };
  const { end, since, endedAt, isMadeAfterwards } = run.whole;
  if (!end) return isRunOver(run) ? { look: 'failed', words: 'stopped' } : { look: 'running', words: wholeWords(run.whole) };
  return { look: isWholeRefused(run) ? 'failed' : 'done', words: isWholeRefused(run) ? 'not shown' : run.whole.views.length ? plural(run.whole.views.length, 'view') : 'done', ...(!isMadeAfterwards && { took: `${Math.round(endedAt - since)} s` }) };
}
const labeller = (run: Run) => (byWorkflows(run) ? 'Gemini' : 'Model');
// Returns what goes on before the first label: the sheets are made within seconds, and then the model reads them for much longer.
function signsOfLabels(run: Run): string {
  const areAllMade = isDone(run, 'cuts') && run.shots.every((_, shot) => run.sheets.has(shot));
  if (!run.sheets.size) return 'making the sheets';
  return areAllMade ? `${labeller(run)} is reading` : `${plural(run.sheets.size, 'sheet')} made`;
}
// Returns why a shot has no label: what it still waits for, or, once the run is over, that there is none.
export function whyNoLabel(run: Run, shot: number): string {
  if (isKickOver(run)) return 'No answer';
  return run.sheets.has(shot) ? `${labeller(run)} is looking` : 'Waiting for its sheet';
}
// Returns what has come of a step before its first shot is done.
function firstSigns(run: Run, step: StepName, { answered }: Count): string | null {
  if (answered) return null;
  if (step === 'pick') return byWorkflows(run) || run.sheets.size ? signsOfLabels(run) : null;
  const found = [...run.roughContacts.values()].filter(({ shot, frame }) => frame !== null && !isDropped(run, shot)).length;
  return step === 'contact' && found ? `${found} rough so far` : null;
}
function stateOnceDone(run: Run, step: StepName, count: Count | null, isMetric: boolean): StepState {
  const took = secondsTaken(run, step);
  if (count) {
    if (!count.of) return { look: '', words: 'none' };
    return { look: count.good ? 'done' : 'failed', words: `${count.good} ${COUNTED_AS[step] ?? ''} of ${count.of}${step === 'joints' ? poseNote(run) : ''}`, took };
  }
  if (step === 'cuts') return { look: 'done', words: plural(run.shots.length, 'shot'), took };
  if (step === 'body3d_solved') return stateOfSolver(run, took);
  const result = step === 'body3d' ? run.body : step === 'body3d_seq' ? run.motion : run.ball;
  if (!result) return { look: 'done', words: 'done' };
  return { look: result.verdict === 'refused' ? 'failed' : 'done', words: resultOf(run, step, isMetric), took };
}
function stateOfSolver({ solved }: Run, took: string): StepState {
  if (!solved) return { look: 'failed', words: 'no solved body' };
  return { look: 'done', words: plural(solved.views.filter(({ used }) => used).length, 'view'), took };
}
function secondsTaken(run: Run, step: StepName): string {
  const last = run.lastAt[step];
  const start = run.startedAt[step];
  const isTimed = last !== undefined && start !== undefined && run.timing !== 'staged' && !run.untimed.has(step);
  return isTimed ? `${Math.round(Math.max(0, last - start))} s` : '';
}
// Returns the model that drew the joints; a run by Workflows names it in the explanation instead.
function poseNote(run: Run): string {
  const [poseName] = run.poseNames;
  if (!poseName || byWorkflows(run)) return '';
  if (run.poseNames.size > 1) return ', mixed';
  return `, ${poseName.includes('fine-tuned') ? 'Fine-tuned' : present(poseName.split(' ')[0])}`; // stock RF-DETR keeps the plain name
}
// Returns what came of a step of the 3D, in a few words.
function resultOf(run: Run, step: StepName, isMetric: boolean): string {
  const { body, ball } = run;
  if (step === 'ball') return ball?.launch?.use ? speedWords(ball.launch, isMetric).speed : ball?.contact ? 'speed not reliable' : 'not found';
  const result = step === 'body3d' ? body : motionBeforeSolver(run); // the solver's body has its own step
  if (result?.joints && result.provisional) return fromViews(result);
  if (!result?.joints) return result?.why?.length ? `refused: ${checkInShort(result)}` : 'none';
  return plural((result.views ?? []).filter((itsView) => itsView.used).length, 'view');
}

// Returns how far the whole move is, in a few words.
export function wholeWords(whole: WholeMove): string {
  if (whole.end) return whole.end.step === 'whole_refused' ? 'not shown' : whole.end.verdict ?? 'done';
  const ofViews = (found: ReadonlySet<number>) => (whole.views.length ? `${found.size} of ${whole.views.length}` : plural(found.size, 'view'));
  switch (whole.latest.step) {
    case 'whole_cameras': return `cameras ${ofViews(whole.cameras)}`;
    case 'whole_scorer': return `scorer in ${ofViews(whole.scorerIn)}`;
    case 'whole_clocks': return 'views lined up';
    case 'whole_ball': return `ball, ${plural(whole.ball.size, 'point')}`;
    case 'whole_touches': return `ball, ${plural(whole.touches.length, 'touch', 'touches')}`;
    case 'whole_passer': return whole.passer?.verdict === 'found' ? 'passer found' : 'no passer';
    case 'whole_passer_track': return `passer in ${ofViews(whole.passerIn)}`;
    case 'whole_bodies': return `${plural(whole.bodies.size, 'body', 'bodies')} in 3D`;
    case 'whole_keeper': return { chosen: 'keeper chosen', body: 'keeper in 3D', shown: 'keeper in the scene' }[whole.latest.state ?? ''] ?? 'no keeper';
    case 'whole_scene': return 'scene written';
    default: return 'running';
  }
}

// Returns the calls of a step that failed, for the note on its box; '' where none did.
export function failureNote(run: Run, step: StepName): string {
  const failures = run.failures.get(step);
  const first = failures?.[0];
  if (step === 'body3d_solved' && run.whyNotSolved !== null) return `${solverFailureWords(run.whyNotSolved)}.\n${run.whyNotSolved}`;
  if (!failures || !first) return '';
  const shots = first.shot === null ? '' : ` in shot ${failures.map(({ shot }) => present(shot) + 1).join(', ')}`;
  return `Failed${shots}: ${first.why}`;
}
// Returns what the explanation line says in place of what a step does, where the step gave nothing: '' elsewhere.
export function whyNothingCame(run: Run, step: ExplainedStep): string {
  if (step === 'body3d_solved' && run.whyNotSolved !== null) return `${solverFailureWords(run.whyNotSolved)}. The motion stays as it was.`;
  const refused = step === 'scene' ? undefined : run.failures.get(step)?.find(({ why }) => roboflowRefusal(why));
  const count = refused && step !== 'scene' ? countOf(run, step) : null;
  if (!refused) return whyRefused(run, step);
  if (count && count.good === count.of) return ''; // each shot has its result after all
  return `${count?.good && refused.shot !== null ? `Shot ${refused.shot + 1}: ` : ''}${refused.why}.`;
}
// Returns the checks that a refused body or motion failed.
function whyRefused(run: Run, step: ExplainedStep): string {
  const result = step === 'body3d' ? run.body : step === 'body3d_seq' ? run.motion : null;
  return result && !result.joints && !result.provisional && result.why?.length ? `Refused: ${checkReasons(result).join(', ')}.` : '';
}
// Returns what a step takes in and who drew its joints, for the note on its box.
export const inputNotes = (run: Run, step: StepName) => [
  STEP_BOXES[step].takes && `Takes in ${STEP_BOXES[step].takes}.`,
  step === 'joints' && run.poseNames.size ? `Drawn by ${[...run.poseNames].join(' and ')}.` : '',
].filter(isTruthy);

// Returns the models that drew the joints, as the events name them.
const poseModels = (run: Run) => [...run.poseNames].join(' and ') || 'A pose model';
// Returns what a step does, in a sentence: pipeline/workflows_run/README.md and the definitions it names. Only for a run
// where every step is a Workflow; the other modes use other models.
export function whatItDoes(run: Run, step: ExplainedStep): string {
  if (step === 'video') return 'The video file is opened on this laptop. A hosted Workflow takes no video file.';
  if (step === 'whole') return run.whole?.latest.what ?? '';
  if (step === 'body3d_solved') return 'Fits one body to the joints seen in all views over the whole clip. Its limbs keep their length, and its knees and elbows bend one way only.';
  if (!byWorkflows(run)) return '';
  switch (step) {
    case 'cuts': return 'Compares each picture with the ones before it, to find where one camera cuts to the next. No model.';
    case 'pick': return 'Gemini 4 Argon, inside a Workflow block, looks at a sheet of small pictures of each shot and says what it shows.';
    case 'contact': return 'Gemini 4 Argon, inside a Workflow block, names the rough moment, then the exact picture where foot meets ball.';
    case 'camera': return 'Two networks find the pitch lines in the contact picture. A solver works out where the camera stood, its aim and its zoom.';
    case 'joints': return `${poseModels(run)} marks the kicker\u2019s joints in the contact picture.${run.ranWhere.get('joints')?.has('contact-toes') ? ' The toes come from a pose service on this laptop, ViTPose.' : ''}`;
    case 'body3d': return 'Puts the joints from all solved cameras together into one 3D body at contact. Geometry, no model.';
    case 'body3d_seq': return 'Follows each camera round the contact, reads the joints in each picture, and joins all views into one 3D motion.';
    case 'ball': return 'A ball detector and SAM 3 look for the ball in each view. Where the views meet gives its path and its speed.';
    case 'scene': return 'Puts the player, the ball and the cameras on one clock, as one scene.';
  }
}
