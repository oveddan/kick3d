// The few words that stand on a 3D stage itself, in place of a panel beside it. What is not there is said, with its reason;
// how good the rest is, is not (how_sure.ts).
import { flightOf, ballPoints } from './ball_path.js';
import { limbDrifts } from './limb_lengths.js';
import type { MoveFacts } from './move_facts.js';
import { countOf, hipHeightAtContact } from './run_facts.js';
import type { Run } from './run_model.js';
import { motionBeforeSolver } from './solver_sides.js';
import type { Stage } from './stage_choice.js';
import { capitalised, checkReason, madeAfterwards, plural, roughReason, speedWords, whyNoBall } from './wording.js';
import { isTruthy } from '../show/type_helpers.js';

export interface Figure { readonly value: string; readonly name: string }
export interface StageWords {
  readonly big: Figure | null; // large, in the corner
  readonly figures: readonly Figure[]; // in a row beside it
  readonly notes: readonly string[]; // small, under the corner
  readonly origin: string | null; // where it is from, in one quiet line under the picture
}
const NONE: StageWords = { big: null, figures: [], notes: [], origin: null };
interface WordsChoice { readonly isMetric: boolean; readonly isBeforeSolver: boolean; readonly moveFacts: MoveFacts | null }

export function stageWords(run: Run, stage: Stage, choice: WordsChoice): StageWords {
  switch (stage.kind) {
    case 'cameras in 3D': return wordsOfCameras(run);
    case 'whole move in 3D': return wordsOfMove(run, choice);
    case 'ball in the views': return wordsOfBall(run, choice.isMetric);
    case 'kick in 3D': return stage.of === 'body' || !run.motion?.joints ? { ...NONE, notes: [notFinal(run.body)].filter(isTruthy) }
      : stage.isAboutSolver ? wordsOfSolver(run, choice.isBeforeSolver) : { ...NONE, notes: [notFinal(run.motion)].filter(isTruthy) };
    default: return NONE;
  }
}
const notFinal = (result: { readonly provisional?: boolean } | null) => Boolean(result?.provisional) && 'Not final yet';

function speedOf({ ball }: Run, isMetric: boolean): Figure | null {
  return ball?.launch?.use ? { value: speedWords(ball.launch, isMetric).speed, name: ball.provisional ? 'off the foot, not final yet' : 'off the foot' } : null;
}
function wordsOfCameras(run: Run): StageWords {
  const count = countOf(run, 'camera');
  return { ...NONE, big: count && { value: `${count.good} of ${count.of}`, name: 'cameras found from the pitch lines' }, notes: ['Click a camera to look through it'] };
}
function wordsOfMove(run: Run, { isMetric, moveFacts }: WordsChoice): StageWords {
  const { whole, ball } = run;
  const metres = (value: number | null | undefined, name: string): Figure | null => (value == null ? null : { value: `${value.toFixed(value < 10 ? 1 : 0)} m`, name });
  const speed = speedOf(run, isMetric);
  const { keeper, passer } = whole ?? {};
  return {
    origin: whole?.isMadeAfterwards ? madeAfterwards(whole.hasBodySolver) : whole?.hasBodySolver ? 'Bodies fitted by the body solver' : null,
    big: speed,
    figures: [metres(moveFacts?.pass, 'pass'), metres(moveFacts?.shot, 'from goal'), metres(moveFacts?.keeper, 'keeper moved'), metres(hipHeightAtContact(run), 'hips off the ground')].filter(isTruthy),
    notes: [
      whole?.scene && !whole.scene.ball.length && 'No ball path', !whole?.end && 'Not final yet', !speed && ball?.contact && 'Ball speed not reliable',
      keeper?.state === 'left_out' && 'Keeper not in this scene', passer?.verdict !== undefined && passer.verdict !== 'found' && 'Passer not found',
    ].filter(isTruthy),
  };
}
// Returns the speed of the ball and what it is worked out from, in one line.
function wordsOfBall(run: Run, isMetric: boolean): StageWords {
  const { ball } = run;
  if (!ball) return NONE;
  if (!ball.contact) return { ...NONE, notes: [`Ball not found: ${whyNoBall(ball)}`] };
  const until = flightOf(ball)?.until;
  const views = plural(ball.views.filter(({ at_contact: isSeen }) => isSeen).length, 'view');
  const positions = `${plural(ballPoints(ball).length, 'position')}${until ? ` over ${until.toFixed(2)} s` : ''}, from ${views}`;
  const speed = speedOf(run, isMetric);
  return { ...NONE, big: speed && { value: speed.value, name: positions }, notes: [ball.provisional && 'Not final yet', !speed && `Speed not reliable: ${roughReason(ball)}`, !speed && capitalised(positions)].filter(isTruthy) };
}
function wordsOfSolver(run: Run, isBefore: boolean): StageWords {
  const motion = isBefore ? motionBeforeSolver(run) : run.motion;
  if (!motion?.joints) return { ...NONE, notes: motion ? [`Not shown: ${checkReason(motion)}`] : [] };
  const hasPlaced = !isBefore && run.solved?.placed_by_body.some((placed) => placed.some((isPlaced, joint) => isPlaced && joint >= 5));
  const [worst] = limbDrifts(motion).sort((first, second) => second.centimetres - first.centimetres);
  return {
    ...NONE,
    big: worst ? { value: `\u00b1 ${worst.centimetres.toFixed(1)} cm`, name: isBefore ? `${worst.name.toLowerCase()} length, the limb that varies most` : 'change in any limb\u2019s length' } : null,
    notes: hasPlaced ? ['Hollow joints: placed by the solver, not seen'] : [],
  };
}
