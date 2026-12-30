// How sure each part of the result is, for when somebody asks: the only place of the page that says "good" or "rough".
import type { Run } from './run_model.js';
import { motionBeforeSolver } from './solver_sides.js';
import { settingsLine } from './facts.js';
import { capitalised, checkReasons, roughReason } from './wording.js';
import { isTruthy } from '../show/type_helpers.js';

export interface PartJudged { readonly name: string; readonly verdict: string; readonly why: string }

export function partsJudged(run: Run): PartJudged[] {
  const { body, ball, solved, whole } = run;
  const motion = motionBeforeSolver(run);
  const checked = (name: string, result: { readonly verdict: string; readonly why?: readonly string[] } | null): PartJudged | null => (
    result && { name, verdict: result.verdict, why: result.verdict === 'good' ? '' : checkReasons(result).join(', ') }
  );
  return [
    checked('3D body', body), checked('3D motion', motion), checked('Body solver', solved),
    ball && { name: 'Ball at the kick', verdict: ball.verdict, why: ball.verdict === 'good' ? '' : roughReason(ball) },
    ...Object.entries(whole?.end?.parts ?? {}).map(([name, part]) => ({ name: `Whole move, ${name}`, verdict: part?.verdict ?? '', why: part?.verdict === 'good' ? '' : part?.why?.[0] ?? '' })),
    whole?.keeper?.verdict ? { name: 'Whole move, goalkeeper', verdict: whole.keeper.verdict, why: whole.keeper.verdict === 'good' ? '' : [whole.keeper.why].flat()[0] ?? '' } : null,
  ].filter(isTruthy);
}
export const startedWith = (run: Run): string => capitalised(settingsLine(run)?.words ?? '');
