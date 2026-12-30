// The list at the side: one short line for each step, added when the step starts and kept until the story starts again;
// whoever goes back through the steps keeps all lines, and the mark goes up. A step the run is still at has a mark that slowly comes and goes.
import type { StoryStep } from './story_steps.js';

interface StageListProps { readonly steps: readonly StoryStep[]; readonly current: number; readonly listed: number } // listed: the furthest step with a line
export function StageList({ steps, current, listed }: StageListProps) {
  const last = Math.max(current, listed);
  return (
    <ol id="stages">
      {steps.slice(0, last + 1).map(({ id, line, isRefused, isWorking, replacesLine }, index) => {
        if (index < last && steps[index + 1]?.replacesLine) return null;
        const isBefore = replacesLine === true && current === index - 1; // at the step whose line this one took over
        const isCurrent = index === current || isBefore;
        return (
          <li key={id} className={`${isRefused ? 'refused' : isCurrent ? 'current' : 'done'}${isWorking ? ' working' : ''}`}>
            <i aria-hidden="true">{isRefused ? '\u2715' : isCurrent ? '\u25cf' : '\u2713'}</i>
            <span>{isBefore ? steps[current]?.line : line}</span>
          </li>
        );
      })}
    </ol>
  );
}
