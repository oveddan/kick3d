// The one thin line under the strip: what is selected or runs now, what came of it, and the way back. What it does and where is behind the "?".
import type { Dispatch } from '../live/page_state.js';
import type { Explanation, Navigation } from '../live/screen.js';
import { workflowsOf } from '../live/where_chips.js';
import type { WorkflowLink } from '../live/workflow_link.js';
import { WorkflowName } from './WorkflowName.js';
import { useSecondsNow } from './use_clock.js';

interface ExplanationLineProps {
  readonly explanation: Explanation | null;
  readonly clockStart: number | null;
  readonly navigation: Navigation;
  readonly onNeighbour: (direction: 1 | -1) => void;
  readonly dispatch: Dispatch;
}
export function ExplanationLine({ explanation, clockStart, navigation, onNeighbour, dispatch }: ExplanationLineProps) {
  const { title, result, sentence, isProblem, look, since } = explanation ?? { title: '', result: '', sentence: '', isProblem: false, look: 'waiting', since: null };
  return (
    <div id="say" className={look}>
      <h2>{title}</h2>
      <span className="result">{isProblem ? [result, sentence].filter(Boolean).join('. ') : result}</span>
      {since !== null && clockStart !== null && <Elapsed since={clockStart + since} />}
      {!navigation.isFollowing && <Workflows links={workflowsOf(explanation?.places ?? [])} />}
      <WayBack navigation={navigation} onNeighbour={onNeighbour} dispatch={dispatch} />
    </div>
  );
}
// The Workflows of the selected step, by name.
function Workflows({ links }: { readonly links: readonly WorkflowLink[] }) {
  if (!links.length) return null;
  return (
    <span className="workflows">
      {links.length > 1 ? 'Workflows' : 'Workflow'} {links.map((link) => <span key={link.name}><WorkflowName link={link} />{link.isOnLaptop && <small>runs on this laptop</small>}</span>)}
    </span>
  );
}
function Elapsed({ since }: { readonly since: number }) {
  return <time>{Math.max(0, Math.floor(useSecondsNow() - since))} s</time>;
}

// The ways out of what is selected: to the shots next to it, to the wider view of its step, and back to following the run.
function WayBack({ navigation: { isFollowing, wayBack, wider, hasNeighbours }, onNeighbour, dispatch }: Pick<ExplanationLineProps, 'navigation' | 'onNeighbour' | 'dispatch'>) {
  if (isFollowing) return <nav className="follows">{wayBack}</nav>;
  return (
    <nav>
      {hasNeighbours && <button type="button" onClick={() => onNeighbour(-1)}>{'\u2190'} Shot</button>}
      {hasNeighbours && <button type="button" onClick={() => onNeighbour(1)}>Shot {'\u2192'}</button>}
      {wider && <WiderButton words={wider} dispatch={dispatch} />}
      <button type="button" className="back" onClick={() => dispatch({ type: 'follow the run' })}>{'\u00d7'} {wayBack}</button>
    </nav>
  );
}
// Lets go of the shot, and keeps the step.
export function WiderButton({ words, dispatch }: { readonly words: string; readonly dispatch: Dispatch }) {
  return <button type="button" onClick={() => dispatch({ type: 'shot let go' })}>{words}</button>;
}
