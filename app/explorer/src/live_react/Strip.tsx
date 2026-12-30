// The steps of the run as a strip of boxes with arrows between them. A click on a box selects its step.
import { useLayoutEffect, useRef, useState } from 'react';
import type { RefObject } from 'react';
import type { Dispatch } from '../live/page_state.js';
import type { StepOnStrip } from '../live/screen.js';
import type { Edge, StepName } from '../live/step_table.js';
import { STEP_BOXES } from '../live/step_table.js';
import type { Side } from '../live/where_chips.js';
import { SIDE_WORDS } from '../live/where_chips.js';

// One place says all of it; of several there is room for where only, and each of those comes once.
function WhereChips({ sides }: { readonly sides: readonly Side[] }) {
  const placeOf = (side: Side) => SIDE_WORDS[side].place;
  const [first, ...others] = sides;
  if (first && !others.length) return <span className={`tag ran ${first}`}>{`${placeOf(first)} ${SIDE_WORDS[first].kind}`}</span>;
  return sides.filter((side, index) => sides.findIndex((other) => placeOf(other) === placeOf(side)) === index)
    .map((side) => <span key={side} className={`tag ran ${side}`}>{placeOf(side)}</span>);
}

function StepBox({ box, rowSpan, dispatch }: { readonly box: StepOnStrip; readonly rowSpan: string; readonly dispatch: Dispatch }) {
  const { title, column } = STEP_BOXES[box.step];
  return (
    <button
      type="button" data-step={box.step} className={`${box.look}${box.isSelected ? ' now' : ''}`} title={box.note} disabled={!box.canSelect}
      aria-pressed={box.isSelected} style={{ gridColumn: column, gridRow: rowSpan }} onClick={() => dispatch({ type: 'step clicked', step: box.step })}
    >
      <b>{title}</b>
      <span className="state">{box.words}</span>
      <span className="tags"><WhereChips sides={box.chips} /></span>
    </button>
  );
}

export function Strip({ steps, edges, dispatch }: { readonly steps: readonly StepOnStrip[]; readonly edges: readonly Edge[]; readonly dispatch: Dispatch }) {
  const strip = useRef<HTMLDivElement>(null);
  const names = steps.map(({ step }) => step);
  const arrows = useArrows(strip, names, edges);
  const rowOf = (step: StepName) => (STEP_BOXES[step].row ? String(STEP_BOXES[step].row) : '1 / 3');
  return (
    <div id="graph" ref={strip} className={names.includes('whole') || names.includes('body3d_solved') ? 'whole' : ''}>
      <svg id="edges" aria-hidden="true">
        <defs>
          <marker id="tip" viewBox="0 0 6 6" refX="5.5" refY="3" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M0 0L6 3L0 6z" /></marker>
        </defs>
        {arrows.map((path) => <path key={path} d={path} markerEnd="url(#tip)" />)}
      </svg>
      {steps.map((box) => <StepBox key={box.step} box={box} rowSpan={rowOf(box.step)} dispatch={dispatch} />)}
    </div>
  );
}

// Returns the arrows between the boxes, measured again whenever a box changes its size.
function useArrows(strip: RefObject<HTMLDivElement | null>, steps: readonly StepName[], edges: readonly Edge[]): readonly string[] {
  const [arrows, setArrows] = useState<readonly string[]>([]);
  const key = steps.join();
  useLayoutEffect(() => {
    const element = strip.current;
    if (!element) return undefined;
    const boxes = new Map([...element.querySelectorAll<HTMLElement>('[data-step]')].map((box) => [box.dataset.step, box]));
    const measure = () => setArrows(edges.flatMap(([from, to]) => {
      const fromBox = boxes.get(from);
      const toBox = boxes.get(to);
      return fromBox && toBox ? [arrowBetween(fromBox, toBox)] : [];
    }));
    const sizes = new ResizeObserver(measure);
    for (const box of [element, ...boxes.values()]) sizes.observe(box);
    measure();
    return () => sizes.disconnect();
  }, [strip, key, edges]);
  return arrows;
}
function arrowBetween(from: HTMLElement, to: HTMLElement): string {
  if (from.offsetLeft === to.offsetLeft) return `M${from.offsetLeft + from.offsetWidth / 2} ${from.offsetTop + from.offsetHeight}V${to.offsetTop}`;
  const right = from.offsetLeft + from.offsetWidth;
  const startHeight = from.offsetTop + from.offsetHeight / 2;
  const endHeight = to.offsetTop + to.offsetHeight / 2;
  const halfway = (right + to.offsetLeft) / 2;
  return `M${right} ${startHeight}C${halfway} ${startHeight} ${halfway} ${endHeight} ${to.offsetLeft} ${endHeight}`;
}
