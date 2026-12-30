// The facts beside the stage, for the steps that have more to say than fits on a picture. Never more than a few lines.
import type { ReactNode } from 'react';
import type { Facts, FactLine } from '../live/facts.js';

export function SidePanel({ facts: { title, big, lines, says }, children }: { readonly facts: Facts; readonly children?: ReactNode }) {
  return (
    <aside id="side">
      <h3>{title}</h3>
      {big && <p className="big">{big}</p>}
      <ul>{lines.map((line) => <Line key={`${line.name} ${line.words}`} line={line} />)}</ul>
      {says && <p className="says">{says}</p>}
      {children}
    </aside>
  );
}
function Line({ line: { mark, name, words, look } }: { readonly line: FactLine }) {
  return <li className={look}>{mark && <i>{mark}</i>}<span>{name && <b>{name} </b>}{words}</span></li>;
}
