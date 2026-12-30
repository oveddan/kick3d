// The "?": what the step on show does and where, how sure each part of the result is, and what the run was started with.
import type { Help as HelpWords } from '../live/screen.js';
import type { PlaceOfWork } from '../live/where_chips.js';
import { chipWords, workflowsOf } from '../live/where_chips.js';
import { WorkflowName } from './WorkflowName.js';

const ROLE_COLOURS: Partial<Record<string, string>> = { passer: 'var(--auto)', scorer: 'var(--solid)', keeper: 'var(--body)' }; // as draw_move_3d.ts draws them
export function Help({ help: { sentence, places, judged, roles, startedWith, kinds } }: { readonly help: HelpWords }) {
  return (
    <details id="legend">
      <summary aria-label="What this step does, and how sure the result is">?</summary>
      <div>
        {sentence && <p>{sentence}</p>}
        {places.length > 0 && <p>{places.map((place) => <Place key={place.side} place={place} />)}</p>}
        {judged.length > 0 && <table><tbody>{judged.map(({ name, verdict, why }) => <tr key={name}><th>{name}</th><td>{verdict}</td><td>{why}</td></tr>)}</tbody></table>}
        {roles.length > 0 && <p>In the whole move: {roles.map((role) => <b key={role} style={{ color: ROLE_COLOURS[role], marginRight: '.8em' }}>{role}</b>)}</p>}
        {startedWith && <p>{startedWith}</p>}
        <p>{kinds}</p>
      </div>
    </details>
  );
}
// One place: its chip's words and its Workflows.
function Place({ place }: { readonly place: PlaceOfWork }) {
  const workflows = workflowsOf([place]);
  return (
    <span className={`place ${place.side}`}>
      <b>{chipWords(place.side)}</b>
      {workflows.length ? workflows.map((link) => <span key={link.name}><WorkflowName link={link} isInFull /> </span>) : place.names.map((name) => <code key={name}>{name}</code>)}
    </span>
  );
}
