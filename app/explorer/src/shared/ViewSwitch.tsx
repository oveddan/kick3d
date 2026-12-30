// The switch between the three views of one run: small, always there, and with no ties to any page's state.
// Its three choices are links that keep the run (after the #) and the rest of the address. V goes to the next one.
import { useEffect } from 'react';
import type { CSSProperties, MouseEvent } from 'react';

export type RunView = 'live' | 'build-up' | 'how it ran';
const VIEWS: readonly { readonly view: RunView; readonly title: string; readonly query: Readonly<Record<string, string>> }[] = [
  { view: 'live', title: 'Live', query: { page: 'react' } },
  { view: 'build-up', title: '3D build-up', query: { page: 'story' } },
  { view: 'how it ran', title: 'How it ran', query: { page: 'react', view: 'how' } },
];
const KEPT_OUT = ['page', 'view', 'run', 'replay', 'scene', 'footage']; // each view sets its own, the run stands after the #, and no link lifts the footage limit

export interface ViewSwitchProps {
  readonly current: RunView;
  readonly runName: string | null; // the run on show, as after the # in the address; null: none yet
  readonly onChoose?: (view: RunView) => boolean; // true: the page has changed the view itself, so nothing is loaded
}
export function ViewSwitch({ current, runName, onChoose }: ViewSwitchProps) {
  const choose = (view: RunView) => { if (view !== current && !onChoose?.(view)) location.assign(addressOf(view, runName)); };
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      if (event.key.toLowerCase() !== 'v' || event.repeat || event.metaKey || event.ctrlKey || event.altKey || isTyping(event.target)) return;
      event.preventDefault();
      choose(viewAfter(current));
    };
    addEventListener('keydown', press);
    return () => removeEventListener('keydown', press);
  });
  const click = (event: MouseEvent, view: RunView) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey) return; // to another tab
    event.preventDefault();
    choose(view);
  };
  return (
    <nav aria-label="Views of this run" title="V: the next view" style={BAR}>
      {VIEWS.map(({ view, title }) => (
        <a key={view} href={addressOf(view, runName)} aria-current={view === current ? 'page' : undefined} style={view === current ? CHOSEN : CHOICE} onClick={(event) => click(event, view)}>{title}</a>
      ))}
    </nav>
  );
}

// Returns the address of a view of a run.
function addressOf(view: RunView, runName: string | null): string {
  const query = new URLSearchParams(location.search);
  for (const name of KEPT_OUT) query.delete(name);
  for (const [name, value] of Object.entries(VIEWS.find((other) => other.view === view)?.query ?? {})) query.set(name, value);
  return `${location.pathname}?${query}${runName === null ? '' : `#${runName}`}`;
}
const viewAfter = (current: RunView): RunView => VIEWS[(VIEWS.findIndex(({ view }) => view === current) + 1) % VIEWS.length]?.view ?? 'live';
const isTyping = (target: EventTarget | null) => target instanceof Element && target.matches('input:not([type=range]), select, textarea');

// Written here, so that any page can use the switch without a style sheet. 1rem is 12.8 px at 1280 x 720.
const BAR: CSSProperties = { display: 'inline-flex', gap: '.2rem', padding: '.15rem', borderRadius: '4px', background: '#2a2142' };
const CHOICE: CSSProperties = { padding: '.05rem .8rem', borderRadius: '3px', color: '#f4f2ec', fontSize: '1.2rem', fontWeight: 600, lineHeight: 1.45, textDecoration: 'none', whiteSpace: 'nowrap' };
const CHOSEN: CSSProperties = { ...CHOICE, background: '#fff', color: '#120d1f' };
