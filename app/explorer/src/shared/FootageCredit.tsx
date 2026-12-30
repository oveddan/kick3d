// One quiet line that says whose footage is on show, with a link to the original. Nothing of it is ever loaded by the page.
import type { CSSProperties } from 'react';
import type { Credit } from '../live/footage_credit.js';

export function FootageCredit({ credit }: { readonly credit: Credit | null }) {
  if (!credit) return null;
  return (
    <a className="credit" href={credit.address} target="_blank" rel="noreferrer" style={LINE} title={credit.title ?? undefined}>
      Footage: {credit.name ?? 'original on YouTube'} {'\u2197'}
    </a>
  );
}
// Written here, as in ViewSwitch.tsx: any page can use it without a style sheet.
const LINE: CSSProperties = { color: 'var(--credit, #b9b1cc)', fontSize: '1.15rem', fontWeight: 500, lineHeight: 1.15, textDecoration: 'none' };
