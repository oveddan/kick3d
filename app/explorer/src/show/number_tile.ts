// One number on the panel. A number the chain does not trust never looks clean.
import type { KickNumber } from './kick_numbers.js';
import { element } from './page_parts.js';
import { SPEED_UNIT, giveText, inKmh, speedText } from './speed_text.js';
import { isClassic } from './theme.js';
import { TRUST } from './verdict_words.js';
import type { Trust } from './verdict_words.js';

export const TRUST_LABEL: Readonly<Record<Trust, string>> = {
  [TRUST.good]: 'good', [TRUST.rough]: 'rough', [TRUST.unchecked]: 'not checked',
  [TRUST.unreliable]: 'not reliable', [TRUST.missing]: 'not measured',
};

// Returns the small label that says how far the chain trusts a number.
export function trustChip(trust: Trust): HTMLElement {
  return element('span', { className: `chip ${trust}`, textContent: TRUST_LABEL[trust] });
}

// Returns one tile: a name, a large value with its unit, the trust label and, if needed, the reason.
function tileWith({ name, number, write, unit, give = '', secondLine, isLarge }: {
  name: string;
  number: KickNumber;
  write: (value: number) => string;
  unit: string;
  give?: string; // the plus or minus
  secondLine?: string;
  isLarge?: boolean;
}): HTMLElement {
  const value = element('b', { textContent: number.value === null ? '\u2013' : write(number.value) });
  const measure = element('div', { className: 'measure' });
  // "about", before every number the chain does not call good
  const isAbout = number.value !== null && number.trust !== TRUST.good;
  if (isAbout) measure.append(element('i', { textContent: '\u2248' }));
  measure.append(value);
  if (give) measure.append(element('i', { className: 'give', textContent: give }));
  if (number.value !== null) measure.append(element('span', { textContent: unit }));
  const created = element(
    'div',
    { className: `tile ${number.trust}${isLarge ? ' large' : ''}`, title: number.details.join('\n') },
    element('div', { className: 'name' }, name, trustChip(number.trust)),
    measure,
  );
  if (secondLine && number.value !== null) {
    created.append(element('div', { className: 'second', textContent: secondLine }));
  }
  // a rough number shares its reason with the others: the note under the panel gives it once
  const needsReason = number.trust === TRUST.unreliable || number.trust === TRUST.missing;
  if (needsReason) created.append(element('div', { className: 'reason', textContent: number.reason }));
  return created;
}

// Returns the tile of a number that is not a speed.
export function tile({ name, number, digits, unit, scale = 1 }: {
  name: string;
  number: KickNumber;
  digits: number; // after the point
  unit: string;
  scale?: number; // from the number's own unit to this one
}): HTMLElement {
  return tileWith({ name, number, write: (value) => (value * scale).toFixed(digits), unit });
}

// Returns the tile of a speed. Its second line has the speed in km/h, where the page shows that, and a
// remark; the classic look has the plus or minus there, not beside the number.
export function speedTile({ name, number, remark = '', isLarge }: {
  name: string;
  number: KickNumber;
  remark?: string;
  isLarge?: boolean;
}): HTMLElement {
  const give = giveText(number).trim();
  const classicGive = isClassic && give ? `${give} ${SPEED_UNIT}` : '';
  return tileWith({
    name, number, write: speedText, unit: SPEED_UNIT, give: isClassic ? '' : give, isLarge,
    secondLine: [inKmh(number.value ?? 0), classicGive, remark].filter(Boolean).join(', '),
  });
}
