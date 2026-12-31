// When the panel with the numbers is on the page, and how the page's address says so.
import assert from 'node:assert/strict';
import test from 'node:test';
import { columnsToFill } from '../../app/explorer/src/show/angle_strip.js';
import { DEFAULTS_OF_COMPARISON } from '../../app/explorer/src/show/comparison_panel.js';
import { areNumbersShown, placeOfWayBack } from '../../app/explorer/src/show/numbers_shown.js';
import {
  DEFAULTS, addressWith, isOn, keptForNextClip, withOwnDefaults,
} from '../../app/explorer/src/show/settings.js';

// Returns the settings of a page opened with this address.
function openedWith(address: string, ownDefaults: Partial<typeof DEFAULTS> = {}): typeof DEFAULTS {
  const asked = new URLSearchParams(address);
  return withOwnDefaults({ ...DEFAULTS, ...Object.fromEntries(asked) }, ownDefaults, asked);
}

const isPanelShown = ({ numbers, style }: typeof DEFAULTS) => (
  areNumbersShown({ isInClassicLook: style === 'classic', showsNumbers: numbers === 'on' })
);

test('an address that says nothing about the numbers has them hidden', () => {
  assert.equal(isOn('numbers'), false);
  assert.equal(isPanelShown(openedWith('')), false);
});

test('an address with numbers=on shows them', () => {
  assert.equal(isPanelShown(openedWith('numbers=on')), true);
  assert.equal(new URLSearchParams(addressWith({ numbers: 'on' })).get('numbers'), 'on');
});

test('the classic look has its numbers either way', () => {
  assert.equal(isPanelShown(openedWith('style=classic')), true);
  assert.equal(isPanelShown(openedWith('style=classic&numbers=off')), true);
});

test('the way back to the whole move is never in a panel that is hidden', () => {
  assert.equal(placeOfWayBack(false), 'story-title');
  assert.equal(placeOfWayBack(true), 'story-hint');
});

test('the choice goes along to the next clip', () => {
  for (const numbers of ['on', 'off']) {
    const kept = new Map(keptForNextClip({ ...DEFAULTS, numbers }, {}));
    assert.equal(kept.get('numbers'), numbers);
  }
});

test('a comparison opens with its panel, unless the address says otherwise, and does not pass it on', () => {
  assert.equal(isPanelShown(openedWith('', DEFAULTS_OF_COMPARISON)), true);
  assert.equal(isPanelShown(openedWith('numbers=off', DEFAULTS_OF_COMPARISON)), false);
  const kept = new Map(keptForNextClip({ ...DEFAULTS, ...DEFAULTS_OF_COMPARISON }, DEFAULTS_OF_COMPARISON));
  assert.equal(kept.get('numbers'), 'off');
});

test('without the numbers the angles fill the side, in as few columns as fit its height', () => {
  const columnsIn = (count: number, width: number, height: number) => (
    columnsToFill({ count, width, height, gap: 6 })
  );
  assert.equal(columnsIn(6, 216, 845), 1); // a narrow window
  assert.equal(columnsIn(6, 443, 838), 2); // a wide one
  assert.equal(columnsIn(4, 443, 838), 2);
  assert.equal(columnsIn(3, 443, 838), 1);
  assert.equal(columnsIn(12, 443, 400), 3);
  assert.equal(columnsIn(2, 443, 10), 2); // never more columns than pictures
});
