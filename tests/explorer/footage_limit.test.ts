// How much of a shot's footage the page plays: all of it, unless the address sets a limit.
import assert from 'node:assert/strict';
import test from 'node:test';
import { AFTER_CUT, footageAround, hasPlayedOut, highlightOf, isLimitOff, longestFootageIn, playedPart } from '../../app/explorer/src/live/footage.js';
import { freshState, reduce } from '../../app/explorer/src/live/page_state.js';
import { applyEvent } from '../../app/explorer/src/live/run_events.js';
import type { RunEvent } from '../../app/explorer/src/live/run_model.js';
import { freshRun } from '../../app/explorer/src/live/run_model.js';
import { screenOf } from '../../app/explorer/src/live/screen.js';
import { NOTHING_SELECTED } from '../../app/explorer/src/live/selection_url.js';
import { INTO_FRAME } from '../../app/explorer/src/show/constants.js';

const FRAMES_PER_SECOND = 25;
const CONTACT_FRAME = 200;
const LAST_FRAME = 500; // a shot of 20 seconds

// A run of one long shot with a kick in it, opened with `footage` in the page's address as given.
function runWith(footage: string | null) {
  const events = [
    { step: 'video', url: '/clip.mp4', fps: FRAMES_PER_SECOND, width: 1280, height: 720, frames: LAST_FRAME },
    { step: 'cuts', shots: [[0, LAST_FRAME]] },
    { step: 'pick', shot: 0, picked: true },
    { step: 'contact', shot: 0, frame: CONTACT_FRAME },
  ] as unknown as RunEvent[];
  return events.reduce((run, event) => applyEvent(run, event, 0), freshRun(null, longestFootageIn(footage)));
}
const secondOf = (frame: number) => (frame + INTO_FRAME) / FRAMES_PER_SECOND;

test('by default a shot is played through', () => {
  assert.equal(isLimitOff(freshRun()), true);
  const run = runWith(null);
  const wholeShot = { from: secondOf(AFTER_CUT), to: secondOf(LAST_FRAME - AFTER_CUT) };
  assert.deepEqual(footageAround(run, 0, CONTACT_FRAME), wholeShot);
  assert.deepEqual(footageAround(run, 0, null), wholeShot);
  assert.deepEqual(highlightOf(run, 0), wholeShot);
  assert.deepEqual(playedPart([-6, 5], run), { from: -6, to: 5 });
});

test('footage=4 plays four seconds of a shot, with the kick in them', () => {
  const run = runWith('4');
  assert.equal(isLimitOff(run), false);
  const { from, to } = footageAround(run, 0, CONTACT_FRAME);
  assert.equal(Math.abs(to - from - 4) < 1e-9, true);
  assert.equal(from < secondOf(CONTACT_FRAME) && secondOf(CONTACT_FRAME) < to, true);
  assert.deepEqual(playedPart([-6, 5], run), { from: -2, to: 2 });
});

test('footage=full, and what is no length of time, set no limit', () => {
  for (const wanted of ['full', '', '0', '-4', 'four']) assert.equal(longestFootageIn(wanted), Infinity, wanted);
  assert.equal(longestFootageIn('2.5'), 2.5);
});

test('until a kick is found the video plays from where it opens: to its end, or as long as the limit', () => {
  assert.deepEqual(highlightOf(freshRun(), 12), { from: 12, to: Infinity });
  assert.deepEqual(highlightOf(freshRun(null, 4), 12), { from: 12, to: 16 });
});

test('the limit stays from run to run, and the page says so only while there is one', () => {
  for (const [footage, note] of [['4', 'Footage limit: 4 s of a shot'], [null, null]] as const) {
    const page = freshState(NOTHING_SELECTED, null, false, longestFootageIn(footage));
    const nextRun = reduce(page, { type: 'new run', wantedMode: null });
    const storedRun = reduce(nextRun, { type: 'stored events', events: [], now: 0 });
    for (const state of [page, nextRun, storedRun]) {
      assert.equal(state.run.longestFootage, longestFootageIn(footage));
      assert.equal(screenOf(state).footageNote, note);
    }
  }
});

test('a video has played out at the end of its excerpt, or where the file ends if the excerpt has no end', () => {
  const held = { ended: false, paused: true, currentTime: 16 };
  assert.equal(hasPlayedOut({ from: 12, to: 16 }, held), true);
  assert.equal(hasPlayedOut({ from: 12, to: Infinity }, held), false); // only paused on its way
  assert.equal(hasPlayedOut({ from: 12, to: Infinity }, { ...held, ended: true }), true);
});
