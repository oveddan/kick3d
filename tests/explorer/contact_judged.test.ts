// A run whose contacts were judged has a kind of event and definitions that the page does not know. They change nothing it shows.
import assert from 'node:assert/strict';
import test from 'node:test';
import { howItRan } from '../../app/explorer/src/live/how_it_ran.js';
import { applyEvent } from '../../app/explorer/src/live/run_events.js';
import { countOf } from '../../app/explorer/src/live/run_facts.js';
import type { RunEvent } from '../../app/explorer/src/live/run_model.js';
import { freshRun } from '../../app/explorer/src/live/run_model.js';

const HOSTED = 'workflow, hosted';
const before = [
  { t: 1, step: 'cuts', partial: false, shots: [[0, 100], [101, 200]], where: 'workflow, local', workflow: 'video-to-shots' },
  { t: 2, step: 'pick', shot: 0, picked: true },
  { t: 2, step: 'pick', shot: 1, picked: true },
  { t: 5, step: 'contact', shot: 0, frame: 40, where: HOSTED, workflow: 'kick3d-contact-exact' },
  { t: 5, step: 'contact', shot: 1, frame: 140, where: HOSTED, workflow: 'kick3d-contact-exact' },
];
const judging = [
  { t: 6, step: 'call', id: 1, workflow: 'kick3d-contact-judge', where: HOSTED, start: 5 },
  { t: 7, step: 'call', id: 1, workflow: 'kick3d-contact-judge', where: HOSTED, start: 5, seconds: 2, error: null },
  { t: 7, step: 'contact_judged', shot: 1, outcome: 'dropped', reason: 'left out', where: HOSTED, workflow: 'kick3d-contact-judge', parts: { 'judge-sheet': 'workflow, local' } },
];
const dropped = { t: 7, step: 'contact', shot: 1, frame: null, why: 'left out: not the scoring contact (assist)', where: HOSTED, workflow: 'kick3d-contact-judge' };
const runOf = (events: readonly object[]) => events.reduce((run: ReturnType<typeof freshRun>, event) => applyEvent(run, event as RunEvent, 0), freshRun());

test('the events of the judge are passed over', () => {
  const run = runOf([...before, ...judging]);
  assert.deepEqual(countOf(run, 'contact'), countOf(runOf(before), 'contact'));
  assert.equal(run.contacts.get(1)?.frame, 140);
  assert.equal(howItRan(run).areTimesKnown, howItRan(runOf(before)).areTimesKnown); // and it does not fail
});

test('a contact that comes again without a frame is no longer counted', () => {
  assert.equal(countOf(runOf([...before, ...judging, dropped]), 'contact')?.good, 1);
});
