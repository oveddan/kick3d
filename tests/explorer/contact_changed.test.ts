// A contact that comes again with another frame: what the page had from the old one goes, and the new camera, joints and body take its place.
import assert from 'node:assert/strict';
import test from 'node:test';
import { applyEvent } from '../../app/explorer/src/live/run_events.js';
import type { RunEvent } from '../../app/explorer/src/live/run_model.js';
import { freshRun } from '../../app/explorer/src/live/run_model.js';

const camera = (shot: number, frame: number) => ({ step: 'camera', shot, frame, accepted: true, score: 1, camera: { position: [frame, 0, 5], rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], focal: 1000, k1: 0 } });
const joints = (shot: number, frame: number) => ({ step: 'joints', shot, frame, xy: Array.from({ length: 17 }, () => [frame, 1]), conf: Array.from({ length: 17 }, () => 1) });
const body = (...frames: readonly number[]) => ({
  step: 'body3d', verdict: 'rough', provisional: true, names: [], doubtful: [], joints: Array.from({ length: 17 }, () => [0, 0, 1]),
  views: frames.map((frame, shot) => ({ shot, frame, used: true })),
});
const first = [
  { step: 'cuts', partial: false, shots: [[0, 100], [101, 200]] },
  { step: 'contact', shot: 0, frame: 40 }, camera(0, 40), joints(0, 40),
  { step: 'contact', shot: 1, frame: 142 }, camera(1, 142), joints(1, 142),
  { step: 'following', shot: 1, failed: 'HTTP 500' },
  body(40, 142),
];
const moved = { step: 'contact', shot: 1, frame: 137, moved_by: -5 };
const runOf = (events: readonly object[]) => events.reduce((run: ReturnType<typeof freshRun>, event, t) => applyEvent(run, { t, ...event } as RunEvent, 0), freshRun());

test('a changed contact takes its camera, joints, failures and the body with it', () => {
  const run = runOf([...first, moved]);
  assert.equal(run.cameras.has(1) || run.joints.has(1) || run.jointsFound.has(1), false);
  assert.equal(run.body, null);
  assert.equal(run.failures.size, 0);
  assert.equal(run.cameras.get(0)?.event.frame, 40);
  assert.deepEqual(Object.keys(run.joints.get(0) ?? {}), ['40']);
});

test('the new ones take their place, with none of the old', () => {
  const run = runOf([...first, moved, camera(1, 137), joints(1, 137), body(40, 137)]);
  assert.equal(run.cameras.get(1)?.event.frame, 137);
  assert.deepEqual(Object.keys(run.joints.get(1) ?? {}), ['137']);
  assert.equal(run.body?.views?.[1]?.frame, 137);
});

test('the same contact told again changes nothing', () => {
  const run = runOf([...first, { step: 'contact', shot: 1, frame: 142 }]);
  assert.equal(run.cameras.has(1) && run.joints.has(1) && run.body !== null, true);
});
