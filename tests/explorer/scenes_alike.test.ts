// The rules that have every scene look alike: the delivery to the scorer, the end of a move, the names on
// the chart, the order of the players, and what the page opens.
import assert from 'node:assert/strict';
import test from 'node:test';
import { EXAMPLES, whatToOpen } from '../../app/explorer/src/show/clip_menu.js';
import { nameEvents } from '../../app/explorer/src/show/event_names.js';
import { passNumbers } from '../../app/explorer/src/show/kick_numbers.js';
import { endOfMove, withoutLooseEnds } from '../../app/explorer/src/show/move_end.js';
import { deliveryTitles, inRowOrder } from '../../app/explorer/src/show/scene_numbers_panel.js';
import { deliveryOf, isByFoot, measuredSpan } from '../../app/explorer/src/show/scene_model.js';
import type { Player, SceneEvent, SceneModel } from '../../app/explorer/src/show/scene_model.js';
import { withBallSpeedRemark } from '../../app/explorer/src/show/scene_source.js';

const eventAt = (name: string, time: number): SceneEvent => ({ name, time, player: null });
const SHOT = eventAt('shot', 0);

// A player who is measured at these times.
const playerAt = (role: string, times: readonly number[]): Player => ({
  id: role.replace(' ', '-'), role, name: null, kickingFoot: null, times,
  joints: times.map(() => []), support: times.map(() => []), verdict: 'rough', why: [],
});

function moveOf(
  players: readonly Player[], events: readonly SceneEvent[], ballTimes: readonly number[] = [],
): SceneModel {
  return {
    name: 'made-up', title: 'Made up', made: { how: '', date: '', byHand: [] },
    video: { address: '/none.mp4', framesPerSecond: 50 },
    players,
    events,
    ball: {
      points: ballTimes.map((time) => ({ time, position: [10 * time, 0, 0] })),
      speedOffFoot: { value: 20, trust: 'good', reason: '', details: [] }, placeTrust: 'good', why: [],
    },
    angles: [], soundShot: 0, remarks: [], gaps: [],
  };
}

// ---- the delivery

test('a pass, a cross and a header are all the delivery to the scorer', () => {
  for (const name of ['pass', 'cross', 'header']) {
    const events = [eventAt(name, -2), SHOT, eventAt('net', 1)];
    assert.equal(deliveryOf({ events })?.name, name);
  }
});

test('the delivery is the last one before the shot', () => {
  const events = [eventAt('pass', -5), eventAt('cross', -2), eventAt('trap', -1), SHOT, eventAt('pass', 1)];
  assert.equal(deliveryOf({ events })?.time, -2);
  assert.equal(deliveryOf({ events: [SHOT, eventAt('pass', 1)] }), undefined);
});

test('the tiles are named after the delivery, and there without one', () => {
  assert.deepEqual(deliveryTitles({ events: [eventAt('header', -1), SHOT] }), {
    speed: 'Header speed', length: 'Header length',
  });
  assert.deepEqual(deliveryTitles({ events: [SHOT] }), { speed: 'Pass speed', length: 'Pass length' });
});

test('a header is measured like a pass; without a delivery there is a reason in place of a number', () => {
  const times = [-1, -0.75, -0.5, -0.25, 0];
  const { passSpeed, passLength } = passNumbers(moveOf([], [eventAt('header', -1), SHOT], times));
  assert.equal(passSpeed.value, 10);
  assert.equal(passLength.value, 10);
  const none = passNumbers(moveOf([], [SHOT], times));
  assert.equal(none.passSpeed.value, null);
  assert.equal(none.passSpeed.reason, 'no pass in this scene');
});

test('only a header does not come from a foot', () => {
  assert.equal(isByFoot(eventAt('header', -1)), false);
  assert.equal(isByFoot(eventAt('cross', -1)), true);
});

// ---- the end of a move

test('a move ends when the first of those who are there to the end is gone', () => {
  const players = [
    playerAt('passer', [-3, -1]), playerAt('scorer', [-3, 1.67]), playerAt('keeper', [-3, 1.7]),
  ];
  assert.equal(endOfMove({ players, events: [SHOT] }), 1.67);
});

test('one who left during the move does not end it', () => {
  const players = [playerAt('defender 1', [-3, 0.02]), playerAt('scorer', [-3, 2]), playerAt('keeper', [-3, 2.2])];
  assert.equal(endOfMove({ players, events: [SHOT] }), 2);
});

test('a move never ends before its last event, and has no end without players', () => {
  const players = [playerAt('scorer', [-3, 1]), playerAt('keeper', [-3, 1.5])];
  assert.equal(endOfMove({ players, events: [SHOT, eventAt('net', 1.2)] }), 1.2);
  assert.equal(endOfMove({ players: [playerAt('scorer', [])], events: [SHOT] }), null);
});

test('without its loose ends, all that is measured of a move ends together', () => {
  const model = moveOf(
    [playerAt('scorer', [0, 1, 1.5]), playerAt('keeper', [0, 1, 1.5, 2])], [SHOT], [0, 1, 1.5, 2, 3],
  );
  const played = withoutLooseEnds(model);
  assert.deepEqual(measuredSpan(played), { start: 0, end: 1.5 });
  assert.equal(played.players[1].joints.length, 3);
  assert.equal(played.players[1].support?.length, 3);
});

test('a single kick is left as it is', () => {
  const kick = moveOf([playerAt('kicker', [0, 1])], [SHOT], [0, 1, 2]);
  assert.equal(withoutLooseEnds(kick), kick);
});

// ---- the names on the chart

const LETTER = 10; // pixels
const rowOf = (pixelsPerSecond: number) => ({
  width: 1000, height: 20, closest: 30,
  placeOf: (time: number) => 500 + time * pixelsPerSecond,
  widthOf: (name: string) => name.length * LETTER,
});
const namesIn = (events: readonly SceneEvent[], pixelsPerSecond: number) => (
  nameEvents(events, rowOf(pixelsPerSecond)).map(({ name }) => name)
);

test('every event has a name of its own where there is room, whatever it is called', () => {
  const events = [eventAt('header', -2), SHOT, eventAt('keeper', 1), eventAt('something new', 2)];
  assert.deepEqual(namesIn(events, 200), ['header', 'shot', 'keeper', 'something new']);
});

test('events without room for a name each share one, and none is left out', () => {
  const events = [
    eventAt('pass', -4), SHOT, eventAt('bounce', 0.3), eventAt('net', 1.2), eventAt('goal line', 0.9),
    eventAt('post', 0.92),
  ];
  const named = nameEvents(events, rowOf(100));
  assert.equal(named.flatMap((group) => group.events).length, events.length);
  assert.equal(named.at(-1)?.name.endsWith('goal line, post, net'), true);
  named.slice(1).forEach(({ box }, index) => assert.equal(box.left >= named[index].box.right, true));
});

test('the goal line is called the line after another event', () => {
  assert.deepEqual(namesIn([eventAt('post', 1), eventAt('goal line', 1.01)], 100), ['post, line']);
  assert.deepEqual(namesIn([], 100), []);
});

// ---- the players, the ball speed and the opening

test('the table has the scorer first in every scene', () => {
  const roles = ['passer', 'referee', 'defender 1', 'scorer', 'teammate 1', 'keeper', 'defender 2'];
  assert.deepEqual(inRowOrder(roles.map((role) => playerAt(role, []))).map(({ role }) => role), [
    'scorer', 'passer', 'keeper', 'teammate 1', 'defender 1', 'defender 2', 'referee',
  ]);
});

test('a checked ball speed says what the check was; one that is not checked does not', () => {
  const players = [playerAt('scorer', [0, 1]), playerAt('keeper', [0, 1])];
  const model = moveOf(players, [SHOT], [0]);
  assert.equal(withBallSpeedRemark(model).remarks.length, 1);
  const unchecked = { ...model, ball: null };
  assert.equal(withBallSpeedRemark(unchecked).remarks.length, 0);
});

test('without an address the page opens the first example the server has', () => {
  const nothing = { scene: '', run: '' };
  const [first, second] = EXAMPLES.map(({ scene }) => scene);
  assert.deepEqual(whatToOpen(nothing, EXAMPLES, [second, first]), { scene: first });
  assert.deepEqual(whatToOpen(nothing, EXAMPLES, [second]), { scene: second });
});

test('what the address asks for is opened, and a scene wins over a run', () => {
  assert.deepEqual(whatToOpen({ scene: '', run: 'some-run' }, EXAMPLES, []), { run: 'some-run' });
  assert.deepEqual(whatToOpen({ scene: 'some-scene', run: 'some-run' }, EXAMPLES, []), { scene: 'some-scene' });
});
