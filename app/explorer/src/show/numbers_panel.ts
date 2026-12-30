// The panel with the numbers of a scene.
import { MILLISECONDS } from './constants.js';
import type { SceneNumbers } from './kick_numbers.js';
import { speedTile, tile } from './number_tile.js';
import { byId } from './page_parts.js';
import { isWholeMove, kickerOf, strikeOf } from './scene_model.js';
import type { SceneModel } from './scene_model.js';
import { deliveryTiles, playerRows, verdictText } from './scene_numbers_panel.js';
import type { Runner } from './speeds.js';
import { isClassic } from './theme.js';
import { plainReasons } from './verdict_words.js';

// Returns the names of the two large tiles.
const namesOfSpeeds = () => (
  isClassic ? { ball: 'Ball speed', foot: 'Foot speed' } : { ball: 'Ball off the shot', foot: 'Foot, peak' }
);

// Returns the two large tiles: the ball and the foot.
function speedTiles(numbers: SceneNumbers): HTMLElement[] {
  const { ballSpeed, footPeak } = numbers;
  const names = namesOfSpeeds();
  return [
    speedTile({
      name: names.ball, number: ballSpeed, remark: ballSpeed.isAlongPath ? 'along its path' : '',
      isLarge: true,
    }),
    speedTile({
      name: names.foot, number: footPeak, remark: isClassic ? 'at its peak' : '', isLarge: true,
    }),
  ];
}

// Returns the small tiles.
function smallTiles(numbers: SceneNumbers): HTMLElement[] {
  return [
    speedTile({
      name: isClassic ? 'At contact' : 'Foot at contact', number: numbers.footAtContact,
    }),
    tile({
      name: isClassic ? 'Ball / foot' : 'Ball / peak foot', number: numbers.ratio, digits: 1, unit: 'times',
    }),
    tile({ name: 'To goal line', number: numbers.goalLineDistance, digits: 1, unit: 'm' }),
    tile({ name: 'Ball height', number: numbers.contactHeight, digits: 2, unit: 'm' }),
    tile({ name: 'Knee angle', number: numbers.kneeAngle, digits: 0, unit: '\u00b0' }),
    tile({
      name: 'Swing time', number: numbers.swingTime, digits: 0, unit: 'ms',
      scale: MILLISECONDS,
    }),
  ];
}

// Returns how the foot speed was smoothed and what the chain says of the 3D.
function noteText(model: SceneModel): string {
  const positions = isWholeMove(model) ? [verdictText(model.players)] : [];
  const start = [...model.remarks, ...positions].map((remark) => `${remark} `).join('');
  const strike = strikeOf(model);
  const { why = [], verdict } = kickerOf(model) ?? {};
  if (!strike) return `${start}No 3D of the kick: ${plainReasons(why) || 'the leg was not measured'}.`;
  const { times } = strike;
  const span = Math.round((times[2] - times[0]) * MILLISECONDS);
  const viewCount = model.angles.filter((angle) => angle.isInMotion).length;
  const reasons = why.length ? `: ${plainReasons(why)}` : '';
  return `${start}Foot speed is the ankle\u2019s, lightly smoothed over ${span} ms, `
    + `from the poses before they are smoothed and repaired for display. `
    + `3D from ${viewCount} angles, ${verdict ? `verdict ${verdict}` : 'not checked'}${reasons}.`;
}

// Fills the panel with the numbers of a scene; `runners` are the players' speeds, from speeds.ts.
export function showNumbers(
  model: SceneModel, numbers: SceneNumbers, runners: readonly Runner[],
): void {
  const isMove = isWholeMove(model);
  byId('speeds').replaceChildren(...speedTiles(numbers));
  byId('tiles').replaceChildren(...(isMove ? deliveryTiles(model, numbers) : smallTiles(numbers)));
  byId('players').replaceChildren(...(isMove ? playerRows(model.players, runners) : []));
  byId('note').textContent = noteText(model);
  byId('note').title = (kickerOf(model)?.why ?? []).join('\n');
  byId('chart-title').hidden = !numbers.curves;
}
