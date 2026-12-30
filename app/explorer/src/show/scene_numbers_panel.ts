// The part of the panel only a whole move has: the pass, and who is in the scene.
import type { SceneNumbers } from './kick_numbers.js';
import { TRUST_LABEL, speedTile, tile, trustChip } from './number_tile.js';
import { element } from './page_parts.js';
import { hasMotion, nameOf } from './scene_model.js';
import type { Player, SceneModel } from './scene_model.js';
import { coloursOf } from './scene_world.js';
import { speedWithUnit } from './speed_text.js';
import type { Runner } from './speeds.js';
import { isClassic } from './theme.js';
import { present } from './type_helpers.js';
import { TRUST, plainReasons, trustOf } from './verdict_words.js';
import type { Trust } from './verdict_words.js';

// Returns the tiles of the pass, none where the scene has no pass.
export function passTiles(
  model: SceneModel, { passSpeed, passLength }: SceneNumbers,
): HTMLElement[] {
  if (!model.events.some((event) => event.name === 'pass')) return [];
  return [
    speedTile({ name: 'Pass speed', number: passSpeed, remark: 'average' }),
    tile({ name: 'Pass length', number: passLength, digits: 0, unit: 'm' }),
  ];
}

// Returns a player's top speed and the way he ran while he was measured, or nothing.
function runTexts(runner: Runner | undefined): HTMLElement[] {
  if (!runner?.top) return [];
  return [
    element('span', { className: 'top', textContent: speedWithUnit(runner.top.value) }),
    element('span', { className: 'way', textContent: `${runner.metres.toFixed(0)} m` }),
  ];
}

// Returns how far the chain trusts the 3D of a player.
const trustOfPlayer = (player: Player): Trust => (
  hasMotion(player) ? trustOf(player.verdict) : TRUST.missing
);

// Returns the verdicts on the players' 3D, each with its players, the most common one first.
const verdictsOf = (players: readonly Player[]) => [...Map.groupBy(players, trustOfPlayer)]
  .sort((first, second) => second[1].length - first[1].length);

// Returns the line over the table with the usual verdict on the players' 3D.
function verdictLine(players: readonly Player[]): HTMLElement {
  const [[usual]] = verdictsOf(players);
  const textContent = `3D positions: ${TRUST_LABEL[usual]}`;
  return element('div', { className: 'player-verdict', textContent });
}

// Returns the sentence with every verdict on the players' 3D, and whose differs from the usual one.
export function verdictText(players: readonly Player[]): string {
  const [[usual], ...others] = verdictsOf(players);
  const exceptions = others.map(([trust, some]) => (
    `; of ${some.map(nameOf).join(', ')}: ${TRUST_LABEL[trust]}`
  ));
  return `3D positions: ${TRUST_LABEL[usual]}${exceptions.join('')}.`;
}

// Returns the row of one player: his colour, his name or role, how he ran; the classic look has the
// verdict on his 3D as well.
function playerRow(player: Player, colour: string, runner: Runner | undefined): HTMLElement {
  const swatch = element('i');
  swatch.style.background = colour;
  const row = element(
    'button',
    { type: 'button', className: 'player', title: plainReasons(player.why) },
    swatch, element('span', { className: 'who', textContent: nameOf(player) }),
    ...runTexts(runner), ...(isClassic ? [trustChip(trustOfPlayer(player))] : []),
  );
  row.dataset.player = player.id;
  return row;
}

// Returns the rows of all players, under a row that says what is in them.
export function playerRows(
  players: readonly Player[], runners: readonly Runner[],
): HTMLElement[] {
  const colours = coloursOf(players);
  const runnerOf = (player: Player) => runners.find((runner) => runner.player === player);
  const heads = ['', 'Player', 'Top speed', 'Ran'];
  const head = element(
    'div', { className: 'player-head' }, ...heads.map((textContent) => element('span', { textContent })),
  );
  const rows = players.map((player) => (
    playerRow(player, present(colours.get(player.id)), runnerOf(player))
  ));
  return [verdictLine(players), head, ...rows];
}
