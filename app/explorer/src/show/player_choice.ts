// The player whose own curves the chart shows: chosen by a click on him in the picture, on his name
// there or on his row in the panel, and let go by a second click or the button on the chart.
import { byId, markPressed } from './page_parts.js';
import { nameOf } from './scene_model.js';
import type { Player } from './scene_model.js';
import { changeSetting, setting } from './settings.js';

export class PlayerChoice {
  // called with the id of the player whose row the pointer is on, or ''
  onHover: (id: string) => void = () => {};
  current = ''; // the id of the player who is chosen
  readonly players: readonly Player[];
  readonly onChange: (id: string) => void;

  // `onChange` is called with the player's id, or '' for the whole move.
  constructor({ players, onChange }: {
    players: readonly Player[]; onChange: (id: string) => void;
  }) {
    this.players = players;
    this.onChange = onChange;
    for (const row of this.#rows()) {
      const { player = '' } = row.dataset;
      row.onclick = () => this.pick(player);
      row.onpointerenter = () => this.onHover(player);
      row.onpointerleave = () => this.onHover('');
    }
    byId('story-back').onclick = () => this.pick('');
    this.#choose(players.some(({ id }) => id === setting('player')) ? setting('player') : '');
  }

  #rows() {
    return byId('players').querySelectorAll<HTMLElement>('[data-player]');
  }

  // Chooses a player, or lets him go if it is the one chosen already.
  pick(id: string): void {
    this.#choose(id === this.current ? '' : id);
  }

  #choose(id: string): void {
    this.current = id;
    changeSetting('player', id);
    byId('story-back').hidden = !id;
    byId('story-hint').hidden = Boolean(id) || this.players.length < 2;
    for (const row of this.#rows()) markPressed(row, row.dataset.player === id);
    this.onChange(id);
  }

  // Returns the name of the chosen player, or ''.
  get name(): string {
    const player = this.players.find(({ id }) => id === this.current);
    return player ? nameOf(player) : '';
  }
}
