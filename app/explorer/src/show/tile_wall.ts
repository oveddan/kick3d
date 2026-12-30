// The tiles: every usable shot of the run side by side, all at the same moment of the kick.
import { PICTURE_HEIGHT, PICTURE_WIDTH } from './camera_math.js';
import { byId, element, markPressed } from './page_parts.js';
import type { ReplayClock } from './replay_clock.js';
import type { ShownAngle } from './scene_model.js';
import type { SceneWorld } from './scene_world.js';
import { changeSetting, setting } from './settings.js';
import { ShotTile } from './shot_tile.js';
import type { TileLook } from './shot_tile.js';
import { SmoothnessCheck } from './smoothness_check.js';
import { isClassic } from './theme.js';

const GAP = 10; // pixels between two tiles, as in show.css
const LONGEST_PAUSE = 500; // milliseconds between two drawings: longer, the page was not in view
const STEPPING_REMARK = 'This computer cannot play so many videos at once: the main shot plays, the '
  + 'others show a few pictures a second.';

export class TileWall {
  #tiles: ShotTile[] = [];
  #lastDraw = 0;
  readonly clock: ReplayClock;
  readonly world: SceneWorld;
  readonly videoAddress: string;
  readonly onPick: (angle: ShownAngle) => void;
  readonly angles: readonly ShownAngle[]; // the usable ones
  keys: readonly string[]; // of the angles that are shown
  readonly check = new SmoothnessCheck();

  constructor({ clock, world, videoAddress, onPick }: {
    clock: ReplayClock;
    world: SceneWorld;
    videoAddress: string;
    onPick: (angle: ShownAngle) => void;
  }) {
    this.clock = clock;
    this.world = world;
    this.videoAddress = videoAddress;
    this.onPick = onPick;
    const angles = clock.angles.filter((angle) => angle.isUsable);
    // their names count in the clock's order; the classic look has the shots' own numbers
    if (isClassic) angles.sort((first, second) => first.shot - second.shot);
    this.angles = angles;
    this.keys = this.#keysFromSettings();
    changeSetting('shots', this.keys.join(','));
    new ResizeObserver(() => this.#layOut()).observe(byId('tile-room'));
  }

  // Returns the shots asked for in the address that are usable; all of them where none is.
  #keysFromSettings(): readonly string[] {
    const all = this.angles.map((angle) => angle.key);
    const asked = setting('shots').split(',').filter((key) => all.includes(key));
    return asked.length ? asked : all;
  }

  open(): void {
    byId('wall').hidden = false;
    this.#lastDraw = performance.now();
    this.#fillChoices();
    this.#fillTiles();
  }

  close(): void {
    this.#tiles.forEach((tile) => tile.close());
    this.#tiles = [];
    byId('wall').hidden = true;
  }

  // Fills the row of switches, one for each usable shot.
  #fillChoices(): void {
    byId('tile-choices').replaceChildren(...this.angles.map((angle) => {
      const button = element('button', {
        type: 'button', textContent: angle.name, onclick: () => this.#toggle(angle.key),
      });
      markPressed(button, this.keys.includes(angle.key));
      return button;
    }));
  }

  // Shows or hides one shot; the last one stays.
  #toggle(key: string): void {
    const isShown = this.keys.includes(key);
    if (isShown && this.keys.length === 1) return;
    this.keys = this.angles.map((angle) => angle.key)
      .filter((other) => (other === key ? !isShown : this.keys.includes(other)));
    changeSetting('shots', this.keys.join(','));
    this.#fillChoices();
    this.#fillTiles();
  }

  // Makes the tiles that are missing, drops those no longer wanted, and puts them in order.
  #fillTiles(): void {
    const { clock, world, videoAddress, onPick } = this;
    const existing = new Map(this.#tiles.map((tile) => [tile.angle.key, tile]));
    const wanted = this.angles.filter((angle) => this.keys.includes(angle.key));
    this.#tiles = wanted.map((angle) => (
      existing.get(angle.key) ?? new ShotTile({ angle, clock, world, videoAddress, onPick })
    ));
    existing.forEach((tile, key) => {
      if (!this.keys.includes(key)) tile.close();
    });
    byId('tile-room').replaceChildren(...this.#tiles.map((tile) => tile.element));
    this.check.restart();
    this.#layOut();
  }

  // Finds the number of columns that makes the tiles largest.
  #layOut(): void {
    const room = byId('tile-room');
    const count = this.#tiles.length;
    if (!count) return;
    const shape = PICTURE_WIDTH / PICTURE_HEIGHT;
    const widths = this.#tiles.map((_, index) => {
      const columns = index + 1;
      const rows = Math.ceil(count / columns);
      const widthByColumns = (room.clientWidth - GAP * (columns - 1)) / columns;
      const heightByRows = (room.clientHeight - GAP * (rows - 1)) / rows;
      return Math.floor(Math.min(widthByColumns, heightByRows * shape));
    });
    const width = Math.max(...widths);
    room.style.gridTemplateColumns = `repeat(${widths.indexOf(width) + 1}, ${width}px)`;
  }

  // Draws all tiles. To be called for every picture.
  draw(look: TileLook): void {
    const now = performance.now();
    const elapsed = now - this.#lastDraw;
    this.#lastDraw = now;
    if (elapsed > LONGEST_PAUSE) this.check.restart();
    const { isStuttering } = this.check;
    this.#tiles.forEach((tile) => tile.update({ look, elapsed, isStepping: isStuttering }));
    if (!isStuttering) this.check.update(this.#tiles, this.clock);
    byId('tile-remark').textContent = isStuttering ? STEPPING_REMARK : '';
  }
}
