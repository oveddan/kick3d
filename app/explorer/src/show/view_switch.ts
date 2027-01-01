// Which of the three views is on: one video, the tiles, or the 3D.
import { markVideoOff } from './angle_strip.js';
import { playersWithEyes } from './eye_view.js';
import { byId, markPressed } from './page_parts.js';
import type { ReplayClock } from './replay_clock.js';
import type { ShownAngle } from './scene_model.js';
import type { Viewpoint } from './scene_world.js';
import { changeSetting, isOn, setting } from './settings.js';
import type { StageState, StageView } from './stage_view.js';
import type { TileWall } from './tile_wall.js';
import type { Transport } from './transport.js';
import { present } from './type_helpers.js';

const VIEWS = ['single', 'tiles', '3d'] as const;
export type ViewName = (typeof VIEWS)[number];

// Returns the view that a text names, or undefined.
const viewNamed = (text: string) => VIEWS.find((name) => name === text);

export class ViewSwitch {
  current: ViewName = 'single';
  onEyesChange: (playerId: string) => void = () => {};
  #fittedTo: ViewName | null = null; // the view the controls were last fitted to
  readonly clock: ReplayClock;
  readonly view: StageView;
  readonly wall: TileWall | null; // null where there are no tiles
  #transport: Transport | null = null; // known from start() on

  constructor({ clock, view, wall }: {
    clock: ReplayClock; view: StageView; wall: TileWall | null;
  }) {
    this.clock = clock;
    this.view = view;
    this.wall = wall;
    for (const button of byId('views').querySelectorAll('button')) {
      button.onclick = () => this.show(present(viewNamed(button.value)));
      button.hidden = button.value === 'tiles' && !wall;
    }
  }

  // Ties the switch to the controls and opens the view the address asks for.
  start(transport: Transport): void {
    this.#transport = transport;
    this.view.onStateChange = (state) => this.#onStage(state);
    this.view.onVideoChange = (showsVideo) => this.#onVideo(showsVideo);
    const isVideoWanted = isOn('video');
    const asked = viewNamed(setting('view')) ?? 'single';
    if (asked === '3d') {
      this.view.showAtOnce(this.#lookAskedFor());
      this.lookThrough(setting('eyes'));
    }
    else if (asked === 'tiles' && this.wall) this.#openTiles(this.wall);
    else this.#settle('single');
    this.view.showVideo(isVideoWanted || this.current !== 'single');
  }

  // Returns the place to look from that the address asks for, or undefined.
  #lookAskedFor(): Viewpoint | undefined {
    return this.view.world.viewpoints().find((viewpoint) => viewpoint.key === setting('look'));
  }

  // Goes to a view; from the tiles, the main shot is where a flight starts.
  show(name: ViewName): void {
    if (this.view.state === 'flight') return;
    if (name === this.current) {
      if (name === 'single') this.view.bringVideoBack();
      return;
    }
    if (name === 'tiles') {
      if (!this.wall) return;
      this.view.cutToAngle();
      this.#openTiles(this.wall);
      return;
    }
    this.wall?.close();
    if (name === '3d') this.view.flyToFreeView();
    else if (this.current === '3d') this.view.flyToAngle(this.clock.angle);
    else this.#settle('single');
  }

  // Shows a shot as the main one; the one on screen already loses its video, or gets it back.
  pick(angle: ShownAngle): void {
    if (this.current !== 'tiles') {
      if (this.view.isAt(angle)) this.view.toggleVideo();
      else this.view.flyToAngle(angle);
      return;
    }
    this.clock.showAngle(angle, this.clock.time);
    this.show('single');
  }

  // Looks at the 3D through a player's eyes, or with '' from the free camera, where that was left.
  lookThrough(playerId: string): void {
    const isThere = playersWithEyes(this.view.world.model).some(({ id }) => id === playerId);
    this.view.eyesOf = isThere ? playerId : '';
    changeSetting('eyes', this.view.eyesOf);
    this.onEyesChange(this.view.eyesOf);
  }

  #openTiles(wall: TileWall): void {
    wall.open();
    this.#settle('tiles');
  }

  // Follows the stage: it takes off, and lands in the 3D or at a shot.
  #onStage(state: StageState): void {
    byId('fly').disabled = state === 'flight';
    if (state === 'flight') this.#mark('single');
    else this.#settle(state === 'free' ? '3d' : 'single');
  }

  // Notes whether the angle on screen shows its video.
  #onVideo(showsVideo: boolean): void {
    changeSetting('video', showsVideo ? 'on' : 'off');
    markVideoOff(showsVideo ? null : this.clock.angle);
  }

  // Fits the page to a view it has arrived at. From one angle to another, the speed stays as it is.
  #settle(name: ViewName): void {
    this.#mark(name);
    changeSetting('view', name);
    if (name !== '3d') {
      changeSetting('look', '');
      this.lookThrough('');
    }
    if (name !== this.#fittedTo) present(this.#transport).fitTo(name);
    this.#fittedTo = name;
  }

  #mark(name: ViewName): void {
    this.current = name;
    document.body.dataset.view = name;
    for (const button of byId('views').querySelectorAll('button')) {
      markPressed(button, button.value === name);
    }
  }
}
