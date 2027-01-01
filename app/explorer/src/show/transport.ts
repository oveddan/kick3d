// The controls under the stage: play, the timeline, the speed, the switches and the replay angles.
import { showPanel } from './look_switch.js';
import { areNumbersShown } from './numbers_shown.js';
import { playersWithEyes } from './eye_view.js';
import { byId, element, markPressed, secondsText } from './page_parts.js';
import type { SwitchButtonName } from './page_parts.js';
import type { ReplayClock } from './replay_clock.js';
import { nameOf } from './scene_model.js';
import type { SceneEvent, ShownAngle, Span } from './scene_model.js';
import type { DisplayChoice } from './scene_world.js';
import { changeSetting, setting } from './settings.js';
import type { StageView } from './stage_view.js';
import { isClassic } from './theme.js';
import { entriesOf } from './type_helpers.js';
import type { ViewName, ViewSwitch } from './view_switch.js';

// What a switch can turn on and off on the stage.
type StageChoice = 'showsPose' | 'showsLabels' | 'showsNames' | 'showsLines' | 'isCloseUp' | 'isBlending'
  | 'showsFootprint';

const RATES = [
  { rate: 1, name: '1\u00d7' }, { rate: 0.5, name: '\u00bd' },
  { rate: 0.25, name: '\u00bc' }, { rate: 0.1, name: '\u2152' },
];
const TIME_DIGITS = 3; // of the seconds in the address: finer than a frame
const ON_AND_OFF = { on: 'on', off: 'off' }; // the values of a switch in the address
const UNSEEN_VALUES = { on: 'faint', off: 'full' }; // and of the one that has words of its own
const RATE_ON_VIDEO = 1; // real speed, so that the sound is as it was

// Returns the place of a time on the timeline, in per cent.
function percentOf(axis: Span, time: number): number {
  const share = (time - axis.start) / (axis.end - axis.start);
  return 100 * Math.min(1, Math.max(0, share));
}

// Returns on which side of its time a mark's name goes, so that close neighbours do not overlap.
function sideOfMark(axis: Span, marks: readonly SceneEvent[], index: number): string {
  const CLOSE_PER_CENT = 4;
  // at either end there is no neighbour
  const isClose = (first: SceneEvent | undefined, second: SceneEvent | undefined) => first && second
    && percentOf(axis, second.time) - percentOf(axis, first.time) < CLOSE_PER_CENT;
  if (isClose(marks[index - 1], marks[index])) return 'after';
  return isClose(marks[index], marks[index + 1]) ? 'before' : '';
}

// Returns a bar on the timeline between two times.
function bar(axis: Span, className: string, { start, end }: Span): HTMLElement {
  const created = element('i', { className });
  created.style.left = `${percentOf(axis, start)}%`;
  created.style.right = `${100 - percentOf(axis, end)}%`;
  return created;
}

export class Transport {
  #openingRate: number | null = Number(setting('speed')); // null once it was used
  readonly clock: ReplayClock;
  readonly view: StageView;
  readonly views: ViewSwitch;

  // `views` is the switch between the three views, `view` the stage.
  constructor({ clock, view, views, marks }: {
    clock: ReplayClock; view: StageView; views: ViewSwitch; marks: readonly SceneEvent[];
  }) {
    this.clock = clock;
    this.view = view;
    this.views = views;
    this.#fillTimeline(marks);
    this.#fillRates();
    byId('play').onclick = () => this.togglePlay();
    const slider = byId('timeline');
    slider.oninput = () => this.seek(Number(slider.value));
    byId('fly').onclick = () => this.toggleFreeView();
    this.#fillViewpoints();
    this.#wireEyes();
    this.#wireSwitches();
    addEventListener('keydown', (event) => this.#onKey(event));
  }

  // ---- what the controls do

  togglePlay(): void {
    if (this.clock.isPlaying) this.clock.pause();
    else this.clock.play();
  }

  seek(time: number): void {
    if (this.clock.isPlaying) this.clock.pause();
    this.clock.seek(time);
  }

  toggleFreeView(): void {
    this.views.show(this.views.current === '3d' ? 'single' : '3d');
  }

  // Goes one frame back or on.
  #step(frames: number): void {
    this.seek(this.clock.time + (frames * this.clock.angle.replaySpeed) / this.clock.framesPerSecond);
  }

  #onKey(event: KeyboardEvent): void {
    const isInMenu = event.target instanceof Element && event.target.matches('select');
    if (isInMenu || event.metaKey || event.ctrlKey) return;
    const actions: Readonly<Partial<Record<string, () => void>>> = {
      ' ': () => this.togglePlay(),
      ArrowLeft: () => this.#step(-1),
      ArrowRight: () => this.#step(1),
      f: () => this.toggleFreeView(),
      t: () => this.views.show(this.views.current === 'tiles' ? 'single' : 'tiles'),
    };
    const angle = this.#angleOfKey(event.key);
    const action = actions[event.key] ?? (angle && (() => this.views.pick(angle)));
    if (!action) return;
    event.preventDefault();
    action();
  }

  // Returns the angle that a number key stands for, or undefined.
  #angleOfKey(key: string): ShownAngle | undefined {
    return this.clock.angles[Number(key) - 1];
  }

  // ---- filling them

  // Puts the stretches on the timeline, and the marks with their names above it.
  #fillTimeline(marks: readonly SceneEvent[]): void {
    const { axis } = this.clock;
    const slider = byId('timeline');
    Object.assign(slider, { min: axis.start, max: axis.end, step: 0.001 });
    byId('marks').replaceChildren(...marks.map(({ time, name }, index) => {
      const button = element('button', {
        type: 'button',
        textContent: name,
        className: sideOfMark(axis, marks, index),
        onclick: () => this.seek(time),
      });
      button.style.left = `${percentOf(axis, time)}%`;
      return button;
    }));
  }

  // Shows which stretch the shot on screen covers, and where in it there is 3D.
  showCoverage(): void {
    const { axis, angle } = this.clock;
    const bars = [bar(axis, 'shot', this.clock.footageOf(angle))];
    const { span } = this.view.world;
    if (span) bars.push(bar(axis, 'motion', span));
    byId('coverage').replaceChildren(...bars);
  }

  #fillRates(): void {
    byId('rates').replaceChildren(...RATES.map(({ rate, name }) => element('button', {
      type: 'button', textContent: name, value: String(rate), onclick: () => this.#setRate(rate),
    })));
  }

  #setRate(rate: number): void {
    changeSetting('speed', rate);
    this.clock.setRate(rate);
    for (const button of byId('rates').querySelectorAll('button')) {
      markPressed(button, Number(button.value) === rate);
    }
  }

  #fillViewpoints(): void {
    const buttons = this.view.world.viewpoints().map((viewpoint) => element('button', {
      type: 'button',
      textContent: viewpoint.name,
      onclick: () => {
        changeSetting('look', viewpoint.key);
        this.view.flyToFreeView(viewpoint);
      },
    }));
    byId('viewpoints').replaceChildren(...buttons);
  }

  // Ties the choice between the free camera and a player's eyes. It starts at the one who kicks.
  #wireEyes(): void {
    const { model, kicker } = this.view.world;
    const players = playersWithEyes(model);
    const menu = byId('eyes-of');
    menu.replaceChildren(...players.map((player) => new Option(nameOf(player), player.id)));
    menu.value = (players.find(({ id }) => id === kicker?.id) ?? players.at(0))?.id ?? '';
    menu.onchange = () => this.views.lookThrough(menu.value);
    byId('through-eyes').onclick = () => this.views.lookThrough(menu.value);
    byId('free-camera').onclick = () => this.views.lookThrough('');
    this.views.onEyesChange = (playerId) => this.#showEyes(playerId);
    this.#showEyes(this.view.eyesOf);
  }

  // Marks whose eyes the 3D is seen through. The places to look from belong to the free camera.
  #showEyes(playerId: string): void {
    if (playerId) byId('eyes-of').value = playerId;
    markPressed(byId('through-eyes'), playerId !== '');
    markPressed(byId('free-camera'), playerId === '');
    byId('viewpoints').hidden = this.views.current !== '3d' || playerId !== '';
  }

  // Ties each switch to its setting and to what it turns on and off on the stage.
  #wireSwitches(): void {
    const onStage = (property: StageChoice) => (isWanted: boolean) => { this.view[property] = isWanted; };
    const inWorld = (name: DisplayChoice) => (isWanted: boolean) => (
      this.view.world.setDisplay(name, isWanted)
    );
    const switches: Record<Exclude<SwitchButtonName, 'sound'>, (isWanted: boolean) => void> = {
      pose: onStage('showsPose'),
      labels: onStage('showsLabels'),
      numbers: (isWanted) => (
        showPanel(areNumbersShown({ isInClassicLook: isClassic, showsNumbers: isWanted }))
      ),
      names: onStage('showsNames'),
      lines: onStage('showsLines'),
      close: onStage('isCloseUp'),
      blend: onStage('isBlending'),
      footprint: onStage('showsFootprint'),
      face: inWorld('face'),
      smooth: inWorld('smooth'),
      repair: inWorld('repair'),
      show_weak: inWorld('show_weak'),
      unseen: () => {}, // the drawing asks for it (sighting.ts)
    };
    for (const [name, turn] of entriesOf(switches)) {
      const button = byId(`switch-${name}`);
      const values = name === 'unseen' ? UNSEEN_VALUES : ON_AND_OFF;
      const isPressed = () => setting(name) === values.on;
      const apply = () => {
        turn(isPressed());
        markPressed(button, isPressed());
      };
      button.onclick = () => {
        changeSetting(name, isPressed() ? values.off : values.on);
        apply();
      };
      apply();
    }
  }

  // ---- keeping them up to date

  // Fits the controls to a view: the 3D of a kick loops, slowly; a video plays as it was. The first
  // time, the speed is the one in the address.
  fitTo(viewName: ViewName): void {
    const isIn3d = viewName === '3d';
    byId('fly').textContent = isIn3d ? 'Back to the replay' : 'Fly into 3D';
    byId('viewpoints').hidden = !isIn3d || this.view.eyesOf !== '';
    byId('eyes').hidden = !isIn3d || byId('eyes-of').options.length === 0;
    const { span } = this.view.world;
    this.clock.loop = isIn3d && span ? span : this.clock.axis;
    const usualRate = isIn3d ? this.clock.freeRate : RATE_ON_VIDEO;
    const opening = RATES.find(({ rate }) => rate === this.#openingRate);
    this.#setRate(opening?.rate ?? usualRate);
    this.#openingRate = null;
    this.showCoverage();
  }

  // Shows the present moment. To be called for every picture.
  update(): void {
    const { time, isPlaying } = this.clock;
    if (!isPlaying) changeSetting('t', Number(time.toFixed(TIME_DIGITS)));
    byId('timeline').value = String(time);
    byId('now').textContent = secondsText(time);
    byId('play').className = isPlaying ? 'playing' : '';
    byId('play').setAttribute('aria-label', isPlaying ? 'Pause' : 'Play');
  }
}
