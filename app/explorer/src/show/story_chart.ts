// The chart over the whole clip, which is also its timeline: speeds over time, the scene's events, and
// a line that goes with the playback. Dragging along it moves the time. Where it is given little
// height, it is a strip with the events and that line. The names and values stay where they are: the
// line goes by behind the letters of a name, and behind the whole plate of a value.
//
// The 3D of a single kick is a small part of the clip. The chart is then of the kick alone, and under it
// lies a thin line with the whole clip, on which the kick's part is marked, exactly under the chart.
import { readingAt } from './kick_numbers.js';
import { LabelPlaces, closerPoints } from './label_places.js';
import type { LabelBox } from './label_places.js';
import { byId, element } from './page_parts.js';
import type { SceneEvent, Span } from './scene_model.js';
import type { Pixel } from './space.js';
import { CLIP_LEVELS, SPEED_UNIT_WORDS, speedWithUnit } from './speed_text.js';
import type { Curve } from './speeds.js';
import type { Callout, Story, StoryCurve } from './story.js';
import { timeScale } from './time_scale.js';
import type { TimeScale } from './time_scale.js';
import { present } from './type_helpers.js';

const LOWEST_TOP = 12; // m/s the chart reaches at the least
const HEADROOM = 1.12; // times the highest value: how far up the chart goes
const EDGE_REMS = { left: 2, right: 0.9, top: 1.45, bottom: 1.2 };
const BAR_REMS = 0.55; // the room for the line with the whole clip, under a kick
const ROW_HEIGHT = 1.35; // of the events' row, in sizes of their names
const NAME_ROOM_REMS = 0.9; // beside the name of an event, both sides together
const GROUP_REMS = 2.6; // events nearer to one another than this share one name
const LONGEST_JOIN = 0.25; // seconds between two parts of a curve that a faint line joins
const STRIP_REMS = 5; // lower than this, there is no room for curves
const EVENT_REMS = 1; // the size of the events' names
const CALLOUT_REMS = 1.1; // and of the values at the peaks; both as in show.css
const TICK_PIXELS = 90; // the least between two times on the axis
const TICK_STEPS = [0.1, 0.2, 0.5, 1, 2]; // seconds
// The most important events come first. The lesser ones are named where there is room beside them, and all
// others where no name has to change sides for it.
const MAIN_EVENTS = ['shot', 'goal line', 'pass', 'cross', 'trap', 'net', 'post'];
const LESSER_EVENTS = ['first touch', 'bounce'];
// after another event under the same name
const SHORT_NAMES: Readonly<Partial<Record<string, string>>> = { 'goal line': 'line' };

const NO_ROOM: LabelBox = { left: 0, right: 0, top: 0, bottom: 0 }; // for texts that are only measured

// Where everything is on the chart, in its pixels.
interface ChartScale extends TimeScale {
  readonly width: number;
  readonly height: number;
  readonly rem: number;
  readonly isStrip: boolean; // too low for curves
  readonly left: number; // the box of the curves
  readonly right: number;
  readonly top: number;
  readonly bottom: number;
  readonly topSpeed: number;
  readonly axis: Span;
  readonly barHeight: number;
  readonly y: (speed: number) => number;
}

// Events that follow each other closely, under one name.
interface EventGroup {
  readonly events: readonly SceneEvent[];
  readonly name: string;
  readonly place: number; // of the first one's line
  readonly width: number; // of the name with its room
}

// Where the names of the events go, and how many of them touch another name or cover its line.
interface NameSides {
  readonly cost: number;
  readonly boxes: readonly LabelBox[];
  readonly touching: number;
}

// The parts of a drawing that go under the playhead, and over it.
interface Layers {
  readonly under: string;
  readonly over: string;
}

// A curve in the legend.
interface Reading {
  readonly curve: StoryCurve;
  readonly sureValues: Curve['values'];
  readonly text: HTMLElement;
}

const escaped = (text: string) => text.replace(/[&<>"]/g, (sign) => `&#${sign.charCodeAt(0)};`);
const timeText = (time: number, digits: number) => time.toFixed(digits).replace('-', '\u2212');

export class StoryChart {
  #story: Story | null = null;
  #scale: ChartScale | null = null;
  #named: readonly EventGroup[] = []; // the events that have a name on the chart
  #readings: readonly Reading[] = [];
  readonly axis: Span;
  readonly events: readonly SceneEvent[];
  readonly onScrub: (time: number) => void;
  readonly svg = byId('story-chart');
  now: SVGElement | null = null; // the line that goes with the playback
  dots: readonly SVGElement[] = []; // one on every curve

  // `axis` are the seconds of the clip, `events` the scene's; `onScrub` is called with a time.
  constructor({ axis, events, onScrub }: {
    axis: Span; events: readonly SceneEvent[]; onScrub: (time: number) => void;
  }) {
    this.axis = axis;
    this.events = events;
    this.onScrub = onScrub;
    this.svg.setAttribute('aria-label', `Speeds over the whole clip, in ${SPEED_UNIT_WORDS}`);
    new ResizeObserver(() => this.#draw()).observe(this.svg);
    this.#listenForScrubbing();
  }

  // The scale of the last drawing; everything on the chart is placed by it.
  get #drawnScale(): ChartScale {
    return present(this.#scale);
  }

  // Shows a story of story.ts; without one, only the events.
  show(story: Story | null): void {
    this.#story = story ?? { title: '', focus: this.axis, curves: [], callouts: [], note: '' };
    byId('story-title').textContent = story?.title ?? 'No 3D of this kick, so no speeds';
    byId('story-note').textContent = story?.note ?? '';
    this.#fillLegend(this.#story);
    this.#draw();
  }

  #fillLegend(story: Story): void {
    this.#readings = story.curves.map((curve) => ({
      curve,
      sureValues: curve.values.map((value, index) => (curve.doubts[index] ? null : value)),
      text: element('b'),
    }));
    byId('story-legend').replaceChildren(...this.#readings.map(({ curve, sureValues, text }) => {
      const swatch = element('i', { className: classOf(curve) });
      swatch.style.borderColor = curve.colour;
      const isAllDoubt = sureValues.every((value) => value === null);
      return element('span', {}, swatch, curve.name, isAllDoubt ? ' not reliable' : text);
    }));
  }

  // ---- scales

  // Returns the places of times and speeds in the chart's pixels.
  #scaleFor({ focus, curves, callouts }: Story): ChartScale {
    const { clientWidth: width, clientHeight: height } = this.svg;
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
    const isStrip = height < STRIP_REMS * rem;
    const [left, right] = [EDGE_REMS.left * rem, width - EDGE_REMS.right * rem];
    const { axis } = this;
    const times = timeScale({ axis, focus, left, right });
    const barHeight = times.focus && !isStrip ? BAR_REMS * rem : 0;
    const top = EDGE_REMS.top * rem;
    const bottom = height - (isStrip ? 0 : EDGE_REMS.bottom * rem + barHeight);
    const known = curves.flatMap((curve) => (
      curve.values.filter((value, index): value is number => value !== null && !curve.doubts[index])
    ));
    const named = callouts.map(({ value, give }) => value + (give ?? 0));
    const topSpeed = Math.max(LOWEST_TOP, ...known, ...named) * HEADROOM;
    return {
      width, height, rem, isStrip, left, right, top, bottom, topSpeed, axis, barHeight,
      ...times,
      y: (speed) => bottom - Math.min(1, speed / topSpeed) * (bottom - top),
    };
  }

  // ---- drawing

  #draw(): void {
    this.svg.innerHTML = '';
    if (!this.#story || !this.svg.clientHeight) return;
    this.#scale = this.#scaleFor(this.#story);
    const { width, height, isStrip, top } = this.#scale;
    const curves = isStrip ? [] : this.#story.curves;
    this.svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    this.#named = this.#namedEvents();
    const labels = this.#labels(this.#story);
    this.svg.innerHTML = [
      isStrip ? '' : this.#levels() + this.#ticks() + this.#bar(),
      ...curves.map((curve) => this.#curve(curve)),
      this.#eventLines(),
      labels.under,
      `<line class="now" y1="${isStrip ? 0 : top}" y2="${height}"/>`,
      labels.over,
      ...curves.map((curve) => `<circle class="reading" r="5" fill="${curve.colour}"/>`),
    ].join('');
    this.now = this.svg.querySelector<SVGElement>('.now');
    this.dots = [...this.svg.querySelectorAll<SVGElement>('.reading')];
  }

  // Returns the line with the whole clip under the chart of a kick, with the kick's part marked on it. What
  // is before the kick and what is after it have scales of their own.
  #bar(): string {
    const { focus, left, right, height, barHeight } = this.#drawnScale;
    if (!focus) return '';
    const row = height - barHeight / 2;
    const line = (start: number, end: number, name: string) => (
      `<line class="bar ${name}" x1="${start}" x2="${end}" y1="${row}" y2="${row}"/>`
    );
    const caps = [focus.left, focus.right].map((place) => (
      `<line class="bar cap" x1="${place}" x2="${place}" y1="${height - barHeight}" y2="${height}"/>`
    ));
    return [line(left, right, ''), line(focus.left, focus.right, 'kick'), ...caps].join('');
  }

  // Returns the level lines with their speeds.
  #levels(): string {
    const { focus, topSpeed, y, rem } = this.#drawnScale;
    const { left, right } = focus ?? this.#drawnScale;
    const levels = CLIP_LEVELS.filter(({ speed }) => speed < topSpeed);
    return levels.map(({ speed, text }) => (
      `<line class="level" x1="${left}" x2="${right}" y1="${y(speed)}" y2="${y(speed)}"/>`
        + `<text class="axis end" x="${left - rem * 0.4}" y="${y(speed)}" dy=".34em">${text}</text>`
    )).join('');
  }

  // Returns the seconds under the chart; under that of a kick, also those at the ends of the clip.
  #ticks(): string {
    const { axis, focus, pixelsPerSecond, x, height, barHeight, rem } = this.#drawnScale;
    const { start, end } = focus ?? axis;
    const step = TICK_STEPS.find((seconds) => seconds * pixelsPerSecond >= TICK_PIXELS)
      ?? TICK_STEPS[TICK_STEPS.length - 1];
    const digits = step < 1 ? 1 : 0;
    const [first, last] = [Math.ceil(start / step), Math.floor(end / step)];
    const ticks = Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step)
      .map((time) => ({ time, text: timeText(time, digits) + (time === 0 ? ' s' : '') }));
    const ends: [side: string, time: number][] = focus ? [['', axis.start], ['end', axis.end]] : [];
    const row = height - barHeight - rem * 0.25;
    return ticks.map(({ time, text }) => (
      `<text class="axis middle" x="${x(time)}" y="${row}">${text}</text>`
    )).join('') + ends.map(([side, time]) => (
      `<text class="axis ${side}" x="${x(time)}" y="${row}">${timeText(time, 0)} s</text>`
    )).join('');
  }

  // Returns the lines at the events that are named. Of several under one name, only the first line goes
  // up to it.
  #eventLines(): string {
    const { x, bottom, rem } = this.#drawnScale;
    const lineFrom = (top: number) => ({ time }: SceneEvent) => (
      `<line class="event" x1="${x(time)}" x2="${x(time)}" y1="${top}" y2="${bottom}"/>`
    );
    return this.#named.flatMap(({ events: [first, ...others] }) => (
      [lineFrom(rem * 0.2)(first), ...others.map(lineFrom(this.#rowHeight()))]
    )).join('');
  }

  // Returns the height of the row with the events' names, in pixels.
  #rowHeight(): number {
    return EVENT_REMS * ROW_HEIGHT * this.#drawnScale.rem;
  }

  // Returns the events on the axis in groups with one name each: the main ones that follow each other too
  // closely for two names are one group.
  #eventGroups(): SceneEvent[][] {
    const { x, rem, axis } = this.#drawnScale;
    const inside = this.events.filter(({ time }) => time >= axis.start && time <= axis.end)
      .sort((first, second) => first.time - second.time);
    const isMain = ({ name }: SceneEvent) => MAIN_EVENTS.includes(name);
    const groups: SceneEvent[][] = [];
    for (const event of inside.filter(isMain)) {
      const last = groups.at(-1);
      if (last && x(event.time) - x(last[0].time) < GROUP_REMS * rem) last.push(event);
      else groups.push([event]);
    }
    return [...groups, ...inside.filter((event) => !isMain(event)).map((event) => [event])];
  }

  // Returns the groups of events whose names fit in one row, from left to right: the main ones first, to
  // either side of their lines, then the others where there is room.
  #namedEvents(): readonly EventGroup[] {
    const { x } = this.#drawnScale;
    const places = this.#rowPlaces();
    const ranking = [...MAIN_EVENTS, ...LESSER_EVENTS];
    const rankOf = ({ events }: EventGroup) => Math.min(...events.map(({ name }) => (
      ranking.includes(name) ? ranking.indexOf(name) : ranking.length
    )));
    const wanted = this.#eventGroups().map((events) => {
      const name = events.map((event, index) => (
        index ? SHORT_NAMES[event.name] ?? event.name : event.name
      )).join(', ');
      const width = places.widthOf(name.toUpperCase()) + NAME_ROOM_REMS * this.#drawnScale.rem;
      return { events, name, place: x(events[0].time), width };
    }).sort((first, second) => rankOf(first) - rankOf(second) || first.place - second.place);
    return wanted.reduce<readonly EventGroup[]>((named, event) => {
      const more = [...named, event].sort((one, other) => one.place - other.place);
      const { boxes, touching } = this.#bestSides(more);
      const isRanked = rankOf(event) < ranking.length;
      const isInPlace = isRanked || this.#bestSides(named).boxes.every((box) => (
        boxes.some(({ left }) => left === box.left)
      ));
      return touching || !isInPlace ? named : more;
    }, []);
  }

  // Returns what measures the texts in the events' row.
  #rowPlaces(): LabelPlaces {
    const size = EVENT_REMS * this.#drawnScale.rem;
    return new LabelPlaces({ inked: [], limits: NO_ROOM, size, font: this.#font(600, size) });
  }

  // Returns where the names of `named` go. A name is to the right of its line, or to the left where that
  // is taken.
  #bestSides(named: readonly EventGroup[]): NameSides {
    const { width } = this.#drawnScale;
    const boxOf = (event: EventGroup, isLeft: boolean): LabelBox => ({
      left: isLeft ? event.place - event.width : event.place,
      right: isLeft ? event.place : event.place + event.width,
      top: 0, bottom: this.#rowHeight(),
    });
    let best: NameSides | null = null;
    for (let way = 0; way < 2 ** named.length; way += 1) {
      const boxes = named.map((event, index) => boxOf(event, Boolean(way & (1 << index))));
      const moved = boxes.filter((box, index) => box.left < named[index].place).length;
      const touching = boxes.filter((box, index) => box.left < 0 || box.right > width
        || (index && box.left < boxes[index - 1].right)
        || named.some(({ place }) => place > box.left && place < box.right)).length;
      const cost = touching * named.length * 2 + moved;
      if (!best || cost < best.cost) best = { cost, boxes, touching };
    }
    return present(best); // there is at least one way
  }

  // Returns the title, the events' names and the values at the peaks. They keep their places while the
  // clip plays.
  #labels(story: Story): Layers {
    const { rem, isStrip } = this.#drawnScale;
    const { boxes } = this.#bestSides(this.#named);
    const plates = boxes.map(({ left, right, top, bottom }) => (
      plateOf({ left: left + rem * 0.15, right: right - rem * 0.15, top, bottom })
    )).join('');
    const names = boxes.map(({ left, right }, index) => (
      `<text class="event" x="${(left + right) / 2}" y="${EVENT_REMS * rem}">`
        + `${escaped(this.#named[index].name)}</text>`
    )).join('');
    if (isStrip) return { under: plates, over: names };
    const values = this.#values(story);
    const title = this.#titleBeside(story.title, boxes, this.#rowPlaces());
    return { under: title + plates + values.under, over: names + values.over };
  }

  // Returns the title, at the left end of the events' row, or at the right one if an event is in its way.
  #titleBeside(title: string, placed: readonly LabelBox[], places: LabelPlaces): string {
    const { left, right, rem } = this.#drawnScale;
    const width = places.widthOf(title) + rem;
    const isFree = (start: number) => placed.every((box) => box.left > start + width || box.right < start);
    const start = [left, right - width].find(isFree);
    if (start === undefined) return '';
    return `<text class="title" x="${start}" y="${EVENT_REMS * rem}">${escaped(title)}</text>`;
  }

  // Returns a font of the chart as a canvas wants it.
  #font(weight: number, size: number): string {
    return `${weight} ${size}px ${getComputedStyle(this.svg).fontFamily}`;
  }

  // Returns a curve: whole where it can be trusted, faint and dotted where it cannot. The main one is
  // filled down to the ground.
  #curve(curve: StoryCurve): string {
    const { x, y, bottom } = this.#drawnScale;
    const isSure = (index: number) => !curve.doubts[index];
    const sure = stretchesOf(curve, x, y, isSure);
    const doubtful = stretchesOf(curve, x, y, (index) => curve.doubts[index]);
    const areas = curve.isMain ? sure.map((points) => (
      `${lineThrough(points)}L${points[points.length - 1][0]} ${bottom}L${points[0][0]} ${bottom}Z`
    )) : [];
    const lineOf = (stretches: readonly (readonly Pixel[])[]) => stretches.map(lineThrough).join('');
    const joins = this.#joinsOf(curve).map(lineThrough).join('');
    return `<path class="area" fill="${curve.colour}" d="${areas.join('')}"/>`
      + `<path class="curve join" stroke="${curve.colour}" d="${joins}"/>`
      + `<path class="curve ${classOf(curve)}" stroke="${curve.colour}" d="${lineOf(sure)}"/>`
      + `<path class="curve doubtful" stroke="${curve.colour}" d="${lineOf(doubtful)}"/>`;
  }

  // Returns the short lines over the holes in a curve, each two points: where the ball is touched, no speed
  // can be measured across the touch.
  #joinsOf({ times, values, doubts }: Curve): Pixel[][] {
    const { x, y } = this.#drawnScale;
    const sure = times.flatMap((time, index) => {
      const value = values[index];
      return value !== null && !doubts[index] ? [{ time, value, index }] : [];
    });
    return sure.slice(1).flatMap((next, index) => {
      const last = sure[index];
      const isHole = next.index > last.index + 1 && next.time - last.time <= LONGEST_JOIN;
      return isHole ? [[last, next].map(({ time, value }): Pixel => [x(time), y(value)])] : [];
    });
  }

  // Returns the marks at the peaks, and the values beside them on plates that hide the
  // playhead, as a number with a line through it is hard to read.
  #values({ curves, callouts }: Story): Layers {
    const { x, y, left, right, top, bottom, rem } = this.#drawnScale;
    const size = CALLOUT_REMS * rem;
    const inked = curves.flatMap((curve) => (
      [...stretchesOf(curve, x, y, () => true), ...this.#joinsOf(curve)]
        .flatMap((points) => closerPoints(points, size / 2))
    ));
    const limits = { left, right, top, bottom };
    const places = new LabelPlaces({ inked, limits, size, font: this.#font(700, size) });
    callouts.forEach(({ time, value }) => places.keepClear([x(time), y(value)]));
    for (const { time, value, give, until } of callouts) {
      if (!give || !until) continue;
      places.block({ left: x(time), right: x(until), top: y(value + give), bottom: y(value - give) });
    }
    const shown = callouts.flatMap((callout) => {
      const { time, value, text, side } = callout;
      const box = places.find(text, [x(time), y(value)], side);
      return box ? [{ ...callout, box }] : [];
    });
    return {
      under: callouts.map((callout) => this.#mark(callout)).join(''),
      over: shown.map(({ text, box, colour }) => plateOf(box) + textIn(box, text, colour)).join(''),
    };
  }

  // Returns the ring at a peak, with its plus or minus: as a pale band up to where the curve starts, or
  // else as a line through the ring where that is large enough to see.
  #mark({ time, value, give, until, colour }: Callout): string {
    const { x, y } = this.#drawnScale;
    const [across, down] = [x(time), y(value)];
    const reach = give ? y(value) - y(value + give) : 0;
    const RING = 4.5; // pixels
    const ring = (radius: number) => (
      `<circle class="peak" cx="${across}" cy="${down}" r="${radius}" stroke="${colour}"/>`
    );
    if (give && until) {
      return `<rect class="band" fill="${colour}" x="${across}" y="${down - reach}" `
        + `width="${x(until) - across}" height="${2 * reach}"/>${ring(RING)}`;
    }
    const CAP = 6;
    const cap = (height: number) => `M${across - CAP} ${height}h${2 * CAP}`;
    const whisker = reach > RING
      ? `<path class="give" stroke="${colour}" d="M${across} ${down - reach}V${down + reach}`
        + `${cap(down - reach)}${cap(down + reach)}"/>` : '';
    return whisker + ring(whisker ? RING / 2 : RING);
  }

  // ---- the present moment

  // Moves the line and the readings to a time. To be called for every picture.
  moveTo(time: number): void {
    if (!this.#story || !this.now) return;
    const { x, y } = this.#drawnScale;
    const { focus, height, barHeight, top, isStrip } = this.#drawnScale;
    this.now.setAttribute('transform', `translate(${x(time)} 0)`);
    // beside the chart of a kick there is only the bar
    const isBeside = focus && !isStrip && (time < focus.start || time > focus.end);
    this.now.setAttribute('y1', String(isStrip ? 0 : isBeside ? height - barHeight : top));
    this.#readings.forEach(({ curve, sureValues, text }, index) => {
      const speed = readingAt({ times: curve.times, values: sureValues }, time);
      const reading = speed === null ? '\u2013' : speedWithUnit(speed);
      if (text.textContent !== reading) text.textContent = reading;
      const dot = this.dots.at(index);
      if (!dot) return; // a strip has none
      dot.style.display = speed === null ? 'none' : '';
      if (speed !== null) dot.setAttribute('transform', `translate(${x(time)} ${y(speed)})`);
    });
  }

  // Calls `onScrub` with the time under the pointer while it is held down on the chart.
  #listenForScrubbing(): void {
    const { svg } = this;
    const scrub = (event: PointerEvent) => {
      if (this.#scale) this.onScrub(this.#scale.timeAt(event.clientX - svg.getBoundingClientRect().left));
    };
    svg.onpointerdown = (event) => {
      svg.setPointerCapture(event.pointerId);
      scrub(event);
    };
    svg.onpointermove = (event) => {
      if (event.buttons) scrub(event);
    };
  }
}

// Returns the class of a curve's line, on the chart and in the legend.
const classOf = ({ isThin, isDashed }: StoryCurve) => (
  [isThin && 'thin', isDashed && 'dashed'].filter(Boolean).join(' ')
);

// Returns the stretches of a curve whose values are known and wanted, each a list of points.
function stretchesOf(
  { times, values }: Curve,
  x: (time: number) => number,
  y: (speed: number) => number,
  isWanted: (index: number) => boolean,
): Pixel[][] {
  let stretch: Pixel[] = [];
  const stretches = [stretch];
  times.forEach((time, index) => {
    const value = values[index];
    if (value !== null && isWanted(index)) stretch.push([x(time), y(value)]);
    else if (stretch.length) {
      stretch = [];
      stretches.push(stretch);
    }
  });
  return stretches.filter((points) => points.length);
}

// Returns the SVG path through some points.
const lineThrough = (points: readonly Pixel[]) => (
  points.map(([across, down], index) => `${index ? 'L' : 'M'}${across.toFixed(1)} ${down.toFixed(1)}`)
    .join('')
);

// Returns the plate that keeps the curves off a text.
const plateOf = ({ left, right, top, bottom }: LabelBox) => (
  `<rect class="plate" x="${left}" y="${top}" width="${right - left}" height="${bottom - top}"/>`
);

// Returns a text in the middle of its box.
function textIn({ left, right, top, bottom }: LabelBox, text: string, colour: string): string {
  return `<text class="callout" x="${(left + right) / 2}" y="${(top + bottom) / 2}" dy=".34em" `
    + `fill="${colour}">${escaped(text)}</text>`;
}
