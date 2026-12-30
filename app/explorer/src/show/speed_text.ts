// How a speed is written, the same everywhere on the page: a number that is shown in two places is
// rounded once, here. The page works in metres per second throughout; this is the only place that
// knows in which unit a reader sees them, and the only one that turns them into it.
import { setting } from './settings.js';

const KMH_PER_METRE_PER_SECOND = 3.6;

// A unit a speed can be shown in.
interface SpeedUnit {
  readonly name: string;
  readonly words: string; // the name in full
  readonly perMetrePerSecond: number;
  readonly clipLevels: readonly number[]; // the lines across the chart of the clip, in this unit
  readonly swingLevelStep: number; // from one line to the next on the chart of the foot's swing
  readonly hasKmh: boolean; // whether km/h stands beside it
}

const MILES_PER_HOUR: SpeedUnit = {
  name: 'mph', words: 'miles an hour', perMetrePerSecond: 2.236936,
  clipLevels: [0, 20, 40, 60], swingLevelStep: 10, hasKmh: false,
};
const METRIC: SpeedUnit = {
  name: 'm/s', words: 'meters a second', perMetrePerSecond: 1,
  clipLevels: [0, 10, 20, 30], swingLevelStep: 5, hasKmh: true,
};
const UNIT = setting('units') === 'metric' ? METRIC : MILES_PER_HOUR;

export const SPEED_UNIT = UNIT.name;
export const SPEED_UNIT_WORDS = UNIT.words;
// The same with the second unit, where the page has one.
export const SPEED_UNITS_WORDS = UNIT.hasKmh ? `${UNIT.words} and kilometers an hour` : UNIT.words;

// Returns a speed as text, without the unit. Like every speed given to this file, it is in m/s.
export const speedText = (speed: number): string => (speed * UNIT.perMetrePerSecond).toFixed(1);

// Returns the plus or minus of a speed that has one, such as " \u00b1 1.8", to stand right after it.
export const giveText = ({ give }: { readonly give?: number | null }): string => (
  give == null ? '' : ` \u00b1 ${speedText(give)}`
);

// Returns a speed with its plus or minus, if it is given one, and the unit.
export const speedWithUnit = (speed: number, give?: number | null): string => (
  `${speedText(speed)}${giveText({ give })} ${SPEED_UNIT}`
);

// Returns the same speed in whole km/h, with the unit, or '' where the page does not show km/h. It is
// worked out from the text above, so that two speeds that read the same in m/s do so in km/h.
export const inKmh = (speed: number): string => (
  UNIT.hasKmh ? `${Math.round(Number(speedText(speed)) * KMH_PER_METRE_PER_SECOND)} km/h` : ''
);

// ---- the lines across a chart

// A line at a round number of the unit.
export interface SpeedLevel {
  readonly speed: number; // in m/s
  readonly text: string;
  readonly kmh: string; // the same in km/h, or '' where the page does not show km/h
}

// Returns the line at a number of the unit.
const levelAt = (shown: number): SpeedLevel => {
  const speed = shown / UNIT.perMetrePerSecond;
  const kmh = UNIT.hasKmh ? String(Math.round(speed * KMH_PER_METRE_PER_SECOND)) : '';
  return { speed, text: String(shown), kmh };
};

// The lines of the chart over the whole clip; the last one is for a ball that is that fast.
export const CLIP_LEVELS: readonly SpeedLevel[] = UNIT.clipLevels.map(levelAt);

// Returns the lines of the chart of the foot's swing: from 0 to the first one at or above the highest
// speed, and at least three.
export function swingLevels(highest: number): SpeedLevel[] {
  const steps = Math.max(2, Math.ceil((highest * UNIT.perMetrePerSecond) / UNIT.swingLevelStep));
  return Array.from({ length: steps + 1 }, (_, index) => levelAt(index * UNIT.swingLevelStep));
}
