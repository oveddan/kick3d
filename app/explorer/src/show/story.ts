// What the chart over the whole clip shows: of all speeds there are, the two or three that tell the
// story of the whole move, of one player, or of a single kick; and the few numbers named on it.
import type {
  FootPeak, KickNumber, MeasuredNumber, MissingNumber, SceneNumbers,
} from './kick_numbers.js';
import type { Side } from './label_places.js';
import {
  drawnBallPoints, isWholeMove, kickerOf, measuredSpan, nameOf, deliveryOf, isByFoot, passerOf,
} from './scene_model.js';
import type { Player, SceneModel, Span } from './scene_model.js';
import { coloursOf } from './scene_world.js';
import { SPEED_UNIT, giveText, speedText, speedWithUnit } from './speed_text.js';
import {
  HAND_WINDOW, RUN_WINDOW, ballSpeedOf, during, handOf, highestOf, passingFootOf,
} from './speeds.js';
import type { BallCurve, Curve, PassingFoot, Peak, Runner } from './speeds.js';
import { THEME } from './theme.js';
import { isTruthy, present } from './type_helpers.js';
import { TRUST } from './verdict_words.js';

export interface Story {
  readonly title: string;
  readonly focus: Span; // the seconds that have 3D; the chart gives them the most room
  readonly curves: readonly StoryCurve[]; // in m/s
  readonly callouts: readonly Callout[]; // at most three
  readonly note: string;
}

export interface StoryCurve extends Curve {
  readonly name: string;
  readonly colour: string;
  readonly isMain?: boolean;
  readonly isThin?: boolean;
  readonly isDashed?: boolean;
  readonly breaksAtHoles?: boolean; // no faint line goes across a stretch without positions
  readonly filledTimes?: readonly number[]; // but across one with these: places that are drawn, not measured
}

// A peak, and what may be drawn at it.
interface NamedPeak extends Peak {
  readonly give?: number | null; // a plus or minus,
  readonly until?: number; // as a band up to here, where the curve it belongs to starts
}

// A number that is named on the chart.
export interface Callout extends NamedPeak {
  readonly text: string;
  readonly colour: string;
  readonly side: Side; // of the point
}

const BALL_COLOUR = '#ffffff';
const HAND_COLOUR = '#e9e2ff';
const FOCUS_MARGIN = 0.05; // seconds beside the 3D of a single kick
const LEFT: Side = -1; // where a call-out goes, seen from its point
const RIGHT: Side = 1;
const EITHER: Side = 0;

// Returns a call-out at a peak, or nothing where there is none.
const calloutAt = (
  peak: NamedPeak | null | undefined, text: (speed: string) => string, colour: string, side: Side,
): Callout[] => (
  peak ? [{ ...peak, text: text(speedText(peak.value)), colour, side }] : []
);

// Returns a player's name, or his role with a capital.
const titleOf = (player: Player) => nameOf(player).replace(/^./, (letter) => letter.toUpperCase());

// Whether a number may be named: it is there, and the chain has not turned it down.
const isUsable = <Known extends MeasuredNumber>(number: Known | MissingNumber): number is Known => (
  number.value !== null && number.trust !== TRUST.unreliable
);

// Returns "≈ " before a number that is not called good, as on the panel.
const aboutText = ({ trust }: KickNumber | FootPeak) => (trust === TRUST.good ? '' : '\u2248 ');

// Returns the foot's speed as a curve, in the swing of the kick only: before it the same foot runs, up
// to twice as fast as the body. All of it is in doubt where the chain does not trust the number.
function kickingFootCurve({ curves, footPeak, footSwing }: SceneNumbers): Curve | null {
  if (!curves || !footSwing) return null;
  const values = curves.ankle;
  const isDoubted = footPeak.trust === TRUST.unreliable;
  return during({ times: curves.times, values, doubts: values.map(() => isDoubted) }, footSwing);
}

// Returns a player's run without what comes after the first hole once the play is over: a few loose ends
// of a man jogging back.
function untilPlayIsOver({ times, values, doubts }: Curve, over: number): Curve {
  const hole = values.findIndex((value, instant) => value === null && times[instant] > over);
  return hole < 0 ? { times, values, doubts } : during(
    { times, values, doubts }, { start: -Infinity, end: times[hole] },
  );
}

// Returns one curve of several that do not overlap in time, with a gap between them.
function joined(...parts: (Curve | null | undefined)[]): Curve {
  const known = parts.filter(isTruthy);
  const between = known.slice(1).map((part) => part.times[0]);
  return known.reduce<Curve>((whole, part, index) => ({
    times: [...whole.times, ...(index ? [between[index - 1]] : []), ...part.times],
    values: [...whole.values, ...(index ? [null] : []), ...part.values],
    doubts: [...whole.doubts, ...(index ? [false] : []), ...part.doubts],
  }), { times: [], values: [], doubts: [] });
}

// Returns when the play is over: at the last event after the shot, where there is one.
function endOfPlay({ events }: SceneModel): number {
  const last = Math.max(...events.map(({ time }) => time));
  return last > 0 ? last : Infinity;
}

// Returns why the ball's curve starts late, or ''.
function leftOutText({ leftOut }: BallCurve, { ballSpeed }: SceneNumbers): string {
  if (!leftOut) return '';
  const start = ` For ${leftOut.until.toFixed(2)} s after the shot the path reads up to `
    + `${speedWithUnit(leftOut.highest)}, more`;
  if (ballSpeed.value === null) return `${start} than any ball can do: the curve starts after that.`;
  return `${start} than the ${speedText(ballSpeed.value)} off the shot `
    + 'allows: the two measurements disagree there, and the curve starts where they agree.';
}

export class Stories {
  readonly model: SceneModel;
  readonly numbers: SceneNumbers;
  readonly runners: readonly Runner[];
  readonly colours: ReadonlyMap<string, string>; // of the players, by their ids
  readonly playEnd: number;
  readonly ball: BallCurve;
  readonly kicker: Runner | undefined;
  readonly passer: Runner | undefined;
  readonly passingFoot: PassingFoot | null;

  constructor(model: SceneModel, numbers: SceneNumbers, runners: readonly Runner[]) {
    this.model = model;
    this.numbers = numbers;
    this.runners = runners;
    this.colours = coloursOf(model.players);
    this.playEnd = endOfPlay(model);
    this.ball = ballSpeedOf(model);
    this.kicker = this.#runnerOf(kickerOf(model)?.id);
    const delivery = deliveryOf(model);
    this.passer = this.#runnerOf(passerOf(model)?.id);
    this.passingFoot = this.passer && delivery && isByFoot(delivery)
      ? passingFootOf(this.passer.player, delivery.time) : null;
  }

  #runnerOf(id: string | undefined): Runner | undefined {
    return this.runners.find(({ player }) => player.id === id);
  }

  // Returns the story of a player by his id; without one, of the whole move or the kick. Null where
  // the scene has no 3D of anybody.
  of(id: string): Story | null {
    if (!this.runners.length) return null;
    if (!isWholeMove(this.model)) return this.#kick();
    const chosen = this.#runnerOf(id);
    if (!chosen) return this.#wholeMove();
    if (chosen === this.passer) return this.#passer(chosen);
    if (/keeper/.test(chosen.player.role)) return this.#keeper(chosen);
    return this.#other(chosen);
  }

  // ---- the parts of a story

  #colourOf({ id }: Player): string {
    return present(this.colours.get(id));
  }

  #run({ player, run }: Runner, more: { readonly isMain?: boolean } = { isMain: true }): StoryCurve {
    const curve = untilPlayIsOver(run, this.playEnd);
    return { name: titleOf(player), colour: this.#colourOf(player), ...curve, ...more };
  }

  // Wherever the ball was measured, before the delivery to the scorer and after the goal too.
  // The path's speed is not the checked one off the foot, and says so.
  #ballCurve(): StoryCurve {
    const sureTimes = drawnBallPoints(this.model).filter(({ isDoubtful }) => !isDoubtful).map(({ time }) => time);
    const filledTimes = (this.model.ball?.filled ?? []).map(({ time }) => time)
      .filter((time) => sureTimes.includes(time));
    return { name: 'Ball along its path', colour: BALL_COLOUR, breaksAtHoles: true, filledTimes, ...this.ball };
  }

  #footCurve(foot: Curve | null, name = 'Foot'): StoryCurve | null {
    return foot && { name, colour: THEME.footColour, ...foot, isThin: true };
  }

  // Returns the call-out of a player's top speed: the number of his row on the panel.
  #topSpeed({ player, top }: Runner): Callout[] {
    const name = titleOf(player);
    return calloutAt(top, (speed) => `${name} ${speed}`, this.#colourOf(player), EITHER);
  }

  // Returns the call-out of the ball's speed off the foot: the number of the panel. Its plus or minus is
  // drawn up to `until`, in seconds: usually where the ball's curve starts.
  #ballOff(until = this.#startOfFlight()): Callout[] {
    const { ballSpeed } = this.numbers;
    if (!isUsable(ballSpeed)) return [];
    const peak = { time: 0, value: ballSpeed.value, give: ballSpeed.give, until };
    const text = (speed: string) => `ball off the shot ${aboutText(ballSpeed)}${speed}${giveText(ballSpeed)}`;
    return calloutAt(peak, text, BALL_COLOUR, RIGHT);
  }

  // Returns the first time after the shot that the ball's curve has a speed, or undefined.
  #startOfFlight(): number | undefined {
    const { times, values, doubts } = this.ball;
    return times.find((time, index) => time > 0 && values[index] !== null && !doubts[index]);
  }

  // Returns the call-out of the kicking foot's highest speed: the number of the panel.
  #footPeak(): Callout[] {
    const { footPeak } = this.numbers;
    const text = (speed: string) => `foot ${aboutText(footPeak)}${speed}`;
    return isUsable(footPeak) ? calloutAt(footPeak, text, THEME.footColour, LEFT) : [];
  }

  #story(
    title: string,
    curves: readonly (StoryCurve | null | undefined | false)[],
    callouts: readonly Callout[],
    note = '',
  ): Story {
    const runs = `Speeds on the chart are from the measured positions, over ${RUN_WINDOW} s. `
      + 'A run is the middle of the hips, along the grass. The ball\u2019s curve is its speed along '
      + 'the path we measured, faint where it only joins two parts; its speed off the shot is worked '
      + 'out on its own, from every angle at once. The foot is drawn while it swings at the ball: '
      + 'before that it runs, and in a stride it is faster than in the kick.'
      + leftOutText(this.ball, this.numbers);
    return {
      title: `${title}, ${SPEED_UNIT}`,
      focus: present(measuredSpan(this.model)),
      curves: curves.filter(isTruthy).filter((curve) => curve.values.some((value) => value !== null)),
      callouts,
      note: `${runs}${note}`,
    };
  }

  // ---- the stories

  #wholeMove(): Story {
    const { kicker } = this;
    const feet = joined(this.passingFoot, kickingFootCurve(this.numbers));
    return this.#story('Speed over the move', [
      kicker && this.#run(kicker), this.#ballCurve(), this.#footCurve(feet),
    ], [
      ...this.#ballOff(), ...this.#footPeak(), ...(kicker ? this.#topSpeed(kicker) : []),
    ]);
  }

  #passer(passer: Runner): Story {
    const { passingFoot } = this;
    const text = (speed: string) => `foot \u2248 ${speed}`;
    return this.#story(titleOf(passer.player), [
      this.#run(passer), this.#ballCurve(), this.#footCurve(passingFoot, 'Passing foot'),
    ], [
      ...this.#topSpeed(passer), ...calloutAt(passingFoot?.peak, text, THEME.footColour, LEFT),
    ]);
  }

  #keeper(keeper: Runner): Story {
    const hand = handOf(keeper.player);
    const isAfterShot = (time: number) => time >= 0;
    const text = (speed: string) => `hand \u2248 ${speed}`;
    return this.#story(titleOf(keeper.player), [
      this.#run(keeper), this.#ballCurve(),
      { name: 'Hand', colour: HAND_COLOUR, ...hand, isThin: true, isDashed: true },
    ], [
      ...this.#topSpeed(keeper),
      ...calloutAt(highestOf(hand, isAfterShot), text, HAND_COLOUR, RIGHT),
    ], ` The hand is the faster of the two, measured over ${HAND_WINDOW} s.`);
  }

  // A defender is seen beside the scorer he runs with; the scorer himself beside the ball.
  #other(runner: Runner): Story {
    const isKicker = runner === this.kicker;
    const { kicker } = this;
    return this.#story(titleOf(runner.player), [
      this.#run(runner),
      isKicker ? this.#ballCurve() : kicker && this.#run(kicker, {}),
      isKicker && this.#footCurve(kickingFootCurve(this.numbers)),
    ], [
      ...(isKicker ? [...this.#ballOff(), ...this.#footPeak()] : []), ...this.#topSpeed(runner),
    ]);
  }

  // Returns the story of a single kick. Its ball flies for a few pictures only, so the chain's one
  // speed is drawn as a level and not as a curve.
  #kick(): Story {
    const { numbers: { ballSpeed }, model } = this;
    const [kicker] = this.runners;
    const flight = (model.ball?.points ?? []).map(({ time }) => time).filter((time) => time >= 0);
    const level = isUsable(ballSpeed) && flight.length > 1 && {
      name: 'Ball off the shot', colour: BALL_COLOUR,
      times: flight, values: flight.map(() => ballSpeed.value), doubts: flight.map(() => false),
    };
    const story = this.#story('Speed through the kick', [
      { ...this.#run(kicker), name: 'Body' }, level, this.#footCurve(kickingFootCurve(this.numbers)),
    ], [
      ...this.#ballOff(flight.at(-1)), ...this.#footPeak(),
      ...this.#topSpeed(kicker).map((callout) => ({ ...callout, text: `body ${speedText(callout.value)}` })),
    ]);
    const { start, end } = story.focus;
    const last = Math.max(end, ...flight);
    return { ...story, focus: { start: start - FOCUS_MARGIN, end: last + FOCUS_MARGIN } };
  }
}
