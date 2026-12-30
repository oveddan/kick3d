// The big numbers of the kick and of the whole move, and when the story has come to each.
import type { Moment, StepId } from './story_steps.js';
import type { SolverSide } from './director.js';
import type { KickMeasures, LegSpeeds, Measure, Stretch, WholeMeasures } from './measurements.js';
import { inFeet, kickMeasures, legSpeeds, wholeMeasures } from './measurements.js';
import type { BigNumber, PanelContent } from './measure_panel.js';
import { eased } from './motion_math.js';
import type { StoryData } from './story_model.js';

const AFTER_CONTACT = 0.05; // seconds of the kick: then its lengths are there also where nothing holds the clock at contact
export class StepNumbers {
  private readonly data: StoryData;
  private readonly sides: Readonly<Record<SolverSide, { readonly kick: KickMeasures; readonly speeds: LegSpeeds | null }>>;
  private readonly whole: WholeMeasures;
  constructor(data: StoryData) {
    this.data = data;
    const sideOf = (side: SolverSide) => ({ kick: kickMeasures(data, side), speeds: legSpeeds(data, side) });
    this.sides = { before: sideOf('before'), after: sideOf('after') };
    this.whole = wholeMeasures(data);
  }
  // Returns how far the lengths of the kick have come, from 0 to 1: they are taken the first time that the foot meets the ball.
  reachedAt(id: StepId, seconds: number, clock: Moment | null, hasAll: boolean): number {
    if (id !== 'kick') return 0;
    if (!clock) return this.data.motion ? 0 : eased(seconds, 0.6, 1); // there is only the body at contact
    if (hasAll || clock.round > 0 || clock.time > AFTER_CONTACT) return 1;
    return clock.isAtContact ? eased(clock.held ?? 0, 0, 0.4) : clock.time > 0 ? 1 : 0;
  }
  contentAt(id: StepId, seconds: number, clock: Moment | null, side: SolverSide, hasAll: boolean): PanelContent | null {
    if (id === 'kick') {
      const { kick, speeds } = this.sides[side];
      const isReached = this.reachedAt(id, seconds, clock, hasAll) > 0;
      const number = (label: string, unit: string, digits: number, total: Measure | null): BigNumber[] => (total ? [{ label, unit, digits, total, now: isReached ? total.value : null }] : []);
      const numbers = [...number('Kicking foot', 'mph', 0, kick.footSpeed), ...number('Foot height', 'ft', 1, kick.footHeight && inFeet(kick.footHeight)), ...number('Ball', 'mph', 0, kick.ballSpeed)];
      return speeds || numbers.length ? { speeds, time: clock?.time ?? 0, numbers } : null;
    }
    if (id !== 'whole' || !this.data.whole || !clock) return null;
    const isOver = hasAll || clock.round > 0;
    const way = (label: string, stretch: Stretch | null): BigNumber[] => (stretch ? [{
      label, unit: 'm', digits: 1, total: stretch.total, now: isOver ? stretch.total.value : clock.time <= stretch.from ? null : stretch.lengthUntil(clock.time),
    }] : []);
    return { speeds: null, time: clock.time, numbers: [...way('Pass', this.whole.pass), ...way('Shot', this.whole.shot), ...way('Goalkeeper moved', this.whole.keeper)] };
  }
}
