// Lines that measure, as on a technical drawing: with a tick at each end, over everything else, each with its length beside it.
import { Group, Vector3 } from 'three';
import { COLOURS } from './colours.js';
import type { Label } from './label_layer.js';
import type { CameraDistance, KickMeasures, WholeMeasures } from './measurements.js';
import { cameraDistances, feetWords, kickMeasures, metreWords, wholeMeasures } from './measurements.js';
import { clampShare, eased, vectorOf } from './motion_math.js';
import type { SolverSide } from './director.js';
import type { StoryData } from './story_model.js';
import { GrowingLine } from './thick_lines.js';

const UP = new Vector3(0, 0, 1);
const ON_GRASS = 0.03; // metres over it
const OVER_ALL = 10; // drawn after everything else

// One such line: ink with a light edge, so that it is seen on grass, on paper and on a picture.
class DimensionLine extends Group {
  private readonly pieces: readonly { readonly edge: GrowingLine; readonly ink: GrowingLine }[];
  constructor(colour: string, width = 4) {
    super();
    this.pieces = [0, 1, 2].map(() => ({ edge: new GrowingLine({ colour: COLOURS.background, width: width + 4 }), ink: new GrowingLine({ colour, width }) }));
    for (const { edge, ink } of this.pieces) for (const [line, order] of [[edge, OVER_ALL], [ink, OVER_ALL + 1]] as const) {
      line.renderOrder = order;
      line.material.depthTest = false;
      this.add(line);
    }
  }
  // `across`: the way the ticks go; `tick`: their length in metres. The line grows from its start.
  show(from: Vector3, to: Vector3, across: Vector3, tick: number, share: number, opacity: number): void {
    this.visible = opacity > 0.01 && share > 0.001;
    if (!this.visible) return;
    const end = from.clone().lerp(to, share);
    const half = across.clone().normalize().multiplyScalar(tick / 2);
    const lines = [[from, end], [from.clone().sub(half), from.clone().add(half)], [end.clone().sub(half), end.clone().add(half)]] as const;
    this.pieces.forEach(({ edge, ink }, index) => { const [start, stop] = lines[index] ?? lines[0]; edge.show(start, stop, 1, opacity); ink.show(start, stop, 1, opacity); });
  }
}

const MOST_TICKS = 40;
const FAR_TICK = 0.9; // metres
export interface KickLook { readonly share: number; readonly strength: number; readonly right: Vector3; readonly side: SolverSide; readonly hasGoalLine: boolean; readonly beside?: number | null }
export class DimensionLines extends Group {
  private readonly height = new DimensionLine(COLOURS.sight, 5);
  private readonly leader = new GrowingLine({ colour: COLOURS.sight, width: 3, isDashed: true, dash: 0.05 });
  private readonly toGoal = new DimensionLine(COLOURS.ink, 5);
  private readonly metreMarks = Array.from({ length: MOST_TICKS }, () => new GrowingLine({ colour: COLOURS.ink, width: 3 }));
  private readonly toCameras: readonly DimensionLine[] = [0, 1].map(() => new DimensionLine(COLOURS.sight));
  private readonly keeper = new DimensionLine(COLOURS.goalkeeper, 5);
  private readonly kicks: Readonly<Record<SolverSide, KickMeasures>>;
  private readonly cameras: readonly CameraDistance[];
  private readonly whole: WholeMeasures;
  constructor(data: StoryData) {
    super();
    this.kicks = { before: kickMeasures(data, 'before'), after: kickMeasures(data, 'after') };
    this.cameras = cameraDistances(data);
    this.whole = wholeMeasures(data);
    this.add(this.height, this.leader, this.toGoal, ...this.metreMarks, ...this.toCameras, this.keeper);
    for (const line of [this.leader, ...this.metreMarks]) { line.renderOrder = OVER_ALL + 1; line.material.depthTest = false; }
  }

  // At contact: how high the kicking foot is, and how far the ball is from the goal line, with a mark at every metre.
  showKick({ share, strength, right, side, hasGoalLine, beside: wanted }: KickLook, labels: Map<string, Label>): void {
    const { ankle, ball, footHeight, toGoalLine } = this.kicks[side];
    const opacity = strength * clampShare(share * 3);
    this.height.visible = this.leader.visible = this.toGoal.visible = false;
    for (const mark of this.metreMarks) mark.visible = false;
    if (opacity < 0.01) return;
    const goalSide = new Vector3(-1, 0, 0);
    if (ankle && footHeight) {
      const foot = vectorOf(ankle);
      const beside = right.clone().multiplyScalar(wanted ?? (right.dot(goalSide) > 0 ? -0.9 : 0.9)); // away from where the ball goes, if nobody wants it elsewhere
      const top = foot.clone().add(beside);
      const ground = top.clone().setZ(0);
      this.height.show(ground, top, right, 0.22, eased(share, 0, 0.6), opacity);
      this.leader.show(top, foot, 1, opacity);
      labels.set('foot height', { words: feetWords(footHeight), place: top.clone().add(new Vector3(0, 0, 0.1)), opacity: opacity * eased(share, 0.4, 0.3), look: 'measure hot above' });
    }
    if (ball && toGoalLine && hasGoalLine) {
      const start = vectorOf(ball).setZ(ON_GRASS);
      const end = start.clone().setX(0);
      const grown = eased(share, 0.3, 0.7);
      this.toGoal.show(start, end, new Vector3(0, 1, 0), 0.6, grown, opacity);
      this.metreMarks.forEach((mark, index) => {
        const metre = index + 1;
        const half = metre % 5 ? 0.12 : 0.26;
        const at = start.clone().add(new Vector3(-metre, 0, 0));
        mark.show(at.clone().add(new Vector3(0, -half, 0)), at.clone().add(new Vector3(0, half, 0)), 1, metre < toGoalLine.value * grown ? opacity : 0);
      });
      labels.set('to goal', { words: `${metreWords(toGoalLine)} to goal line`, place: start.clone(), opacity: opacity * eased(share, 0.6, 0.3), look: 'measure under' });
    }
  }
  // From the ball to the nearest and the farthest camera. `seconds`: since they all stood in their places.
  showCameras(seconds: number, strength: number, isWanted: (shot: number) => number, labels: Map<string, Label>): void {
    this.toCameras.forEach((line, index) => {
      const camera = this.cameras[index];
      line.visible = false;
      if (!camera) return;
      const { stand, distance, from: measuredFrom, isToGoal } = camera;
      const share = eased(seconds, index * 0.7, 1.2) * isWanted(stand.shown.shot);
      const [from, to] = [vectorOf(measuredFrom), vectorOf(stand.place)];
      const across = to.clone().sub(from).cross(UP);
      line.show(from, to, across, 2.4, share, strength);
      if (strength * share > 0.01) labels.set(`distance ${index}`, { words: `${Math.round(distance)} m ${isToGoal ? 'from the goal' : 'away'}`, place: from.clone().lerp(to, 0.5), opacity: strength * eased(share, 0.6, 0.4), look: 'measure hot' });
    });
  }
  // The pass and the shot count their metres while the ball flies, and keep them; so does the goalkeeper's way.
  showWhole(time: number, strength: number, ballAt: Vector3 | null, labels: Map<string, Label>): void {
    const { pass, shot, keeper } = this.whole;
    this.keeper.visible = false;
    if (strength < 0.01) return;
    for (const [name, stretch] of [['pass', pass], ['shot', shot]] as const) {
      if (!stretch || !ballAt || time <= stretch.from || time > stretch.to) continue;
      const done = stretch.lengthUntil(time);
      labels.set('ball way', { words: `${name} ${metreWords({ ...stretch.total, value: done })}`, place: ballAt.clone(), opacity: strength * clampShare(done / 2), look: 'measure under' });
    }
    if (!keeper) return;
    const now = vectorOf(keeper.placeAt(time)).setZ(ON_GRASS);
    const start = vectorOf(keeper.start).setZ(ON_GRASS);
    const done = keeper.lengthUntil(time);
    if (done < 0.3) return;
    this.keeper.show(start, now, now.clone().sub(start).cross(UP), FAR_TICK, 1, strength);
    if (time > (shot?.from ?? 0)) labels.set('keeper way', { words: metreWords({ ...keeper.total, value: done }), place: start.clone().lerp(now, 0.5), opacity: strength * eased(time, 0, 0.5), look: 'measure under' });
  }
}
