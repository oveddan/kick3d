// The kick in 3D: the body through the motion, the way of the kicking foot, the ball as it was measured and as it flies.
import { Group, Mesh, MeshBasicMaterial, SphereGeometry } from 'three';
import { ballAt, ballPoints, flightOf, isDoubtful, viewsOff } from '../live/ball_path.js';
import type { BodyJoints, MotionEvent } from '../live/live_events.js';
import { mix, range } from '../live/pitch_3d.js';
import { placedAt } from '../live/solver_sides.js';
import type { Place } from '../show/space.js';
import { COLOURS } from './colours.js';
import { vectorOf } from './motion_math.js';
import type { LegColours } from './person_3d.js';
import { Person3d } from './person_3d.js';
import type { StoryData } from './story_model.js';
import { ThickLines } from './thick_lines.js';

const ROUND = new SphereGeometry(1, 16, 12);
const LIMB_THICKNESS = 0.042; // metres
// Returns the body between the two moments round a time.
export function bodyAt({ times, joints }: MotionEvent, time: number): { readonly body: BodyJoints; readonly moment: number } | null {
  if (!joints?.length) return null;
  const moment = Math.max(0, times.findLastIndex((stored) => stored <= time + 1e-6));
  const [start, end] = [times[moment] ?? 0, times[moment + 1]];
  const [before, after] = [joints[moment], joints[moment + 1]];
  if (!before) return null;
  if (!after || end === undefined) return { body: before, moment };
  const share = Math.max(0, Math.min(1, (time - start) / (end - start)));
  return { moment, body: before.map((joint, index) => { const next = after[index]; return joint && next ? mix(joint, next, share) : null; }) };
}

export const legColoursOf = ({ kickingAnkle }: StoryData): LegColours => (
  kickingAnkle === null ? { kickingIsRight: true, kicking: COLOURS.body, other: COLOURS.body } : { kickingIsRight: kickingAnkle % 2 === 0, kicking: COLOURS.kickingLeg, other: COLOURS.otherLeg }
);
export class KickMotion extends Group {
  private readonly data: StoryData;
  private readonly person: Person3d;
  private readonly ball: Mesh<SphereGeometry, MeshBasicMaterial>;
  private readonly footPath = new ThickLines([], { colour: COLOURS.footPath, width: 5 });
  private readonly flight: ThickLines;
  private readonly measured = new Group();
  private pathOf: MotionEvent | null = null;
  constructor(data: StoryData) {
    super();
    this.data = data;
    this.person = new Person3d(COLOURS.body, legColoursOf(data));
    const isSure = data.ball?.verdict === 'good';
    const colour = isSure ? COLOURS.ball : COLOURS.roughBall;
    this.ball = new Mesh(ROUND, new MeshBasicMaterial({ color: colour, transparent: true }));
    this.ball.scale.setScalar(data.ball?.radius ?? 0.11);
    const path = data.ball && flightOf(data.ball);
    // dashed where the run calls its ball rough
    this.flight = new ThickLines(path ? [range(0, 24).map((part) => path.placeAt(path.until * part / 24))] : [], { colour, width: 4, isDashed: !isSure, dash: 0.12 });
    this.addMeasured(colour);
    this.add(this.person, this.ball, this.footPath, this.flight, this.measured);
  }
  private addMeasured(colour: string): void {
    const { ball } = this.data;
    if (!ball) return;
    const off = viewsOff(ball);
    for (const point of ballPoints(ball)) {
      const dot = new Mesh(ROUND, new MeshBasicMaterial({ color: colour, transparent: true, opacity: isDoubtful(point, off) ? 0.25 : 0.8 }));
      dot.scale.setScalar(0.028);
      dot.position.copy(vectorOf(point.position));
      this.measured.add(dot);
    }
  }
  // `trail`: his bodies stay behind him, with the way of his foot; once it is complete he himself is one of them.
  show(motion: MotionEvent | null, isBefore: boolean, time: number, opacity: number, trail: 'none' | 'growing' | 'complete' = 'none'): void {
    const now = motion && bodyAt(motion, time);
    this.visible = Boolean(now) && opacity > 0.01;
    if (!motion || !now || !this.visible) return;
    const placed = this.data.run.solved && !isBefore ? placedAt(this.data.run.solved.placed_by_body, now.moment) : undefined;
    this.person.show(now.body, { thickness: LIMB_THICKNESS, opacity: trail === 'complete' ? 0 : opacity, ...(placed && { pale: placed }) });
    if (this.pathOf !== motion) { this.pathOf = motion; this.footPath.showPaths(unbroken(motion.joints?.map((body) => body[motion.names.indexOf(motion.kicking_foot)] ?? null) ?? [])); }
    const place = this.data.ball && ballAt(this.data.ball, trail === 'complete' ? 0 : time); // the trail has it where it was met
    this.ball.visible = Boolean(place);
    this.ball.scale.setScalar(this.data.ball?.radius ?? 0.11);
    if (place) this.ball.position.copy(vectorOf(place));
    this.ball.material.opacity = opacity;
    this.footPath.setOpacity(trail === 'none' ? opacity : 0);
    this.flight.setOpacity((time >= 0 ? 0.9 : 0.35) * opacity);
    this.measured.visible = time >= 0 && opacity > 0.5;
  }
  // Shows the ball where it was at contact, with nobody: the body at contact is another one.
  showBallOnly(place: Place, share: number): void {
    this.visible = true;
    for (const part of [this.person, this.footPath, this.flight, this.measured]) part.visible = false;
    this.ball.visible = share > 0;
    this.ball.material.opacity = 1;
    this.ball.position.copy(vectorOf(place));
    this.ball.scale.setScalar((this.data.ball?.radius ?? 0.11) * share);
  }
}
// Returns the stretches of a path that have no gap.
export function unbroken(places: readonly (Place | null)[]): Place[][] {
  const stretches: Place[][] = [[]];
  for (const place of places) if (place) stretches.at(-1)?.push(place); else stretches.push([]);
  return stretches.filter((stretch) => stretch.length > 1);
}
