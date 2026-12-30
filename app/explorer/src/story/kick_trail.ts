// The kick as one picture: the body at even steps of time, each left standing where it was, the way of the foot through
// them, and the ball where it was met. After the picture of the bicycle kick in the project's first page.
import { CatmullRomCurve3, Color, Group, Mesh, MeshBasicMaterial, RingGeometry, SphereGeometry, Vector3 } from 'three';
import type { Quaternion } from 'three';
import { ballAt } from '../live/ball_path.js';
import type { BodyJoints, MotionEvent } from '../live/live_events.js';
import { placedAt } from '../live/solver_sides.js';
import { COLOURS } from './colours.js';
import type { SolverSide } from './director.js';
import { bodyAt } from './kick_motion.js';
import type { Label } from './label_layer.js';
import { kickMeasures, legSpeeds, motionOn } from './measurements.js';
import type { Measure } from './measurements.js';
import { clampShare, placeOf, vectorOf } from './motion_math.js';
import { Person3d } from './person_3d.js';
import type { StoryData } from './story_model.js';
import type { Moment } from './story_steps.js';
import { trailLoop } from './story_steps.js';
import { ThickLines } from './thick_lines.js';

export const TRAIL_EVERY = 0.05; // seconds from one body to the next; one of them is at contact
const PALEST = 0.3; // of its colour, in the earliest body; the rest is paper
const STRONGEST = 0.65; // in the last ones: only the body at contact has all of it
const APPEARS = 0.03; // seconds of the kick
const LOW_FOOT = 0.6; // metres
const PATH_PARTS = 90;
const BALL_LABEL_AT = 0.05; // seconds after contact
const SHAPES = { round: new SphereGeometry(1, 14, 10), ring: new RingGeometry(0.86, 1, 48) };
const isContact = (time: number) => Math.abs(time) < TRAIL_EVERY / 2;

interface Ghost { readonly time: number; readonly body: BodyJoints; readonly placed: ReadonlySet<number> | undefined; readonly person: Person3d }
interface TrailOfSide {
  readonly ghosts: readonly Ghost[];
  readonly path: { readonly line: ThickLines; readonly from: number; readonly to: number } | null;
  readonly fastest: { readonly time: number; readonly place: Vector3; readonly speed: Measure } | null;
}
// Returns the times of the bodies in the trail, in order: even steps to both sides of the contact.
export function trailTimes(data: StoryData): number[] {
  const { from, to } = trailLoop(data, 'normal');
  const [first, last] = [Math.ceil(from / TRAIL_EVERY - 1e-6), Math.floor(to / TRAIL_EVERY + 1e-6)];
  return Array.from({ length: Math.max(0, last - first + 1) }, (_, index) => (first + index) * TRAIL_EVERY);
}
// Returns everything that the picture has to hold: every body of the trail, and the first of the ball's way.
export function trailPoints(data: StoryData): Vector3[] {
  const { motion, ball } = data;
  if (!motion) return [];
  const bodies = trailTimes(data).flatMap((time) => bodyAt(motion, time)?.body.flatMap((joint) => (joint ? [vectorOf(joint)] : [])) ?? []);
  const away = ball ? [ball.contact?.position, ballAt(ball, BALL_LABEL_AT)].flatMap((place) => (place ? [vectorOf(place)] : [])) : [];
  return [...bodies, ...away];
}
const paler = (colour: string, strength: number) => `#${new Color(COLOURS.background).lerp(new Color(colour), strength).getHexString()}`;

export class KickTrail extends Group {
  private readonly data: StoryData;
  private readonly sides: Readonly<Record<SolverSide, TrailOfSide>>;
  private readonly fastestMark = new Mesh(SHAPES.round, new MeshBasicMaterial({ color: COLOURS.kickingLeg, transparent: true }));
  private readonly ring = new Mesh(SHAPES.ring, new MeshBasicMaterial({ color: COLOURS.sight, transparent: true, depthTest: false }));
  constructor(data: StoryData) {
    super();
    this.data = data;
    const after = this.sideOf('after');
    this.sides = { after, before: data.motionBefore ? this.sideOf('before') : after };
    this.fastestMark.scale.setScalar(0.06);
    this.ring.scale.setScalar(2.1 * (data.ball?.radius ?? 0.11));
    this.ring.renderOrder = 5;
    this.add(this.fastestMark, this.ring);
    this.visible = false;
  }
  private sideOf(side: SolverSide): TrailOfSide {
    const motion = motionOn(this.data, side);
    if (!motion) return { ghosts: [], path: null, fastest: null };
    const { kickingAnkle, run } = this.data;
    const times = trailTimes(this.data);
    const ghosts = times.flatMap((time, index): Ghost[] => {
      const now = bodyAt(motion, time);
      if (!now) return [];
      const strength = isContact(time) ? 1 : PALEST + (STRONGEST - PALEST) * index / Math.max(1, times.length - 1);
      const [body, kicking, other] = [COLOURS.body, kickingAnkle === null ? COLOURS.body : COLOURS.kickingLeg, kickingAnkle === null ? COLOURS.body : COLOURS.otherLeg].map((colour) => paler(colour, strength)) as [string, string, string]; // a cast: three in, three out
      const person = new Person3d(body, { kickingIsRight: kickingAnkle !== null && kickingAnkle % 2 === 0, kicking, other });
      if (!isContact(time)) person.standBehind(); // he at contact is never hidden by where he was before
      person.drawAt(isContact(time) ? 2 : 1);
      this.add(person);
      return [{ time, body: now.body, placed: side === 'after' && run.solved ? placedAt(run.solved.placed_by_body, now.moment) : undefined, person }];
    });
    return { ghosts, path: this.pathOf(motion), fastest: this.fastestOf(motion, side) };
  }
  // Returns the way of the kicking ankle: a smooth line through every place that the motion has of it.
  private pathOf(motion: MotionEvent): TrailOfSide['path'] {
    const { kickingAnkle } = this.data;
    const { from, to } = trailLoop(this.data, 'normal');
    if (kickingAnkle === null) return null;
    const known = motion.times.flatMap((time, moment) => {
      const place = motion.joints?.[moment]?.[kickingAnkle];
      return place && time >= from - 1e-6 && time <= to + 1e-6 ? [{ time, place }] : [];
    });
    const [first, last] = [known[0], known.at(-1)];
    if (!first || !last || known.length < 3) return null;
    const curve = new CatmullRomCurve3(known.map(({ place }) => vectorOf(place)), false, 'centripetal');
    const line = new ThickLines([curve.getPoints(PATH_PARTS).map(placeOf)], { colour: COLOURS.kickingLeg, width: 6 });
    this.add(line);
    return { line, from: first.time, to: last.time };
  }
  private fastestOf(motion: MotionEvent, side: SolverSide): TrailOfSide['fastest'] {
    const { kickingAnkle } = this.data;
    const peak = legSpeeds(this.data, side)?.curves.find(({ name }) => name === 'Ankle')?.peak;
    const speed = kickMeasures(this.data, side).footSpeed;
    const place = peak && kickingAnkle !== null ? bodyAt(motion, peak.time)?.body[kickingAnkle] : null;
    return peak && speed && place ? { time: peak.time, place: vectorOf(place), speed } : null;
  }

  // Shows what the kick has left behind up to a moment. In round 1 all of it is there. `facing`: the way the eye is turned.
  show(clock: Moment | null, side: SolverSide, strength: number, facing: Quaternion, right: Vector3, labels: Map<string, Label>): void {
    this.visible = clock !== null && strength > 0.01;
    if (!clock || !this.visible) return;
    const isComplete = clock.round > 0;
    const shareAt = (time: number) => strength * (isComplete ? 1 : clampShare((clock.time - time) / APPEARS));
    const shown = this.sides[side];
    for (const { ghosts, path } of [this.sides.before, this.sides.after]) if (ghosts !== shown.ghosts) {
      for (const { person } of ghosts) person.visible = false;
      path?.line.setOpacity(0);
    }
    for (const { time, body, placed, person } of shown.ghosts) {
      const isMain = isContact(time);
      person.show(body, { thickness: isMain ? 0.045 : 0.03, opacity: shareAt(time), shadow: isMain ? 0.45 : 0.08, ...(placed && { pale: placed }) });
    }
    if (shown.path) {
      const { line, from, to } = shown.path;
      const share = isComplete ? 1 : clampShare((clock.time - from) / (to - from));
      line.geometry.instanceCount = Math.round(share * PATH_PARTS);
      line.setOpacity(share > 0 ? strength : 0);
    }
    const contact = this.data.ball?.contact?.position;
    this.ring.visible = Boolean(contact) && (isComplete || clock.time >= 0);
    if (contact) this.ring.position.copy(vectorOf(contact));
    this.ring.quaternion.copy(facing);
    this.ring.material.opacity = strength;
    this.showSpeeds(shown, shareAt, side, right, labels);
  }
  // Returns where the words about the foot stand: under a low one, and beside a high one, on the side away from the body.
  private besideFoot(foot: Vector3, right: Vector3): Vector3 {
    return foot.clone().add(foot.z < LOW_FOOT ? new Vector3(0, 0, -0.42) : right.clone().multiplyScalar(0.72 * this.openSide(foot, right)));
  }
  // Returns the side of a high foot on which there is no body: 1 is to the right in the picture, -1 to the left.
  private openSide(foot: Vector3, right: Vector3): 1 | -1 {
    const joints = this.sides.after.ghosts.find(({ time }) => isContact(time))?.body.flatMap((joint) => (joint ? [vectorOf(joint)] : [])) ?? [];
    const middle = joints.reduce((sum, joint) => sum.add(joint), new Vector3()).divideScalar(Math.max(1, joints.length));
    return foot.dot(right) >= middle.dot(right) ? 1 : -1;
  }
  // Returns how far to the right of the foot at contact its height is measured, in metres: beyond all the bodies, on the
  // side that the words about its speed leave free. null: the usual place does, as it does for a low foot.
  heightBeside(right: Vector3): number | null {
    const { fastest, ghosts } = this.sides.after;
    const foot = this.data.kickingAnkle === null ? null : ghosts.find(({ time }) => isContact(time))?.body[this.data.kickingAnkle];
    if (!foot || !fastest || fastest.place.z < LOW_FOOT) return null;
    const side = -this.openSide(fastest.place, right);
    const reach = Math.max(...ghosts.flatMap(({ body }) => body.flatMap((joint) => (joint ? [side * (vectorOf(joint).dot(right) - vectorOf(foot).dot(right))] : []))));
    return side * (reach + 0.3);
  }
  // The two speeds stand where they belong: on the foot's way at its fastest, and where the ball leaves.
  private showSpeeds({ fastest }: TrailOfSide, shareAt: (time: number) => number, side: SolverSide, right: Vector3, labels: Map<string, Label>): void {
    const words = ({ value, isRough }: Measure) => `${isRough ? 'about ' : ''}${Math.round(value)} mph`;
    this.fastestMark.visible = fastest !== null;
    if (fastest) {
      this.fastestMark.position.copy(fastest.place);
      this.fastestMark.material.opacity = shareAt(fastest.time);
      labels.set('foot speed', { words: `foot ${words(fastest.speed)}`, place: this.besideFoot(fastest.place, right), opacity: shareAt(fastest.time), look: 'measure hot small' });
    }
    const { ballSpeed } = kickMeasures(this.data, side);
    const place = this.data.ball && ballAt(this.data.ball, BALL_LABEL_AT);
    if (ballSpeed && place) labels.set('ball speed', { words: `ball ${words(ballSpeed)}`, place: vectorOf(place), opacity: shareAt(BALL_LABEL_AT), look: 'measure above' });
  }
}
