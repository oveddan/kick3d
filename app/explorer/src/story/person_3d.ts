// A body in 3D from its joints: round limbs, a head, a shadow on the grass.
import { CircleGeometry, CylinderGeometry, Group, Mesh, MeshBasicMaterial, MeshLambertMaterial, Quaternion, SphereGeometry, Vector3 } from 'three';
import type { BodyJoints } from '../live/live_events.js';
import { meanPlace } from '../live/pitch_3d.js';
import { COCO_BONES, FACE_JOINTS } from '../live/run_model.js';
import { vectorOf } from './motion_math.js';

const UPWARDS = new Vector3(0, 1, 0);
const LIMB = new CylinderGeometry(1, 1, 1, 10);
const ROUND = new SphereGeometry(1, 14, 10);
const DISC = new CircleGeometry(0.45, 24);
const HEAD_RADIUS = 0.115; // metres
const JOINT_COUNT = 19; // with the two toes

export interface PersonLook {
  readonly thickness: number; // of a limb, in metres from its middle
  readonly opacity: number;
  readonly arrived?: (joint: number) => number; // 0 to 1: how far a joint is there; a limb comes with the later of its two
  readonly shadow?: number; // how dark, from 0 to 1
  readonly pale?: ReadonlySet<number>; // joints that are doubtful, or put there by the solver
}
interface Paint { readonly sure: MeshLambertMaterial; readonly unsure: MeshLambertMaterial }
const paintOf = (colour: string): Paint => ({ sure: new MeshLambertMaterial({ color: colour, transparent: true }), unsure: new MeshLambertMaterial({ color: colour, transparent: true, opacity: 0.45 }) });
const FIRST_LEG_JOINT = 11; // the joints from here on are of the legs: odd ones left, even ones right
export interface LegColours { readonly kickingIsRight: boolean; readonly kicking: string; readonly other: string }
export class Person3d extends Group {
  private readonly paint: Paint;
  private readonly legs: { readonly left: Paint; readonly right: Paint };
  private readonly limbs = COCO_BONES.map(() => new Mesh(LIMB));
  private readonly neck = new Mesh(LIMB);
  private readonly joints = Array.from({ length: JOINT_COUNT }, () => new Mesh(ROUND));
  private readonly head = new Mesh(ROUND);
  private readonly shadow = new Mesh(DISC, new MeshBasicMaterial({ color: '#000000', transparent: true, opacity: 0.45, depthWrite: false }));
  // With `legs` the kicking leg and the other one have colours of their own.
  constructor(colour: string, legs?: LegColours) {
    super();
    this.paint = paintOf(colour);
    const [kicking, other] = legs ? [paintOf(legs.kicking), paintOf(legs.other)] : [this.paint, this.paint];
    this.legs = legs?.kickingIsRight ? { left: other, right: kicking } : { left: kicking, right: other };
    this.neck.material = this.head.material = this.paint.sure;
    this.add(this.shadow, this.neck, this.head, ...this.limbs, ...this.joints);
    this.visible = false;
  }
  // Lets whatever is drawn after it stand in front of it.
  standBehind(): void { for (const { sure, unsure } of [this.paint, this.legs.left, this.legs.right]) sure.depthWrite = unsure.depthWrite = false; }
  // The order in which the graphics card draws goes by each part, not by the group.
  drawAt(order: number): void { this.traverse((part) => { part.renderOrder = order; }); }
  private paintFor(from: number, to: number): Paint {
    const isLeg = from >= FIRST_LEG_JOINT && to >= FIRST_LEG_JOINT && from % 2 === to % 2;
    return isLeg ? from % 2 ? this.legs.left : this.legs.right : this.paint;
  }
  show(joints: BodyJoints | null, { thickness, opacity, arrived = () => 1, shadow = 0.45, pale }: PersonLook): void {
    this.visible = joints !== null && opacity > 0.01;
    if (!joints || !this.visible) return;
    for (const { sure, unsure } of [this.paint, this.legs.left, this.legs.right]) { sure.opacity = opacity; unsure.opacity = 0.45 * opacity; }
    COCO_BONES.forEach(([from, to], index) => {
      const limb = this.limbs[index];
      if (!limb) return;
      const { sure, unsure } = this.paintFor(from, to);
      limb.material = pale?.has(from) || pale?.has(to) ? unsure : sure;
      this.placeLimb(limb, joints[from], joints[to], thickness, Math.min(arrived(from), arrived(to)));
    });
    this.joints.forEach((ball, index) => {
      const joint = joints[index];
      const size = arrived(index);
      ball.visible = index >= FACE_JOINTS && Boolean(joint) && size > 0;
      if (!joint) return;
      const { sure, unsure } = this.paintFor(index, index);
      ball.material = pale?.has(index) ? unsure : sure;
      ball.position.copy(vectorOf(joint));
      ball.scale.setScalar(thickness * (1.05 + 1.3 * Math.sin(Math.PI * size))); // swells as it lands
    });
    const face = joints.slice(0, FACE_JOINTS).filter((joint) => joint !== null);
    const [left, right] = joints.slice(5, 7);
    const headShare = Math.min(arrived(5), arrived(6));
    this.head.visible = face.length > 0 && headShare > 0;
    if (face.length) {
      this.head.position.copy(vectorOf(meanPlace(face)));
      this.head.scale.setScalar(Math.max(HEAD_RADIUS, thickness * 1.9) * headShare);
    }
    this.placeLimb(this.neck, left && right ? meanPlace([left, right]) : null, face.length ? meanPlace(face) : null, thickness, headShare);
    const found = joints.filter((joint) => joint !== null);
    this.shadow.visible = found.length > 0;
    this.shadow.material.opacity = shadow * opacity;
    if (found.length) { const [along, across] = meanPlace(found); this.shadow.position.set(along, across, 0.01); }
  }
  private placeLimb(limb: Mesh, from: BodyJoints[number] | undefined, to: BodyJoints[number] | undefined, thickness: number, share: number): void {
    limb.visible = Boolean(from && to) && share > 0;
    if (!from || !to || !limb.visible) return;
    const start = vectorOf(from);
    const way = vectorOf(to).sub(start);
    const length = Math.max(1e-4, way.length());
    limb.position.copy(start).addScaledVector(way, share / 2);
    limb.quaternion.copy(new Quaternion().setFromUnitVectors(UPWARDS, way.divideScalar(length)));
    limb.scale.set(thickness, length * share, thickness);
  }
}
