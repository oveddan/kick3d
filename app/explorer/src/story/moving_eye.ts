// The eye of the scene: it follows where the story wants it, on a soft spring, so that it eases and never jumps,
// also when somebody steps back and forth. A drag turns it away until the next step.
import { PerspectiveCamera, Vector3 } from 'three';
import { FIELD_OF_VIEW } from './layouts.js';
import type { EyePose } from './motion_math.js';
import { eyePlace, withinHalfTurn } from './motion_math.js';

const STIFFNESS = 2.7; // per second: it arrives after about two seconds
const STEEPEST = 1.4;
const FASTEST_TURN = 70 * Math.PI / 180; // per second: faster than that tears over a video call
type Values = [targetX: number, targetY: number, targetZ: number, azimuth: number, elevation: number, distance: number];

export class MovingEye {
  readonly camera = new PerspectiveCamera(FIELD_OF_VIEW, 1, 0.3, 900);
  private values: Values | null = null;
  private speeds: Values = [0, 0, 0, 0, 0, 0];
  private turned = 0; // by hand
  private tilted = 0;
  constructor() { this.camera.up.set(0, 0, 1); }

  get distance(): number { return this.values ? Math.exp(this.values[5]) : 1; }
  turnBy(across: number, down: number): void {
    this.turned -= across * 0.006;
    this.tilted = Math.max(-0.5, Math.min(1, this.tilted + down * 0.004));
  }
  letGo(): void { this.turned = this.tilted = 0; }
  // `seconds`: that have passed. `rate`: how much faster than usual this step goes.
  follow({ target, azimuth, elevation, distance }: EyePose, passed: number, rate: number): void {
    const seconds = passed * rate;
    // the distance by its logarithm: from near to far it then changes evenly
    const wanted: Values = [target.x, target.y, target.z, azimuth + this.turned, Math.min(STEEPEST, Math.max(0.04, elevation + this.tilted)), Math.log(distance)];
    if (!this.values) this.values = wanted;
    const { values, speeds } = this;
    wanted[3] = values[3] + withinHalfTurn(wanted[3] - values[3]);
    const steps = Math.max(1, Math.ceil(seconds / 0.02));
    for (let step = 0; step < steps; step++) for (let index = 0; index < 6; index++) {
      const [value, speed, aim] = [values[index] ?? 0, speeds[index] ?? 0, wanted[index] ?? 0];
      const free = speed + (STIFFNESS ** 2 * (aim - value) - 2 * STIFFNESS * speed) * seconds / steps;
      const next = index === 3 ? Math.max(-FASTEST_TURN / rate, Math.min(FASTEST_TURN / rate, free)) : free;
      speeds[index] = next;
      values[index] = value + next * seconds / steps;
    }
    const middle = new Vector3(values[0], values[1], values[2]);
    this.camera.position.copy(eyePlace({ target: middle, azimuth: values[3], elevation: values[4], distance: Math.exp(values[5]) }));
    this.camera.position.z = Math.max(0.4, this.camera.position.z);
    this.camera.lookAt(middle);
  }
  resize(width: number, height: number): void {
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }
}
