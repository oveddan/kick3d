// Watches how well the computer keeps up with the drawing. Where it falls behind, less is asked of it, one step at a
// time: first fewer pixels and fewer new pictures on the clips, then fewer pictures of the scene. A slower, even pace
// looks calm where a fast one that stumbles does not.

export interface DrawingPlan {
  readonly milliseconds: number; // between two pictures of the scene, at least
  readonly mostPixels: number; // for each CSS pixel
  readonly clipTurns: number; // each clip gets a new picture in one of so many pictures of the scene
}
const PLANS: readonly [DrawingPlan, ...DrawingPlan[]] = [
  { milliseconds: 30, mostPixels: 1.5, clipTurns: 1 }, // about 30 a second; more pixels are not seen over a video call
  { milliseconds: 30, mostPixels: 1, clipTurns: 2 },
  { milliseconds: 47, mostPixels: 1, clipTurns: 2 }, // about 20 a second
];
const LOOKED_AT = 45; // pictures, before it judges
const LATE_BY = 18; // milliseconds: a picture of the screen was missed
const MANY_LATE = 0.25; // of the pictures looked at
const AWAY = 1000; // milliseconds: the page was hidden, or something was being loaded
const CALM_FIRST = 10; // judgements without a late picture, before more is asked again
export class DrawingLoad {
  private level = 0;
  private seen = 0;
  private late = 0;
  private calm = 0;
  private calmNeeded = CALM_FIRST;
  get plan(): DrawingPlan { return PLANS[this.level] ?? PLANS[0]; }
  // Takes the time between two pictures. Returns whether the plan is another one now.
  note(milliseconds: number): boolean {
    if (milliseconds > AWAY) return false;
    this.seen++;
    if (milliseconds > this.plan.milliseconds + LATE_BY) this.late++;
    if (this.seen < LOOKED_AT) return false;
    const [share, before] = [this.late / this.seen, this.level];
    this.seen = this.late = 0;
    this.calm = share === 0 ? this.calm + 1 : 0;
    if (share > MANY_LATE && this.level < PLANS.length - 1) {
      this.level++;
      this.calmNeeded *= 2; // it does not go to and fro
      this.calm = 0;
    } else if (this.level > 0 && this.calm >= this.calmNeeded) { this.level--; this.calm = 0; }
    return this.level !== before;
  }
}
