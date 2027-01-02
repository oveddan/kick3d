// The whole move in 3D: everybody the scene has, and the ball with the way it came.
import { BufferGeometry, Group, Mesh, MeshBasicMaterial, Points, PointsMaterial, RingGeometry, SphereGeometry } from 'three';
import type { Vector3 } from 'three';
import type { ScenePlayer } from '../live/stored_scene.js';
import type { PlayedScene } from '../live/scene_play.js';
import { LONGEST_STEP, poseOf, sceneBallAt } from '../live/scene_play.js';
import type { BallKind } from '../show/ball_kind.js';
import { kindBetween } from '../show/ball_kind.js';
import { jointsPlacedFromBall } from '../show/placed_from_ball.js';
import type { Place } from '../show/space.js';
import { COLOURS } from './colours.js';
import { vectorOf } from './motion_math.js';
import { Person3d } from './person_3d.js';
import { ThickLines } from './thick_lines.js';

const ROLE_COLOURS: Readonly<Partial<Record<string, string>>> = { passer: COLOURS.passer, scorer: COLOURS.kickingLeg, keeper: COLOURS.goalkeeper };
const LEAST_PIXELS = 2.4; // of half a limb: thinner ones are lost in a video call

const PATH_AHEAD = 0.6; // how clear the way is that the ball has not gone yet
const DOT_PIXELS = 9;
const BALL_STAYS = 0.4; // seconds at its latest known place, while the points between are still being looked for

const KINDS: readonly BallKind[] = ['measured', 'fitted'];
const DASHED = { isDashed: true, dash: 0.3 }; // metres
// Returns a ring that always faces the eye: the outline of a ball.
function hollowBall(): Mesh<RingGeometry, MeshBasicMaterial> {
  const ring = new Mesh(new RingGeometry(0.65, 1, 32), new MeshBasicMaterial({ color: COLOURS.ball, transparent: true }));
  ring.onBeforeRender = (_renderer, _scene, eye) => { ring.quaternion.copy(eye.quaternion); ring.updateMatrixWorld(); };
  return ring;
}

export class WholeMove3d extends Group {
  private readonly scene: PlayedScene;
  private readonly people: readonly { readonly player: ScenePlayer; readonly person: Person3d }[];
  private readonly ball = new Mesh(new SphereGeometry(1, 16, 12), new MeshBasicMaterial({ color: COLOURS.ball, transparent: true }));
  private readonly hollowBall = hollowBall(); // where it was not measured
  private readonly allOfPath: Readonly<Record<BallKind, ThickLines>>;
  private readonly pathSoFar: Readonly<Record<BallKind, ThickLines>> = {
    measured: new ThickLines([], { colour: COLOURS.path, width: 6 }), fitted: new ThickLines([], { colour: COLOURS.path, width: 6, ...DASHED }),
  };
  private shownUntil = -1;
  ballNow: Vector3 | null = null; // where it was drawn last
  private readonly isUnfinished: boolean;
  constructor(scene: PlayedScene, isUnfinished: boolean) {
    super();
    this.scene = scene;
    this.isUnfinished = isUnfinished;
    this.people = scene.players.map((player) => ({ player, person: new Person3d(ROLE_COLOURS[player.role] ?? COLOURS.pitchLine) }));
    const ahead = { colour: COLOURS.roughBall, width: 3, opacity: PATH_AHEAD };
    this.allOfPath = {
      measured: new ThickLines(this.pathUntil(scene.ball.length, 'measured'), ahead), fitted: new ThickLines(this.pathUntil(scene.ball.length, 'fitted'), { ...ahead, ...DASHED }),
    };
    this.add(...this.people.map(({ person }) => person), this.ball, this.hollowBall, ...Object.values(this.allOfPath), ...Object.values(this.pathSoFar));
    if (isUnfinished) this.add(this.dots());
  }
  // Every known place of the ball by itself: nothing is drawn between two that are far apart.
  private dots(): Points {
    const places = new BufferGeometry().setFromPoints(this.scene.ball.map(({ xyz }) => vectorOf(xyz)));
    const dots = new Points(places, new PointsMaterial({ color: COLOURS.path, size: DOT_PIXELS, sizeAttenuation: false }));
    dots.frustumCulled = false;
    return dots;
  }
  private ballNowAt(time: number): { readonly xyz: Place; readonly kind: BallKind } | null {
    const ball = sceneBallAt(this.scene, time);
    if (ball || !this.isUnfinished) return ball;
    const latest = this.scene.ball.findLast(({ t }) => t <= time);
    return latest && time - latest.t < BALL_STAYS ? { xyz: latest.xyz, kind: kindBetween(latest.kind, latest.kind) } : null;
  }
  // The ball's points up to one of them that are joined as measured, or as fitted; broken where the ball is not known.
  private pathUntil(count: number, kind: BallKind): Place[][] {
    const stretches: Place[][] = [];
    const points = this.scene.ball.slice(0, count);
    let isGoingOn = false;
    points.forEach((point, index) => {
      const before = points[index - 1];
      const isJoined = before !== undefined && point.t - before.t <= LONGEST_STEP && kindBetween(before.kind, point.kind) === kind;
      if (isJoined && !isGoingOn) stretches.push([before.xyz]);
      if (isJoined) stretches.at(-1)?.push(point.xyz);
      isGoingOn = isJoined;
    });
    return stretches;
  }
  // Shows a moment. `metresPerPixel` is at the middle of the view.
  show(time: number, opacity: number, metresPerPixel: number): void {
    this.visible = opacity > 0.01;
    if (!this.visible) return;
    for (const { player, person } of this.people) {
      const joints = poseOf(player, time, this.scene.longestStep);
      person.show(joints, { thickness: Math.max(0.045, LEAST_PIXELS * metresPerPixel), opacity, pale: jointsPlacedFromBall(player, time) });
    }
    for (const lines of Object.values(this.allOfPath)) lines.setOpacity(PATH_AHEAD * opacity);
    const ball = this.ballNowAt(time);
    this.ballNow = ball && vectorOf(ball.xyz);
    for (const [shape, kind] of [[this.ball, 'measured'], [this.hollowBall, 'fitted']] as const) {
      shape.material.opacity = opacity;
      shape.visible = ball?.kind === kind;
      if (this.ballNow) shape.position.copy(this.ballNow);
      shape.scale.setScalar(Math.max(0.11, 5 * metresPerPixel));
    }
    const until = this.scene.ballTimes.findLastIndex((stored) => stored <= time) + 1;
    if (until !== this.shownUntil) { this.shownUntil = until; for (const kind of KINDS) this.pathSoFar[kind].showPaths(this.pathUntil(until, kind)); }
    for (const lines of Object.values(this.pathSoFar)) lines.setOpacity(opacity);
  }
}
