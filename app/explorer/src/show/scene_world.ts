// What there is to draw at each moment of a scene: the players, the ball, the path of the foot, the
// labels; and the places to look at it all from.
import type { Rig } from './camera_math.js';
import { fitsPicture } from './confidence.js';
import { displayTrack, isSamePlace } from './display_track.js';
import { eyeViewAt } from './eye_view.js';
import { mixColours } from './drawing.js';
import type { BallToDraw, BallTrack, FootPathPoint } from './drawing.js';
import { mix, valueAt } from './interpolation.js';
import { middleOf, readingAt } from './kick_numbers.js';
import type { SceneNumbers } from './kick_numbers.js';
import type { DistanceLabel, Label, NameLabel, ReadingLabel } from './labels.js';
import { pageColour } from './page_parts.js';
import { jointsPlacedFromBall } from './placed_from_ball.js';
import {
  HEAD, JOINT, ballAtTime, bodyAtTime, drawnBallPoints, isBallDoubtful, isBallFitted, isWholeMove, kickerOf,
  measuredSpan, nameOf, nearestBallPoint, passerOf, strikeOf, waysByKind,
} from './scene_model.js';
import type {
  BallPoint, Body, DoubtedBallPoint, Joint, Misses, Motion, Player, SceneModel, Span, Strike,
} from './scene_model.js';
import type { SightingOf } from './sighting.js';
import { smoothedPoints } from './smoothing.js';
import type { Place } from './space.js';
import { speedWithUnit } from './speed_text.js';
import type { NearestDefender } from './speeds.js';
import { THEME, isClassic } from './theme.js';
import { isTruthy, present } from './type_helpers.js';
import { TRUST } from './verdict_words.js';

const BALL_RADIUS = 0.11; // metres, a football's
const BALL_COLOUR = '#ffffff';
const UNTRUSTED_COLOUR = '#a3acbb';
const SLOW_COLOUR = '#5b5fd6'; // the path of the foot goes from this to the ball's yellow at its peak
const TRAIL_SECONDS = 1; // of the ball's way that is drawn behind it in a whole move
const SPEED_LABEL_SECONDS = 0.5; // for which the ball's speed goes along with it after the kick
// How far the close-up may enlarge the video. Beyond the first, it is only blur; the second keeps the
// players round the ball in the picture.
const LARGEST_ZOOM_ON_KICK = 3.2;
const LARGEST_ZOOM_ON_MOVE = 2;
const NEARNESS_LABEL_SECONDS = 0.3; // before and after the nearest moment that it is written
const NAME_HEIGHT = 2.6; // metres above the grass: a player with his name
// of the goal, as the players are looked at
const NEAR_POST: readonly Place[] = [[0, -3.66, 0], [0, -3.66, 2.44]];
const MARKING_METRES = 6; // a defender further from the scorer pulls the view no more than one here
const PENALTY_SPOT_AT_HIP_HEIGHT: Place = [11, 0, 1]; // where to look in a scene with nothing in it

// The colours of the live page: one for each role, one family of shades for the defenders. A role
// that is not here gets one of the others, in the order of the players.
const ROLE_COLOURS: Readonly<Partial<Record<string, string>>> = {
  passer: '#39c2f2', scorer: '#ff8ad8', kicker: '#ff8ad8', keeper: '#6ff0a4', goalkeeper: '#6ff0a4',
  'defender 1': '#ffd699', 'defender 2': '#ff9f1c', 'defender 3': '#e8560a',
};

// A place to look from in the free view. Angles are in radians.
export interface Viewpoint extends Pick<Rig, 'target' | 'distance' | 'azimuth' | 'elevation'> {
  readonly key: string;
  readonly name: string;
  readonly follows?: (time: number) => Place; // the target moves along with the time
  readonly frames?: (time: number) => readonly Place[]; // these points stay in the picture
  readonly eyesOf?: string; // the view goes with the head of the player with this id, in place of the angles
}

// A player at a time. `joints` are drawn, null where he is not; `wholeJoints` is all there is.
interface PlayerNow {
  readonly placedJoints: readonly number[]; // those that only the ball placed
  readonly id: string;
  readonly name: string;
  readonly joints: Body | null;
  readonly wholeJoints: Body | null;
  readonly colour: string;
  readonly kickingJoints: readonly number[];
  readonly kickingColour: string;
  readonly sighting: number; // how surely the view sees him, from 0 to 1
}
export interface DrawnPlayer extends PlayerNow {
  readonly joints: Body;
}
// What fails the rule of a player, or what only the ball placed.
interface WeakPlayer extends DrawnPlayer {
  readonly sureJoints?: Body;
}

// Everything to draw at a time.
export interface ThingsToDraw {
  readonly players: readonly DrawnPlayer[];
  readonly weakPlayers: readonly WeakPlayer[];
  readonly ball: BallToDraw | null;
  readonly ballTrack: BallTrack;
  readonly footPath: readonly FootPathPoint[];
  readonly labels: readonly Label<Place>[];
}

// The choices of display that change the poses.
export type DisplayChoice = 'smooth' | 'repair' | 'face' | 'show_weak';

// Returns the colour of every player, by his id.
export function coloursOf(players: readonly Player[]): Map<string, string> {
  const { otherColours } = THEME;
  const others = players.filter((player) => !ROLE_COLOURS[player.role]);
  return new Map(players.map((player) => [
    player.id,
    ROLE_COLOURS[player.role] ?? otherColours[others.indexOf(player) % otherColours.length],
  ]));
}

// Returns a point of a path at a time, carried over gaps. Only for where to look, never drawn.
function pathAt(points: readonly BallPoint[], time: number): Place {
  const times = points.map((point) => point.time);
  const positions = points.map((point) => point.position);
  return present(valueAt(times, positions, time, { holdsEnds: true }));
}

// Returns the middle of the hips in a player's track, at every instant that has both.
function hipPathOf(track: Motion): BallPoint[] {
  return track.times.flatMap((time, instant) => {
    const joints = track.joints[instant];
    const [left, right] = [joints[JOINT.leftHip], joints[JOINT.rightHip]];
    return left && right ? [{ time, position: middleOf(left, right) }] : [];
  });
}

export class SceneWorld {
  nearest: NearestDefender | null = null; // where the page has it
  readonly #display: Record<DisplayChoice, boolean> = {
    smooth: true, repair: true, face: true, show_weak: false,
  };
  readonly #sureTracks = new Map<Player, Motion>(); // of every player, what passes the rule
  readonly #wholeTracks = new Map<Player, Motion>(); // and everything that was measured
  readonly model: SceneModel;
  readonly numbers: SceneNumbers;
  readonly presentTime: () => number;
  readonly isWhole: boolean;
  readonly largestZoom: number;
  readonly kicker: Player | null;
  readonly strike: Strike | null;
  readonly colours: ReadonlyMap<string, string>;
  readonly kickingColour: string;
  readonly span: Span | null;
  readonly ballPoints: readonly DoubtedBallPoint[];
  hipPath: readonly BallPoint[] = []; // the way of the kicker's hips
  ballPath: readonly BallPoint[] = []; // and that of the ball, steadied

  // `presentTime` returns the clock's time: the whole move is looked at where the ball is.
  constructor(model: SceneModel, numbers: SceneNumbers, presentTime = () => 0) {
    this.model = model;
    this.numbers = numbers;
    this.presentTime = presentTime;
    this.isWhole = isWholeMove(model);
    this.largestZoom = this.isWhole ? LARGEST_ZOOM_ON_MOVE : LARGEST_ZOOM_ON_KICK;
    this.kicker = kickerOf(model);
    this.strike = model.comparison ? null : strikeOf(model);
    this.colours = coloursOf(model.players);
    this.kickingColour = pageColour('ball');
    this.span = measuredSpan(model);
    this.ballPoints = drawnBallPoints(model);
    this.#makeTracks();
  }

  // Turns one of the choices of display on or off.
  setDisplay(name: DisplayChoice, isOn: boolean): void {
    if (this.#display[name] === isOn) return;
    this.#display[name] = isOn;
    if (name === 'smooth' || name === 'repair') this.#makeTracks();
  }

  // Works out the motion that is drawn, and the paths the view follows.
  #makeTracks(): void {
    const { smooth: isSmooth, repair: isRepaired } = this.#display;
    for (const player of this.model.players) {
      this.#sureTracks.set(player, displayTrack(player, { isSmooth, isRepaired }));
      this.#wholeTracks.set(player, displayTrack(player, { isSmooth, isWhole: true }));
    }
    this.hipPath = this.kicker ? this.#hipPathOfPlayer(this.kicker) : [];
    const times = this.ballPoints.map((point) => point.time);
    const positions = this.ballPoints.map((point) => point.position);
    const steady = isSmooth ? smoothedPoints(times, positions) : positions;
    this.ballPath = times.map((time, index) => ({ time, position: steady[index] }));
  }

  // Returns the way of a player's hips as they are drawn, or as they were measured if none are.
  #hipPathOfPlayer(player: Player): BallPoint[] {
    const drawn = hipPathOf(present(this.#sureTracks.get(player)));
    return drawn.length ? drawn : hipPathOf(present(this.#wholeTracks.get(player)));
  }

  // ---- where to look

  // The point a flight turns round: the kicker at contact, or in a whole move where the ball is.
  get target(): Place {
    return this.isWhole ? this.#ballInView(this.presentTime()) : this.#kickerInView(0);
  }

  #ballInView(time: number): Place {
    return this.ballPath.length ? pathAt(this.ballPath, time) : this.#kickerInView(time);
  }

  #kickerInView(time: number): Place {
    if (this.hipPath.length) return pathAt(this.hipPath, time);
    return nearestBallPoint(this.model, 0)?.position ?? PENALTY_SPOT_AT_HIP_HEIGHT;
  }

  // Returns the point the close-up is aimed at: the ball in a whole move, else the middle of the
  // kicker's hips; or null.
  subjectAt(time: number): Place | null {
    if (this.isWhole) return this.#ballInView(time);
    const joints = this.kicker && bodyAtTime(present(this.#wholeTracks.get(this.kicker)), time);
    const leftHip = joints?.[JOINT.leftHip];
    const rightHip = joints?.[JOINT.rightHip];
    return leftHip && rightHip ? middleOf(leftHip, rightHip) : null;
  }

  // Returns the places to look from in the free view, in metres and radians.
  viewpoints(): Viewpoint[] {
    return this.isWhole ? this.#viewpointsOfMove() : this.#viewpointsOfKick();
  }

  #viewpointsOfKick(): Viewpoint[] {
    const { target } = this;
    const near = { target, distance: 6.2 };
    return [
      { key: 'side', name: 'Side', ...near, azimuth: -Math.PI / 2, elevation: 0.12 },
      { key: 'goal', name: 'From the goal', ...near, azimuth: Math.PI, elevation: 0.15 },
      { key: 'above', name: 'Above', ...near, azimuth: -Math.PI / 2, elevation: 1.35 },
      { key: 'wide', name: 'Wide', target, distance: 19, azimuth: 0.7, elevation: 0.35 },
    ];
  }

  #viewpointsOfMove(): Viewpoint[] {
    const fromSide = -Math.PI / 2;
    const followBall = (time: number) => this.#ballInView(time);
    const followScorer = (time: number) => this.#kickerInView(time);
    const now = this.presentTime();
    const above: Viewpoint = {
      key: 'above', name: 'Above', ...this.#wholeGround(), azimuth: fromSide, elevation: 1.35,
      frames: (time) => this.pointsToFrame(time),
    };
    const scorer: Viewpoint = {
      key: 'scorer', name: 'Follow the scorer', target: followScorer(now), follows: followScorer,
      distance: 8, azimuth: 0.5, elevation: 0.2,
    };
    const kickerId = this.kicker?.id ?? '';
    const eyes: Viewpoint[] = eyeViewAt(this.model, kickerId, now)
      ? [{ ...scorer, key: 'eyes', name: 'The scorer\u2019s eyes', eyesOf: kickerId }] : [];
    const others: Viewpoint[] = [
      {
        key: 'whole', name: 'Players', ...this.#wholeGround(), azimuth: fromSide, elevation: 0.3,
        frames: (time) => this.pointsToFrame(time),
      },
      { key: 'pitch', name: 'Whole pitch', ...this.#wholeGround(), azimuth: fromSide, elevation: 0.42 },
      {
        key: 'ball', name: 'Follow the ball', target: followBall(now), follows: followBall,
        distance: 17, azimuth: fromSide + 0.45, elevation: 0.2,
      },
      scorer,
      ...eyes,
      {
        key: 'goal', name: 'Behind the goal', target: [7, 1.5, 0.8],
        distance: 19, azimuth: Math.PI, elevation: 0.27,
      },
    ];
    // a comparison is about where its bodies stand: that is seen from above, and it has no ball
    if (this.model.comparison) return [above, ...others.filter(({ key }) => key !== 'ball' && key !== 'eyes')];
    return [...others, above];
  }

  // Returns where to stand to have the whole move in the picture, seen from the side.
  #wholeGround(): Pick<Rig, 'target' | 'distance'> {
    const DISTANCE_PER_METRE = 1.03; // of the move's length, for the free view's lens
    const DEPTH_WEIGHT = 1.6; // across the pitch the picture shows less
    const NEAREST = 20; // metres
    const points = [...this.ballPoints, ...[...this.#wholeTracks.values()].flatMap(hipPathOf)];
    if (!points.length) return { target: PENALTY_SPOT_AT_HIP_HEIGHT, distance: NEAREST };
    const rangeOf = (axis: 0 | 1) => {
      const values = points.map((point) => point.position[axis]);
      return [Math.min(...values), Math.max(...values)];
    };
    const [[nearX, farX], [nearY, farY]] = [rangeOf(0), rangeOf(1)];
    const size = Math.max(farX - nearX, (farY - nearY) * DEPTH_WEIGHT);
    return {
      target: [(nearX + farX) / 2, (nearY + farY) / 2, 0],
      distance: Math.max(NEAREST, size * DISTANCE_PER_METRE),
    };
  }

  // ---- what to draw

  // Returns everything to draw at a time. On a video, `misses` says whose pose misses him, and
  // `sightingOf` (sighting.ts) returns how surely this view sees a player, by his id.
  at(time: number, misses: Misses | null = null, sightingOf: SightingOf = () => 1): ThingsToDraw {
    const all = this.model.players.map((player): PlayerNow => ({
      ...this.#playerAt(player, time, misses), sighting: sightingOf(player.id),
    }));
    const players = all.filter((player): player is DrawnPlayer => player.joints !== null);
    const weakPlayers = all.flatMap(this.#display.show_weak ? weakPartOf : placedPartOf);
    const isKickerSure = this.kicker !== null && fitsPicture(misses, this.kicker.id);
    const position = ballAtTime(this.ballPoints, time);
    const colour = this.#ballColour();
    const isDoubtful = isBallDoubtful(this.ballPoints, time);
    const way = this.#ballWay(time);
    const placesOf = (points: readonly BallPoint[]) => points.map((point) => point.position);
    return {
      players,
      weakPlayers,
      ball: position && { position, radius: BALL_RADIUS, colour, isDoubtful, isFitted: isBallFitted(this.ballPoints, time) },
      ballTrack: {
        ways: waysByKind(way.filter((point) => !point.isDoubtful)).map(({ kind, points }) => ({ kind, points: placesOf(points) })),
        doubtfulPoints: placesOf(way.filter((point) => point.isDoubtful)),
        colour,
      },
      footPath: isKickerSure ? this.#footPath(time) : [],
      labels: [...this.#speedLabels(time, isKickerSure), ...this.#moveLabels(players)],
    };
  }

  // Returns a player at a time, but for how surely he is seen.
  #playerAt(player: Player, time: number, misses: Misses | null): Omit<PlayerNow, 'sighting'> {
    const strike = player === this.kicker ? this.strike : null;
    return {
      id: player.id,
      name: nameOf(player),
      joints: fitsPicture(misses, player.id) ? this.#bodyAt(this.#sureTracks, player, time) : null,
      wholeJoints: this.#bodyAt(this.#wholeTracks, player, time),
      placedJoints: [...jointsPlacedFromBall(player, time)],
      colour: present(this.colours.get(player.id)),
      kickingJoints: strike ? [strike.hip, strike.knee, strike.ankle, strike.toe] : [],
      kickingColour: this.kickingColour,
    };
  }

  // Returns the points of a player at a time, the pointer only where it is wanted.
  #bodyAt(tracks: ReadonlyMap<Player, Motion>, player: Player, time: number): Body | null {
    const joints = bodyAtTime(present(tracks.get(player)), time);
    if (!joints || this.#display.face) return joints;
    return joints.map((joint, index) => (index === HEAD.pointer ? null : joint));
  }

  #ballColour(): string {
    const isDoubtful = !this.isWhole && this.numbers.ballSpeed.trust !== TRUST.good;
    return isDoubtful ? UNTRUSTED_COLOUR : BALL_COLOUR;
  }

  // Returns the ball's points: all of a kick, or the last second of a whole move.
  #ballWay(time: number): DoubtedBallPoint[] {
    const isShown = (point: BallPoint) => !this.isWhole
      || (point.time <= time && point.time > time - TRAIL_SECONDS);
    return this.ballPoints.filter(isShown);
  }

  // Whether a time lies in the stretch round the kick that has the foot's numbers.
  #isInStrike(time: number): boolean {
    if (!this.strike) return false;
    const { times } = this.strike;
    const HALF_A_FRAME = 0.02; // seconds, at 25 pictures a second
    return time >= times[0] - HALF_A_FRAME && time <= times[times.length - 1] + HALF_A_FRAME;
  }

  // Whether the foot's speed is written beside it: in the new look only while it swings at the ball.
  #hasFootSpeed(time: number): boolean {
    const { footSwing } = this.numbers;
    if (isClassic || !footSwing) return this.#isInStrike(time);
    const present = this.presentTime();
    return present >= footSwing.start && present <= footSwing.end;
  }

  // Returns the path of the kicking ankle, coloured by its speed.
  #footPath(time: number): FootPathPoint[] {
    if (!this.strike || !this.#isInStrike(time)) return [];
    const { curves, footPeak } = this.numbers;
    return this.strike.times.map((instantTime, instant) => {
      const speed = curves?.ankle[instant] ?? 0;
      const share = Math.min(1, speed / (footPeak.value ?? Infinity));
      return {
        position: this.#ankleAt(instantTime),
        colour: mixColours(SLOW_COLOUR, this.kickingColour, share),
        isPast: instantTime <= time,
      };
    });
  }

  // Returns the kicking ankle as it is drawn, or null.
  #ankleAt(time: number): Joint {
    if (!this.kicker || !this.strike) return null;
    const joints = bodyAtTime(present(this.#sureTracks.get(this.kicker)), time);
    return joints?.[this.strike.ankle] ?? null;
  }

  // Returns the speeds that go along with the foot, if the kicker is drawn, and the ball.
  #speedLabels(time: number, isKickerSure: boolean): ReadingLabel<Place>[] {
    if (this.model.comparison) return [];
    const labels: ReadingLabel<Place>[] = [];
    const { isWhole: isQuiet } = this;
    const ownBody = this.kicker?.id;
    const ankle = isKickerSure && this.#hasFootSpeed(time) ? this.#ankleAt(time) : null;
    // the speed is that of the page's clock, like every other reading; the picture may be a moment off
    const { curves } = this.numbers;
    const footSpeed = ankle && curves
      ? readingAt({ times: curves.times, values: curves.ankle }, this.presentTime()) : null;
    if (ankle && footSpeed !== null && this.numbers.footPeak.trust !== TRUST.unreliable) {
      const text = `foot \u2248 ${speedWithUnit(footSpeed)}`;
      labels.push({ point: ankle, text, tone: 'kick', side: -1, ownBody, isQuiet });
    }
    const isJustKicked = time > 0 && (!this.isWhole || time < SPEED_LABEL_SECONDS);
    const ballPosition = isJustKicked && ballAtTime(this.ballPoints, time);
    if (ballPosition) {
      labels.push({ point: ballPosition, side: 1, ownBody, isQuiet, ...this.#ballLabel() });
    }
    return labels;
  }

  // Returns the labels only a whole move has: the names, and how close the nearest defender gets.
  #moveLabels(players: readonly DrawnPlayer[]): Label<Place>[] {
    if (!this.isWhole) return [];
    const names = players.flatMap((player) => nameAboveHead(player, this.#partOf(player)));
    if (isClassic) return [...names, ...this.#nearnessLabel(players)];
    // the first ones have the first choice of a place; the distance is left out where there is none
    names.sort((first, second) => Number(second.isScorer) - Number(first.isScorer));
    return [...names, ...this.#nearnessLabel(players)];
  }

  // Returns whether a player's name is always shown, and whether he scores.
  #partOf({ id }: DrawnPlayer): Pick<NameLabel<Place>, 'isMain' | 'isScorer'> {
    const passer = passerOf(this.model)?.id;
    const { role } = present(this.model.players.find((player) => player.id === id));
    const isScorer = id === this.kicker?.id;
    const isMain = Boolean(this.model.comparison) || isScorer || id === passer || /keeper/.test(role)
      || id === this.nearest?.player.id;
    return { isMain, isScorer };
  }

  // Returns the label that says how close the nearest defender is to the scorer, when he is.
  #nearnessLabel(players: readonly DrawnPlayer[]): DistanceLabel<Place>[] {
    const { nearest, kicker } = this;
    if (!nearest || !kicker) return [];
    if (Math.abs(this.presentTime() - nearest.time) > NEARNESS_LABEL_SECONDS) return [];
    const hipOf = ({ id }: Player) => (
      players.find((other) => other.id === id)?.joints[JOINT.rightHip]
    );
    const [defenderHip, scorerHip] = [hipOf(nearest.player), hipOf(kicker)];
    if (!defenderHip || !scorerHip) return [];
    const text = `${nearest.metres.toFixed(1)} m apart`;
    return [{
      point: middleOf(defenderHip, scorerHip),
      ends: [defenderHip, scorerHip],
      pair: [nearest.player.id, kicker.id],
      text,
      tone: 'ball',
      side: 1,
      isQuiet: true,
    }];
  }

  // Returns the points the free view keeps in the picture: the near post, the keeper, the scorer, the
  // ball, and the defenders as far as they are near the scorer. A lone one far off does not count whole:
  // the picture would be of him. Of a comparison, all its bodies.
  pointsToFrame(time: number): Place[] {
    if (this.model.comparison) {
      const places = this.model.players.map((player) => this.#groundAt(player, time)).filter(isTruthy);
      return places.length ? places.flatMap(standingAt) : [this.#kickerInView(time)];
    }
    const scorer = this.#groundAt(this.kicker, time) ?? this.#ballInView(time);
    const placesOf = (role: RegExp) => this.model.players.filter((player) => role.test(player.role))
      .map((player) => this.#groundAt(player, time)).filter(isTruthy);
    const defenders = placesOf(/defender/).map((place) => {
      const away = Math.hypot(place[0] - scorer[0], place[1] - scorer[1]);
      return away > MARKING_METRES ? mix(scorer, place, MARKING_METRES / away) : place;
    });
    const standing = [scorer, ...placesOf(/keeper/), ...defenders];
    const ball = this.ballPath.length ? [pathAt(this.ballPath, time)] : [];
    return [...NEAR_POST, ...standing.flatMap(standingAt), ...ball];
  }

  // Returns where a player stands on the grass at a time, or null.
  #groundAt(player: Player | null, time: number): Joint {
    const joints = player && bodyAtTime(present(this.#wholeTracks.get(player)), time);
    const hip = joints?.[JOINT.leftHip] ?? joints?.[JOINT.rightHip];
    return hip ? [hip[0], hip[1], 0] : null;
  }

  // Returns the ball's label: its speed, or that the chain does not trust it.
  #ballLabel(): Pick<ReadingLabel<Place>, 'text' | 'tone'> {
    const { value, give, trust } = this.numbers.ballSpeed;
    if (value === null || trust === TRUST.unreliable) {
      return { text: 'ball speed not reliable', tone: 'untrusted' };
    }
    const about = trust === TRUST.good ? '' : '\u2248\u2009';
    const from = isClassic ? 'foot' : 'shot';
    const speed = speedWithUnit(value, isClassic ? null : give);
    return { text: `ball off the ${from} ${about}${speed}`, tone: 'ball' };
  }
}

// Returns what to draw as a player sees it himself: without his own head, and without the labels on him.
export function withoutHeadOf(things: ThingsToDraw, playerId: string): ThingsToDraw {
  const headless = <Shown extends DrawnPlayer>(player: Shown): Shown => (player.id !== playerId ? player : {
    ...player, joints: player.joints.map((joint, index) => (index >= HEAD.centre ? null : joint)),
  });
  return {
    ...things,
    players: things.players.map(headless),
    weakPlayers: things.weakPlayers.map(headless),
    labels: things.labels.filter((label) => !(label.tone === 'name' && label.id === playerId)),
  };
}

// Returns the lowest and the highest point of a player with his name, from where he stands.
const standingAt = ([across, along]: Place): Place[] => (
  [[across, along, 0], [across, along, NAME_HEIGHT]]
);

// Returns what fails the rule of a player, to be drawn faint where it was measured: some of his joints,
// or all of him.
function weakPartOf(player: PlayerNow): WeakPlayer[] {
  const { joints, wholeJoints } = player;
  if (!wholeJoints) return [];
  const sureJoints = joints?.map((joint, index) => (
    isSamePlace(joint, wholeJoints[index]) ? joint : null
  ));
  return [{ ...player, joints: wholeJoints, sureJoints }];
}

// Returns the limbs of a player that go to a joint only the ball placed, to be drawn faint, on the body as
// it is drawn; nothing where he is not drawn.
function placedPartOf(player: PlayerNow): WeakPlayer[] {
  const { joints, wholeJoints, placedJoints } = player;
  if (!joints || !wholeJoints || !placedJoints.length) return [];
  const withPlaced = joints.map((joint, index) => (
    placedJoints.includes(index) ? wholeJoints[index] : joint
  ));
  return [{ ...player, joints: withPlaced, sureJoints: joints }];
}

// Returns the label with a player's name, or nothing where his head or he himself is not seen.
function nameAboveHead(
  { id, name, joints, colour, sighting }: DrawnPlayer,
  part: Pick<NameLabel<Place>, 'isMain' | 'isScorer'>,
): NameLabel<Place>[] {
  const head = joints[HEAD.centre];
  if (!head || sighting === 0) return [];
  return [{ point: head, text: name, tone: 'name', side: 0, colour, id, sighting, ...part }];
}
