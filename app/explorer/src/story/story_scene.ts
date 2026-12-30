// The one scene of the explainer. For every picture it asks the director where the story is and puts everything in its
// place for that moment: nothing here remembers what came before, so the story can be stepped and replayed at will.
import { AmbientLight, Color, DirectionalLight, Quaternion, Scene, SRGBColorSpace, Vector3, WebGLRenderer } from 'three';
import { meanPlace } from '../live/pitch_3d.js';
import { showWords } from '../live_react/use_each_frame.js';
import type { BallSighting, BallSightings } from './ball_sightings.js';
import type { CardContent } from './clip_card.js';
import { ClipCard } from './clip_card.js';
import type { ClipReader } from './clip_reader.js';
import { CloseUpCard } from './close_up_card.js';
import { COLOURS } from './colours.js';
import type { Playhead, SolverSide } from './director.js';
import { PictureFade } from './picture_fade.js';
import type { CardStage, Undone } from './stepping_back.js';
import { BACK_SECONDS, cardStageOf, stillSeconds } from './stepping_back.js';
import { KickTrail } from './kick_trail.js';
import { DrawingLoad } from './drawing_load.js';
import { bodyAt, KickMotion, legColoursOf } from './kick_motion.js';
import type { Label } from './label_layer.js';
import { LabelLayer } from './label_layer.js';
import type { CloseUpPlan, Layouts } from './layouts.js';
import { LINES_FIRST, liveCardPose } from './live_layout.js';
import { OpeningFilm } from './opening_film.js';
import type { LiveMoment, Teller } from './teller.js';
import type { ContactViews } from './contact_views.js';
import { contactViewsOf } from './contact_views.js';
import { PICTURE_WIDTH } from '../show/camera_math.js';
import { CLOSE_UP_TIMES, cropOf, FLY_SECONDS, FLY_STAGGER, layoutsOf } from './layouts.js';
import type { CardPose } from './motion_math.js';
import { clampShare, eased, mixPoses, vectorOf } from './motion_math.js';
import { MovingEye } from './moving_eye.js';
import { Person3d } from './person_3d.js';
import { PitchFloor, ScaleBar } from './pitch_floor.js';
import { shortReason } from './story_words.js';
import { arrivalTimes, firstJointOf, SIGHT_TIMES, SightLines } from './sight_lines.js';
import type { Clip, Stand, StoryData } from './story_model.js';
import { closeUpClipsOf, LEAD_FROM, TOGETHER_FROM } from './story_model.js';
import type { Moment, Pace, StepId, StoryStep } from './story_steps.js';
import { clockWords, CONTACT_TIMES, contactMoment, kickLoop, LEAD_IN, linesLoop, loopTime, previewMoment, togetherLoop, trailLoop, trailMoment, unfinishedMoment, wholeRate } from './story_steps.js';
import { DimensionLines } from './dimension_lines.js';
import { MeasurePanel } from './measure_panel.js';
import { StepNumbers } from './step_numbers.js';
import { disposeLines, GrowingLine } from './thick_lines.js';
import { WholeMove3d } from './whole_move.js';

const MOST_NUMBERED = 18; // shots: with more there is room for the word only, under those set aside
const LIVE_SPEED = 4.5; // per second: a card is there after about 0.6 s
const INTRO_LONGEST = 100; // seconds: a contact shown before that was there when the page was opened
const LONGEST_STEP = 0.1; // seconds: after a stall the story goes on where it was

const REST_IN_LOOP = 3; // of the whole move's own seconds, where it is held and goes round
const BACK_EYE_RATE = 2.4; // how much faster the eye goes while a step is taken away

export interface SceneParts { readonly host: HTMLElement; readonly labels: HTMLElement; readonly clock: HTMLElement; readonly scrubber: HTMLInputElement; readonly panel: HTMLElement }
interface CloseUp { readonly plan: CloseUpPlan; readonly card: CloseUpCard }
interface MeasuredMoment { readonly id: StepId; readonly seconds: number; readonly clock: Moment | null; readonly live: LiveMoment | null; readonly undone: Undone | null; readonly hasAll: boolean; readonly side: SolverSide; readonly hasTrail: boolean }
interface Frustum { readonly stand: Stand; readonly edges: readonly GrowingLine[]; readonly start: number }

// Returns the time from the contact that a step shows, whether it stands at the contact, and the round it is in.
export function clockOf(data: StoryData, id: StepId, seconds: number, pace: Pace, isLive = false, isHeld = false): Moment | null {
  const into = seconds - LEAD_IN[id];
  if (id === 'kicks') return contactMoment(seconds, LEAD_FROM);
  if (id === 'together') return loopTime(togetherLoop(data, pace), Math.max(0, into));
  if (id === 'lines') return into < 0 ? { time: 0, isAtContact: false, round: 0 } : loopTime(linesLoop(data, pace), into);
  if (id === 'kick' && data.motion) return into < 0 ? { time: 0, isAtContact: false, round: 0 } : loopTime(kickLoop(data, pace), into);
  if (id === 'whole' && data.whole && isLive && !data.run.whole?.end) return unfinishedMoment(data.whole, Math.max(0, into), wholeRate(pace)); // it goes round while more of it comes
  if (id === 'whole' && data.whole && isHeld) return loopTime({ from: data.whole.from, to: data.whole.to, rate: wholeRate(pace), hold: 0, rest: REST_IN_LOOP }, Math.max(0, into));
  if (id === 'whole' && data.whole) return { time: Math.min(data.whole.to, data.whole.from + Math.max(0, into) * wholeRate(pace)), isAtContact: false, round: 0 };
  return null;
}
// Returns the second of a step at which its clock shows a time: what the slider asks for.
export function secondsFor(data: StoryData, { seconds, pace, hasTrail }: Playhead, id: StepId, time: number): number {
  if (id === 'whole' && data.whole) return LEAD_IN.whole + (time - data.whole.from) / wholeRate(pace);
  const loop = kickLoop(data, pace);
  const length = (loop.to - loop.from) / loop.rate + loop.hold + loop.rest;
  const round = hasTrail ? 0 : Math.max(0, Math.floor((seconds - LEAD_IN.kick) / length)) % 2;
  return LEAD_IN.kick + round * length + (time - loop.from) / loop.rate + (time > 0 ? loop.hold : 0);
}

// Returns what a card shows when its marks have gone so far: the pitch lines, the ring, and the way into the close-up.
function withoutMarks(content: CardContent, gone: number): CardContent {
  if (!gone) return content;
  const { closeUp, linesShare, ball } = content;
  return { ...content, linesShare: linesShare * (1 - gone), ball: gone > 0.3 ? null : ball, isLit: false, closeUp: closeUp && { ...closeUp, share: closeUp.share * (1 - gone) } };
}

export class StoryScene {
  readonly eye = new MovingEye();
  private data: StoryData;
  private teller: Teller;
  private reader: ClipReader | null = null;
  private film: OpeningFilm | null = null;
  private readonly eyeBefore = { place: new Vector3(), turn: new Quaternion() }; // of the last picture
  private readonly introAt = new Map<number, number>(); // by shot: when its clip could first play, on the clock of the run
  private readonly places = new Map<number, CardPose>(); // where each card is now
  private readonly parts: SceneParts;
  private layouts: Layouts;
  private readonly renderer = new WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  private readonly scene = new Scene();
  private readonly floor = new PitchFloor();
  private readonly labels: LabelLayer;
  private readonly cards = new Map<number, ClipCard>();
  private closeUps: readonly CloseUp[];
  private frustums: readonly Frustum[];
  private sightLines: SightLines;
  private body: Person3d;
  private dimensions: DimensionLines;
  private scale: ScaleBar;
  private numbers: StepNumbers;
  private readonly panel: MeasurePanel;
  private room = 0; // pixels that the scene has moved to the left, for the sheet with the numbers
  private arrivals: ReadonlyMap<number, number>;
  private kick: KickMotion;
  private trail: KickTrail | null = null; // made when it is first asked for
  private whole: WholeMove3d | null;
  private readonly watcher: ResizeObserver;
  private sightings: BallSightings | null = null; // null: not here yet
  private views: ContactViews = new Map();
  private request = 0;
  private latest = 0;
  private readonly fade = new PictureFade();
  private shownStep = -1;
  private shownJumps = 0;
  private strength = 0; // of the pitch
  private pictures = 0;
  readonly load = new DrawingLoad();
  constructor(teller: Teller, parts: SceneParts) {
    this.teller = teller;
    this.data = teller.data;
    this.parts = parts;
    this.labels = new LabelLayer(parts.labels);
    this.layouts = layoutsOf(this.data, teller.live !== null);
    ({ closeUps: this.closeUps, frustums: this.frustums, sightLines: this.sightLines, arrivals: this.arrivals } = this.partsFromCameras());
    this.body = new Person3d(COLOURS.body, legColoursOf(this.data));
    this.panel = new MeasurePanel(parts.panel);
    [this.dimensions, this.scale, this.numbers] = [new DimensionLines(this.data), new ScaleBar(this.data.kickPlace), new StepNumbers(this.data)];
    this.kick = new KickMotion(this.data);
    this.whole = this.data.whole && new WholeMove3d(this.data.whole, !this.data.run.whole?.end);
    this.renderer.outputColorSpace = SRGBColorSpace;
    this.scene.background = new Color(COLOURS.background);
    const sun = new DirectionalLight('#ffffff', 1.6);
    sun.position.set(0.3, -0.5, 1);
    this.scene.add(new AmbientLight('#ffffff', 2.4), sun, this.floor, this.scale, this.body, this.kick, this.dimensions, ...this.cameraParts());
    if (this.whole) this.scene.add(this.whole);
    this.addCards();
    parts.host.prepend(this.renderer.domElement, this.fade.element);
    this.watcher = new ResizeObserver(() => this.resize());
    this.watcher.observe(parts.host);
    this.resize();
    this.makeReady();
    this.request = requestAnimationFrame(this.tick);
  }
  // Another one tells the story from here: the run is finished.
  listenTo(teller: Teller): void { this.teller = teller; this.shownJumps = teller.playhead.jumps; this.takeData(true); }
  // Has the graphics card make ready what comes later: the first picture with something new in it would hang.
  private readonly makeReady = () => { this.renderer.compile(this.scene, this.eye.camera); };
  takeReader(reader: ClipReader, url: string): void {
    this.reader = reader;
    if (this.teller.live) { this.film = new OpeningFilm(url); this.scene.add(this.film.mesh); }
    this.askForPictures();
  }
  private partsFromCameras() {
    return {
      closeUps: this.layouts.closeUps.map((plan) => ({ plan, card: new CloseUpCard() })),
      frustums: this.data.stands.map((stand, index) => ({
        stand, start: 0.5 + index * FLY_STAGGER, edges: Array.from({ length: 4 }, () => new GrowingLine({ colour: COLOURS.frustum, width: 3 })),
      })),
      sightLines: new SightLines(this.data), arrivals: arrivalTimes(this.data),
    };
  }
  private readonly cameraParts = () => [this.sightLines, ...this.closeUps.map(({ card }) => card.mesh), ...this.frustums.flatMap(({ edges }) => edges)];
  private addCards(): void {
    for (const { shot } of this.data.clips) if (!this.cards.has(shot)) {
      const card = new ClipCard();
      this.cards.set(shot, card);
      this.scene.add(card.mesh);
    }
  }
  // Takes over what the teller knows now, and makes anew only the parts that it changes.
  private takeData(isAll = false): void {
    const [before, data] = [this.data, this.teller.data];
    this.data = data;
    this.layouts = layoutsOf(data, this.teller.live !== null);
    this.addCards();
    const camerasOf = ({ run, stands, body, kickingAnkle }: StoryData) => [run.body, run.joints.size, body, kickingAnkle, ...stands.flatMap(({ clips, camera }) => [clips.length, camera])];
    const [old, now] = [camerasOf(before), camerasOf(data)];
    if (isAll || old.length !== now.length || old.some((value, index) => value !== now[index])) {
      for (const part of this.cameraParts()) { this.scene.remove(part); disposeLines(part); }
      for (const { card } of this.closeUps) card.dispose();
      ({ closeUps: this.closeUps, frustums: this.frustums, sightLines: this.sightLines, arrivals: this.arrivals } = this.partsFromCameras());
      this.scene.add(...this.cameraParts());
    }
    if (isAll || before.ball !== data.ball || before.motion !== data.motion || before.run.solved !== data.run.solved) {
      this.scene.remove(this.kick);
      disposeLines(this.kick);
      this.kick = new KickMotion(data);
      this.scene.add(this.kick);
      if (this.trail) { this.scene.remove(this.trail); disposeLines(this.trail); this.trail = null; }
    }
    if (isAll || before.kickingAnkle !== data.kickingAnkle) {
      this.scene.remove(this.body);
      this.body = new Person3d(COLOURS.body, legColoursOf(data));
      this.scene.add(this.body);
    }
    if (before.run.whole !== data.run.whole || before.whole !== data.whole) {
      if (this.whole) { this.scene.remove(this.whole); disposeLines(this.whole); }
      this.whole = data.whole && new WholeMove3d(data.whole, !data.run.whole?.end);
      if (this.whole) this.scene.add(this.whole);
    }
    for (const part of [this.dimensions, this.scale]) { this.scene.remove(part); disposeLines(part); }
    [this.dimensions, this.scale, this.numbers] = [new DimensionLines(data), new ScaleBar(data.kickPlace), new StepNumbers(data)];
    this.scene.add(this.dimensions, this.scale);
    this.makeReady();
    this.askForPictures();
  }
  private askForPictures(): void {
    if (!this.sightings) return;
    const { clips, kicks, views, stands, leaving } = this.data;
    const isLive = this.teller.live !== null;
    const balls = new Map(views.flatMap((clip) => { const ball = this.ballIn(clip); return ball ? [[clip.shot, ball] as const] : []; }));
    // the crop of a clip stays the one it had first: a new one would make its picture jump
    this.views = new Map([...contactViewsOf(isLive ? kicks : views, balls), ...isLive ? this.views : []]);
    this.reader?.want(clips, isLive ? kicks.filter(({ shot }) => !leaving.has(shot)) : views, stands.flatMap(closeUpClipsOf).flatMap((clip) => (clip.joints ? [{ clip, crop: cropOf(clip.joints) }] : [])), this.views, isLive ? clips.filter((clip) => !clip.camera && !this.reader?.hasClip(clip)) : []);
  }
  // Takes what the run saw in its contact pictures: only then is it known which parts of them to read.
  takeSightings(sightings: BallSightings): void { this.sightings = sightings; this.askForPictures(); }
  get picturesDrawn(): number { return this.pictures; }
  dispose(): void {
    cancelAnimationFrame(this.request);
    this.watcher.disconnect();
    this.labels.clear();
    this.film?.dispose();
    for (const card of this.cards.values()) card.dispose();
    for (const { card } of this.closeUps) card.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.fade.element.remove();
  }

  private resize(): void {
    const { clientWidth, clientHeight } = this.parts.host;
    if (!clientWidth || !clientHeight) return;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, this.load.plan.mostPixels));
    this.renderer.setSize(clientWidth, clientHeight, false);
    this.eye.resize(clientWidth, clientHeight);
  }
  private readonly tick = (now: number): void => {
    this.request = requestAnimationFrame(this.tick); // first: a drawing that fails once must not be the last
    if (now - this.latest < this.load.plan.milliseconds) return;
    if (this.load.note(now - this.latest)) this.resize();
    const seconds = Math.min(LONGEST_STEP, (now - this.latest) / 1000);
    this.latest = now;
    this.teller.act({ type: 'time passed', seconds, isReady: this.isReadyFor(this.teller.steps[this.teller.playhead.step]?.id) });
    this.draw(seconds);
  };

  // No card comes up, goes into a close-up or plays before its pictures are there.
  private isReadyFor(id: StepId | undefined): boolean {
    if (id === 'whole' || (id === 'kick' && this.teller.playhead.direction === 'back')) return true; // no picture of the video in it
    if (!this.reader || !this.sightings) return false;
    return id === 'filter' || (id === 'shots' ? this.reader.hasStills(this.data.clips) : this.reader.isReady);
  }
  private draw(passed: number): void {
    if (this.teller.data !== this.data) this.takeData();
    const { playhead, steps, live } = this.teller;
    this.fadeFromLatest(playhead.jumps);
    const { pace, isAuto, direction, hasTrail } = playhead;
    const step = steps[playhead.undone ? playhead.undone.step - 1 : playhead.step];
    if (!step) return;
    const { id } = step;
    const stepSeconds = playhead.undone ? step.settled : playhead.seconds;
    const seconds = direction === 'back' ? stillSeconds(id, stepSeconds) : stepSeconds;
    if (this.shownStep !== playhead.step) { this.shownStep = playhead.step; this.eye.letGo(); }
    const isTrail = hasTrail && id === 'kick' && this.data.motion !== null;
    const clock = isTrail ? trailMoment(trailLoop(this.data, pace), seconds, direction === 'back') : live && (id === 'kicks' || id === 'cameras') ? loopTime(togetherLoop(this.data, 'normal'), live.clock) : clockOf(this.data, id, seconds, pace, live !== null, !isAuto);
    const undone = this.undoneOf(playhead, steps);
    const { clientWidth: width, clientHeight: height } = this.parts.host;
    this.eyeBefore.place.copy(this.eye.camera.position);
    this.eyeBefore.turn.copy(this.eye.camera.quaternion);
    const wantedEye = isTrail ? this.layouts.trailEyeAt(seconds, (width - 2 * this.room) / Math.max(1, height)) : this.layouts.eyeAt(id, seconds, clock?.time ?? 0, width / Math.max(1, height));
    this.eye.follow(wantedEye, passed, undone ? BACK_EYE_RATE : step.rate);
    const onPitch = (id === 'cameras' && seconds > 0.3) || id === 'pose' || id === 'kick' || id === 'whole';
    this.strength += ((onPitch ? 1 : 0) - this.strength) * Math.min(1, passed * 2 * (undone ? BACK_EYE_RATE : step.rate));
    this.floor.setStrength(this.strength);

    this.eye.camera.updateMatrixWorld();
    const labels = new Map<string, Label>();
    this.film?.show(live !== null && !this.data.clips.length, this.layouts.cellOf(0, 1), passed);
    const cards = cardStageOf({ id, seconds, clock, opensFromCloseUp: step.opensFromCloseUp === true }, undone, this.data);
    for (const clip of this.data.clips) {
      if (live) this.showLiveCard(clip, id, seconds / step.rate, passed, clock, live, labels); else this.showCard(clip, cards, passed, labels);
    }
    // what a step added in 3D goes as what the one before it has comes
    const { back = 0 } = undone ?? {};
    const isGoing = (gone: StepId) => undone?.id === gone;
    this.showFrustums(isGoing('cameras') ? 'cameras' : id, isGoing('cameras') ? cards.seconds : seconds, live, labels, isGoing('pose') ? back : 1);
    const pose = undone && isGoing('pose') ? { id: undone.id, seconds: stillSeconds('pose', undone.seconds), strength: 1 - back } : { id, seconds, strength: isGoing('kick') ? back : 1 };
    this.showCloseUps(pose.id, pose.seconds, pose.strength, labels);
    this.showBody(pose.id, pose.seconds, pose.strength);
    if (undone && isGoing('kick')) this.showKick('kick', undone.seconds, playhead, undone.clock, 1 - back, labels);
    else this.showKick(id, seconds, playhead, clock, isGoing('whole') ? back : 1, labels);
    if (undone && isGoing('whole')) this.showWhole('whole', undone.seconds, undone.clock?.time ?? 0, 1 - back, height);
    else this.showWhole(id, seconds, clock?.time ?? 0, 1, height);
    this.showMeasures({ id, seconds, clock, live, undone, hasAll: direction === 'back' || (live !== null && !hasTrail), side: playhead.solverSide, hasTrail }, passed, width, height, labels);
    this.showClock(id, clock, step.isRefused || (live !== null && (id === 'kicks' || id === 'cameras' || this.data.kicks.length < 2) && id !== 'kick' && id !== 'whole'));
    this.eye.camera.updateMatrixWorld();
    this.labels.show(labels, this.eye.camera, width, height, 2 * this.room);
    this.renderer.render(this.scene, this.eye.camera);
    this.pictures++;
  }

  // The lengths in the scene, and the sheet with the big numbers. `hasAll`: at once, and not as the story reaches each.
  private showMeasures(moment: MeasuredMoment, passed: number, width: number, height: number, labels: Map<string, Label>): void {
    const { undone, live, side } = moment;
    const isGoing = undone !== null && (undone.id === 'cameras' || undone.id === 'kick' || undone.id === 'whole');
    const { id, seconds, clock } = isGoing ? undone : moment;
    const strength = isGoing ? 1 - undone.back : undone ? undone.back : 1;
    const reached = this.numbers.reachedAt(id, seconds, clock, moment.hasAll);
    const right = new Vector3(1, 0, 0).applyQuaternion(this.eye.camera.quaternion).setZ(0).normalize();
    this.dimensions.showKick({ share: reached, strength: id === 'kick' ? strength : 0, right, side, hasGoalLine: !moment.hasTrail || !this.data.motion, beside: moment.hasTrail ? this.trail?.heightBeside(right) ?? null : null }, labels);
    const landed = Math.max(0, ...this.frustums.map(({ start }) => start)) + FLY_SECONDS + 0.3;
    const hasLanded = (shot: number) => (live ? eased(live.ageOf('camera', shot), LINES_FIRST + 1, 0.8) : 1);
    this.dimensions.showCameras(live ? 100 : seconds - landed, id === 'cameras' ? strength : 0, hasLanded, labels);
    const time = clock?.time ?? 0;
    const ball = this.whole?.ballNow ?? null;
    this.dimensions.showWhole(time, id === 'whole' && this.data.whole ? strength * eased(seconds, 0.4, 0.8) : 0, ball, labels);
    const scale = this.strength * (id === 'whole' ? strength : 0);
    this.scale.show(scale);
    // its words make way for the ball's own, when it comes near
    const clear = ball ? eased(Math.hypot(ball.x - this.scale.labelPlace.x, ball.y - this.scale.labelPlace.y), 5, 3) : 1;
    if (scale * clear > 0.01) labels.set('scale', { words: '5 m', place: this.scale.labelPlace, opacity: scale * clear, look: 'ruler measure' });

    // the chart of a whole trail stands at the contact, as the body does that is drawn in full
    const chartClock = moment.hasTrail && id === 'kick' && clock && clock.round > 0 ? { ...clock, time: 0 } : clock;
    const content = this.numbers.contentAt(id, seconds, chartClock, side, moment.hasAll);
    const panelWidth = this.panel.show(content, strength * eased(seconds, 0.3, 0.7));
    this.room += (strength * panelWidth / 2 - this.room) * Math.min(1, passed * 5);
    if (this.room > 1) this.eye.camera.setViewOffset(width, height, this.room, 0, width, height); else this.eye.camera.clearViewOffset();
    this.parts.host.style.setProperty('--room', `${this.room.toFixed(1)}px`);
    this.parts.host.style.setProperty('--sheet', `${panelWidth}px`);
  }
  // Returns the step that is being taken away, with its clock stopped.
  private undoneOf({ undone, pace, isAuto, hasTrail }: Playhead, steps: readonly StoryStep[]): Undone | null {
    const id = undone && steps[undone.step]?.id;
    if (!id) return null;
    return { id, seconds: undone.seconds, clock: hasTrail && id === 'kick' && this.data.motion ? trailMoment(trailLoop(this.data, pace), undone.seconds, true) : clockOf(this.data, id, undone.seconds, pace, false, !isAuto), back: eased(undone.passed, 0, BACK_SECONDS[id]), opensFromCloseUp: steps[undone.step]?.opensFromCloseUp === true };
  }
  // At a jump the picture before it is drawn once more, to fade over what comes.
  private fadeFromLatest(jumps: number): void {
    if (jumps === this.shownJumps) return;
    this.shownJumps = jumps;
    if (!this.pictures) return;
    this.renderer.render(this.scene, this.eye.camera);
    this.fade.start(this.renderer.domElement);
  }

  // ---- the cards

  private showCard(clip: Clip, { id, seconds, clock, opacity, gone, opensFromCloseUp }: CardStage, passed: number, labels: Map<string, Label>): void {
    const card = this.cards.get(clip.shot);
    if (!card) return;
    const place = this.layouts.cardAt(clip, id, seconds);
    const pose = { ...place, opacity: place.opacity * opacity };
    this.places.set(clip.shot, pose);
    card.place(pose);
    if (!card.mesh.visible) return;
    card.show(withoutMarks(this.contentOf(clip, id, seconds, clock, opensFromCloseUp), gone), passed, this.isItsTurn(clip));
    this.labelCard(clip, id, seconds, pose, labels);
  }
  private readonly isItsTurn = ({ shot }: Clip) => (this.pictures + shot) % this.load.plan.clipTurns === 0;
  // While the run is being made: the card is on its way to where its latest result puts it, and plays when it can.
  private showLiveCard(clip: Clip, id: StepId, stepSeconds: number, passed: number, clock: Moment | null, live: LiveMoment, labels: Map<string, Label>): void {
    const card = this.cards.get(clip.shot);
    if (!card) return;
    const hasPicture = this.reader?.stillOf(clip.shot) != null;
    const target = liveCardPose(clip, { data: this.data, layouts: this.layouts, live, id, stepSeconds, eye: this.eye.camera });
    const wanted = hasPicture ? target : { ...target, opacity: 0 };
    const latest = this.places.get(clip.shot) ?? { ...wanted, opacity: 0 };
    const pose = mixPoses(target.isInView ? this.goneAlong(latest) : latest, wanted, 1 - Math.exp(-LIVE_SPEED * passed));
    this.places.set(clip.shot, pose);
    card.place(pose);
    if (!card.mesh.visible) return;
    card.show(this.liveContentOf(clip, id, clock, live), passed, this.isItsTurn(clip));
    const isFlying = id === 'cameras' && clip.camera !== null && live.ageOf('camera', clip.shot) > LINES_FIRST;
    if ((id === 'shots' || id === 'kicks' || id === 'cameras') && !isFlying) {
      const label = this.labelUnder(clip, pose, this.data.leaving.get(clip.shot) ?? '');
      const isAway = clampShare(pose.centre.distanceTo(wanted.centre) / (0.6 * wanted.width)); // no words while cards pass over each other
      labels.set(`card ${clip.shot}`, { ...label, opacity: label.opacity * (1 - isAway) });
    }
  }
  // Returns a place moved as the eye has moved since the last picture.
  private goneAlong(pose: CardPose): CardPose {
    const { position, quaternion } = this.eye.camera;
    const turned = quaternion.clone().multiply(this.eyeBefore.turn.clone().invert());
    return { ...pose, centre: pose.centre.clone().sub(this.eyeBefore.place).applyQuaternion(turned).add(position), turn: turned.clone().multiply(pose.turn) };
  }
  private liveContentOf(clip: Clip, id: StepId, clock: Moment | null, live: LiveMoment): CardContent {
    const still = this.previewContent(clip, live) ?? this.stillOf(clip);
    if (clip.contactFrame === null) return still;
    const answered = live.ageOf('camera', clip.shot);
    if (clip.camera && id !== 'kicks' && id !== 'shots') return { ...this.stillOf(clip), lines: clip.camera, linesShare: eased(answered, 0, 1), isLit: answered > LINES_FIRST + 0.5 && answered < LINES_FIRST + 1.1 };
    const seconds = this.introSeconds(clip, live);
    if (seconds < 0 || !clock) return still;
    const zoomedAt = CONTACT_TIMES.play - TOGETHER_FROM + CONTACT_TIMES.zoom + CONTACT_TIMES.zoomLength + CONTACT_TIMES.hold;
    if (seconds < zoomedAt + 0.8 && id === 'kicks') {
      const content = this.contactContent(clip, contactMoment(seconds, TOGETHER_FROM));
      return content ? { ...content, closeUp: content.closeUp && { ...content.closeUp, share: content.closeUp.share - eased(seconds, zoomedAt, 0.7) } } : still;
    }
    const playing = this.playingContent(clip, clock);
    return playing ? { ...playing, foot: id === 'kicks' ? this.footOf(clip, Number(playing.pictureName)) : null } : still;
  }
  // The clip plays up to its contact and stops there, with a ring on the ball; then the card goes into the close-up.
  private contactContent(clip: Clip, moment: Moment): CardContent | null {
    const playing = this.reader?.playingAt(clip, moment.time, clip.contactFrame ?? clip.zeroFrame);
    if (!playing) return null;
    const { isAtContact, held = 0 } = moment;
    return {
      ...this.stillOf(clip), picture: playing.picture, pictureName: String(playing.frame), stretch: 'up to the contact', isLit: isAtContact && held < 0.9,
      ball: isAtContact ? this.ballIn(clip) : null, pulse: eased(held, 0, 0.6), closeUp: this.closeUpOn(clip, eased(held, CONTACT_TIMES.zoom, CONTACT_TIMES.zoomLength)),
    };
  }
  // Returns the seconds since a clip of a run that is being made could play; negative: not yet.
  private introSeconds(clip: Clip, live: LiveMoment): number {
    if (live.ageOf('contact', clip.shot) > INTRO_LONGEST) return Infinity;
    if (!this.introAt.has(clip.shot) && this.reader?.hasClip(clip)) this.introAt.set(clip.shot, live.clock);
    return live.clock - (this.introAt.get(clip.shot) ?? Infinity);
  }
  private previewContent(clip: Clip, live: LiveMoment): CardContent | null {
    const { time, round } = previewMoment(this.data.framesPerSecond, live.clock);
    const playing = this.reader?.previewAt(clip, time);
    return playing ? { ...this.stillOf(clip), picture: playing.picture, pictureName: String(playing.frame), stretch: `preview ${round}` } : null;
  }
  private stillOf(clip: Clip): CardContent {
    return { picture: this.reader?.stillOf(clip.shot) ?? null, pictureName: `still ${clip.stillFrame}`, stretch: `still ${clip.stillFrame}`, lines: null, linesShare: 0, ball: null, pulse: 1, isLit: false };
  }
  private playingContent(clip: Clip, clock: Moment): CardContent | null {
    const playing = this.reader?.playingAt(clip, clock.time);
    return playing ? { ...this.stillOf(clip), picture: playing.picture, pictureName: String(playing.frame), stretch: `round ${clock.round}`, isLit: clock.isAtContact, ...this.contactMarks(clip, playing.frame, clock) } : null;
  }
  private contentOf(clip: Clip, id: StepId, seconds: number, clock: Moment | null, opensFromCloseUp = false): CardContent {
    const still = this.stillOf(clip);
    if (clip.contactFrame === null || id === 'shots' || id === 'filter') return still;
    if (id === 'kicks') return this.contactContent(clip, contactMoment(seconds, LEAD_FROM)) ?? still;
    if (id === 'together') {
      if (seconds < LEAD_IN.together || !clock) return { ...still, ...this.leavingCloseUp(clip, seconds, LEAD_IN.together) };
      const playing = this.playingContent(clip, clock);
      return playing ? { ...playing, foot: this.footOf(clip, Number(playing.pictureName)) } : still;
    }
    if (id === 'lines') {
      const linesShare = eased(seconds, 0.4, 1.2);
      // a clip with a camera for its contact picture only stands still on that picture
      const playing = clip.cameras.size > 1 && clock && seconds > LEAD_IN.lines ? this.playingContent(clip, clock) : null;
      if (!playing) return { ...still, lines: clip.cameras.size > 1 ? this.cameraNear(clip, clip.zeroFrame) : clip.camera, linesShare, ...(opensFromCloseUp && this.leavingCloseUp(clip, seconds, LEAD_IN.lines)) };
      return { ...playing, lines: this.cameraNear(clip, Number(playing.pictureName)), linesShare };
    }
    return { ...still, lines: clip.camera, linesShare: 1, isLit: id === 'cameras' && this.isLanding(clip, seconds) };
  }
  private readonly cameraNear = (clip: Clip, frame: number) => clip.cameras.get(frame) ?? null;
  // The way out of the close-up of the contact, with the ball still marked: over once the clock of the step starts.
  private leavingCloseUp(clip: Clip, seconds: number, leadIn: number): Pick<CardContent, 'ball' | 'closeUp'> {
    return seconds < leadIn ? { ball: this.ballIn(clip), closeUp: this.closeUpOn(clip, 1 - eased(seconds, 0, leadIn * 0.9)) } : { ball: null, closeUp: null };
  }
  private closeUpOn(clip: Clip, share: number): CardContent['closeUp'] {
    const area = this.views.get(clip.shot)?.wide;
    return area && share > 0 ? { area, picture: this.reader?.contactOf(clip.shot) ?? null, share } : null;
  }
  // Returns the ring that closes in on the ball while the clips stand at the contact: on the frame it was seen in only.
  private contactMarks(clip: Clip, frame: number, { isAtContact, held = 0 }: Moment): Pick<CardContent, 'ball' | 'pulse'> {
    return { ball: isAtContact && frame === clip.contactFrame ? this.ballIn(clip) : null, pulse: eased(held, 0, 0.35) };
  }
  private footOf(clip: Clip, frame: number): CardContent['foot'] {
    const area = this.views.get(clip.shot)?.foot;
    const picture = this.reader?.footAt(frame);
    return area && picture ? { area, picture, isLeft: area.left + area.width / 2 > PICTURE_WIDTH * 0.4 } : null; // in the corner away from him
  }
  private isLanding(clip: Clip, seconds: number): boolean {
    const landed = (this.frustums.find(({ stand }) => stand.shown === clip)?.start ?? Infinity) + FLY_SECONDS;
    return seconds > landed - 0.1 && seconds < landed + 0.5;
  }
  // Returns the ball in the contact picture: as the run saw it.
  private ballIn(clip: Clip): BallSighting | null {
    const seen = this.sightings?.get(clip.shot);
    if (seen) return seen;
    const view = this.data.ball?.views.find(({ shot }) => shot === clip.shot);
    return view?.at_contact && view.xy ? { centre: view.xy, radius: 9 } : null;
  }
  private labelCard(clip: Clip, id: StepId, seconds: number, pose: CardPose, labels: Map<string, Label>): void {
    if (id === 'cameras' || id === 'pose') return;
    const reason = this.data.leaving.get(clip.shot);
    const words = id === 'filter' && reason && seconds > this.layouts.setAsideAt(reason) + 0.2 ? reason : id === 'lines' && clip.cameras.size < 2 ? 'held' : '';
    const label = this.labelUnder(clip, pose, words, id !== 'shots' && id !== 'filter');
    const soon = this.layouts.cardAt(clip, id, seconds + 0.3).centre.distanceTo(this.layouts.cardAt(clip, id, seconds).centre);
    labels.set(`card ${clip.shot}`, { ...label, opacity: label.opacity * (1 - clampShare(3 * soon / pose.width - 0.2)) }); // no words while cards pass over each other
  }
  // Returns the number of a card, and why it leaves where it does.
  private labelUnder(clip: Clip, pose: CardPose, words: string, isFew = false): Label {
    const place = pose.centre.clone().add(new Vector3(0, -pose.height / 2 - 0.02 * pose.width, 0).applyQuaternion(pose.turn));
    const isNamed = this.data.clips.length <= MOST_NUMBERED || !this.data.leaving.has(clip.shot);
    // the words stay readable on a card that has gone dim, and leave with it
    const name = isFew ? `Shot ${clip.name}` : clip.name;
    return { words: words ? isNamed ? `${name}${isFew ? ', ' : '  '}${words}` : shortReason(words) : name, place, opacity: Math.min(1, pose.opacity * (words ? 2.6 : 1)), look: this.data.leaving.has(clip.shot) && words ? 'under dim' : 'under' };
  }

  // ---- the cameras

  private showFrustums(id: StepId, seconds: number, live: LiveMoment | null, labels: Map<string, Label>, strength: number): void {
    const isShown = id === 'cameras' || id === 'pose';
    for (const { stand, edges, start } of this.frustums) {
      const card = (live && this.places.get(stand.shown.shot)) ?? this.layouts.cardAt(stand.shown, 'cameras', id === 'cameras' ? seconds : Infinity);
      const there = id !== 'cameras' ? 1 : live ? eased(live.ageOf('camera', stand.shown.shot), LINES_FIRST + 0.5, 0.6) : eased(seconds, start + FLY_SECONDS * 0.6, 0.6);
      const opacity = strength * (!isShown ? 0 : id === 'pose' ? 1 - eased(seconds, 0, 1) : there);
      const apex = vectorOf(stand.place);
      edges.forEach((edge, corner) => {
        const local = new Vector3((corner % 2 ? 0.5 : -0.5) * card.width, (corner < 2 ? 0.5 : -0.5) * card.height, 0);
        edge.show(apex, local.applyQuaternion(card.turn).add(card.centre), 1, opacity);
      });
      if (opacity > 0) labels.set(`camera ${stand.shown.shot}`, { words: `${stand.clips.length > 1 ? 'Shots' : 'Shot'} ${stand.clips.map(({ name }) => name).join(' and ')}`, place: apex.clone(), opacity, look: 'camera above' });
    }
    if (id === 'cameras' && this.data.isPlaceKnown) labels.set('kick', { words: 'the kick', place: vectorOf(this.data.kickPlace).setZ(1), opacity: strength * eased(seconds, 0.6, 0.6), look: 'kick above' });
  }

  // ---- the joints, and the lines of sight that make the body

  private showCloseUps(id: StepId, seconds: number, strength: number, labels: Map<string, Label>): void {
    const { appear, toWindows, fly } = CLOSE_UP_TIMES;
    this.closeUps.forEach(({ plan: { clip, crop, window, inRow }, card }, index) => {
      const pose = mixPoses(inRow, window, eased(seconds, toWindows + index * 0.12, fly));
      const isLeft = this.data.body !== null && !clip.isInBody;
      const opacity = id === 'pose' ? strength * eased(seconds, appear + index * 0.15, 0.7) * (isLeft ? 0.6 : 1) : id === 'kick' ? 1 - eased(seconds, 0, 0.9) : 0;
      card.place({ ...(id === 'kick' ? window : pose), opacity });
      if (!card.mesh.visible || !clip.joints) return;
      card.show(this.reader?.closeUpOf(clip.shot) ?? null, clip.joints, crop, id === 'kick' ? 1 : clampShare((seconds - 1.2 - index * 0.1) / 1.8), !isLeft);
      const { name } = clip;
      if (id === 'pose' && seconds < toWindows + fly) {
        const under = pose.centre.clone().add(new Vector3(0, -pose.height / 2 - 0.05, 0).applyQuaternion(pose.turn));
        labels.set(`close-up ${clip.shot}`, { words: isLeft ? `Shot ${name}, ${clip.leftOut || 'left out'}` : `Shot ${name}`, place: under, opacity, look: isLeft ? 'under dim' : 'under' });
      }
    });
  }
  private showBody(id: StepId, seconds: number, strength: number): void {
    const { body, motion } = this.data;
    const isPose = id === 'pose';
    // where the motion was refused, the body at contact is all there is: it stays
    const staysOn = id === 'kick' && !motion;
    this.sightLines.show(isPose ? seconds : Infinity, strength);
    const doubtful = new Set(body?.doubtful.map((name) => body.names.indexOf(name)));
    const opacity = isPose || staysOn ? strength * (body?.provisional ? 0.55 : 1) : 0;
    this.body.show(body?.joints ?? null, {
      thickness: 0.042, opacity, pale: doubtful,
      arrived: (joint) => (staysOn ? 1 : eased(seconds, (this.arrivals.get(joint) ?? SIGHT_TIMES.fade) - 0.15, 0.5)),
    });
  }

  // ---- the kick and the whole move

  private showKick(id: StepId, seconds: number, { solverSide, hasTrail }: Playhead, clock: Moment | null, strength: number, labels: Map<string, Label>): void {
    const { motion, motionBefore, ball, kickingAnkle } = this.data;
    const isBefore = motionBefore !== null && solverSide === 'before';
    this.parts.host.dataset.side = isBefore ? 'before' : 'after';
    this.kick.show(isBefore ? motionBefore : motion, isBefore, clock?.time ?? 0, id === 'kick' && motion ? strength : 0, !hasTrail ? 'none' : clock && clock.round > 0 ? 'complete' : 'growing');
    if (hasTrail && !this.trail && id === 'kick' && motion) { this.trail = new KickTrail(this.data); this.scene.add(this.trail); }
    this.trail?.show(clock, isBefore ? 'before' : 'after', hasTrail && id === 'kick' && motion ? strength : 0, this.eye.camera.quaternion, new Vector3(1, 0, 0).applyQuaternion(this.eye.camera.quaternion).setZ(0).normalize(), labels);
    const now = id === 'kick' && motion && motionBefore ? bodyAt(isBefore ? motionBefore : motion, clock?.time ?? 0)?.body.filter((joint) => joint !== null) : undefined;
    if (now?.length && !hasTrail) labels.set('side', { words: isBefore ? 'before the body solver' : 'after the body solver', place: vectorOf(meanPlace(now)).setZ(Math.max(...now.map(([, , up]) => up)) + 0.35), opacity: strength * eased(seconds, 0.5, 0.5), look: 'player above' });
    const contact = ball?.contact?.position;
    if (id === 'pose' && contact && seconds > SIGHT_TIMES.ankle + SIGHT_TIMES.ankleGrow && firstJointOf(this.data) === kickingAnkle) {
      this.kick.showBallOnly(contact, eased(seconds, SIGHT_TIMES.ankle + SIGHT_TIMES.ankleGrow, 0.5));
      labels.set('ankle', { words: 'kicking ankle', place: vectorOf((kickingAnkle === null ? null : this.data.body?.joints[kickingAnkle]) ?? contact).add(new Vector3(0, 0, -0.18)), opacity: 1 - eased(seconds, SIGHT_TIMES.others + 0.5, 0.6), look: 'under' });
    } else if (id === 'kick' && !motion && contact) this.kick.showBallOnly(contact, 1);
  }
  private showWhole(id: StepId, seconds: number, time: number, strength: number, height: number): void {
    const metresPerPixel = 2 * this.eye.distance * Math.tan(this.eye.camera.fov * Math.PI / 360) / Math.max(1, height);
    this.whole?.show(time, id === 'whole' ? strength * eased(seconds, 0, 0.8) : 0, metresPerPixel);
  }

  // ---- the clock over the scene, and the slider

  private showClock(id: StepId, clock: Moment | null, isRefused: boolean): void {
    const { clock: element, scrubber } = this.parts;
    const isShown = clock !== null && !isRefused;
    element.style.opacity = isShown ? '1' : '0';
    if (!isShown) return;
    const { from: start, to: end } = trailLoop(this.data, 'normal');
    const isWholeTrail = id === 'kick' && this.teller.playhead.hasTrail && clock.round > 0;
    showWords(element, isWholeTrail ? `${(-start).toFixed(1)} s before contact to ${end.toFixed(1)} s after` : clockWords(clock.time));
    element.classList.toggle('contact', Math.abs(clock.time) < 0.009);
    if ((id !== 'kick' && id !== 'whole') || document.activeElement === scrubber && this.teller.playhead.isPlaying === false) return;
    const [from, to] = id === 'whole' && this.data.whole ? [this.data.whole.from, this.data.whole.to] : [kickLoop(this.data, 'normal').from, kickLoop(this.data, 'normal').to];
    scrubber.min = String(from);
    scrubber.max = String(to);
    scrubber.value = String(clock.time);
  }
}
