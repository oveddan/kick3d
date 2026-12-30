// Tells a run while it is being made. Each result waits its turn and is then shown for good: at a pace that can be
// followed, and quicker where many wait. It never shows a step before its result is there.
import { wholeMoveOf } from '../live/scene_play.js';
import { freshRun } from '../live/run_model.js';
import type { Run } from '../live/run_model.js';
import type { Beat, BeatKind, ShownBeat } from './beats.js';
import { shownRun, waitingBeats } from './beats.js';
import type { Playhead, PlayheadAction } from './director.js';
import { AT_START, withTrail } from './director.js';
import type { LiveStepId } from './live_steps.js';
import { LIVE_ORDER, liveStepsOf } from './live_steps.js';
import { isRunOver } from './run_questions.js';
import type { StoryData } from './story_model.js';
import { storyDataOf } from './story_model.js';
import type { StoryStep } from './story_steps.js';
import type { LiveMoment, Teller } from './teller.js';
import { hasWorkBegun } from './working_on.js';

const GAPS: Readonly<Record<BeatKind, number>> = { shots: 0.2, pick: 0.12, contact: 0.35, camera: 1, joints: 0.05, body: 0.6, motion: 0.5, ball: 0.1, whole: 0.4 }; // seconds before the next
const EASY = 6; // with more than so many waiting it hurries
const LEAST_GAP = 0.2; // of the usual one
const HOLD_AT_END = 5; // seconds: the finished scene stands before the story is told from the start
const SCENE_WAIT = 5; // seconds for the file of the whole move
const LONG_AGO = 1000;
const BALL_SEEN = 5; // seconds: the ball and its distance stand in the kick before the whole move takes over

export class Follower implements Teller {
  data: StoryData = storyDataOf(freshRun(), null);
  steps: readonly StoryStep[] = liveStepsOf(this.data, 'shots', freshRun());
  isFinished = false; // all has been shown for long enough
  private run: Run = freshRun();
  private readonly shown = new Map<string, ShownBeat>();
  private latest: LiveStepId = 'shots'; // the furthest step reached
  private latestSince = 0; // on the clock
  private clock = 0;
  private nextAt = 0;
  private quietSince = 0;
  private current: Playhead = AT_START;
  private announced: Playhead = AT_START;
  private readonly listeners = new Set<() => void>();
  readonly live: LiveMoment;
  constructor(run: Run) {
    this.live = this.momentNow();
    this.run = run;
    this.takeAllAtOnce();
  }
  get playhead(): Playhead { return this.current; }
  readonly announcedPlayhead = (): Playhead => this.announced;
  readonly subscribe = (listener: () => void): (() => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };

  // Most events only count calls. Only results wait for their turn, and `pass` finds those: here there is something to
  // tell at once only where the run broke off, or began its work.
  takeRun(run: Run): void {
    const isTold = run.problem === this.run.problem && hasWorkBegun(run) === hasWorkBegun(this.run);
    this.run = run;
    if (!isTold) this.tell();
  }
  readonly act = (action: PlayheadAction): void => {
    switch (action.type) {
      case 'time passed': this.pass(action.seconds); return;
      case 'go to step': this.show(Math.max(0, Math.min(this.steps.length - 1, action.step)), { isPlaying: true, isAuto: false }); break;
      case 'go to seconds': this.current = { ...this.current, seconds: Math.max(0, action.seconds), isPlaying: false }; break;
      case 'play or pause':
        if (this.current.isPlaying && this.current.isAuto) this.current = { ...this.current, isPlaying: false };
        else this.show(this.steps.length - 1, { isPlaying: true, isAuto: true });
        break;
      case 'start again': this.show(this.steps.length - 1, { isPlaying: true, isAuto: true }); break;
      case 'solver side': this.current = { ...this.current, solverSide: action.side }; break;
      case 'trail': this.current = withTrail(this.current, action.isOn, this.steps); break;
      case 'pace': return; // it goes as fast as the run
    }
    this.announce();
  };

  private momentNow(): LiveMoment {
    const clockNow = () => this.clock;
    return { get clock() { return clockNow(); }, ageOf: (kind, shot) => { const at = this.shown.get(`${kind} ${shot}`)?.at; return at === undefined ? -1 : this.clock - at; } };
  }
  // The page was opened, or loaded again, in the middle of a run: what is already there is put in place at once.
  private takeAllAtOnce(): void {
    this.clock = LONG_AGO;
    for (const beat of waitingBeats(this.run, this.shown)) this.shown.set(beat.key, { ...beat, at: 0 });
    this.renew();
    this.latestSince = 0;
    for (let next = this.nextStep(); next; next = this.nextStep()) this.latest = next;
    this.latestSince = this.latest === 'kick' || this.latest === 'whole' ? this.clock : this.shown.size ? 0 : this.clock;
    this.tell();
    this.show(this.steps.length - 1, {});
    if (this.latest === 'pose' || this.latest === 'cameras' || this.latest === 'kicks') this.current = { ...this.current, seconds: 100 }; // its movements are over
    this.announced = this.current;
  }
  private pass(seconds: number): void {
    if (!this.current.isPlaying) return; // paused: the results wait
    this.clock += seconds;
    this.current = { ...this.current, seconds: this.current.seconds + seconds * (this.steps[this.current.step]?.rate ?? 1) };
    const waiting = waitingBeats(this.run, this.shown);
    if (this.clock >= this.nextAt) {
      const beat = waiting.find((candidate) => this.mayShow(candidate, waiting));
      if (beat) this.play(beat, waiting.length);
    }
    const next = this.nextStep();
    if (next) this.goOn(next);
    this.watchTheEnd(waiting);
  }
  private play(beat: Beat, waiting: number): void {
    this.shown.set(beat.key, { ...beat, at: this.clock });
    const isAnswerOnly = beat.kind === 'camera' && !this.run.cameras.get(beat.shot)?.numbers; // nothing to look at
    this.nextAt = this.clock + (isAnswerOnly ? 0.05 : GAPS[beat.kind]) * Math.max(LEAST_GAP, Math.min(1, EASY / waiting));
    const wasOver = this.data.run.whole?.end != null;
    this.renew();
    if (this.latest === 'whole' && !wasOver && this.data.run.whole?.end) { // all of it is there now: it plays once from the start
      this.latestSince = this.clock;
      if (this.current.isAuto) this.show(this.steps.length - 1, {});
    }
    this.tell();
  }
  private goOn(step: LiveStepId): void {
    this.latest = step;
    this.latestSince = this.clock;
    this.tell();
    if (this.current.isAuto) this.show(this.steps.length - 1, {});
    this.announce();
  }
  // Whether a result can be shown now: the scene has to have come to the step before it, and to have shown that.
  private mayShow({ kind }: Beat, waiting: readonly Beat[]): boolean {
    switch (kind) {
      case 'shots': return true;
      case 'pick': case 'contact': case 'joints': return this.hasBeenAt('shots', 1.6);
      case 'camera': return this.hasBeenAt('kicks', 5);
      case 'body': return this.hasBeenAt('cameras', 3) && !waiting.some((other) => other.kind === 'camera');
      case 'ball': return this.hasBeenAt('pose', 1);
      case 'motion': return this.hasBeenAt('pose', 7);
      case 'whole': return this.hasBeenAt('kick', 7) && this.data.motion !== null;
    }
  }
  private readonly hasBeenAt = (step: LiveStepId, seconds: number) => {
    const ahead = LIVE_ORDER.indexOf(this.latest) - LIVE_ORDER.indexOf(step);
    return ahead > 0 || (ahead === 0 && this.clock - this.latestSince >= seconds);
  };
  // Returns the step after the present one, if its first result is on show.
  private nextStep(): LiveStepId | null {
    const { run, kicks, stands, whole } = this.data;
    switch (this.latest) {
      case 'shots': return kicks.length && this.hasBeenAt('shots', 2.5) ? 'kicks' : null;
      case 'kicks': return stands.length && this.hasBeenAt('kicks', 5.5) ? 'cameras' : null;
      case 'cameras': return run.body && (run.body.joints || !run.body.provisional) ? 'pose' : null;
      case 'pose': return this.data.body && run.motion && (run.motion.joints || !run.motion.provisional) ? 'kick' : null;
      case 'kick': return this.data.motion && (whole || run.whole?.end) && this.clock - (this.shown.get('ball')?.at ?? 0) >= BALL_SEEN ? 'whole' : null;
      case 'whole': return null;
    }
  }
  private renew(): void {
    const run = shownRun(this.run, this.shown);
    this.data = storyDataOf(run, wholeMoveOf(run));
  }
  private readonly show = (step: number, how: Partial<Playhead>): void => { this.current = { ...this.current, step, seconds: 0, solverSide: 'after', ...how }; };
  // The run is over and everything is on show: it stands a while, and then the story can be told from the start.
  private watchTheEnd(waiting: readonly Beat[]): void {
    const isLoading = this.run.whole?.address != null && !this.run.whole.scene;
    const isAtRest = isRunOver(this.run) && !this.run.problem && this.current.isAuto && !waiting.some((beat) => this.mayShow(beat, waiting)) && this.hasShownItsStep();
    if (!isAtRest) { this.quietSince = this.clock; return; }
    if (this.isFinished || this.clock - this.quietSince < HOLD_AT_END + (isLoading ? SCENE_WAIT : 0)) return;
    this.isFinished = true;
    this.announce(true);
  }
  private hasShownItsStep(): boolean {
    const step = this.steps.at(-1);
    return step !== undefined && (step.isRefused || !this.data.clips.length || (this.clock - this.latestSince) * step.rate >= Math.min(step.seconds, 16));
  }
  private tell(): void {
    this.steps = liveStepsOf(this.data, this.latest, this.run);
    this.announce(true);
  }
  private announce(isChanged = false): void {
    const isSame = (['step', 'isPlaying', 'isAuto', 'solverSide', 'hasTrail'] as const).every((name) => this.current[name] === this.announced[name]);
    if (isSame && !isChanged) return;
    this.announced = { ...this.current };
    for (const listener of this.listeners) listener();
  }
}
