// The steps of the explainer for one run: what each says, how long it takes, and where the story has to stop. Pure.
import { besideContact, capitalised, plural, speedWords } from '../live/wording.js';
import { hipHeightAtContact, isKickOver, isWholeRefused } from '../live/run_facts.js';
import { present } from '../show/type_helpers.js';
import type { PlayedScene } from '../live/scene_play.js';
import type { StoryData } from './story_model.js';
import { PREVIEW_SECONDS, TOGETHER_FROM, TOGETHER_TO } from './story_model.js';
import { feetWords } from './measurements.js';
import { captionBack, NUMBERS, settledAt } from './stepping_back.js';
import { LEAVING, solverWords, whyMotionRefused } from './story_words.js';

export type StepId = 'shots' | 'filter' | 'kicks' | 'together' | 'lines' | 'cameras' | 'pose' | 'kick' | 'whole';
export interface StoryStep {
  readonly id: StepId;
  readonly caption: string; // one short sentence, over the scene
  readonly captionBack: string; // the same for somebody who comes back to it from the step after
  readonly line: string; // for the list at the side, which keeps it
  readonly seconds: number; // of the step's own time
  readonly settled: number; // the second at which all that it adds is there
  readonly rate: number; // how fast its own time passes: 2 is two of its seconds in one
  readonly replacesLine?: boolean; // its line says all that the one before it does
  readonly isWorking?: boolean; // the run is still at it
  readonly isRefused: boolean; // the run gave no result here: the story ends with it
  readonly opensFromCloseUp?: boolean; // the step before it ends in the close-ups of the contact: this one first goes out of them
  readonly staysAtEnd?: boolean; // the story holds here once it is over, and does not begin again
}
type Draft = Omit<StoryStep, 'isRefused' | 'rate' | 'settled' | 'captionBack'> & { readonly isRefused?: boolean };

// ---- how the clock runs inside a step

// A stretch of time that is played over and over, with a stop at the contact.
export interface Loop { readonly from: number; readonly to: number; readonly rate: number; readonly hold: number; readonly rest: number }
export const loopSeconds = ({ from, to, rate, hold, rest }: Loop) => (to - from) / rate + hold + rest;
// Returns the seconds from the contact that a loop shows, and whether it stands at the contact.
export interface Moment { readonly time: number; readonly isAtContact: boolean; readonly round: number; readonly held?: number } // held: seconds that it has stood at the contact
export function loopTime(loop: Loop, seconds: number): Moment {
  const { from, to, rate, hold } = loop;
  const length = loopSeconds(loop);
  const into = ((seconds % length) + length) % length;
  const untilContact = -from / rate;
  const round = Math.max(0, Math.floor(seconds / length));
  if (into < untilContact) return { time: from + into * rate, isAtContact: false, round };
  if (into < untilContact + hold) return { time: 0, isAtContact: true, round, held: into - untilContact };
  return { time: Math.min(to, (into - untilContact - hold) * rate), isAtContact: false, round };
}

// ---- the two paces. All movements are written in a step's own time; a pace says how fast that time passes in each step
// and where the step ends. Normal fits a talk: all steps in about 45 seconds. Slow is for looking closely.
export type Pace = 'normal' | 'slow';
const RATES: Readonly<Record<Pace, Readonly<Record<StepId, number>>>> = {
  normal: { shots: 1.5, filter: 1.3, kicks: 1, together: 1, lines: 1.5, cameras: 1.7, pose: 1.9, kick: 2, whole: 2 },
  slow: { shots: 1, filter: 1, kicks: 1, together: 1, lines: 1, cameras: 1, pose: 1, kick: 1, whole: 1 },
};
const LENGTHS: Readonly<Record<Pace, { readonly shots: number; readonly filter: number; readonly kicks: number; readonly cameras: number; readonly pose: number; readonly refused: number; readonly end: number }>> = {
  normal: { shots: 4.2, filter: 5.6, kicks: 5.1, cameras: 8, pose: 14, refused: 9, end: 1.2 }, // end: seconds that the last step stands still
  slow: { shots: 5, filter: 7.5, kicks: 8, cameras: 9, pose: 15, refused: 9, end: 5 },
};
// The step with the contacts: all views play at the speed of life, stop together where the foot meets the ball, and only
// then go into the close-up. In its own seconds; for a run that is being made each view has them for itself.
export const CONTACT_TIMES = { play: 0.4, zoom: 0.8, zoomLength: 0.9, hold: 1.7 }; // play: after so long; the others count from the contact
export function contactMoment(seconds: number, from: number): Moment {
  const time = Math.min(0, from + Math.max(0, seconds - CONTACT_TIMES.play));
  return { time, isAtContact: time === 0, round: 0, held: Math.max(0, seconds - CONTACT_TIMES.play + from) };
}
const PICTURES_EACH_SECOND = 30; // that the scene draws
// Returns the rate nearest to the wanted one at which every frame of the video stays for the same number of the scene's
// pictures. At any other rate some stay longer than others, and the clip seems to stutter.
export function evenRate(framesEachSecond: number, wanted: number): number {
  const picturesEach = Math.max(1, Math.round(PICTURES_EACH_SECOND / (wanted * framesEachSecond)));
  return PICTURES_EACH_SECOND / picturesEach / framesEachSecond;
}
export const togetherLoop = ({ framesPerSecond }: StoryData, pace: Pace): Loop => (
  { from: TOGETHER_FROM, to: TOGETHER_TO, rate: evenRate(framesPerSecond, pace === 'slow' ? 0.35 : 0.6), hold: 0.7, rest: 0 }
);
// Returns the moment of a stretch that is played over and over, before there is a contact to stop at.
export function previewMoment(framesEachSecond: number, seconds: number): { readonly time: number; readonly round: number } {
  const played = seconds * evenRate(framesEachSecond, 0.6);
  return { time: played % PREVIEW_SECONDS, round: Math.floor(played / PREVIEW_SECONDS) };
}
// Returns the moment of the whole move while it is being worked out: what is there of it goes round, and the stretches in
// which neither the ball nor a player is known yet are passed over.
export function unfinishedMoment({ from, to, ballTimes, players }: PlayedScene, seconds: number, rate: number): Moment {
  const times = [...new Set([...ballTimes, ...players.flatMap((player) => player.times)])].sort((first, second) => first - second);
  const spans: [from: number, to: number][] = [];
  for (const time of times) { const span = spans.at(-1); if (span && time - span[1] < EMPTY_FROM) span[1] = time; else spans.push([time, time]); }
  const played = spans.filter(([start, end]) => end > start);
  const length = played.reduce((sum, [start, end]) => sum + end - start, 0);
  if (!length) return { time: from, isAtContact: false, round: 0 };
  const around = length + REST_AT_END * rate;
  let into = Math.min(length, (seconds * rate) % around);
  const round = Math.floor(seconds * rate / around);
  for (const [start, end] of played) { if (into <= end - start) return { time: start + into, isAtContact: false, round }; into -= end - start; }
  return { time: to, isAtContact: false, round };
}
const EMPTY_FROM = 0.4; // seconds between two known instants
const TRAIL_TO = 0.2; // seconds after contact: the swing is over, as in the chart
export const trailLoop = (data: StoryData, pace: Pace): Loop => { const loop = kickLoop(data, pace); return { ...loop, to: Math.min(loop.to, TRAIL_TO) }; };
// Returns the moment of a trail: it grows once, and then stands complete.
export function trailMoment(loop: Loop, seconds: number, isComplete: boolean): Moment {
  const into = seconds - LEAD_IN.kick;
  if (isComplete || into >= loopSeconds(loop) - loop.rest) return { time: loop.to, isAtContact: false, round: 1 };
  return into < 0 ? { time: loop.from, isAtContact: false, round: 0 } : loopTime(loop, into);
}
const REST_AT_END = 2; // seconds
// Returns the stretch that the motion covers: in it every frame has its own camera.
export function motionLoop({ run }: StoryData, rate: number, hold: number, rest: number): Loop {
  const times = run.motion?.times;
  return times?.length ? { from: present(times[0]), to: present(times.at(-1)), rate, hold, rest } : { from: -0.4, to: 0.2, rate, hold, rest };
}
export const linesLoop = (data: StoryData, pace: Pace) => motionLoop(data, evenRate(data.framesPerSecond, 0.2) / (pace === 'slow' ? 1 : RATES.normal.lines), 1.2, 0);
const SLOWER = { slow: { times: 6, words: 'six' }, normal: { times: 4, words: 'four' } }; // the kick, than life
const SWING_FROM = -0.32; // seconds from the contact: the chart starts there too, and he is in the picture from the first moment
export const kickLoop = (data: StoryData, pace: Pace) => {
  const loop = motionLoop(data, 1 / SLOWER[pace].times / RATES[pace].kick, 0.5, pace === 'slow' ? 0.7 : 0.5);
  return { ...loop, from: Math.max(loop.from, SWING_FROM) };
};
export const LEAD_IN: Readonly<Record<StepId, number>> = { shots: 0, filter: 0, kicks: 0, together: 1, lines: 1, cameras: 0, pose: 0, kick: 1.6, whole: 1.8 }; // seconds before the clock of a step starts
export const wholeRate = (pace: Pace) => (pace === 'slow' ? 0.8 : 0.75);
export const clockWords = (time: number) => besideContact(time);

// ---- the steps

const rated = (words: string, verdict: string) => (verdict === 'good' ? words : `${words}, ${verdict}`);

function shotsStep({ clips }: StoryData, pace: Pace): Draft {
  return {
    id: 'shots', seconds: LENGTHS[pace].shots + clips.length * 0.05,
    caption: `${plural(clips.length, 'shot')} in the video.`, line: plural(clips.length, 'shot'),
  };
}
// Returns how many shots drop out for each reason: '3 not the kick, 2 same angle'.
export function leavingWords({ leaving }: StoryData): string {
  const reasons = [...leaving.values()];
  return Object.values(LEAVING).flatMap((words) => { const count = reasons.filter((reason) => reason === words).length; return count ? [`${count} ${words}`] : []; }).join(', ');
}
function filterStep(data: StoryData, pace: Pace): Draft {
  const { clips, kicks, views } = data;
  const others = leavingWords(data);
  const line = `${plural(clips.length, 'shot')} \u2192 ${plural(views.length, 'view')}`;
  const step = { id: 'filter', seconds: LENGTHS[pace].filter, line, replacesLine: true } as const;
  if (views.length) return { ...step, caption: others ? `${capitalised(NUMBERS[views.length] ?? String(views.length))} ${views.length === 1 ? 'angle' : 'angles'} kept: the kick, with enough pitch lines.` : 'Every shot can be used.' };
  return { ...step, seconds: LENGTHS[pace].refused, isRefused: true, caption: kicks.length ? 'No shot shows enough of the pitch lines, so there is no 3D.' : 'No shot has a clear moment of contact, so there is no 3D.' };
}
function kicksStep({ views }: StoryData, pace: Pace): Draft {
  return { id: 'kicks', seconds: LENGTHS[pace].kicks, caption: 'Each view, stopped where he kicks the ball.', line: `Contact found in ${views.length}` };
}
function togetherStep(data: StoryData, pace: Pace): Draft {
  const { views } = data;
  return {
    id: 'together', seconds: LEAD_IN.together + 2 * loopSeconds(togetherLoop(data, pace)),
    caption: views.length > 1 ? `${capitalised(NUMBERS[views.length] ?? String(views.length))} cameras, one clock.` : 'The kick, stopped at the contact.', line: `${plural(views.length, 'view')} lined up`,
  };
}
function linesStep(data: StoryData, pace: Pace): Draft {
  return { id: 'lines', seconds: LEAD_IN.lines + (pace === 'slow' ? 2 : 1) * loopSeconds(linesLoop(data, pace)), caption: 'The pitch is a ruler: the box is 16.5 m deep.', line: 'Pitch lines found' };
}
function camerasStep({ stands }: StoryData, pace: Pace): Draft {
  return { id: 'cameras', seconds: LENGTHS[pace].cameras, caption: 'Cameras placed around the pitch, in meters.', line: `${plural(stands.length, 'camera')}` };
}
function poseStep({ body, clips }: StoryData, pace: Pace): Draft {
  if (!body) return { id: 'pose', seconds: LENGTHS[pace].refused, isRefused: true, caption: '3D body refused by the run\u2019s own checks.', line: '3D body refused' };
  const views = clips.filter(({ isInBody }) => isInBody).length; // as the run counts them: two can be from one camera
  return {
    id: 'pose', seconds: LENGTHS[pace].pose, caption: 'Each joint is where the sight lines cross.',
    line: rated(`Body from ${plural(views, 'view')}`, body.provisional ? 'not final' : body.verdict),
  };
}
function kickStep(data: StoryData, pace: Pace): Draft {
  const { run, motion, clips } = data;
  const views = clips.filter(({ isInMotion }) => isInMotion).length;
  if (!motion) {
    const reason = run.motion ? `3D motion refused: ${whyMotionRefused(run.motion.why ?? [], run.body?.joints ?? null)}` : 'No 3D motion in this run';
    return { id: 'kick', seconds: LENGTHS[pace].refused, isRefused: true, caption: `${reason}.`, line: reason };
  }
  const launch = run.ball?.launch;
  const speed = launch?.use ? speedWords(launch).speed : null;
  const solver = solverWords(run, isKickOver(run));
  const hipHeight = hipHeightAtContact(run);
  const hips = hipHeight === null ? null : `hips ${feetWords({ value: hipHeight, isRough: false })} off the ground`; // how good the motion is stands before it
  return {
    id: 'kick', seconds: LEAD_IN.kick + 2 * loopSeconds(kickLoop(data, pace)),
    caption: launch?.use ? `The kick in 3D: the ball leaves at ${speed}.` : `The kick in 3D, ${SLOWER[pace].words} times slower than life.`, line: [rated(views ? `Kick from ${plural(views, 'view')}` : 'Kick', motion.verdict), speed, hips, solver].filter(Boolean).join(', ').replace(', (', ' ('),
  };
}
// Returns what the run says of its goalkeeper, where he is in the scene and is not good.
function keeperWords({ whole }: StoryData['run']): string {
  const { state, verdict } = whole?.keeper ?? {};
  return state === 'shown' && verdict && verdict !== 'good' ? rated('goalkeeper', verdict).replace(',', '') : '';
}
function wholeStep({ run, whole }: StoryData, pace: Pace): Draft | null {
  if (!whole && !isWholeRefused(run)) return null;
  if (!whole) return { id: 'whole', seconds: LENGTHS[pace].refused, isRefused: true, caption: 'The whole move was refused; the kick stands.', line: 'Whole move refused' };
  const verdict = run.whole?.end?.verdict;
  return {
    id: 'whole', seconds: LEAD_IN.whole + (whole.to - whole.from) / wholeRate(pace) + (pace === 'slow' ? 3 : 1), caption: whole.ball.length ? 'The whole move, from the pass to the net.' : 'The players through the whole move. No ball path.',
    line: verdict ? [rated('Whole move', verdict), keeperWords(run)].filter(Boolean).join(', ') : 'Whole move, stored scene',
  };
}

const MAKERS: Readonly<Record<StepId, (data: StoryData, pace: Pace) => Draft | null>> = {
  shots: shotsStep, filter: filterStep, kicks: kicksStep, together: togetherStep, lines: linesStep, cameras: camerasStep, pose: poseStep, kick: kickStep, whole: wholeStep,
};
export const isStepId = (name: string): name is StepId => name in MAKERS;
export function storyStepOf(id: StepId, data: StoryData, pace: Pace): StoryStep | null {
  const draft = MAKERS[id](data, pace);
  if (!draft) return null;
  // a step without a result in a run that broke off was not refused: it says what stopped the run
  const { problem } = data.run;
  const words = draft.isRefused && problem ? { caption: problem, line: 'The run stopped' } : { caption: draft.caption, line: draft.line };
  return { isRefused: false, rate: RATES[pace][id], settled: settledAt(id, data, pace), ...draft, ...words, captionBack: draft.isRefused ? words.caption : captionBack(id, words.caption, data) };
}
// Returns the steps in order. After one that the run refused there are no more. `skipped`: the numbers, from 1, of steps to leave out.
export function storyStepsOf(data: StoryData, pace: Pace, skipped: ReadonlySet<number> = new Set()): StoryStep[] {
  const steps: StoryStep[] = [];
  for (const id of Object.keys(MAKERS) as StepId[]) { // a cast: the keys are written right above
    const step = storyStepOf(id, data, pace);
    if (step) steps.push(step);
    if (step?.isRefused) break;
  }
  const last = steps.at(-1);
  const all = last ? [...steps.slice(0, -1), { ...last, seconds: last.seconds + LENGTHS[pace].end * last.rate }] : steps;
  return withoutSteps(all, skipped);
}
// Returns the steps without those of these numbers. A refused one stays, since it says why the story ends; so do all, if none were left.
function withoutSteps(all: readonly StoryStep[], skipped: ReadonlySet<number>): StoryStep[] {
  const kept = all.filter(({ isRefused }, index) => isRefused || !skipped.has(index + 1));
  if (!kept.length) return [...all];
  const isEndLeftOut = kept.at(-1) !== all.at(-1);
  return kept.map((step, index) => ({
    ...step,
    ...(step.id === 'lines' && kept[index - 1]?.id === 'kicks' && { opensFromCloseUp: true }),
    ...(isEndLeftOut && index === kept.length - 1 && { staysAtEnd: true }),
  }));
}
