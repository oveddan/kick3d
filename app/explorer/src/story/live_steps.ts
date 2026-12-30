// The steps of the story while the run is being made: fewer than for a finished one, and each says how far it is.
// Counts are those of the results on show; a count of what is still to come is never given.
import { hasSolverSaid, isDone, isKickOver } from './run_questions.js';
import type { Run } from '../live/run_model.js';
import { plural } from '../live/wording.js';
import { hasWorkBegun } from './working_on.js';
import type { StoryData } from './story_model.js';
import type { StepId, StoryStep } from './story_steps.js';
import { storyStepOf } from './story_steps.js';
import { LEAVING } from './story_words.js';

export const LIVE_ORDER = ['shots', 'kicks', 'cameras', 'pose', 'kick', 'whole'] as const satisfies readonly StepId[];
export type LiveStepId = typeof LIVE_ORDER[number];
const SO_FAR = ' so far';

// The first line fills in as the shots drop out, to the end: the labels, the contacts and the cameras all take some.
function shotsWords(data: StoryData): Partial<StoryStep> {
  const { run, clips } = data;
  const dropped = [...data.leaving.values()].filter((words) => words !== LEAVING.notReached).length;
  if (!clips.length) return { caption: 'Finding the shots in the video.', line: 'Finding the shots', isWorking: true };
  if (isDone(run, 'camera')) return { caption: `${plural(clips.length, 'shot')} in the video.`, line: storyStepOf('filter', data, 'normal')?.line ?? '' };
  return { caption: `${plural(clips.length, 'shot')}: looking for the kick in each.`, line: `${plural(clips.length, 'shot')}${dropped ? `, ${dropped} dropped` : ''}`, isWorking: true };
}
function kicksWords({ run, kicks }: StoryData): Partial<StoryStep> {
  const caption = 'The moment of contact, shot by shot.';
  if (isDone(run, 'contact')) return { caption, line: `Contact found in ${kicks.length}` };
  return { caption, line: `Contact in ${kicks.length}${SO_FAR}`, isWorking: true };
}
function camerasWords({ run, stands }: StoryData): Partial<StoryStep> {
  const caption = 'The pitch lines say where each camera stood.';
  if (isDone(run, 'camera')) return { caption };
  return { caption, line: `${plural(stands.length, 'camera')}${SO_FAR}`, isWorking: true };
}
function poseWords({ run }: StoryData): Partial<StoryStep> {
  if (!run.body?.provisional) return {};
  const views = new Set(run.body.from_shots).size;
  return { caption: `A first body, from ${plural(views, 'view')}. It is not final.`, line: `Body from ${plural(views, 'view')}${SO_FAR}`, isWorking: true };
}
const kickWords = ({ run }: StoryData): Partial<StoryStep> => (run.motion?.joints && !hasSolverSaid(run) && !isKickOver(run) ? { isWorking: true } : {});
const wholeWords = ({ run }: StoryData): Partial<StoryStep> => (
  run.whole?.end ? {} : { caption: 'The whole move, as far as it is worked out.', line: `Whole move${SO_FAR}`, isWorking: true }
);
const WORDS: Readonly<Record<LiveStepId, (data: StoryData) => Partial<StoryStep>>> = {
  shots: shotsWords, kicks: kicksWords, cameras: camerasWords, pose: poseWords, kick: kickWords, whole: wholeWords,
};
// Returns the steps up to the one the story is at. If the run broke off, the last says why in the run's own words.
export function liveStepsOf(data: StoryData, latest: LiveStepId, run: Run): StoryStep[] {
  const { problem } = run;
  const reached = LIVE_ORDER.slice(0, LIVE_ORDER.indexOf(latest) + 1);
  const steps = reached.flatMap((id): StoryStep[] => {
    const step = storyStepOf(id, data, 'normal');
    return step ? [{ ...step, ...(step.isRefused && id !== 'shots' ? {} : WORDS[id](data)) }] : [];
  });
  if (!hasWorkBegun(run) && !problem) return steps.map((step) => ({ ...step, caption: 'The video is in. The run is starting.', line: 'Starting the run' }));
  const last = steps.at(-1);
  return problem && last ? [...steps.slice(0, -1), { ...last, caption: problem, line: 'The run stopped', isWorking: false, isRefused: true }] : steps;
}
