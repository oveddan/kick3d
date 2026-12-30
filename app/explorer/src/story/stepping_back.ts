// Going back through the story one step at a time, to say how each result was got: what a step added is taken away again,
// and the step before it stands there complete. Pure.
import { CARD_STAGGER, FILTER_TIMES, FLY_SECONDS, FLY_STAGGER } from './layouts.js';
import { clampShare, mixNumbers } from './motion_math.js';
import { SIGHT_TIMES } from './sight_lines.js';
import { LEAD_FROM } from './story_model.js';
import type { StoryData } from './story_model.js';
import type { Moment, Pace, StepId } from './story_steps.js';
import { CONTACT_TIMES, kickLoop, LEAD_IN, linesLoop, togetherLoop } from './story_steps.js';

export const BACK_SECONDS: Readonly<Record<StepId, number>> = { shots: 0, filter: 0.9, kicks: 1.3, together: 0.9, lines: 0.7, cameras: 1.1, pose: 0.9, kick: 0.9, whole: 1 }; // real ones, to take a step away
// Two steps tell most in the middle: the shots with the reasons on them, and the lines of sight while they meet.
const STANDS_AT: Partial<Record<StepId, number>> = { filter: FILTER_TIMES.leave - 0.1, pose: SIGHT_TIMES.fade };
const FILTER_OVER = FILTER_TIMES.leave + 1.7; // only the views are left, in their places
const CLOSE_UP_SHARE = 0.4; // of the way back from the contacts: first out of the close-ups, then the other shots return

export const stillSeconds = (id: StepId, seconds: number): number => Math.min(seconds, STANDS_AT[id] ?? Infinity);
const landedAt = ({ stands }: StoryData) => 0.5 + Math.max(0, stands.length - 1) * FLY_STAGGER + FLY_SECONDS + 0.5;
// Returns the second of a step at which everything it adds is there, and its loop begins.
export function settledAt(id: StepId, data: StoryData, pace: Pace): number {
  const upToContact = ({ from, rate }: { readonly from: number; readonly rate: number }) => -from / rate;
  switch (id) {
    case 'shots': return data.clips.length * CARD_STAGGER + 0.8;
    case 'filter': case 'pose': return stillSeconds(id, Infinity);
    case 'kicks': return CONTACT_TIMES.play - LEAD_FROM + CONTACT_TIMES.zoom + CONTACT_TIMES.zoomLength;
    case 'together': return LEAD_IN.together + upToContact(togetherLoop(data, pace));
    case 'lines': return LEAD_IN.lines + upToContact(linesLoop(data, pace));
    case 'cameras': return landedAt(data);
    case 'kick': return data.motion ? LEAD_IN.kick + upToContact(kickLoop(data, pace)) : LEAD_IN.kick;
    case 'whole': return LEAD_IN.whole;
  }
}

// A step that is being taken away: where it was, and how far that is, from 0 to 1.
export interface Undone { readonly id: StepId; readonly seconds: number; readonly clock: Moment | null; readonly back: number; readonly opensFromCloseUp: boolean }
// What the cards show: a step, a moment of it, how clear they are, and how far its marks have gone.
export interface CardStage { readonly id: StepId; readonly seconds: number; readonly clock: Moment | null; readonly opacity: number; readonly gone: number; readonly opensFromCloseUp: boolean }
export function cardStageOf(present: Pick<CardStage, 'id' | 'seconds' | 'clock' | 'opensFromCloseUp'>, undone: Undone | null, data: StoryData): CardStage {
  const settled: CardStage = { ...present, opacity: 1, gone: 0 };
  if (!undone) return settled;
  const { id, seconds, clock, back, opensFromCloseUp } = undone;
  const stage = { id, clock, opacity: 1, gone: 0, opensFromCloseUp };
  switch (id) {
    case 'filter': return { ...stage, seconds: mixNumbers(Math.min(seconds, FILTER_OVER), 0, back) };
    case 'kicks': {
      if (back < CLOSE_UP_SHARE) return { ...stage, seconds, gone: back / CLOSE_UP_SHARE };
      return { ...stage, id: 'filter', seconds: mixNumbers(FILTER_OVER, stillSeconds('filter', Infinity), clampShare((back - CLOSE_UP_SHARE) / (1 - CLOSE_UP_SHARE))) };
    }
    case 'together': return { ...stage, seconds: LEAD_IN.together * 0.99 * (1 - back) };
    case 'lines': return opensFromCloseUp ? { ...stage, seconds: LEAD_IN.lines * 0.99 * (1 - back) } : { ...stage, seconds, gone: back };
    case 'cameras': return { ...stage, seconds: mixNumbers(Math.min(seconds, landedAt(data)), 0, back) };
    case 'pose': return { ...settled, opacity: back };
    case 'shots': case 'kick': case 'whole': return settled;
  }
}

export const NUMBERS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'];
// Returns the caption of a step that is come back to: the answer to 'how did it get that?'.
export function captionBack(id: StepId, caption: string, { views, clips }: StoryData): string {
  const count = NUMBERS[views.length] ?? String(views.length);
  switch (id) {
    case 'shots': return `It all starts from one video, cut into ${clips.length} shots.`;
    case 'filter': return 'Kept: the kick with enough pitch lines, once for each angle.';
    case 'kicks': return 'The moment of contact, found in each view.';
    case 'together': return views.length > 1 ? `The same kick from ${count} angles, on one clock.` : caption;
    case 'lines': return caption;
    case 'cameras': return 'Each camera\u2019s place, in meters, from the pitch lines.';
    case 'pose': return 'His joints in 3D: where the sight lines cross.';
    case 'kick': return 'The kick itself in 3D, measured in meters.';
    case 'whole': return caption;
  }
}
