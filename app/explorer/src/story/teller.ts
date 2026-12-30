// What the scene and the controls need of whatever tells the story: the Director, which goes through a finished run
// again and again, or the Follower, which builds the scene while the run is still being made.
import type { Playhead, PlayheadAction } from './director.js';
import type { StoryData } from './story_model.js';
import type { StoryStep } from './story_steps.js';

// The moment of a run that is still being made.
export interface LiveMoment {
  readonly clock: number; // seconds that it has been followed
  readonly ageOf: (kind: 'contact' | 'camera', shot: number) => number; // seconds since this result was shown; Infinity: long ago; negative: not yet
}
export interface Teller {
  readonly data: StoryData;
  readonly steps: readonly StoryStep[];
  readonly playhead: Playhead;
  readonly live: LiveMoment | null; // null: the run is finished
  readonly act: (action: PlayheadAction) => void;
  readonly subscribe: (listener: () => void) => () => void;
  readonly announcedPlayhead: () => Playhead;
}
