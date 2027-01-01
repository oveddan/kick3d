// One table for the whole page: with this step selected, this is on the stage, these controls are there, the facts stand
// here, and the shot bar shows these shots. A control that means nothing for a step is not on the page at all.
import type { StepName } from './step_table.js';

export type Control =
  | 'shot to shot' // to the shots next to the selected one
  | 'before or after' // the body solver
  | 'clock' // play, the slider and how fast
  | 'size'; // larger, and full screen
export interface StepView {
  readonly stage: string; // what the stage shows; stage_choice.ts chooses it
  readonly controls: readonly Control[];
  readonly facts: 'panel' | 'on the stage'; // step_facts.ts and stage_words.ts write them
  readonly shots: string; // on the shot bar; step_shots.ts chooses them
  readonly click: string; // where a click on a shot goes
}
export const STEP_VIEWS: Readonly<Record<StepName, StepView>> = {
  video: { stage: 'a short excerpt round the first kick, with its sound', controls: [], facts: 'panel', shots: 'every shot', click: 'a short excerpt round the kick of the shot' },
  cuts: { stage: 'a still of each shot, with where it was cut', controls: ['shot to shot'], facts: 'panel', shots: 'every shot', click: 'start of the shot' },
  pick: { stage: 'a still of each shot, with its label', controls: ['shot to shot'], facts: 'panel', shots: 'every shot, dropped ones struck out', click: 'start of the shot' },
  contact: { stage: 'the contact picture of each shot', controls: ['shot to shot'], facts: 'panel', shots: 'the kept shots', click: 'a second before contact, held at contact' },
  camera: { stage: 'every camera where it stood, in 3D; with a shot, its picture with the pitch laid over it', controls: ['shot to shot', 'size'], facts: 'panel', shots: 'those with a contact, unsolved ones struck out', click: 'a second before contact, held with the pitch lines' },
  joints: { stage: 'the skeleton on each picture', controls: ['shot to shot'], facts: 'panel', shots: 'those with a camera', click: 'a second before contact, held with the skeleton' },
  body3d: { stage: 'lines of sight that meet in the 3D body, with the clips beside it', controls: ['shot to shot', 'size'], facts: 'on the stage', shots: 'the views offered, left-out ones struck out', click: 'the shot at contact with the 3D body on it; dragged, it turns into 3D' },
  body3d_seq: { stage: 'the body through the kick, before the solver, with the clips', controls: ['shot to shot', 'clock', 'size'], facts: 'on the stage', shots: 'the views offered, left-out ones struck out', click: 'its clip with the 3D on it; dragged, it turns into 3D' },
  body3d_solved: { stage: 'the body through the kick, before or after, with the clips', controls: ['shot to shot', 'before or after', 'clock', 'size'], facts: 'on the stage', shots: 'the views it fitted, left-out ones struck out', click: 'its clip with the 3D on it; dragged, it turns into 3D' },
  ball: { stage: 'the lines of sight that meet in the ball, with the clips and who found it there', controls: ['clock', 'size'], facts: 'on the stage', shots: 'the views looked at, struck out where it was not found', click: 'the contact and the flight after it' },
  whole: { stage: 'the whole move, seen along with the ball, or through the scorer’s eyes; with the clips if asked', controls: ['shot to shot', 'clock', 'size'], facts: 'on the stage', shots: 'the views it used', click: 'its clip with the 3D on it; dragged, it turns into 3D' },
};
export const hasControl = (step: StepName | null, control: Control) => (
  step === null ? control !== 'before or after' : STEP_VIEWS[step].controls.includes(control)
); // with no step the stage shows the result: the body after the solver
