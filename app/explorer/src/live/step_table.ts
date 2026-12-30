// The steps of a run: their names, their places in the strip, and the Workflows that each one calls.
import { entriesOf } from '../show/type_helpers.js';

export const STEPS = ['video', 'cuts', 'pick', 'contact', 'camera', 'joints', 'body3d', 'body3d_seq', 'ball', 'body3d_solved', 'whole'] as const;
export type StepName = typeof STEPS[number];
// The steps the page explains: those of the strip, and the scene, which has no box of its own.
export type ExplainedStep = StepName | 'scene';
export const isStepName = (name: string): name is StepName => (STEPS as readonly string[]).includes(name);

export interface StepBox {
  readonly title: string;
  readonly column: number;
  readonly row: 0 | 1 | 2; // 0: between the two
  readonly takes: string;
}
export const STEP_BOXES: Readonly<Record<StepName, StepBox>> = {
  video: { title: 'Video', column: 1, row: 0, takes: '' },
  cuts: { title: 'Cuts', column: 2, row: 0, takes: 'the video' },
  pick: { title: 'Shots picked', column: 3, row: 0, takes: 'each shot, as soon as it is cut' },
  contact: { title: 'Contact', column: 4, row: 0, takes: 'each picked shot' },
  camera: { title: 'Camera', column: 5, row: 1, takes: 'the contact picture' },
  joints: { title: 'Joints', column: 5, row: 2, takes: 'the contact picture, once its camera is accepted' },
  body3d: { title: '3D body', column: 6, row: 0, takes: 'the joints and cameras of all views' },
  body3d_seq: { title: '3D motion', column: 7, row: 1, takes: 'the 3D body, the cameras and the video' },
  body3d_solved: { title: 'Body solver', column: 8, row: 1, takes: 'the 3D motion and the joints of all views' },
  whole: { title: 'Whole move', column: 9, row: 0, takes: 'the finished run and the video' },
  ball: { title: 'Ball', column: 7, row: 2, takes: 'the cameras, the 3D body, the motion and the video' },
};
export type Edge = readonly [from: StepName, to: StepName];
export const EDGES: readonly Edge[] = [
  ['video', 'cuts'], ['cuts', 'pick'], ['pick', 'contact'], ['contact', 'camera'], ['contact', 'joints'], ['camera', 'joints'],
  ['camera', 'body3d'], ['joints', 'body3d'], ['body3d', 'body3d_seq'], ['body3d', 'ball'], ['body3d_seq', 'ball'],
  ['body3d_seq', 'body3d_solved'], ['body3d_seq', 'whole'], ['ball', 'whole'], ['body3d_solved', 'whole'],
];
export const stepTitle = (step: ExplainedStep) => (step === 'scene' ? 'Scene' : STEP_BOXES[step].title);

// The Workflow definitions of each step, in the order they are called, and where they run: the diagram in
// pipeline/workflows_run/README.md. Always the same, but for `sometimes`.
interface StepWorkflows {
  readonly hosted: readonly string[];
  readonly local: readonly string[];
  readonly sometimes?: readonly string[];
}
export const STEP_WORKFLOWS: Readonly<Record<ExplainedStep, StepWorkflows>> = {
  video: { hosted: [], local: [] },
  cuts: { hosted: [], local: ['video-to-shots'], sometimes: ['video-to-pieces', 'kick3d-piece-cuts', 'kick3d-join-cuts'] },
  pick: { hosted: ['kick3d-sheets', 'kick3d-pick'], local: ['sheet-frames'] },
  contact: { hosted: ['kick3d-contact', 'kick3d-contact-exact'], local: ['contact-frames'] },
  camera: { hosted: [], local: ['contact-to-camera'] },
  joints: { hosted: [], local: [], sometimes: ['contact-joints', 'kick3d-picture', 'contact-toes'] }, // by one model or another: its events say it
  body3d: { hosted: ['kick3d-body'], local: [] },
  body3d_seq: { hosted: ['kick3d-motion-further'], local: ['follow-camera', 'kicker-crops', 'view-to-numbers'], sometimes: ['following', 'kicker-joints', 'kick3d-motion-joints'] },
  ball: { hosted: ['kick3d-ball-looks', 'kick3d-ball'], local: ['ball-crops'], sometimes: ['kick3d-ball-streaks'] },
  scene: { hosted: ['kick3d-combine'], local: [] },
  body3d_solved: { hosted: [], local: [], sometimes: ['body-solver', 'kick3d-body-solver'] }, // its event says it
  whole: { hosted: [], local: [] }, // each of its events says it
};
// Events and definitions that are no step of their own: the step they belong to.
export const HOME_STEP: Partial<Record<string, ExplainedStep>> = { scene: 'scene', sheet: 'pick', rough_contact: 'contact', body_solver_failed: 'body3d_solved' };
for (const [step, { hosted, local, sometimes = [] }] of entriesOf(STEP_WORKFLOWS)) {
  for (const name of [...hosted, ...local, ...sometimes]) HOME_STEP[name] = step;
}
