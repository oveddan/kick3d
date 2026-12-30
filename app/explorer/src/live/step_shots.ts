// Which shots a step worked on, and which of them it could not use: what the shot bar shows while the step is selected.
import { foundContacts, isDropped, shotsWorkedOn, solvedCameras } from './run_facts.js';
import type { Run } from './run_model.js';
import type { StepName } from './step_table.js';

export interface ShotOfStep { readonly shot: number; readonly isUsed: boolean }

export function shotsOfStep(run: Run, step: StepName): ShotOfStep[] {
  switch (step) {
    case 'video':
    case 'cuts': return run.shots.map((_, shot) => ({ shot, isUsed: true }));
    case 'pick': return run.shots.map((_, shot) => ({ shot, isUsed: !isDropped(run, shot) }));
    case 'contact': return shotsWorkedOn(run).map((shot) => ({ shot, isUsed: run.contacts.get(shot)?.frame !== null }));
    case 'camera': return foundContacts(run).map(({ shot }) => ({ shot, isUsed: run.cameras.get(shot)?.event.accepted !== false }));
    case 'joints': return solvedCameras(run).map(({ shot }) => ({ shot, isUsed: run.jointsFound.get(shot) !== false }));
    case 'body3d': return viewsOf(run.body?.views);
    case 'body3d_seq':
    case 'body3d_solved': return viewsOf(run.motion?.views);
    case 'ball': return viewsOf(run.ball?.views.map(({ shot, at_contact: used }) => ({ shot, used })));
    case 'whole': return [...run.whole?.views ?? []].sort((first, second) => first - second).map((shot) => ({ shot, isUsed: true }));
  }
}
const viewsOf = (views: readonly { readonly shot: number; readonly used: boolean }[] = []): ShotOfStep[] => (
  views.map(({ shot, used }) => ({ shot, isUsed: used })).sort((first, second) => first.shot - second.shot)
);
