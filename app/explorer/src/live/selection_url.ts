// What is selected, as the part of the address behind the #: "RUN&step=camera&shot=3". Shots count from 1 there, as on the page.
import { entriesOf } from '../show/type_helpers.js';
import type { StepName } from './step_table.js';

export interface Selection { readonly step: StepName | null; readonly shot: number | null } // the shot counts from 0
export const NOTHING_SELECTED: Selection = { step: null, shot: null };

const NAMES_IN_ADDRESS: Readonly<Record<StepName, string>> = {
  video: 'video', cuts: 'cuts', pick: 'labels', contact: 'contact', camera: 'camera', joints: 'joints',
  body3d: 'body', body3d_seq: 'motion', body3d_solved: 'solver', ball: 'ball', whole: 'whole',
};

export interface PageAddress { readonly runName: string | null; readonly selection: Selection }

// Returns the run and the selection that an address names; what it does not understand it leaves out.
export function readAddress(hash: string): PageAddress {
  const parts = hash.replace(/^#/, '').split('&').filter(Boolean);
  const runName = parts.find((part) => !part.includes('=')) ?? null;
  const named = new Map(parts.map((part) => part.split('=')).map(([key = '', value = '']) => [key, value]));
  const step = entriesOf(NAMES_IN_ADDRESS).find(([, name]) => name === named.get('step'))?.[0] ?? null;
  const shot = Number(named.get('shot'));
  return { runName, selection: { step, shot: Number.isInteger(shot) && shot > 0 ? shot - 1 : null } };
}

// Returns the part of the address for a run and a selection, with its #, or nothing where there is neither.
export function writeAddress({ runName, selection: { step, shot } }: PageAddress): string {
  const parts = [runName, step && `step=${NAMES_IN_ADDRESS[step]}`, shot !== null && `shot=${shot + 1}`].filter(Boolean);
  return parts.length ? `#${parts.join('&')}` : '';
}
