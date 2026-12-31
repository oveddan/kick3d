// The types of the events of the whole move, which follow the live run: pipeline/whole_move/README.md, "Events". Only types,
// like live_events.ts. Every field but `step` may be missing: the page then says less.
// Metres, and seconds from the shot. A `shot` is the live run's number of the cut.
import type { FilePlacedJoint } from '../show/placed_from_ball.js';
import type { Place } from '../show/space.js';
import type { BodyJoints, Verdict } from './live_events.js';

export type WholeEvent = WholeStartEvent | WholeViewEvent | WholeClocksEvent | WholeBallEvent | WholeTouchesEvent
  | WholePasserEvent | WholeBodiesEvent | WholeKeeperEvent | WholeSceneEvent | WholeEndEvent;

interface WholeStamped {
  readonly t?: number; // seconds since the whole move started
  readonly run_t?: number; // seconds since the live run started
  readonly where?: string; // 'Roboflow, hosted Workflow', 'Roboflow, hosted model' or 'This laptop, local code'
  readonly workflow?: readonly string[] | string;
  readonly seconds?: number | null; // its work took
  readonly what?: string; // one sentence, to show as it is
}

export interface WholeStartEvent extends WholeStamped {
  readonly step: 'whole_start';
  readonly shots?: readonly number[];
  readonly window?: readonly [from: number, to: number];
  readonly body_solver?: boolean; // its bodies go through the solver
  readonly made_afterwards?: boolean; // from the stored events of a run that was over: its times are none of that run's
}

export interface WholeViewEvent extends WholeStamped {
  readonly step: 'whole_cameras' | 'whole_scorer' | 'whole_passer_track';
  readonly shot?: number;
}

export interface WholeClocksEvent extends WholeStamped {
  readonly step: 'whole_clocks';
  readonly used?: readonly number[];
}

export interface WholeBallEvent extends WholeStamped {
  readonly step: 'whole_ball';
  readonly points?: readonly { readonly time: number; readonly place: Place }[]; // the new ones, in any order
}

export interface WholeTouch {
  readonly time: number;
  readonly kind?: string; // 'touch' or 'bounce'
}

export interface WholeTouchesEvent extends WholeStamped {
  readonly step: 'whole_touches';
  readonly touches?: readonly WholeTouch[];
}

export interface WholePasserEvent extends WholeStamped {
  readonly step: 'whole_passer';
  readonly verdict?: 'found' | 'none' | 'refused';
  readonly time?: number | null;
  readonly distance?: number | null; // from the ball to his nearest joint
  readonly why?: string | readonly string[] | null;
  readonly scorer_touches?: readonly { readonly time: number }[];
}

export interface WholeBodiesEvent extends WholeStamped {
  readonly step: 'whole_bodies';
  readonly role?: string;
  readonly times?: readonly number[];
  readonly joints?: readonly (BodyJoints | null)[];
  readonly placed_from_ball?: readonly FilePlacedJoint[] | null; // where the ball, and no view, says the joint was
}

// The goalkeeper: chosen, then his body, then whether the scene has him.
export interface WholeKeeperEvent extends WholeStamped {
  readonly step: 'whole_keeper';
  readonly state?: string; // 'chosen', 'body', 'shown' or 'left_out'
  readonly choice?: string | null; // 'found' or 'unchecked'
  readonly verdict?: Verdict | null;
  readonly why?: string | readonly string[] | null;
  readonly views?: readonly number[] | null;
  readonly in_scene?: boolean;
  readonly address?: string; // of a new scene that has him, where he came late
  readonly waited?: number | null; // seconds that the scene waited for him
}

export interface WholeSceneEvent extends WholeStamped {
  readonly step: 'whole_scene';
  readonly address?: string;
}

export interface WholePart {
  readonly verdict?: Verdict;
  readonly why?: readonly string[];
}

export interface WholeEndEvent extends WholeStamped {
  readonly step: 'whole_done' | 'whole_refused';
  readonly verdict?: Verdict;
  readonly parts?: Readonly<Partial<Record<string, WholePart>>>;
  readonly reasons?: readonly string[];
}
