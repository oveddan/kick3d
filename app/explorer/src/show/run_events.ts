// The types of what the server says of the stored runs, and of the events in a run's file: one JSON
// object a line, told apart by its `step` (app/explorer/README.md). Only the fields the page reads are here.
import type { StoredCamera } from '../geometry.js';
import type { Camera, Pixel, Place } from './space.js';

export type RunVerdict = 'good' | 'rough' | 'refused';

// ---- /api/stored

export interface StoredList {
  readonly runs: readonly RunSummary[]; // the newest first
  readonly scenes: SceneDates;
}

// When each stored scene was written, in seconds since 1970, by its name.
export type SceneDates = Readonly<Partial<Record<string, number>>>;

export interface RunSummary {
  readonly name: string;
  readonly finished: number; // seconds since 1970
  readonly frames: number; // of its video: that is how the page knows the clip
  readonly fps: number;
  readonly motion_verdict: RunVerdict;
  readonly ball_verdict: RunVerdict | null;
  readonly ball_launch: Launch | null;
}

// ---- the events

export type RunEvent = CutsEvent | PickEvent | ContactEvent | CameraEvent | JointsEvent | BodyEvent
  | SequenceEvent | BallEvent | DoneEvent | UnreadEvent;

// The events of one step.
export type EventOf<Step extends RunEvent['step']> = Extract<RunEvent, { readonly step: Step }>;

// Steps the page has no use for.
interface UnreadEvent {
  readonly step: 'body3d_seq_started' | 'definitions' | 'replay_of' | 'scene';
}

export interface CutsEvent {
  readonly step: 'cuts';
  readonly shots: readonly (readonly [firstFrame: number, lastFrame: number, startsWith: string])[];
  readonly frames_read: number;
  readonly fps?: number; // not in all of the early ones, sent while the video is still being read
}

export interface PickEvent {
  readonly step: 'pick';
  readonly shot: number;
  readonly kind: string | null;
  readonly description: string | null;
}

export interface ContactEvent {
  readonly step: 'contact';
  readonly shot: number;
  readonly frame: number | null;
}

export interface CameraEvent {
  readonly step: 'camera';
  readonly shot: number;
  readonly frame: number | null;
  readonly accepted: boolean;
  readonly camera: StoredCamera | null;
  readonly why?: readonly string[];
}

// The 2D joints of the kicker at contact, in one shot.
export interface JointsEvent {
  readonly step: 'joints';
  readonly shot: number;
  readonly frame: number;
  readonly xy: readonly Pixel[] | null;
}

// The 3D body at contact.
export interface BodyEvent {
  readonly step: 'body3d';
  readonly doubtful?: readonly string[]; // names of joints
  readonly views: readonly {
    readonly shot: number; readonly frame?: number; readonly xy?: readonly Pixel[];
  }[];
}

// The 3D motion round contact.
export interface SequenceEvent {
  readonly step: 'body3d_seq';
  readonly verdict: RunVerdict;
  readonly why: readonly string[];
  readonly names: readonly string[]; // of the 17 joints
  readonly times: readonly number[];
  readonly joints: readonly (readonly (Place | null)[])[] | null; // one body for each time; null: refused
  readonly left_toe?: readonly (Place | null)[]; // one for each time, as the lists below
  readonly right_toe?: readonly (Place | null)[];
  readonly joint_views?: readonly (readonly number[])[]; // how many views measured each joint
  readonly toe_views?: readonly (readonly [left: number, right: number])[];
  readonly kicking_foot?: 'left_ankle' | 'right_ankle';
  readonly views: readonly SequenceView[];
}

export interface SequenceView {
  readonly shot: number;
  readonly used: boolean;
  readonly why: string | null;
  readonly frames?: readonly (number | null)[]; // one for each time, as the cameras
  readonly cameras?: readonly (Camera | null)[];
  readonly speed?: number; // seconds of the kick in one second of video
}

export interface BallEvent {
  readonly step: 'ball';
  readonly verdict: RunVerdict;
  readonly why?: readonly string[];
  readonly contact: { readonly position: Place } | null;
  readonly launch: Launch | null;
  readonly track?: readonly { readonly t: number; readonly position: Place }[];
  readonly views: readonly BallView[];
}

export interface Launch {
  readonly speed_ms: number;
  readonly give_ms: number | null; // its plus or minus
  readonly use: boolean; // whether a page may show it
  readonly why_not?: string;
}

// Where the ball was found in a shot: at contact, and in flight.
export interface BallView {
  readonly shot: number;
  readonly frame: number | null;
  readonly xy: Pixel | null;
  readonly flight?: readonly { readonly frame: number; readonly xy: Pixel }[];
}

export interface DoneEvent {
  readonly step: 'done';
  readonly usable_shots: readonly number[] | null;
}
