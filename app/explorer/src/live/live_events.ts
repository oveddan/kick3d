// The types of what the live page hears from the server (app/explorer/README.md): one event at a time, told
// apart by its `step`. Only types: this compiles to an empty file that the browser never asks for.
import type { StoredCamera } from '../geometry.js';
import type { Camera, Pixel, Place } from '../show/space.js';

export type Verdict = 'good' | 'rough' | 'refused';

// A joint that was not found is null.
export type PictureJoints = readonly (Pixel | null)[];
export type BodyJoints = readonly (Place | null)[];

// ---- /api/config

export interface ServerConfig {
  readonly mode: string;
  readonly modes: readonly string[];
  readonly pose?: string;
  readonly poses?: Readonly<Record<string, string>>; // not from an older server
}

// ---- the events

export type LiveEvent = SettingsEvent | CallEvent | UploadEvent | DownloadEvent | VideoEvent | StartedEvent | CutsEvent | SheetEvent | PickEvent
  | RoughContactEvent | ContactEvent | LateEvent | CameraEvent | JointsEvent | BodyEvent | BodyTrackEvent | MotionStartedEvent | MotionEvent
  | SolvedMotionEvent | SolverFailedEvent | BallEvent | SceneEvent | DefinitionsEvent | FollowingEvent | DoneEvent | ErrorEvent | EndEvent;

// What any event of a run may carry.
interface Stamped {
  readonly t?: number; // seconds since the run started
  readonly time_unsure?: boolean; // redone later, so its time says nothing
  readonly where?: string; // 'workflow, hosted', 'workflow, local' or the laptop
  readonly workflow?: string;
  readonly parts?: Readonly<Record<string, string>>; // the other Workflows of this step, and where they ran
}

// What a run was started with. Any of it may be missing.
export interface SettingsEvent extends Stamped {
  readonly step: 'settings';
  readonly order?: Setting;
  readonly pose?: Setting;
  readonly pose_name?: Setting;
  readonly body_solver?: Setting;
  readonly whole_move?: Setting;
  readonly goalkeeper?: Setting;
}
export type Setting = string | number | boolean | null;

export interface UploadEvent extends Stamped {
  readonly step: 'upload';
  readonly percent: number;
}

export interface DownloadEvent extends Stamped {
  readonly step: 'download';
  readonly percent: number;
  readonly saved?: boolean;
}

export interface VideoEvent extends Stamped {
  readonly step: 'video';
  readonly url: string;
  readonly fps: number;
  readonly frames: number;
  readonly size: readonly [width: number, height: number];
}

export interface StartedEvent extends Stamped {
  readonly step: 'started';
  readonly mode: string;
  readonly timing?: string | null; // 'staged': the times are made up
  readonly recorded?: number | null; // seconds since 1970
}

export type Shot = readonly [firstFrame: number, lastFrame: number, startsWith: string];

export interface CutsEvent extends Stamped {
  readonly step: 'cuts';
  readonly shots?: readonly Shot[];
  readonly partial?: boolean;
}

// The sheet of small pictures that the label is made from.
export interface SheetEvent extends Stamped {
  readonly step: 'sheet';
  readonly shot: number;
  readonly sheet: string;
  readonly provisional?: boolean;
}

// The rough moment of contact, from a second sheet. The exact contact follows.
export interface RoughContactEvent extends Stamped {
  readonly step: 'rough_contact';
  readonly shot: number;
  readonly frame: number | null; // null: none, and `why` says why
  readonly sheet: string;
  readonly tile_box: readonly [left: number, top: number, width: number, height: number] | null; // that frame on the sheet
  readonly why?: string | null;
  readonly provisional?: boolean;
}

// The run went on without this shot.
export interface LateEvent extends Stamped {
  readonly step: 'late';
  readonly shot: number;
  readonly why?: string | null;
}

export interface PickEvent extends Stamped {
  readonly step: 'pick';
  readonly shot: number;
  readonly picked: boolean;
  readonly kind?: string | null;
  readonly why?: string | null;
  readonly description?: string | null;
}

export interface ContactEvent extends Stamped {
  readonly step: 'contact';
  readonly shot: number;
  readonly provisional?: boolean; // came before the shot's label: it may still be dropped
  readonly box?: Box | null; // the kicker's, in pixels of the full picture
  readonly kicker_box?: Box | null; // the same from a Workflow: top, left, bottom, right in thousandths of the picture
  readonly confidence?: number | null; // the model's own, from 0 to 1
  readonly frame: number | null;
  readonly why?: string | null;
}

// A line, an arc or a point of the pitch, in pixels of the full picture.
export interface Marking { readonly name: string; readonly points: readonly Pixel[] }
export interface CameraEvent extends Stamped {
  readonly step: 'camera';
  readonly shot: number;
  readonly provisional?: boolean;
  readonly frame: number | null;
  readonly accepted: boolean;
  readonly method?: string | null; // 'learned', 'classical' or 'carried'
  readonly markings?: readonly Marking[] | null; // what was found in the picture, before any camera
  readonly markings_frame?: number | null; // the picture they were found in
  readonly markings_on_paint?: boolean | null; // each confirmed on real paint, and the camera rests on them; else only what the networks saw
  readonly camera: (StoredCamera & { readonly size?: readonly [number, number] }) | null;
  readonly why?: readonly string[] | string | null;
}

interface Toes<Point> {
  readonly left_toe?: Point | null;
  readonly right_toe?: Point | null;
}

// The joints of the kicker: of one picture, or of many by their frame numbers.
export interface JointsEvent extends Stamped, Toes<Pixel> {
  readonly step: 'joints';
  readonly shot: number;
  readonly provisional?: boolean;
  readonly frame?: number | null;
  readonly xy?: PictureJoints | null;
  readonly frames?: Readonly<Record<string, PictureJoints>>;
  readonly conf?: readonly number[] | null; // of each joint in xy, 0 to 1
  readonly crop?: Box | null;
  readonly pose_name?: string;
  readonly seconds?: number;
  readonly why?: string | null;
}

export type Box = readonly [left: number, top: number, right: number, bottom: number];

// The body at contact. It may come several times: each replaces the one before, and the last is not provisional.
export interface BodyEvent extends Stamped, Toes<Place> {
  readonly step: 'body3d';
  readonly provisional?: boolean;
  readonly from_shots?: readonly number[]; // the shots used so far
  readonly verdict: Verdict;
  readonly why?: readonly string[];
  readonly names: readonly string[];
  readonly joints: BodyJoints | null; // null: refused
  readonly doubtful: readonly string[];
  readonly views?: readonly BodyView[];
  // only the final body: a better one from fewer shots that was shown before it, and the views it does not fit
  readonly replaces_provisional?: { readonly verdict: Verdict; readonly from_shots?: readonly number[] | null };
  readonly views_that_miss?: readonly { readonly shot: number; readonly miss_pct: number; readonly limit_pct: number }[];
  readonly seconds?: number;
}

export interface BodyView extends Toes<Pixel> {
  readonly shot: number;
  readonly used: boolean;
  readonly why?: string | null;
  readonly frame?: number | null;
  readonly xy?: PictureJoints | null;
  readonly miss_px?: number;
  readonly joints_used?: number;
  readonly naming?: string; // whether left and right were as the pose model named them
}

// A body in one shot at many of its frames: a proposal, tested with made-up events only.
export interface BodyTrackEvent extends Stamped {
  readonly step: 'body3d';
  readonly verdict?: undefined;
  readonly shot: number;
  readonly frames: readonly number[];
  readonly xyz: readonly (readonly Place[])[];
  readonly ball?: readonly Place[];
  readonly seconds?: number;
}

export interface MotionStartedEvent extends Stamped {
  readonly step: 'body3d_seq_started';
}

// The body through the kick: lists with one entry for each time.
export interface MotionEvent extends Stamped {
  readonly step: 'body3d_seq';
  readonly provisional?: boolean; // as for the body
  readonly from_shots?: readonly number[];
  readonly verdict: Verdict;
  readonly why?: readonly string[];
  readonly names: readonly string[];
  readonly times: readonly number[]; // seconds from contact
  readonly joints: readonly BodyJoints[] | null; // null: refused
  readonly left_toe?: readonly (Place | null)[];
  readonly right_toe?: readonly (Place | null)[];
  readonly kicking_foot: string;
  readonly reference_shot: number;
  readonly views: readonly MotionView[];
  readonly seconds?: number;
}

// The motion again, with one body of fixed limb lengths fitted to it (pipeline/body_solver/). `verdict`, `why` and `checks` are
// those of the fitted body, and `before` has the motion's own. In runs stored before that body had checks, they are
// still the motion's, and `checks_are_of` says so.
export interface SolvedMotionEvent extends Omit<MotionEvent, 'step' | 'joints'> {
  readonly step: 'body3d_solved';
  readonly joints: readonly BodyJoints[];
  readonly before: Pick<MotionEvent, 'joints' | 'left_toe' | 'right_toe'> & Partial<Pick<MotionEvent, 'verdict' | 'why'>>;
  readonly placed_by_body: readonly (readonly boolean[])[]; // for each time, the 17 joints and the two toes: not measured
  readonly checks_are_of?: string;
  readonly added_afterwards?: boolean; // only in a stored copy of a run that did not run the solver itself
  readonly what?: string;
}

// In place of body3d_solved: why there is no such body. The motion stays as it is.
export interface SolverFailedEvent extends Stamped {
  readonly step: 'body_solver_failed';
  readonly why?: string | readonly string[];
}

export interface MotionView {
  readonly shot: number;
  readonly used: boolean;
  readonly why?: string | null;
  readonly frames: readonly (number | null)[];
  readonly cameras: readonly (Camera | null)[];
}

export interface BallEvent extends Stamped {
  readonly step: 'ball';
  readonly provisional?: boolean; // as for the body
  readonly from_shots?: readonly number[];
  readonly verdict: Verdict;
  readonly why?: readonly string[];
  readonly radius: number;
  readonly contact: { readonly position: Place } | null;
  readonly launch: Launch | null;
  readonly track?: readonly BallPoint[];
  readonly views: readonly BallView[]; // pixels of a 1920x1080 picture
  readonly looks?: readonly BallLook[] | null; // every picture that the finders looked at
  readonly seconds?: number;
}

export interface BallPoint {
  readonly t: number;
  readonly position: Place;
  readonly shots?: readonly number[]; // the views it was measured from
}

export interface Launch {
  readonly use?: boolean; // whether a page may show the speed
  readonly speed_ms: number;
  readonly speed_kmh: number;
  readonly why_not?: string; // where `use` is false
  // the flight fitted to all views: where it starts, in metres, and how fast, in m/s
  readonly start?: Place;
  readonly velocity?: Place;
}

// What the finders said of one picture. Both null: nothing found. SAM 3 is asked only where the detector is not enough.
export interface BallLook {
  readonly shot: number;
  readonly frame: number;
  readonly detector: { readonly box: Box; readonly conf: number } | null;
  readonly sam3: { readonly box: Box; readonly conf: number; readonly outline?: readonly Pixel[] | null } | null;
  readonly asked_sam3?: boolean;
  readonly xy?: Pixel | null; // null: the 3D did not use it
  readonly centre_from?: string | null; // 'detector', 'sam3', or 'streak': by its movement
}
export interface BallView {
  readonly shot: number;
  readonly frame: number | null;
  readonly at_contact: boolean;
  readonly why?: string | null; // where it was not found
  readonly xy: Pixel | null;
  readonly flight_miss_cm?: number | null; // how far this view is from the flight
  readonly flight: readonly { readonly frame: number; readonly xy: Pixel }[];
}

export interface SceneEvent extends Stamped {
  readonly step: 'scene';
  readonly scene?: unknown; // null: it failed
}

// Every Workflow definition a run called.
export interface DefinitionsEvent extends Stamped {
  readonly step: 'definitions';
  readonly steps: Readonly<Record<string, DefinitionTimes>>;
}
export interface DefinitionTimes {
  readonly where: string;
  readonly times?: number; // how often it was called
  readonly first_start?: number | null; // seconds since the run started
  readonly last_end?: number | null;
}
// One call of a Workflow: once when it starts, and again, with the same id, when it is over.
export interface CallEvent extends Stamped {
  readonly step: 'call';
  readonly id: number | string;
  readonly workflow: string;
  readonly where: string;
  readonly start: number; // seconds since the run started
  readonly seconds?: number | null; // only when it is over
  readonly error?: string | null;
}

// The pictures round one shot's contact, where reading them failed.
export interface FollowingEvent extends Stamped {
  readonly step: 'following';
  readonly shot: number;
  readonly failed: string;
}

export interface DoneEvent extends Stamped {
  readonly step: 'done';
  readonly seconds: number;
  readonly late_shots?: readonly number[]; // those the run went on without
  readonly usable_shots?: readonly number[] | null; // those with a solved camera
  readonly error?: string;
  readonly from_run?: string;
}

export interface ErrorEvent extends Stamped {
  readonly step: 'error';
  readonly message: string;
}

export interface EndEvent extends Stamped {
  readonly step: 'end';
}
