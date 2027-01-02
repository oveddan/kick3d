// What the page knows of one run. It only ever changes by applyEvent in run_events.ts, which works on a copy.
import type { Bone } from '../geometry.js';
import type { Camera, NumberList, Place } from '../show/space.js';
import type {
  BallEvent, BodyEvent, BodyTrackEvent, Box, CallEvent, CameraEvent, ContactEvent, DefinitionTimes, DoneEvent, LiveEvent, MotionEvent, PickEvent,
  PictureJoints, RoughContactEvent, SettingsEvent, Shot, SolvedMotionEvent, VideoEvent,
} from './live_events.js';
import type { ExplainedStep, StepName } from './step_table.js';
import type { StoredScene } from './stored_scene.js';
import type { WholeBodiesEvent, WholeEndEvent, WholeEvent, WholeKeeperEvent, WholePasserEvent, WholeTouch } from './whole_events.js';

export type RunEvent = LiveEvent | WholeEvent;

export interface SolvedCamera {
  readonly event: CameraEvent;
  readonly numbers: Camera | null; // null: no camera
  readonly cameAt: number; // on the page's own clock
}
export interface BodyTrack {
  readonly t: NumberList;
  readonly xyz: BodyTrackEvent['xyz'];
  readonly ball: { readonly t: NumberList; readonly xyz: readonly Place[] } | null;
}
export interface Transfer { readonly name: 'Upload' | 'Download'; readonly percent: number }
export interface Failure { readonly shot: number | null; readonly why: string }

// The whole move, from the pass to the goal, as far as it is there.
export interface WholeMove {
  latest: WholeEvent;
  since: number; // seconds of the run's clock
  latestAt: number;
  atRoboflow: { readonly start: number; readonly end: number; readonly isStartInferred: boolean } | null; // from its first work there to its last
  span: readonly [from: number, to: number] | null; // seconds from the shot
  views: readonly number[];
  cameras: Set<number>;
  scorerIn: Set<number>;
  passerIn: Set<number>;
  ball: Map<number, Place>; // by its time
  touches: readonly WholeTouch[];
  passer: WholePasserEvent | null;
  bodies: Map<string, WholeBodiesEvent>; // by role
  keeper: WholeKeeperEvent | null; // the last word on the goalkeeper
  places: Map<string, Set<string>>; // where it ran, and the Workflows there
  end: WholeEndEvent | null;
  endedAt: number;
  hasBodySolver: boolean; // it says that its bodies went through the solver
  isMadeAfterwards: boolean; // from the run's stored events, so its times say nothing of the run
  address: string | null; // of the finished scene's file
  sceneCount: number; // goes up each time that file is written: a goalkeeper who comes late makes it anew
  scene: StoredScene | null; // the finished one, once it is loaded
  loadedCount: number; // goes up with each scene that is loaded
}

export const LONGEST_FOOTAGE_SECONDS = 3.5; // of the video, however slowly it plays: the limit to switch to; off by default
// Returns a run of which nothing is known yet.
export const freshRun = (wantedMode: string | null = null, longestFootage = Infinity) => ({
  longestFootage, // seconds of any one shot that the page plays (footage.ts); Infinity: no limit
  wantedMode, // the mode that was asked for
  localVideo: null as string | null, // the address of a file dropped on the page
  video: null as VideoEvent | null,
  shots: [] as readonly Shot[],
  cutsDone: false,
  sheets: new Set<number>(), // the shots whose sheet for the label is made
  picks: new Map<number, PickEvent>(),
  roughContacts: new Map<number, RoughContactEvent>(),
  contacts: new Map<number, ContactEvent>(),
  cameras: new Map<number, SolvedCamera>(),
  joints: new Map<number, Readonly<Record<string, PictureJoints>>>(), // of each shot, by the frame number
  jointsFound: new Map<number, boolean>(), // the shots whose joints were asked for
  crops: new Map<number, Box>(),
  tracks: new Map<number, BodyTrack>(),
  lastTrack: null as number | null,
  poseNames: new Set<string>(),
  body: null as BodyEvent | null,
  motion: null as MotionEvent | null, // with a solved body: the solved side
  solved: null as SolvedMotionEvent | null,
  whyNotSolved: null as string | null, // the body solver gave no body: its reason, as the run says it
  motionRuns: false,
  late: new Map<number, string>(), // the shots the run went on without, and why
  areJointsFirst: false, // the joints do not wait for the camera
  isEarly: false, // the shots are worked on before their labels are in
  ball: null as BallEvent | null,
  hasScene: false,
  whole: null as WholeMove | null, // what follows the kick, where the server makes it
  transfer: null as Transfer | null,
  clockStart: null as number | null, // on the page's own clock
  startedAt: {} as Partial<Record<StepName, number>>,
  lastAt: {} as Partial<Record<string, number>>,
  firstSeen: {} as { readonly contact?: number; readonly body3d?: number }, // when the first of them was there to look at
  calls: new Map<number | string, CallEvent>(), // of Workflows, by their ids: the newest word on each
  definitions: {} as Readonly<Record<string, DefinitionTimes>>, // the same, summed up at the end
  untimed: new Set<string>(),
  timing: null as string | null,
  ranWhere: new Map<ExplainedStep, ReadonlyMap<string, string>>(), // the Workflows of each step, and where they ran
  failures: new Map<StepName, readonly Failure[]>(),
  done: null as DoneEvent | null,
  over: false,
  stoppedAt: 0,
  problem: null as string | null, // what stopped it, in words
  mode: null as string | null,
  settings: null as SettingsEvent | null, // what the run was started with, where it says so
  stored: false,
  recorded: null as number | null, // seconds since 1970
});
export type Run = ReturnType<typeof freshRun>;

// Returns a copy that can be changed without the first one noticing.
export function copyOfRun(run: Run): Run {
  const { whole } = run;
  return {
    ...run,
    sheets: new Set(run.sheets), picks: new Map(run.picks), roughContacts: new Map(run.roughContacts), contacts: new Map(run.contacts),
    cameras: new Map(run.cameras), joints: new Map(run.joints), jointsFound: new Map(run.jointsFound), crops: new Map(run.crops),
    tracks: new Map(run.tracks), calls: new Map(run.calls), poseNames: new Set(run.poseNames), late: new Map(run.late), startedAt: { ...run.startedAt },
    lastAt: { ...run.lastAt }, untimed: new Set(run.untimed), ranWhere: new Map(run.ranWhere), failures: new Map(run.failures),
    whole: whole && {
      ...whole, cameras: new Set(whole.cameras), scorerIn: new Set(whole.scorerIn), passerIn: new Set(whole.passerIn),
      ball: new Map(whole.ball), bodies: new Map(whole.bodies), places: new Map(whole.places),
    },
  };
}

// The bones between the joints of the COCO list. 17 and 18 are the toes, where the run has them.
export const COCO_BONES: readonly Bone[] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [11, 12], [5, 11], [6, 12], [11, 13], [13, 15], [12, 14], [14, 16], [15, 17], [16, 18],
];
export const FACE_JOINTS = 5; // the first joints are the nose, the eyes and the ears
export const COCO_JOINT_COUNT = 17; // the toes come after them

// Returns the joints with the two toes behind them.
export const withToes = <Point>(
  joints: readonly (Point | null)[], leftToe: Point | null | undefined, rightToe: Point | null | undefined,
): (Point | null)[] => [...joints, leftToe ?? null, rightToe ?? null];
