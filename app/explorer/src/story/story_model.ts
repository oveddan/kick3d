// What the explainer tells of one finished run, worked out once from the run's state. Pure: nothing is drawn or loaded here.
import type { BallEvent, BodyEvent, BodyJoints, CameraEvent, ContactEvent, MotionEvent } from '../live/live_events.js';
import { foundContacts, framesPerSecond, isDropped, isRunOver, videoSize } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import type { PlayedScene } from '../live/scene_play.js';
import { motionBeforeSolver } from '../live/solver_sides.js';
import { PICTURE_HEIGHT, PICTURE_WIDTH, positionOf } from '../show/camera_math.js';
import type { Camera, Pixel, Place } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import type { Leaving } from './story_words.js';
import { LEAVING, leftOutWords } from './story_words.js';

// The rule: no stretch of footage of one shot plays for longer than this, anywhere here. It is time of the video:
// slower, or the same stretch again, is allowed. Every player here is held to it.
export const LONGEST_FOOTAGE_SECONDS = 3.5;
export const TOGETHER_FROM = -0.8; // seconds from the contact: the stretch in which the clips play together
export const TOGETHER_TO = 0.6;
export const PREVIEW_SECONDS = 1.2; // of each shot, played while the run has not found its contact yet
export const LEAD_FROM = -1.2; // and the stretch in which each plays up to its contact
const SAME_PLACE = 2; // metres: cameras nearer to each other than this are one camera shown twice

export interface PictureBox { readonly left: number; readonly top: number; readonly right: number; readonly bottom: number } // in pixels of a 1920 x 1080 picture

// One shot of the video, and all that the run found in it.
export interface Clip {
  readonly shot: number; // counts from 0; `name` is what the page calls it
  readonly name: string;
  readonly firstFrame: number;
  readonly lastFrame: number;
  readonly stillFrame: number; // the contact, or the middle of a shot without one
  readonly isKick: boolean; // the label kept it
  readonly contactFrame: number | null;
  readonly zeroFrame: number; // the frame at time 0: the contact, or where the motion lined it up more finely
  readonly cameras: ReadonlyMap<number, Camera>; // by frame
  readonly camera: Camera | null; // at contact
  readonly leftOut: string; // why the 3D did not use it, if it did not
  readonly joints: readonly (Pixel | null)[] | null; // of the kicker at contact, in pixels of a 1920 x 1080 picture
  readonly isInBody: boolean; // the 3D body was made with it
  readonly isInMotion: boolean; // and the 3D motion
  readonly score: number; // of its camera
  readonly kickerBox: PictureBox | null; // at contact, where the event has it
  readonly sameCameraAs: readonly number[]; // other shots, in the run's own words
}
// A place where a camera stood. The same camera can have made several clips: a goal is often shown twice.
export interface Stand { readonly clips: readonly Clip[]; readonly shown: Clip; readonly camera: Camera; readonly place: Place }

export interface StoryData {
  readonly run: Run;
  readonly framesPerSecond: number;
  readonly clips: readonly Clip[];
  readonly kicks: readonly Clip[]; // those with a contact
  readonly stands: readonly Stand[];
  readonly views: readonly Clip[]; // the clips that go on to the 3D: one for each stand
  readonly leaving: ReadonlyMap<number, Leaving>; // the shots that drop out before that, and why
  readonly body: (BodyEvent & { readonly joints: BodyJoints }) | null;
  readonly kickingAnkle: number | null; // among the joints; null: the run has not said
  readonly motion: MotionEvent | null; // null where it was refused
  readonly motionBefore: MotionEvent | null; // before the body solver; null where there was no solver
  readonly ball: BallEvent | null;
  readonly isPlaceKnown: boolean; // where he kicked: before that `kickPlace` is only somewhere to look
  readonly kickPlace: Place;
  readonly whole: PlayedScene | null;
}

const isWhole = (body: BodyEvent | null): body is BodyEvent & { readonly joints: BodyJoints } => body !== null && body.joints !== null;

// Returns the frame each clip was at when the foot met the ball, as the motion lined them up; the contact where it did not.
function zeroFrameOf(run: Run, shot: number, contactFrame: number): number {
  const view = run.motion?.views.find((candidate) => candidate.shot === shot);
  const times = run.motion?.times ?? [];
  const nearest = times.reduce((best, time, index) => (Math.abs(time) < Math.abs(times[best] ?? Infinity) ? index : best), 0);
  return view?.frames?.[nearest] ?? contactFrame;
}
function camerasOf(run: Run, shot: number): ReadonlyMap<number, Camera> {
  const cameras = new Map<number, Camera>();
  const view = run.motion?.views.find((candidate) => candidate.shot === shot);
  view?.frames?.forEach((frame, index) => {
    const camera = view.cameras?.[index];
    if (frame !== null && camera) cameras.set(frame, camera);
  });
  const solved = run.cameras.get(shot);
  if (solved?.numbers && solved.event.frame !== null) cameras.set(solved.event.frame, solved.numbers);
  return cameras;
}
const isUsedIn = (views: readonly { readonly shot: number; readonly used: boolean }[] | undefined, shot: number) => views?.some((view) => view.shot === shot && view.used) ?? false;
// Two fields that the server sends and the types of ../live do not name.
const scoreOf = (event: CameraEvent | undefined) => (event as { readonly score?: number } | undefined)?.score ?? 0;
function boxIn(event: ContactEvent | undefined): PictureBox | null {
  const box = (event as { readonly kicker_box?: readonly [top: number, left: number, bottom: number, right: number] | null } | undefined)?.kicker_box;
  if (!box) return null;
  const [top, left, bottom, right] = box; // in thousandths of the picture
  return { top: top * PICTURE_HEIGHT / 1000, left: left * PICTURE_WIDTH / 1000, bottom: bottom * PICTURE_HEIGHT / 1000, right: right * PICTURE_WIDTH / 1000 };
}
function clipOf(run: Run, shot: number): Clip {
  const [firstFrame, lastFrame] = present(run.shots[shot]);
  const contactFrame = isDropped(run, shot) ? null : run.contacts.get(shot)?.frame ?? null;
  const solved = contactFrame === null ? undefined : run.cameras.get(shot);
  // the joints are in the pixels of the camera's picture: 1920 wide also where the video itself is smaller
  const [width, height] = solved?.event.camera?.size ?? videoSize(run);
  const joints = solved?.event.frame == null ? null : run.joints.get(shot)?.[solved.event.frame];
  const bodyView = run.body?.views?.find((view) => view.shot === shot);
  return {
    shot, name: String(shot + 1), firstFrame, lastFrame, contactFrame,
    stillFrame: contactFrame ?? (firstFrame + lastFrame) >> 1,
    isKick: run.picks.get(shot)?.picked ?? false,
    zeroFrame: contactFrame === null ? 0 : zeroFrameOf(run, shot, contactFrame),
    cameras: contactFrame === null ? new Map() : camerasOf(run, shot),
    camera: solved?.numbers ?? null,
    leftOut: bodyView && !bodyView.used ? leftOutWords(bodyView.why) : '',
    joints: joints?.map((joint) => joint && [joint[0] * PICTURE_WIDTH / width, joint[1] * PICTURE_HEIGHT / height] as const) ?? null,
    isInBody: bodyView?.used ?? false,
    isInMotion: isUsedIn(run.motion?.views, shot),
    score: scoreOf(solved?.event),
    kickerBox: boxIn(run.contacts.get(shot)),
    sameCameraAs: [...run.body?.views ?? [], ...run.motion?.views ?? []].flatMap((view) => {
      const other = view.shot === shot ? /the same camera as shot (\d+)/.exec(view.why ?? '')?.[1] : undefined;
      return other === undefined ? [] : [Number(other)];
    }),
  };
}

function isSameCamera(first: Clip, second: Clip): boolean {
  if (first.sameCameraAs.includes(second.shot) || second.sameCameraAs.includes(first.shot)) return true;
  if (!first.camera || !second.camera) return false;
  const [here, there] = [positionOf(first.camera), positionOf(second.camera)];
  return Math.hypot(here[0] - there[0], here[1] - there[1], here[2] - there[2]) < SAME_PLACE;
}
// Returns the places where the cameras stood. Of several clips from one, that which the 3D used is shown, else the one with the surest camera.
function standsOf(solved: readonly Clip[]): Stand[] {
  const groups: Clip[][] = [];
  for (const clip of solved) {
    const group = groups.find((others) => others.some((other) => isSameCamera(clip, other)));
    if (group) group.push(clip); else groups.push([clip]);
  }
  const worth = ({ isInMotion, isInBody, score }: Clip) => (isInMotion ? 4 : 0) + (isInBody ? 2 : 0) + score;
  return groups.map((clips) => {
    const shown = clips.reduce((best, clip) => (worth(clip) > worth(best) ? clip : best));
    const camera = present(shown.camera);
    return { clips, shown, camera, place: positionOf(camera) };
  });
}
// Returns why each shot drops out before the 3D, as far as the run has got.
function leavingOf(run: Run, clips: readonly Clip[], views: readonly Clip[]): Map<number, Leaving> {
  const wordsFor = ({ shot, camera }: Clip): Leaving | null => {
    if (isDropped(run, shot)) return LEAVING.otherAction;
    const unanswered = !isRunOver(run) ? null : run.problem ? LEAVING.notReached : undefined; // of a run that broke off nothing is known of the rest
    if (!run.contacts.has(shot)) return unanswered === undefined ? LEAVING.noContact : unanswered;
    if (run.contacts.get(shot)?.frame === null) return LEAVING.noContact;
    if (camera) return views.some((view) => view.shot === shot) ? null : LEAVING.sameAngle;
    return run.cameras.has(shot) || unanswered === undefined ? LEAVING.noLines : unanswered;
  };
  return new Map(clips.flatMap((clip) => { const words = wordsFor(clip); return words ? [[clip.shot, words] as const] : []; }));
}

// Returns the ankle that kicked: as the motion names it, else the one nearest to the ball; null where neither can say.
function kickingAnkleOf(run: Run): number | null {
  const named = run.motion?.names.indexOf(run.motion.kicking_foot) ?? -1;
  if (named >= 0) return named;
  const ball = run.ball?.contact?.position;
  const [leftOff, rightOff] = [15, 16].map((ankle) => {
    const place = run.body?.joints?.[ankle];
    return ball && place ? Math.hypot(place[0] - ball[0], place[1] - ball[1], place[2] - ball[2]) : Infinity;
  });
  if (leftOff === rightOff) return null;
  return present(leftOff) < present(rightOff) ? 15 : 16;
}
function middleOfBody(joints: BodyJoints | null | undefined): Place | null {
  const found = joints?.filter((joint) => joint !== null) ?? [];
  if (!found.length) return null;
  const mean = (axis: 0 | 1 | 2) => found.reduce((sum, joint) => sum + joint[axis], 0) / found.length;
  return [mean(0), mean(1), 0];
}

// Returns the clips whose close-up is shown: one for each stand, and any other that the 3D body was made with.
export const closeUpClipsOf = ({ clips, shown }: Stand): Clip[] => clips.filter((clip) => clip === shown || clip.isInBody);

// Returns everything the explainer shows of a run.
export function storyDataOf(run: Run, whole: PlayedScene | null): StoryData {
  const clips = run.shots.map((_, shot) => clipOf(run, shot));
  const kicks = foundContacts(run).map(({ shot }) => present(clips[shot]));
  const stands = standsOf(kicks.filter(({ camera }) => camera));
  const views = stands.map(({ shown }) => shown);
  const body = isWhole(run.body) ? run.body : null;
  return {
    run, clips, kicks, body, whole, framesPerSecond: framesPerSecond(run),
    stands, views, leaving: leavingOf(run, clips, views),
    kickingAnkle: kickingAnkleOf(run),
    motion: run.motion?.joints ? run.motion : null,
    motionBefore: run.solved ? motionBeforeSolver(run) : null,
    ball: run.ball?.contact ? run.ball : null,
    isPlaceKnown: Boolean(body ?? run.ball?.contact),
    kickPlace: middleOfBody(body?.joints) ?? run.ball?.contact?.position ?? [11, 0, 0],
  };
}

// Returns the frame of a clip at a time from the contact, kept inside its shot.
export const frameAt = ({ zeroFrame, firstFrame, lastFrame }: Clip, time: number, framesEachSecond: number): number => (
  Math.max(firstFrame, Math.min(lastFrame, Math.round(zeroFrame + time * framesEachSecond)))
);
