// Turns the events of a stored run into the page's model (scene_model.ts). Nothing is estimated here:
// every number is the run's own.
import { pack } from '../geometry.js';
import { clipWithFrames } from './clips.js';
import type { KickNumber } from './kick_numbers.js';
import type {
  BallEvent, BodyEvent, CameraEvent, ContactEvent, CutsEvent, EventOf, RunEvent, RunSummary, SequenceEvent,
} from './run_events.js';
import { footNamedIn, momentsFrom } from './scene_model.js';
import type { Angle, Ball, FrameRange, Moment, Player, SceneModel } from './scene_model.js';
import { SPEED_UNIT, speedText } from './speed_text.js';
import { entriesOf } from './type_helpers.js';
import { TRUST, plainReasons, trustOf } from './verdict_words.js';

// The runs' names for the kinds of shot, in plain words; the two versions of the chain differ.
const KIND_WORDS: Readonly<Partial<Record<string, string>>> = {
  live: 'live', live_play: 'live', replay: 'replay', replay_main_action: 'replay',
};

// Returns the last event of a step, or undefined.
function lastEvent<Step extends RunEvent['step']>(
  events: readonly RunEvent[], step: Step,
): EventOf<Step> | undefined {
  return events.findLast((event): event is EventOf<Step> => event.step === step);
}

// Returns the last event of a step about one shot, or undefined.
function lastEventOfShot<Step extends 'camera' | 'joints' | 'pick'>(
  events: readonly RunEvent[], step: Step, shot: number,
): EventOf<Step> | undefined {
  return events.findLast((event): event is EventOf<Step> => (
    event.step === step && 'shot' in event && event.shot === shot
  ));
}

// A shot the run found the kick in.
interface FoundContact extends ContactEvent {
  readonly frame: number;
}

// ---- the player and the ball

// Returns in how many views the run measured each joint, per instant, the toes behind the 17 joints.
// What the 3D body at contact calls doubtful counts as not measured at the instant of contact.
function supportOfRun(
  sequence: SequenceEvent, body: BodyEvent | undefined,
): Player['support'] {
  if (!sequence.joint_views) return null;
  const distances = sequence.times.map(Math.abs);
  const contact = distances.indexOf(Math.min(...distances));
  const doubtful = (body?.doubtful ?? []).map((name) => sequence.names.indexOf(name));
  return sequence.joint_views.map((views, instant) => {
    const counts: (number | null)[] = [...views, ...(sequence.toe_views?.[instant] ?? [null, null])];
    if (instant === contact) doubtful.forEach((joint) => { counts[joint] = 0; });
    return counts;
  });
}

// Returns the kicker, with the toes behind the 17 joints; without 3D where the run refused it.
function kickerOfRun(sequence: SequenceEvent | undefined, body: BodyEvent | undefined): Player {
  const joints = (sequence?.joints ?? []).map((measured, instant) => [
    ...measured, sequence?.left_toe?.[instant] ?? null, sequence?.right_toe?.[instant] ?? null,
  ]);
  return {
    id: 'kicker',
    role: 'kicker',
    name: null,
    kickingFoot: footNamedIn(sequence?.kicking_foot),
    times: sequence && joints.length ? sequence.times : [],
    joints,
    support: sequence && joints.length ? supportOfRun(sequence, body) : null,
    verdict: sequence?.verdict ?? null,
    why: sequence?.why ?? ['the run stopped before the 3D motion'],
  };
}

// Returns the ball's speed off the foot, in m/s, with the chain's word on whether to show it.
function speedOffFootOf(ball: BallEvent): KickNumber {
  const { launch, why = [] } = ball;
  if (!launch) return { value: null, trust: TRUST.missing, reason: plainReasons(why), details: why };
  const number = { value: launch.speed_ms, give: launch.give_ms, details: why };
  // runs stored before the chain asked for a good verdict can say `use` with a rough ball
  if (launch.use && ball.verdict === 'good') return { ...number, trust: TRUST.good, reason: '' };
  return { ...number, trust: TRUST.unreliable, reason: launch.why_not ?? plainReasons(why) };
}

// Returns the ball, its place at contact first, or null if the run did not look for it.
function ballOfRun(ball: BallEvent | undefined): Ball | null {
  if (!ball) return null;
  const flight = (ball.track ?? []).map((point) => ({ time: point.t, position: point.position }));
  const contact = ball.contact && { time: 0, position: ball.contact.position };
  return {
    points: contact ? [contact, ...flight] : [],
    speedOffFoot: speedOffFootOf(ball),
    placeTrust: trustOf(ball.verdict),
    why: ball.why ?? [],
  };
}

// ---- the angles

// Returns the replay angles, in the order of the video: every shot with a contact frame.
function anglesOf(
  events: readonly RunEvent[], cuts: CutsEvent, sequence: SequenceEvent | undefined,
): Angle[] {
  const contacts = events.filter((event): event is FoundContact => (
    event.step === 'contact' && event.frame !== null
  ));
  const latestByShot = new Map(contacts.map((event) => [event.shot, event]));
  const inOrder = [...latestByShot.values()].sort((first, second) => first.shot - second.shot);
  return inOrder.map((contact) => angleOf(contact, events, cuts, sequence));
}

// Returns where a shot lies in the video, from its cut to the next.
function footageOfShot(cuts: CutsEvent, shot: number): FrameRange {
  const [first, last] = cuts.shots[shot];
  return { first, last };
}

// Returns where every shot of a run's video lies in it, by its number; empty where the run does not say.
export function footageOfRun(events: readonly RunEvent[]): FrameRange[] {
  const cuts = lastEvent(events, 'cuts');
  return cuts ? cuts.shots.map((_, shot) => footageOfShot(cuts, shot)) : [];
}

// Returns one replay angle: where its shot lies in the video, and the moments it has a camera for.
function angleOf(
  contact: FoundContact,
  events: readonly RunEvent[],
  cuts: CutsEvent,
  sequence: SequenceEvent | undefined,
): Angle {
  const { shot } = contact;
  const view = sequence?.views.find((candidate) => candidate.shot === shot);
  const solved = lastEventOfShot(events, 'camera', shot);
  const inMotion = sequence?.joints && view?.used && view.frames && view.cameras
    ? momentsFrom({ times: sequence.times, frames: view.frames, cameras: view.cameras }) : null;
  const isInMotion = inMotion !== null;
  const moments = inMotion ?? momentAtContact(solved);
  return {
    shot,
    key: String(shot),
    name: `Shot ${shot}`,
    ...sayingOf(shot, events),
    isUsable: (lastEvent(events, 'done')?.usable_shots ?? []).includes(shot),
    footage: footageOfShot(cuts, shot),
    contactFrame: isInMotion ? frameNearestContact(moments) : contact.frame,
    moments,
    isInMotion,
    // seconds of the kick that pass in one second of this replay: under 1 in slow motion
    // where the run does not say, it is played as if it were 1, and the page says so
    replaySpeed: isInMotion ? view?.speed ?? 1 : 1,
    isSpeedKnown: Boolean(isInMotion && view?.speed),
    foundJoints: foundJointsOf(shot, events),
    foundBalls: foundBallsOf(shot, events),
    whyNoPose: isInMotion ? null : view?.why ?? solved?.why?.[0] ?? 'no camera was solved',
  };
}

// Returns what the run says about a shot.
function sayingOf(
  shot: number, events: readonly RunEvent[],
): Pick<Angle, 'kind' | 'description'> {
  const pick = lastEventOfShot(events, 'pick', shot);
  const kind = pick?.kind ?? '';
  return {
    kind: KIND_WORDS[kind] ?? kind.replaceAll('_', ' '), description: pick?.description ?? '',
  };
}

// Returns the 2D joints the run used in a shot, or null. The 3D body's own list
// comes first: there the run has settled which of the people is the kicker, and left from right.
function foundJointsOf(shot: number, events: readonly RunEvent[]): Angle['foundJoints'] {
  const used = lastEvent(events, 'body3d')?.views.find((view) => view.shot === shot && view.xy);
  const first = lastEventOfShot(events, 'joints', shot);
  const positions = (used ?? first)?.xy;
  const frame = used?.frame ?? first?.frame;
  return positions && frame !== undefined ? { frame, positions } : null;
}

// Returns the pictures of a shot the run found the ball in, at contact and in flight.
function foundBallsOf(shot: number, events: readonly RunEvent[]): Angle['foundBalls'] {
  const views = lastEvent(events, 'ball')?.views ?? [];
  const view = views.find((candidate) => candidate.shot === shot);
  return [view, ...(view?.flight ?? [])].flatMap((sighting) => (
    sighting?.xy && sighting.frame !== null ? [{ frame: sighting.frame, position: sighting.xy }] : []
  ));
}

// Returns the frame of the moment nearest to contact.
function frameNearestContact(moments: readonly Moment[]): number {
  const byDistance = [...moments].sort((first, second) => Math.abs(first.time) - Math.abs(second.time));
  return byDistance[0].frame;
}

// Returns the one moment of an angle that has a camera at contact but no part in the 3D motion.
function momentAtContact(solved: CameraEvent | undefined): Moment[] {
  if (!solved?.accepted || !solved.camera || solved.frame === null) return [];
  return [{ frame: solved.frame, time: 0, camera: pack(solved.camera) }];
}

// ---- the whole

// Returns what the other stored runs of the clip say of the ball's speed, or nothing.
function remarksOnOtherRuns(otherRuns: readonly RunSummary[]): string[] {
  const speeds = otherRuns.flatMap(({ ball_launch: launch, ball_verdict: verdict }) => (
    launch?.use && verdict === 'good' ? [launch.speed_ms] : []
  ));
  if (!speeds.length) return [];
  const lowest = speedText(Math.min(...speeds));
  const highest = speedText(Math.max(...speeds));
  const range = lowest === highest ? lowest : `${lowest} to ${highest}`;
  const runs = speeds.length === 1 ? 'one other stored run' : `${speeds.length} other stored runs`;
  return [`Ball speed in ${runs} of this clip: ${range} ${SPEED_UNIT}.`];
}

// Returns the names of the optional parts this run does not have.
function gapsOf(model: Omit<SceneModel, 'gaps'>): string[] {
  const isWithout = {
    '3D of the kicker': !model.players[0].joints.length,
    ball: !model.ball?.points.length,
    'ball speed': model.ball?.speedOffFoot.value == null,
  };
  const withoutCamera = model.angles.filter((angle) => !angle.moments.length);
  return [
    ...entriesOf(isWithout).filter(([, isMissing]) => isMissing).map(([part]) => part),
    ...withoutCamera.map((angle) => `camera of shot ${angle.shot}`),
  ];
}

// Returns the page's model of a stored run, or throws with a sentence for the screen.
export function modelOfRun({ name, events, date, otherRuns }: {
  name: string; events: readonly RunEvent[]; date: string; otherRuns: readonly RunSummary[];
}): SceneModel {
  const cuts = lastEvent(events, 'cuts');
  if (!cuts?.fps) throw new Error('This stored run stopped before it had read the video');
  const sequence = lastEvent(events, 'body3d_seq');
  const clip = clipWithFrames(cuts.frames_read);
  if (!clip) throw new Error('The video of this stored run is not one the page knows');
  const angles = anglesOf(events, cuts, sequence);
  if (!angles.length) throw new Error('This stored run found the kick in no shot');
  const model = {
    name,
    title: clip.title,
    made: { how: 'Stored run', date, byHand: [] },
    video: { address: clip.video, framesPerSecond: cuts.fps },
    players: [kickerOfRun(sequence, lastEvent(events, 'body3d'))],
    ball: ballOfRun(lastEvent(events, 'ball')),
    events: [{ name: 'contact', time: 0, player: 'kicker' }],
    angles,
    soundShot: angles[0].shot,
    remarks: remarksOnOtherRuns(otherRuns),
  };
  return { ...model, gaps: gapsOf(model) };
}
