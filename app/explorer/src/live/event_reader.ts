// Reads one line of the server's stream. What is broken or unknown is logged and left out: it must never stop the page.
import type { RunEvent } from './run_model.js';

type Fields = Readonly<Record<string, unknown>>;
type Check = (value: unknown) => boolean;
type Needs = Readonly<Record<string, Check>>;

const isFields = (value: unknown): value is Fields => typeof value === 'object' && value !== null && !Array.isArray(value);
const isNumber: Check = (value) => typeof value === 'number' && Number.isFinite(value);
const isRate: Check = (value) => isNumber(value) && Number(value) > 0;
const isText: Check = (value) => typeof value === 'string';
const isFlag: Check = (value) => typeof value === 'boolean';
const isShot: Check = (value) => Number.isInteger(value) && Number(value) >= 0;
const listOf = (check: Check): Check => (value) => Array.isArray(value) && value.every(check);
const orNull = (check: Check): Check => (value) => value === null || check(value);
const orMissing = (check: Check): Check => (value) => value === undefined || value === null || check(value);
const missingIn = (fields: Fields, needs: Needs) => Object.keys(needs).filter((name) => needs[name]?.(fields[name]) === false);
const having = (needs: Needs): Check => (value) => isFields(value) && !missingIn(value, needs).length;

const isPoint = listOf(isNumber); // or a list of times, or the numbers of a camera
const isJoints = listOf(orNull(isPoint));
const isReason = orMissing((value) => isText(value) || listOf(isText)(value));
const isSetting = orMissing((value) => isText(value) || isNumber(value) || isFlag(value));
const isView = having({ shot: isShot, used: isFlag });
const hasPictures = having({ frames: listOf(orNull(isNumber)), cameras: listOf(orNull(isPoint)) });
const isMotionView: Check = (view) => isView(view) && isFields(view) && (!view.used || hasPictures(view)); // a view left out has none
const isBallView = having({ shot: isShot, frame: orNull(isNumber), xy: orNull(isPoint), flight: listOf(having({ frame: isNumber, xy: isPoint })) });
const isFound = orMissing(having({ box: isPoint, outline: orMissing(listOf(isPoint)) }));
const isLook = having({ shot: isShot, frame: isNumber, detector: isFound, sam3: isFound, xy: orMissing(isPoint) });

const ANY_EVENT: Needs = { t: orMissing(isNumber), where: orMissing(isText), parts: orMissing(isFields) };
const REFUSED: Needs = { views: orMissing(listOf(isView)), why: isReason }; // a body or a motion without joints
const MOTION: Needs = {
  names: listOf(isText), times: (times) => isPoint(times) && Array.isArray(times) && times.length > 0, joints: listOf(isJoints), views: listOf(isMotionView), why: isReason,
};
const BODY_AT_CONTACT: Needs = { ...REFUSED, names: listOf(isText), joints: isJoints, doubtful: listOf(isText) };
const BODY_TRACK: Needs = { shot: isShot, frames: isPoint, xyz: listOf(isJoints) };
const WHOLE_VIEW: Needs = { shot: orMissing(isShot) };
const WHOLE_END: Needs = { reasons: orMissing(listOf(isText)) };

// What the page needs of each event it knows. Of the whole move's events every field may be missing.
const NEEDS: Readonly<Partial<Record<string, Needs>>> = {
  settings: { order: isSetting, pose: isSetting, pose_name: isSetting, body_solver: isSetting, whole_move: isSetting, goalkeeper: isSetting },
  call: { id: (id) => isNumber(id) || isText(id), workflow: isText, where: isText, start: isNumber, seconds: orMissing(isNumber), error: orMissing(isText) },
  upload: { percent: isNumber },
  download: { percent: isNumber },
  video: { url: isText, fps: isRate, frames: isNumber, size: isPoint },
  started: { mode: isText },
  cuts: { shots: orMissing(listOf((shot) => Array.isArray(shot) && isNumber(shot[0]) && isNumber(shot[1]))) },
  sheet: { shot: isShot },
  rough_contact: { shot: isShot, frame: orNull(isNumber), why: isReason },
  late: { shot: isShot, why: orMissing(isText) },
  pick: { shot: isShot, picked: isFlag, why: orMissing(isText), kind: orMissing(isText), description: orMissing(isText) },
  contact: { shot: isShot, frame: orNull(isNumber), box: orMissing(isPoint), kicker_box: orMissing(isPoint), why: isReason },
  camera: { shot: isShot, frame: orNull(isNumber), accepted: isFlag, camera: orMissing(isFields), why: isReason, markings: orMissing(listOf(having({ name: isText, points: listOf(isPoint) }))), markings_frame: orMissing(isNumber) },
  joints: { shot: isShot, xy: orMissing(isJoints), frames: orMissing((frames) => isFields(frames) && Object.values(frames).every(isJoints)), conf: orMissing(listOf(isNumber)), crop: orMissing(isPoint), why: isReason },
  body3d_seq_started: {},
  body3d_solved: { ...MOTION, before: isFields, placed_by_body: listOf(listOf(isFlag)) },
  body_solver_failed: { why: isReason },
  ball: { contact: orNull(having({ position: isPoint })), launch: orMissing(isFields), views: listOf(isBallView), why: isReason, looks: orMissing(listOf(isLook)) },
  scene: {},
  definitions: { steps: (steps) => isFields(steps) && Object.values(steps).every(having({ where: isText, times: orMissing(isNumber), first_start: orMissing(isNumber), last_end: orMissing(isNumber) })) },
  following: { shot: isShot, failed: isText },
  done: { late_shots: orMissing(listOf(isShot)), error: orMissing(isText) },
  error: { message: isText },
  end: {},
  whole_start: { shots: orMissing(listOf(isShot)), window: orMissing(isPoint), made_afterwards: orMissing(isFlag), body_solver: orMissing(isFlag) },
  whole_cameras: WHOLE_VIEW,
  whole_scorer: WHOLE_VIEW,
  whole_passer_track: WHOLE_VIEW,
  whole_clocks: { used: orMissing(listOf(isShot)) },
  whole_ball: { points: orMissing(listOf(having({ time: isNumber, place: isPoint }))) },
  whole_touches: { touches: orMissing(listOf(having({ time: isNumber }))) },
  whole_passer: { time: orMissing(isNumber), why: isReason, scorer_touches: orMissing(listOf(having({ time: isNumber }))) },
  whole_bodies: {
    role: orMissing(isText), times: orMissing(isPoint), joints: orMissing(listOf(orNull(isJoints))),
    placed_from_ball: orMissing(listOf(having({ joint: isNumber, from: isNumber, to: isNumber }))),
  },
  whole_keeper: { address: orMissing(isText), state: orMissing(isText), choice: orMissing(isText), verdict: orMissing(isText), why: isReason },
  whole_scene: { address: orMissing(isText) },
  whole_done: WHOLE_END,
  whole_refused: WHOLE_END,
};
function needsOf(step: string, event: Fields): Needs | undefined {
  if (step === 'body3d' && event.verdict === undefined) return BODY_TRACK;
  if (step === 'body3d') return event.joints === null ? REFUSED : BODY_AT_CONTACT;
  if (step === 'body3d_seq') return event.joints === null ? REFUSED : MOTION;
  return Object.hasOwn(NEEDS, step) ? NEEDS[step] : undefined;
}

// Returns why an event cannot be used; null if it can.
function whyUnusable(event: unknown): string | null {
  if (!isFields(event) || typeof event.step !== 'string') return 'it names no step';
  const needs = needsOf(event.step, event);
  if (!needs) return `the page does not know the step ${event.step}`;
  const missing = missingIn(event, { ...ANY_EVENT, ...needs });
  return missing.length ? `${event.step} has no usable ${missing.join(', ')}` : null;
}
// 999 stands for "no value" in two of the run's sentences. The page says what it means.
const withoutPlaceholders = (line: string) => line
  .replace(/lines of sight miss by 999(?:\.0)? cm(?:, at most [\d.]+ allowed)?/g, 'no two views agree')
  .replace(/missed by 999(?:\.0)? px/g, 'could not be checked');

// Returns the event of one line; null for a line that the page has to do without.
export function readEvent(line: string): RunEvent | null {
  try {
    const event: unknown = JSON.parse(withoutPlaceholders(line));
    const why = whyUnusable(event);
    if (why === null) return event as RunEvent; // a cast: just checked
    console.info(`Event left out: ${why}`);
  } catch { console.info('Event left out: it is no JSON'); }
  return null;
}
