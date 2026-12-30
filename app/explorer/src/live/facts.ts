// What the panel beside the stage says: the facts of the step that is selected, or of a shot in it. Only steps whose facts
// cannot stand on the picture have a panel (step_views.ts). Never more than a few short lines.
import type { CameraEvent, Setting } from './live_events.js';
import { countOf, frameCount, framesPerSecond, shotSeconds, solvedCameras, videoSize } from './run_facts.js';
import type { Run } from './run_model.js';
import { COCO_JOINT_COUNT } from './run_model.js';
import type { StepName } from './step_table.js';
import { stepTitle } from './step_table.js';
import type { TrackLook } from './shot_track.js';
import { TRACK_NAMES, trackOf } from './shot_track.js';
import { CAMERA_WORDS, capitalised, CONTACT_WORDS, kindOf, lateWords, minutesAndSeconds, phraseWithin, pickReason, plainReason, plural } from './wording.js';
import { KICKER_NOT_FOUND } from './kicker_found.js';
import { contactIn3d, contactNamer, NOT_IN_MOTION } from './contact_in_3d.js';
import { jointsInBody } from './joints_in_body.js';
import { camerasPlaced } from './cameras_placed.js';
import { positionOf } from '../show/camera_math.js';
import { isTruthy, present } from '../show/type_helpers.js';

export type FactLook = '' | 'good' | 'refused' | 'quiet';
export interface FactLine { readonly mark?: string; readonly name?: string; readonly words: string; readonly look: FactLook }
export interface Facts {
  readonly title: string;
  readonly big: string; // the one number that counts
  readonly lines: readonly FactLine[];
  readonly says: string; // what the step does, in a sentence
}
const MOST_LINES = 6;
const line = (words: string, name?: string): FactLine => ({ words, look: '', ...(name && { name }) });
const refusedLine = (words: string): FactLine => ({ words, look: 'refused' });
const timeInVideo = (run: Run, frame: number) => minutesAndSeconds(frame / framesPerSecond(run));

// Returns the facts of a step over all its shots.
export function stepFacts(run: Run, step: StepName, says: string): Facts {
  return { title: stepTitle(step), big: bigOf(run, step), lines: linesOf(run, step).slice(0, MOST_LINES), says };
}
const COUNT_WORDS: Partial<Record<StepName, string>> = { pick: 'kept', contact: 'found', camera: 'solved', joints: 'found' };
function bigOf(run: Run, step: StepName): string {
  if (step === 'video') return run.video ? minutesAndSeconds(run.video.frames / run.video.fps) : '';
  if (step === 'cuts') return run.shots.length ? plural(run.shots.length, 'shot') : '';
  const count = countOf(run, step);
  return count?.answered ? `${count.good} of ${count.of} ${COUNT_WORDS[step] ?? ''}` : '';
}
function linesOf(run: Run, step: StepName): FactLine[] {
  switch (step) {
    case 'video': return run.video ? [line(`${videoSize(run).join(' \u00d7 ')} pixels`), line(`${Number(framesPerSecond(run).toFixed(2))} pictures a second`), line(`${frameCount(run).toLocaleString('en')} pictures`)] : [];
    case 'cuts': return cutLines(run);
    case 'pick': return grouped([...run.picks.values()].map((pick) => ({ shot: pick.shot, reason: kindOf(pick) })), true);
    case 'contact': return unusedLines(run, [...run.contacts.values()].filter(({ frame }) => frame === null).map(({ shot, why }) => ({ shot, reason: plainReason(why, CONTACT_WORDS) || 'None found' })));
    case 'camera': return cameraLines(run);
    case 'joints': return jointLines(run);
    default: return [];
  }
}
function cutLines(run: Run): FactLine[] {
  const lengths = run.shots.map((_, shot) => shotSeconds(run, shot));
  return lengths.length ? [line(`Shortest ${Math.min(...lengths).toFixed(0)} s, longest ${Math.max(...lengths).toFixed(0)} s`), line(`${frameCount(run).toLocaleString('en')} pictures compared`)] : [];
}
interface ShotReason { readonly shot: number; readonly reason: string }
// Returns one line for each reason: with how many shots it has, or with their numbers.
function grouped(reasons: readonly ShotReason[], isCounted: boolean): FactLine[] {
  const byReason = new Map<string, number[]>();
  for (const { shot, reason } of reasons) byReason.set(reason, [...byReason.get(reason) ?? [], shot + 1]);
  return [...byReason].sort(([, first], [, second]) => second.length - first.length)
    .map(([reason, shots]) => { const numbers = shots.sort((first, second) => first - second); return isCounted ? line(reason, String(numbers.length)) : line(reason, `${numbers.length > 1 ? 'Shots' : 'Shot'} ${numbers.join(', ')}:`); });
}
const unusedLines = (run: Run, reasons: readonly ShotReason[]) => [...grouped(reasons, false), ...grouped([...run.late].map(([shot, why]) => ({ shot, reason: capitalised(lateWords(why)) })), false)];
const METHODS: Partial<Record<string, string>> = { learned: 'Lines found by networks', classical: 'Lines found in the paint', carried: 'Carried over from a picture near by' };
function cameraLines(run: Run): FactLine[] {
  const solved = solvedCameras(run).map(({ shot, method }) => ({ shot, reason: METHODS[method ?? ''] ?? 'Solved' }));
  const missed = [...run.cameras.values()].filter(({ event }) => !event.accepted && event.frame !== null && run.picks.get(event.shot)?.picked !== false)
    .map(({ event }) => ({ shot: event.shot, reason: plainReason(event.why, CAMERA_WORDS) || 'Not solved' }));
  return [...grouped(solved, true).map((solvedLine): FactLine => ({ ...solvedLine, look: 'good' })), ...unusedLines(run, missed)];
}
function jointLines(run: Run): FactLine[] {
  const toes = [...run.joints.values()].some((frames) => Object.values(frames).some((joints) => joints.length > COCO_JOINT_COUNT && joints.at(-1)));
  const missed = [...run.jointsFound].filter(([, isFound]) => !isFound).map(([shot]) => ({ shot, reason: capitalised(KICKER_NOT_FOUND) }));
  return [
    run.poseNames.size > 0 && line([...run.poseNames].join(' and '), 'Model:'),
    run.jointsFound.size > 0 && line(`${COCO_JOINT_COUNT} joints of the kicker${toes ? ', and both toes' : ''}`), ...unusedLines(run, missed),
  ].filter(isTruthy);
}

// Returns the facts of one shot in a step.
export function shotFacts(run: Run, step: StepName | null, shot: number, says: string): Facts {
  const title = `Shot ${shot + 1}`;
  const lines = (step && linesOfShot(run, step, shot)) || wayOfShot(run, shot);
  return { title, big: '', lines: lines.slice(0, MOST_LINES), says: step === null || step === 'pick' ? says : '' };
}
function linesOfShot(run: Run, step: StepName, shot: number): FactLine[] | null {
  const pick = run.picks.get(shot);
  const contact = run.contacts.get(shot);
  const [firstFrame] = present(run.shots[shot]);
  switch (step) {
    case 'video':
    case 'cuts': return [line(timeInVideo(run, firstFrame), 'Starts at'), line(`${shotSeconds(run, shot).toFixed(1)} s`, 'Lasts')];
    case 'pick': return pick ? [{ words: phraseWithin(pickReason(pick), 90), name: pick.picked ? 'Kept.' : 'Dropped.', look: pick.picked ? 'good' : 'refused' }] : null;
    case 'contact': return contact ? [
      contact.frame === null ? refusedLine(plainReason(contact.why, CONTACT_WORDS) || 'None found') : line(`${contact.frame}, at ${timeInVideo(run, contact.frame)}`, `${contactNamer(run)} named picture`),
      contactIn3dLine(run, shot),
      contact.confidence != null && contact.frame !== null && line(`${Math.round(100 * contact.confidence)}%`, 'The model\u2019s own confidence:'),
    ].filter(isTruthy) : null;
    case 'camera': return cameraLinesOfShot(run, shot);
    case 'joints': return jointLinesOfShot(run, shot);
    default: return null;
  }
}
// Returns what the 3D motion made of that picture; null while there is none.
function contactIn3dLine(run: Run, shot: number): FactLine | null {
  const in3d = contactIn3d(run, shot);
  switch (in3d?.kind) {
    case undefined: return null;
    case 'not used': return { name: `${NOT_IN_MOTION}.`, words: in3d.why, look: 'refused' };
    case 'the clock': return { words: 'The 3D lines the other views up to this one', look: '' };
    case 'same picture': return { words: 'The 3D lined this view up at the same picture', look: '' };
    case 'moved': return { words: `The 3D lined this view up ${in3d.away}: ${in3d.linedUp}`, look: '' };
  }
}
const MARKINGS_NEEDED = 5; // the camera's own check asks for as many (pipeline/live/cam/judge.py)
function whyNoCamera(why: string): string {
  const confirmed = /^only (\d+) markings confirmed/.exec(why)?.[1];
  if (confirmed) return `${confirmed === '0' ? 'No pitch marking' : `Only ${plural(Number(confirmed), 'pitch marking')}`} confirmed in the picture, ${MARKINGS_NEEDED} are needed`;
  return why.startsWith('no other frame') ? 'No other picture of this shot gave one either' : capitalised(plainReason(why, CAMERA_WORDS));
}
// Returns what was found of the pitch in the picture; null in runs that do not say.
function markingsInWords({ markings, markings_on_paint: areConfirmed }: CameraEvent): string | null {
  if (!markings) return null;
  if (!markings.length) return 'The model saw no pitch markings';
  return areConfirmed ? `Rests on ${plural(markings.length, 'pitch marking')}, each confirmed on the paint` : `${plural(markings.length, 'pitch marking')} the model saw, not confirmed`;
}
function cameraLinesOfShot(run: Run, shot: number): FactLine[] | null {
  const camera = run.cameras.get(shot);
  if (!camera) return null;
  const { event, numbers } = camera;
  const seen = markingsInWords(event);
  const markings: FactLine[] = seen ? [{ words: seen, look: '' }] : [];
  if (!numbers) return [...[...new Set([event.why ?? []].flat().map(whyNoCamera))].map((words, index): FactLine => ({ words, look: index ? '' : 'refused', ...(!index && { name: 'Not solved.' }) })), ...markings];
  const up = positionOf(numbers)[2];
  const away = camerasPlaced(run).find((placed) => placed.shot === shot)?.metresFromBall ?? null;
  return [
    { words: METHODS[event.method ?? ''] ?? '', name: 'Solved.', look: 'good' } satisfies FactLine, ...markings, line(`${up.toFixed(0)} m above the pitch`, 'It stood'),
    away === null ? null : line(`${away.toFixed(0)} m from the ball`),
  ].filter(isTruthy);
}
function jointLinesOfShot(run: Run, shot: number): FactLine[] | null {
  if (!run.jointsFound.has(shot)) return null;
  const frame = run.contacts.get(shot)?.frame;
  const joints = frame == null ? undefined : run.joints.get(shot)?.[frame];
  const count = joints?.slice(0, COCO_JOINT_COUNT).filter((joint) => joint !== null).length ?? 0;
  if (!count) return [refusedLine(capitalised(KICKER_NOT_FOUND))];
  return [...linesOfUse(run, shot), line(`${count} of ${COCO_JOINT_COUNT} joints found`), line([...run.poseNames].join(' and '), 'Model:')];
}
function linesOfUse(run: Run, shot: number): FactLine[] {
  const inBody = jointsInBody(run, shot);
  return inBody ? [{ name: inBody.label, words: '', look: inBody.isUsed ? 'good' : 'refused' }, ...inBody.details.map((words) => line(words))] : [];
}

const TRACK_MARKS: Readonly<Record<TrackLook, string>> = { ahead: '\u00b7', running: '\u25cb', done: '\u2713', early: '\u2713', stopped: '\u00d7', aside: '\u2212' };
// Returns the way of a shot through the steps.
function wayOfShot(run: Run, shot: number): FactLine[] {
  return trackOf(run, shot).steps.map(({ look, words }, index): FactLine => ({
    mark: TRACK_MARKS[look], name: TRACK_NAMES[index] ?? '', words, look: look === 'done' ? 'good' : look === 'ahead' ? 'quiet' : '',
  }));
}

const SWITCHES = [['body_solver', 'body solver'], ['whole_move', 'whole move'], ['goalkeeper', 'goalkeeper']] as const;
const isOff = (value: Setting) => value === false || value === null || value === 0 || value === '' || value === '0' || value === 'off';
// Returns what the run was started with, as one line; null where the run does not say.
export function settingsLine({ settings }: Run): FactLine | null {
  if (!settings) return null;
  const model = settings.pose_name ?? settings.pose;
  const switched = (isWantedOff: boolean) => SWITCHES.filter(([name]) => settings[name] !== undefined && isOff(settings[name]) === isWantedOff).map(([, title]) => title);
  const off = switched(true);
  const used = [model, settings.order, ...switched(false)].filter(isTruthy).join(', ');
  const words = [used && `Run with ${used}`, off.length > 0 && `${used ? 'without' : 'Run without'} ${off.join(', ')}`].filter(isTruthy).join('; ');
  return words ? { words, look: 'quiet' } : null;
}
