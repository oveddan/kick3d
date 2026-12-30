// The words of the page: how numbers are written, and the reasons of the models and the checks made plain.
import { present } from '../show/type_helpers.js';
import type { BallEvent, BodyEvent, CameraEvent, Launch, PickEvent } from './live_events.js';

export const madeAfterwards = (hasBodySolver: boolean) => `Whole move added afterwards from this run\u2019s records${hasBodySolver ? ', bodies fitted by the body solver' : ''}`;
export const capitalised = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
export const plural = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;
export const uncapitalised = (text: string) => (/^[A-Z][a-z ]/.test(text) ? text.charAt(0).toLowerCase() + text.slice(1) : text);

// Returns a speed in mph, or with isMetric in km/h and m/s. The only place that writes a speed.
const MPH_PER_METRE_PER_SECOND = 2.236936;
export const speedWords = (launch: Launch, isMetric = false) => (isMetric
  ? { speed: `${launch.speed_kmh} km/h`, beside: `${Math.round(launch.speed_ms)} m/s, ` }
  : { speed: `${Math.round(launch.speed_ms * MPH_PER_METRE_PER_SECOND)} mph`, beside: '' });
// Returns a length of time as minutes and seconds, "2:30".
export const minutesAndSeconds = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.round(seconds) % 60).padStart(2, '0')}`;
// Returns a moment beside the contact, "0.46 s before contact".
export const besideContact = (seconds: number) => (
  Math.abs(seconds) < 0.009 ? 'Contact' : `${Math.abs(seconds).toFixed(2)} s ${seconds < 0 ? 'before' : 'after'} contact`
);

// Returns the first sentence, cut at a word.
export function firstSentence(text: string | null | undefined): string {
  const sentence = present((text ?? '').split(/(?<=[a-z)])[.;] /)[0]).replace(/\.$/, '');
  return sentence.length <= 110 ? sentence : `${sentence.slice(0, 110).replace(/[\s,]+\S*$/, '')}...`;
}

// Returns as much of a sentence as fits in this many letters, ended where a phrase ends.
export function phraseWithin(text: string, mostLetters: number): string {
  const whole = capitalised(text.trim().replace(/\.$/, ''));
  if (whole.length <= mostLetters) return whole;
  const phraseEnds = [...whole.matchAll(/[,;:.]\s|\s(?=(?:and|as|while|showing|with|before|after|where|near|on|in|into|for|from|past)\s)/g)]
    .map((match) => match.index).filter((end) => end <= mostLetters && end >= mostLetters * 0.35);
  const end = phraseEnds.at(-1) ?? whole.lastIndexOf(' ', mostLetters);
  return end > 0 ? whole.slice(0, end).replace(/(?:[\s,]+(?:of|the|a|an|and|with|to|in|on|at|for|from|by|as|his))+$/i, '') : whole;
}

// Whether a shot is live or a replay is not said: a label made from one shot alone cannot tell.
export const KIND_WORDS: Partial<Record<string, string>> = {
  graphic: 'Graphic', celebration: 'Celebration', crowd_bench: 'Crowd or bench', other_action: 'Other play', other: 'Something else',
};
export function kindOf(pick: PickEvent): string {
  if (pick.picked) return /\bkick is seen\b/.test(pick.why ?? '') ? 'Kick seen' : 'Kept';
  if (!pick.kind) return 'Not picked';
  if (/^(live|replay)/.test(pick.kind)) return 'Not the kick';
  return KIND_WORDS[pick.kind] ?? capitalised(pick.kind.replaceAll('_', ' '));
}
// Returns a call that Roboflow refused for credits or for its rate, in the words pipeline/whole_move/run.py uses; null for anything else.
const WHY_REFUSED: Readonly<Record<string, string>> = { 402: 'the workspace is out of credits', 429: 'too many calls at once' };
export function roboflowRefusal(reason: string): string | null {
  const said = /(?:^|: )(Roboflow refused the call.*)/s.exec(reason)?.[1]; // "no label, kept: Roboflow refused ..." is one too
  if (said) return said;
  const words = WHY_REFUSED[/\bHTTP (?:Error )?(402|429)\b/.exec(reason)?.[1] ?? ''];
  return words ? `Roboflow refused the call: ${words}` : null;
}
// Returns why a call of a step failed, from the reason it gave; null where the reason is no failure but the step's own answer.
export const failedCall = (reason: string): string | null => roboflowRefusal(reason) ?? /(?:^|: )failed: (.*)/s.exec(reason)?.[1] ?? null;

export const pickReason = (pick: PickEvent) => (failedCall(pick.why ?? '') !== null ? roboflowRefusal(pick.why ?? '') ?? 'The model did not answer' : pick.why || pick.description || '');

// What a reason looks like, and what the page says for it. The first that fits counts.
export type PlainWords = readonly (readonly [pattern: RegExp, words: string])[];
export function inPlainWords(reason: string, words: PlainWords): string {
  const said = roboflowRefusal(reason) ?? words.find(([pattern]) => pattern.test(reason))?.[1] ?? firstSentence(reason);
  // a run counts its shots from 0, the page from 1
  return said.replace(/^the same/, 'same').replace(/\bshot (\d+)\b/g, (_, shot: string) => `shot ${Number(shot) + 1}`);
}
export const CONTACT_WORDS: PlainWords = [
  [/^failed: /, 'The model did not answer'],
  [/kicker was not found/, 'The kicker was not found'],
  [/never jumps from no to yes/, 'No clear moment of contact'],
  [/without enough confidence/, 'Not sure enough of the moment'],
  [/no contact/, 'No contact was seen'],
];
export const CAMERA_WORDS: PlainWords = [
  [/^failed: /, 'The solver stopped'],
  [/^left out: the exact contact/, 'Late: the contact took too long'],
  [/^no camera found/, 'No camera fits'],
  [/^only 0 markings/, 'Pitch lines unclear'],
  [/^only \d+ markings/, 'Too few pitch lines confirmed'],
  [/^leave one marking out/, 'It would hang on a single pitch line'],
  [/^too few constraints/, 'Too few lines to place it'],
  [/^goal frame/, 'The goal does not line up'],
  [/^left-out marking could not be checked/, 'Pitch lines could not be checked'],
  [/^left-out marking|visible template/, 'The pitch lines do not line up'],
  [/^no contact/, 'No contact to start from'],
];
export const LEFT_OUT_WORDS: PlainWords = [
  [/^shows no person that agrees|^does not fit the other views/, 'does not fit the others'],
  [/pictures with a camera and joints/, 'too few pictures'],
];
export function plainReason(why: CameraEvent['why'], words: PlainWords): string {
  const first = [why].flat()[0];
  return first ? inPlainWords(first, words) : '';
}

export function lateWords(why: string): string {
  const seconds = /not finished (\d+) seconds after/.exec(why)?.[1];
  if (seconds) return `late, left out after ${seconds} s`;
  const reason = firstSentence(why.replace(/^left out: /, ''));
  return reason ? `late: ${reason}` : 'late, left out';
}

// The checks of the 3D, by how their reasons start.
export const CHECK_WORDS: PlainWords = [
  [/^(no|only 1) view/, 'Needs 2 views'], [/^views at each/, 'Too few views'], [/^length, s/, 'Short'], [/^limbs (keep|change)/, 'Limb lengths drift'],
  [/^joints found/, 'Joints missing'], [/^shaking/, 'It shakes'], [/^speed of each/, 'Replay speed unsure'], [/^kicking foot/, 'Foot speed unlikely'],
  [/^same body/, 'Differs from the body at contact'], [/^no 3D body/, 'No body at contact'], [/^no joints/, 'No joints'], [/^fewer than 2/, 'Needs 2 views'],
  [/^all views/, 'Needs 2 cameras'], [/^views:/, 'Too few views agree'], [/^body joints/, 'Joints missing'], [/^miss against/, 'Off the pictures'],
  [/^standing height/, 'Wrong height'], [/^left and right limbs/, 'Left and right limbs differ'], [/^left is left/, 'Left or right unclear'],
  [/^joints without/, 'Views disagree on some joints'], [/^no limb/, 'One limb seen twice'], [/^feet/, 'Feet below the grass'], [/^on the pitch/, 'Off the pitch'],
];
// Returns the first failed check in a few words; the event has them all.
export function checkReason(checked: { readonly why?: readonly string[] }): string {
  const reason = checked.why?.[0] ?? '';
  return roboflowRefusal(reason) ?? CHECK_WORDS.find(([pattern]) => pattern.test(reason))?.[1] ?? firstSentence(capitalised(reason));
}

// The same in two or three words, for a box of the strip.
const CHECKS_IN_SHORT: PlainWords = [
  [/^(no|only 1) view|^fewer than 2|^all views/, 'needs 2 views'], [/^views/, 'too few views'], [/^limbs/, 'limbs drift'], [/^shaking/, 'it shakes'],
  [/^joints|^body joints|^no joints/, 'joints missing'], [/^no 3D body/, 'no body'], [/^same body/, 'body differs'], [/^miss/, 'off the pictures'],
];
export function checkInShort({ why = [] }: { readonly why?: readonly string[] }): string {
  const reason = why[0] ?? '';
  return failedCall(reason) === null ? CHECKS_IN_SHORT.find(([pattern]) => pattern.test(reason))?.[1] ?? 'checks failed' : 'call failed';
}
// Returns all failed checks, each in a few words and once: "limb lengths drift".
export const checkReasons = ({ why = [] }: { readonly why?: readonly string[] }) => [...new Set(why.map((reason) => uncapitalised(checkReason({ why: [reason] }))))].filter(Boolean);
// Returns why there is no solved body.
export function solverFailureWords(why: string): string {
  const refusal = roboflowRefusal(why);
  if (refusal) return refusal;
  const seconds = /^took over (\d+) seconds/.exec(why)?.[1];
  if (seconds) return `It took over ${seconds} s`;
  if (why.startsWith('stopped: ')) return 'The rest of the run was done first';
  const failedChecks = why.split('the fitted body is refused: ')[1];
  if (failedChecks) return `The fitted body failed its checks: ${checkReasons({ why: failedChecks.split('; ') }).join(', ')}`;
  return 'The solver stopped with an error';
}
// Returns what the final body says of an earlier one that was better, and of the views it does not fit; a line for each.
export function bodyNotes(body: BodyEvent): string[] {
  const { replaces_provisional: earlier, views_that_miss: misses = [], views = [], verdict } = body;
  const lines = misses.map(({ shot, miss_pct: miss, limit_pct: limit }) => `Shot ${shot + 1} misses by ${Number(miss.toFixed(1))}% of his height (limit ${limit}%)`);
  if (!earlier) return lines;
  const before = earlier.from_shots ?? [];
  const added = views.filter(({ used, shot }) => used && !before.includes(shot)).map(({ shot }) => shot);
  const now = added.length ? `with ${shotsInWords(added)} added it is ${verdict}` : `the final one is ${verdict}`;
  return [`An earlier body${before.length ? ` from ${shotsInWords(before)}` : ''} was ${earlier.verdict}; ${now}`, ...lines];
}
// Returns shots by the numbers the page gives them: "shots 1, 4 and 7".
function shotsInWords(shots: readonly number[]): string {
  const numbers = [...shots].sort((first, second) => first - second).map((shot) => String(shot + 1));
  const last = numbers.pop() ?? '';
  return numbers.length ? `shots ${numbers.join(', ')} and ${last}` : `shot ${last}`;
}

// Returns why the label dropped a shot: what it shows, and the model's reason.
export function droppedWords(pick: PickEvent): string {
  const reason = phraseWithin(pickReason(pick), 48).replace(/\s*\([^)]*$/, ''); // no bracket left open
  return reason ? `${uncapitalised(kindOf(pick))}: ${uncapitalised(reason)}` : uncapitalised(kindOf(pick));
}

// Returns why the run does not trust its ball, in plain words.
export function roughReason(ball: BallEvent): string {
  const reason = ball.launch?.why_not ?? ball.why?.[0] ?? '';
  const views = /^views at contact: (\d+)/.exec(reason)?.[1];
  if (views) return `only ${plural(Number(views), 'view sees', 'views see')} the ball at contact`;
  return uncapitalised(firstSentence(reason.replace(/^no launch speed: /, '').replace(/ \(should be.*$/, ''))) || 'the run does not say why';
}
export function whyNoBall(ball: BallEvent): string {
  const reason = ball.why?.[0] ?? '';
  return roboflowRefusal(reason) ?? (reason.startsWith('failed: POST') ? 'SAM 3 did not answer' : firstSentence(capitalised(reason)));
}
