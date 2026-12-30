// The chain's own reasons, in words an audience can read. The page keeps the full text at hand.

// How sure a number is, from best to worst.
export const TRUST = {
  good: 'good', rough: 'rough', unchecked: 'unchecked', unreliable: 'unreliable', missing: 'missing',
} as const;
export type Trust = keyof typeof TRUST;
const FROM_BEST_TO_WORST: readonly Trust[] = [
  TRUST.good, TRUST.rough, TRUST.unchecked, TRUST.unreliable, TRUST.missing,
];

// What each check of the chain says when it fails, by the first words of its reason.
const PLAIN_WORDS: readonly (readonly [firstWords: string, plain: string])[] = [
  ['limbs keep', 'limb lengths drift over time'],
  ['speed of each', 'the replay speed of one angle is unsure'],
  ['views at each', 'too few angles at some moments'],
  ['views at contact', 'too few angles see the ball at contact'],
  ['miss at contact', 'the angles disagree on where the ball is at contact'],
  ['speed holds up', 'other ways of working out the speed disagree'],
  ['length, s', 'the motion is short'],
  ['joints found', 'some joints are missing'],
  ['shaking', 'the joints shake'],
  ['same body', 'differs from the body measured at contact'],
  ['knees or ankles', 'the legs are lost for a moment'],
  ['kicking foot', 'the foot speed is unlikely'],
  ['joints without', 'the angles disagree on some joints'],
  ['left and right limbs', 'left and right limbs differ in length'],
  ['left is left', 'left and right may be mixed up'],
  ['only 1 view', 'only one angle has a camera, and 3D needs two'],
  ['no contact frame', 'the moment of contact was not found'],
  ['no 3D body', 'there is no 3D body at contact to start from'],
  ['no 3D foot', 'there is no 3D foot to look round for the ball'],
];

// The same for reasons with a number in their first words.
const PLAIN_PATTERNS: readonly (readonly [firstWords: RegExp, plain: string])[] = [
  [/^only \d+ markings/, 'too few pitch lines in the picture to place the camera'],
  [/^only \d+% of the visible/, 'the pitch lines do not fit well enough'],
  [/^only \d+ pictures/, 'too few pictures with a camera and a body'],
];

// Returns one reason of the chain in plain words, or its own first words if it is not in the table.
export function plainReason(reason: string): string {
  const known = PLAIN_WORDS.find(([firstWords]) => reason.startsWith(firstWords));
  const pattern = PLAIN_PATTERNS.find(([firstWords]) => firstWords.test(reason));
  return (known ?? pattern)?.[1] ?? reason.split(':')[0];
}

// Returns several reasons as one line.
export function plainReasons(reasons: readonly string[]): string {
  return [...new Set(reasons.map(plainReason))].join('; ');
}

// Returns the worst of several trust levels.
export function worstTrust(...levels: Trust[]): Trust {
  const ranks = levels.map((level) => FROM_BEST_TO_WORST.indexOf(level));
  return FROM_BEST_TO_WORST[Math.max(...ranks)];
}

// Returns how sure a verdict of the chain makes a number. No verdict: the chain never checked it.
export function trustOf(verdict: string | null | undefined): Trust {
  if (!verdict) return TRUST.unchecked;
  return verdict === TRUST.good || verdict === TRUST.rough ? verdict : TRUST.unreliable;
}

// What stands on a picture whose camera the chain did not work out: nothing can be drawn on it.
export const NO_CAMERA_TEXT = 'Video only: camera not solved here';
