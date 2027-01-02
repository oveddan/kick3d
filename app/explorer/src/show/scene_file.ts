// Turns a file in the format kick3d-scene into the page's model (scene_model.ts).
// This is the only module that knows the format: when the format changes, change it here, raise
// VERSIONS_READ, and open show.html?selftest=1 to see that every scene still loads and draws.
import type { KickNumber } from './kick_numbers.js';
import { withMisses } from './picture_fit.js';
import type {
  FileBall, FileBallSpeed, FileEvent, FileExample, FilePlayer, FileQuality, FileView, SceneFile, Unchecked,
} from './scene_format.js';
import { JOINT, footNamedIn, momentsFrom } from './scene_model.js';
import type {
  Angle, Ball, BallPoint, Comparison, Fits, Joint, Moment, Origin, PictureExample, PictureJoints, PlacedJoint, Player,
  SceneEvent, SceneModel,
} from './scene_model.js';
import type { Camera, NumberList, Place } from './space.js';
import { TRUST, plainReasons, trustOf } from './verdict_words.js';

const FORMAT = 'kick3d-scene';
const VERSIONS_READ = [1];
const CAMERA_NUMBERS = 14;
// A day without a time is midnight in UTC; in local time it could be shown as the day before.
const DATE_STYLE: Intl.DateTimeFormatOptions = {
  day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC',
};

// Where each of the format's joints goes in the page's list. A file may name its joints in any order.
const PLACE_OF_JOINT: Readonly<Partial<Record<string, number>>> = {
  nose: 0, left_eye: 1, right_eye: 2, left_ear: 3, right_ear: 4,
  left_shoulder: JOINT.leftShoulder, right_shoulder: JOINT.rightShoulder,
  left_elbow: JOINT.leftElbow, right_elbow: JOINT.rightElbow,
  left_wrist: JOINT.leftWrist, right_wrist: JOINT.rightWrist,
  left_hip: JOINT.leftHip, right_hip: JOINT.rightHip,
  left_knee: JOINT.leftKnee, right_knee: JOINT.rightKnee,
  left_ankle: JOINT.leftAnkle, right_ankle: JOINT.rightAnkle,
  left_toe: JOINT.leftToe, right_toe: JOINT.rightToe,
};
const JOINTS_NEEDED = Object.keys(PLACE_OF_JOINT).filter((name) => !name.endsWith('_toe'));

// Whether a parsed file says it is in this format.
export const isSceneFile = (file: unknown): file is Unchecked<SceneFile> => (
  typeof file === 'object' && file !== null && 'format' in file && file.format === FORMAT
);

// ---- checking

// Stops the loading with a sentence that names the field.
function refuse(field: string, problem: string): never {
  throw new Error(`This scene file cannot be shown: "${field}" ${problem}`);
}

// Returns a field that has to be there, of the type given.
function needed<Parent extends object, Key extends keyof Parent & string>(
  parent: Parent | null | undefined,
  key: Key,
  type: 'number' | 'string' | 'object' | 'list',
  path = '',
): NonNullable<Parent[Key]> {
  const field = `${path}${key}`;
  const value = parent?.[key];
  if (value === undefined || value === null) refuse(field, 'is missing');
  const isRight = type === 'list' ? Array.isArray(value) : typeof value === type;
  if (!isRight) refuse(field, `should be a ${type}`);
  return value;
}

// Checks that lists that go together are equally long.
function checkSameLength(
  parent: Readonly<Record<string, readonly unknown[]>>, keys: readonly string[], path: string,
): void {
  const [first, ...others] = keys;
  const wanted = parent[first].length;
  for (const key of others) {
    const { length } = parent[key];
    if (length !== wanted) refuse(`${path}${key}`, `has ${length} entries, ${first} has ${wanted}`);
  }
}

// Whether a list is so many numbers, all of them real ones.
const isNumbers = (list: NumberList | null | undefined, count: number) => Array.isArray(list)
  && list.length === count && list.every(Number.isFinite);
const isPlace = (list: NumberList | null | undefined): list is Place => isNumbers(list, 3);
const isCamera = (list: NumberList): list is Camera => isNumbers(list, CAMERA_NUMBERS);

// ---- the parts

// Returns who made the scene, how and when, as the page says it.
function madeOf(file: Unchecked<SceneFile>, gaps: string[]): Origin {
  if (!file.made) gaps.push('how it was made');
  const { date, by_hand: byHand } = file.made ?? {};
  const how = file.made?.how ?? 'origin not given';
  const words: Readonly<Partial<Record<string, string>>> = {
    'live run': 'Stored run', 'built offline': 'Stored scene, built offline',
  };
  const day = date ? new Date(date) : null;
  const isDay = day && !Number.isNaN(day.getTime());
  return {
    how: words[how] ?? how,
    date: isDay ? day.toLocaleDateString('en-GB', DATE_STYLE) : date ?? '',
    byHand: [byHand ?? []].flat(),
  };
}

// Returns joints on a picture by their names.
function pictureJointsOf(
  joints: Readonly<Record<string, NumberList | null | undefined>>, path: string,
): PictureJoints {
  return new Map(Object.entries(joints).map(([name, place]) => {
    if (!place || !isNumbers(place, 2)) refuse(`${path}${name}`, 'should be 2 numbers');
    return [name, { x: place[0], y: place[1] }];
  }));
}

// Returns one picture of a comparison that shows pictures.
function exampleOf(example: Unchecked<FileExample>, index: number): PictureExample {
  const path = `examples[${index}].`;
  const figures = needed(example, 'figures', 'list', path);
  const sideOf = (key: 'one_picture' | 'several_views', place: number) => {
    const side = needed(example, key, 'object', path);
    const figurePath = `${path}figures[${place}].`;
    return {
      name: needed(side, 'name', 'string', `${path}${key}.`),
      joints: pictureJointsOf(needed(side, 'joints', 'object', `${path}${key}.`), `${path}${key}.joints.`),
      figure: {
        value: needed(figures[place], 'value', 'string', figurePath),
        label: needed(figures[place], 'label', 'string', figurePath),
      },
    };
  };
  return {
    title: needed(example, 'title', 'string', path),
    frame: needed(example, 'frame', 'number', path),
    onePicture: sideOf('one_picture', 0),
    severalViews: sideOf('several_views', 1),
    handMarks: pictureJointsOf(needed(example, 'hand_marks', 'object', path), `${path}hand_marks.`),
    wrongJoints: needed(example, 'wrong_joints', 'list', path),
    lines: needed(example, 'lines', 'list', path),
  };
}

// Returns what a comparison says on the screen, or undefined for any other scene.
function comparisonOf(file: Unchecked<SceneFile>): Comparison | undefined {
  if (file.kind !== 'comparison') return undefined;
  const captions = needed(file, 'captions', 'object');
  const figures = needed(captions, 'figures', 'list', 'captions.').map((figure, index) => {
    const path = `captions.figures[${index}].`;
    return {
      value: needed(figure, 'value', 'string', path), label: needed(figure, 'label', 'string', path),
    };
  });
  return {
    figures,
    lines: needed(captions, 'lines', 'list', 'captions.'),
    examples: (file.examples ?? []).map(exampleOf),
  };
}

// Returns the joints of one instant in the page's order; the toes come from a list of their own.
function bodyOf(
  joints: readonly (NumberList | null)[],
  names: readonly string[],
  toes: { readonly left: Joint; readonly right: Joint },
  path: string,
): Joint[] {
  if (joints.length !== names.length) {
    refuse(path, `has ${joints.length} joints, joint_names has ${names.length}`);
  }
  const body: Joint[] = Array(Object.keys(PLACE_OF_JOINT).length).fill(null);
  joints.forEach((joint, index) => {
    if (joint !== null && !isPlace(joint)) refuse(`${path}[${index}]`, 'should be [x, y, z] or null');
    const place = PLACE_OF_JOINT[names[index]];
    if (place !== undefined) body[place] = joint;
  });
  body[JOINT.leftToe] ??= toes.left;
  body[JOINT.rightToe] ??= toes.right;
  return body;
}

// Returns a player's toes at an instant, each null where the file has none.
function toesAt(toes: Unchecked<FilePlayer>['toes'], instant: number, path: string) {
  const toeOf = (foot: 'left' | 'right') => {
    const toe = toes?.[foot]?.[instant] ?? null;
    if (toe !== null && !isPlace(toe)) refuse(`${path}toes.${foot}[${instant}]`, 'should be [x, y, z] or null');
    return toe;
  };
  return { left: toeOf('left'), right: toeOf('right') };
}

// Returns in how many views each joint was measured, per instant in the page's order, or null where
// the file does not say.
function supportOf(
  support: Unchecked<FilePlayer>['support'],
  times: readonly number[],
  names: readonly string[],
  path: string,
): Player['support'] {
  if (!support) return null;
  checkSameLength({ times, support }, ['times', 'support'], path);
  return support.map((counts) => {
    if (!counts) return null;
    const places: (number | null)[] = Array(Object.keys(PLACE_OF_JOINT).length).fill(null);
    counts.forEach((count, index) => {
      const place = PLACE_OF_JOINT[names[index]];
      if (place !== undefined) places[place] = count;
    });
    return places;
  });
}

// Returns the joints that the ball placed, in the page's order of joints.
function placedFromBallOf(
  placed: Unchecked<FilePlayer>['placed_from_ball'], names: readonly string[], path: string,
): PlacedJoint[] {
  return (placed ?? []).flatMap((each, index) => {
    const ofJoint = `${path}placed_from_ball[${index}].`;
    const joint = PLACE_OF_JOINT[names[needed(each, 'joint', 'number', ofJoint)]];
    if (joint === undefined) return [];
    return [{ joint, start: needed(each, 'from', 'number', ofJoint), end: needed(each, 'to', 'number', ofJoint) }];
  });
}

// Returns one player. One without 3D stays in the list, with the reason.
function playerOf(
  player: Unchecked<FilePlayer>, index: number, names: readonly string[], gaps: string[],
): Player {
  const path = `players[${index}].`;
  const role = needed(player, 'role', 'string', path);
  const isRefused = !player.joints?.length;
  if (isRefused) gaps.push(`3D of the ${role}`);
  const times = isRefused ? [] : needed(player, 'times', 'list', path);
  const joints = isRefused ? [] : needed(player, 'joints', 'list', path);
  checkSameLength({ times, joints }, ['times', 'joints'], path);
  return {
    id: player.id ?? role,
    role,
    name: player.name ?? null,
    kickingFoot: footNamedIn(player.kicking_foot),
    times,
    joints: joints.map((body, instant) => (
      bodyOf(body, names, toesAt(player.toes, instant, path), `${path}joints[${instant}]`)
    )),
    support: isRefused ? null : supportOf(player.support, times, names, path),
    placedFromBall: isRefused ? [] : placedFromBallOf(player.placed_from_ball, names, path),
    verdict: player.verdict ?? null,
    why: [player.why ?? []].flat(),
  };
}

// Returns the ball's speed off the foot as a number of the page.
function speedOffFootOf(speed: Unchecked<FileBallSpeed> | null | undefined): KickNumber {
  const value = speed?.metres_per_second ?? null;
  const why = [speed?.why ?? []].flat();
  if (value === null) {
    const reason = plainReasons(why) || 'this scene has no speed for the ball';
    return { value: null, trust: TRUST.missing, reason, details: why };
  }
  // without a verdict nobody checked it; with one, `show` has the last word
  const isTurnedDown = speed?.verdict && !speed.show;
  const trust = isTurnedDown ? TRUST.unreliable : trustOf(speed?.verdict);
  return { value, trust, reason: plainReasons(why), details: why };
}

// Returns the ball, or null. `quality` is what the file says of how it was measured.
function ballOf(
  ball: Unchecked<FileBall> | null | undefined,
  quality: Unchecked<FileQuality>['ball'],
  gaps: string[],
): Ball | null {
  if (!ball?.points?.length) {
    gaps.push('ball');
    return null;
  }
  const points = ball.points.map((point, index) => {
    const path = `ball.points[${index}].`;
    const { xyz: position } = point;
    if (!isPlace(position)) refuse(`${path}xyz`, 'should be [x, y, z]');
    return { time: needed(point, 't', 'number', path), position, ...((point.kind === 'fitted' || point.kind === 'interpolated') && { kind: 'fitted' as const }) };
  });
  const filled = (ball.filled ?? []).map((point, index): BallPoint => {
    const path = `ball.filled[${index}].`;
    if (!isPlace(point.xyz)) refuse(`${path}xyz`, 'should be [x, y, z]');
    return { time: needed(point, 't', 'number', path), position: point.xyz, kind: 'fitted' };
  });
  const give = quality?.launch?.give_ms ?? null; // the plus or minus, in m/s
  const speedOffFoot = { ...speedOffFootOf(ball.speed_off_foot), give };
  if (speedOffFoot.value === null) gaps.push('ball speed');
  return {
    points: points.sort((first, second) => first.time - second.time),
    ...(filled.length && { filled }),
    speedOffFoot,
    placeTrust: trustOf(ball.speed_off_foot?.verdict),
    why: speedOffFoot.details,
  };
}

// Returns the clock of a view as it says itself, or from its own frames where it does not say.
function clockOf(
  view: Unchecked<FileView>, moments: readonly Moment[], framesPerSecond: number, path: string,
): Pick<Angle, 'contactFrame' | 'replaySpeed' | 'isSpeedKnown'> {
  const first = moments.at(0);
  const last = moments.at(-1);
  const isLong = first !== undefined && last !== undefined && last.time > first.time;
  const seconds = isLong ? (last.frame - first.frame) / framesPerSecond : 0;
  const replaySpeed = view.speed ?? (isLong ? (last.time - first.time) / seconds : 1);
  if (!(replaySpeed > 0)) refuse(`${path}speed`, 'should be above 0');
  const contactFrame = view.contact_frame
    ?? (first && first.frame - (first.time / replaySpeed) * framesPerSecond);
  if (contactFrame === undefined) refuse(`${path}contact_frame`, 'is missing, and the view has no camera');
  return { contactFrame, replaySpeed, isSpeedKnown: Boolean(view.speed ?? isLong) };
}

// Returns, for every picture of a view, how far each player's pose is from his 2D joints, in pixels; or
// null where the file does not say.
function fitsOf(
  distances: Unchecked<FileView>['fit_px'], times: readonly number[], path: string,
): Fits[] | null {
  if (!distances) return null;
  for (const [id, list] of Object.entries(distances)) {
    if (list) checkSameLength({ times, [id]: list }, ['times', id], `${path}fit_px.`);
  }
  return times.map((_, instant) => Object.fromEntries(
    Object.entries(distances).map(([id, list]) => [id, list?.[instant] ?? null]),
  ));
}

// Returns one replay angle.
function angleOf(
  view: Unchecked<FileView>,
  index: number,
  { framesPerSecond, players, gaps }: {
    framesPerSecond: number; players: readonly Player[]; gaps: string[];
  },
): Angle {
  const path = `views[${index}].`;
  const shot = needed(view, 'shot', 'number', path);
  const times = view.times ?? [];
  const frames = view.frames ?? [];
  const lists = view.cameras ?? [];
  checkSameLength({ times, frames, cameras: lists }, ['times', 'frames', 'cameras'], path);
  const cameras = lists.map((camera, instant) => {
    if (camera !== null && !isCamera(camera)) {
      refuse(`${path}cameras[${instant}]`, `should be ${CAMERA_NUMBERS} numbers or null`);
    }
    return camera;
  });
  const found = momentsFrom({ times, frames, cameras, fits: fitsOf(view.fit_px, times, path) });
  const moments = withMisses(found, players);
  if (!moments.length) gaps.push(`camera of shot ${shot}`);
  const isInMotion = Boolean(view.used && moments.length);
  return {
    shot,
    key: String(shot),
    name: `Shot ${shot}`,
    kind: '',
    description: view.title ?? '',
    isUsable: moments.length > 0,
    footage: {
      first: needed(view, 'first_frame', 'number', path),
      last: needed(view, 'last_frame', 'number', path),
    },
    ...clockOf(view, moments, framesPerSecond, path),
    moments,
    isInMotion,
    whyNoPose: isInMotion ? null : [view.why ?? 'no camera was solved'].flat().join('; '),
    foundJoints: null,
    foundBalls: [],
  };
}

// Returns the events, or only the kick where the file has none.
function eventsOf(
  events: readonly Unchecked<FileEvent>[] | null | undefined, gaps: string[],
): SceneEvent[] {
  if (!events?.length) {
    gaps.push('events');
    return [{ name: 'contact', time: 0, player: null }];
  }
  return events.map((event, index) => ({
    name: needed(event, 'name', 'string', `events[${index}].`),
    time: needed(event, 't', 'number', `events[${index}].`),
    player: event.player ?? null,
  }));
}

// Returns the page's model of a scene file, or throws with a sentence that names what is wrong.
export function modelOfSceneFile(file: unknown): SceneModel {
  if (!isSceneFile(file)) refuse('format', `should be "${FORMAT}"`);
  const version = needed(file, 'version', 'number');
  if (!VERSIONS_READ.includes(version)) {
    refuse('version', `is ${version}, and this page reads version ${VERSIONS_READ.join(' and ')}`);
  }
  const gaps: string[] = [];
  const names = needed(file, 'joint_names', 'list');
  const missingJoint = JOINTS_NEEDED.find((name) => !names.includes(name));
  if (missingJoint) refuse('joint_names', `has no "${missingJoint}"`);
  const video = needed(file, 'video', 'object');
  const path = needed(video, 'path', 'string', 'video.');
  const framesPerSecond = needed(video, 'fps', 'number', 'video.');
  const players = needed(file, 'players', 'list')
    .map((player, index) => playerOf(player, index, names, gaps));
  const views = needed(file, 'views', 'list');
  if (!views.length) refuse('views', 'is empty');
  const angles = views.map((view, index) => angleOf(view, index, { framesPerSecond, players, gaps }));
  if (file.sound_shot == null) gaps.push('sound shot');
  return {
    name: file.name ?? '',
    title: file.title ?? file.name ?? '',
    comparison: comparisonOf(file),
    made: madeOf(file, gaps),
    video: { address: path.startsWith('/') ? path : `/${path}`, framesPerSecond },
    players,
    ball: ballOf(file.ball, file.quality?.ball, gaps),
    events: eventsOf(file.events, gaps),
    angles,
    soundShot: file.sound_shot ?? Math.min(...angles.map((angle) => angle.shot)),
    remarks: [],
    gaps,
  };
}
