import { entriesOf, keysOf } from './type_helpers.js';

const FLIGHT_SECONDS = 0.4; // of the camera's move between two angles, or into and out of the 3D

// The limits of the rule in confidence.ts.
const FEWEST_VIEWS = 2; // that measured a joint, for it to be drawn
const LARGEST_FIT_SHARE = 0.15; // of a player's size in the picture, from his pose to his 2D joints
const LEAST_FIT_PIXELS = 8; // of the 1920 wide picture, always allowed

// The limits of the repair in body_repair.ts.
const SHORTEST_BONE = 0.6; // times a player's own usual length of that arm or leg bone
const LONGEST_BONE = 1.4;
const LONGEST_BRIDGE_SECONDS = 0.4; // between the good instants on either side of a bad one

// Everything the page can be told in its address, and what holds when it is not told.
// Change a default here and nowhere else. README.md beside this file explains each one.
export const DEFAULTS = {
  run: '', //             the stored run to open
  scene: '', //           the stored scene to open; it wins over `run`. Neither: the first example of the menu
  style: 'new', //        new, or classic: the look the page had before
  units: 'mph', //        of every speed: mph, or metric for m/s and km/h
  player: '', //          whose curves the chart shows, by his id; empty: those of the whole move
  view: 'single', //      single (one video), tiles (all usable shots) or 3d
  shot: '', //            the main shot, by its number; empty: the first one with a pose
  shots: '', //           the shots shown as tiles, such as 0,7,8; empty: all usable ones
  t: '0', //              the time to open at, in seconds from contact
  speed: '', //           1, 0.5, 0.25 or 0.1; empty: 1 on video, 0.25 in the 3D of a kick
  look: '', //            where the 3D is seen from: side, goal, above, wide; empty: near the shot's
  //                      own camera. In a scene: whole, pitch, ball, scorer, goal
  eyes: '', //            in the 3D: through whose eyes, by his id; empty: the free camera
  video: 'on', //         the video behind the 3D at an angle; a second click on its picture hides it
  fly: String(FLIGHT_SECONDS), // seconds a flight between cameras takes; 0 cuts
  pose: 'on', //          the 3D pose on the video
  labels: 'off', //       in the 3D, the text inside the picture: speeds, distance, names
  numbers: 'off', //      the panel with the numbers and the players, beside the picture
  names: 'off', //        the players' names over them on the stage
  face: 'on', //          the pointer that shows where a player faces
  smooth: 'on', //        the poses smoothed over time, for display only
  repair: 'on', //        joints that jump away put back between their neighbours, for display only
  min_bone: String(SHORTEST_BONE),
  max_bone: String(LONGEST_BONE),
  longest_bridge: String(LONGEST_BRIDGE_SECONDS),
  min_views: String(FEWEST_VIEWS),
  max_fit_share: String(LARGEST_FIT_SHARE),
  least_fit_px: String(LEAST_FIT_PIXELS),
  max_fit_px: 'none', // a cap in pixels on top, whatever his size
  show_weak: 'off', //    what fails those limits, drawn faint instead of not at all
  unseen: 'full', //      a player whom the view on screen does not see himself: faint, or full
  blend: 'off', //        in slow motion, a fade from each picture of the video to the next
  footprint: 'off', //    in the 3D, what the chosen replay camera sees of the grass
  lines: 'off', //        the pitch lines on the video
  close: '', //           the close-up; empty: on for one kick, off for a whole move
  no_camera: 'off', //    the replay angles without a solved camera, in the row of angles
  example: '', //         in a comparison of pictures: which one, from 1; empty: the first
  sound: '', //           on or off; empty: on, unless it was turned off before for this clip
};

// The names of the settings, which are also the parameters of the page's address.
export type SettingName = keyof typeof DEFAULTS;
// Those that are on or off, but for the empty ones, which the page fills in as it opens.
export type SwitchName = 'video' | 'pose' | 'labels' | 'numbers' | 'names' | 'face' | 'smooth' | 'repair'
  | 'show_weak' | 'blend' | 'footprint' | 'lines' | 'close' | 'no_camera' | 'sound';
// Those that are a number.
export type NumberSettingName = 'min_bone' | 'max_bone' | 'longest_bridge' | 'min_views'
  | 'max_fit_share' | 'least_fit_px' | 'max_fit_px';
// What else the address can ask for: these are read once, as the page opens, and never change.
type RequestName = 'debug' | 'selftest';
// The values are always text: anybody may write anything into an address.
type SettingValues = Record<SettingName, string>;

// What goes along when another clip is opened from the menu; the rest belongs to one clip.
const KEPT_FOR_NEXT_CLIP: readonly SettingName[] = [
  'style', 'units', 'view', 'fly', 'pose', 'labels', 'numbers', 'names', 'face', 'smooth', 'repair',
  'min_bone', 'max_bone', 'longest_bridge', 'min_views', 'max_fit_share', 'least_fit_px', 'max_fit_px', 'show_weak', 'blend',
  'lines', 'unseen', 'footprint', 'no_camera',
];

const WRITE_AFTER_MILLISECONDS = 250; // browsers refuse an address that changes at every picture

const opened = new URLSearchParams(location.search);
const values: SettingValues = { ...DEFAULTS };
for (const name of keysOf(DEFAULTS)) values[name] = opened.get(name) ?? DEFAULTS[name];
let writing: number | undefined; // the timer until the address bar is changed

// `look=classic` is a second way to write `style=classic`: as a place to look from it means nothing.
// It may stand beside a real one, as in `look=whole&look=classic`.
const STYLES = ['new', 'classic'];
const looks = opened.getAll('look');
values.style = looks.find((look) => STYLES.includes(look)) ?? values.style;
values.look = looks.find((look) => !STYLES.includes(look)) ?? '';


// Returns the present value of a setting, always as text.
export const setting = (name: SettingName): string => values[name];

// Returns a setting as a number; one that is not a number counts as its default.
export function numberSetting(name: NumberSettingName): number {
  const value = Number(values[name]);
  return Number.isFinite(value) ? value : Number(DEFAULTS[name]);
}

// The defaults of the kind of scene on the page, where they differ from DEFAULTS.
let ownDefaults: Partial<SettingValues> = {};

// Has other defaults hold for the scene on the page. What the address asks for still wins.
export function useOwnDefaults(defaults: Partial<SettingValues>): void {
  ownDefaults = defaults;
  const filled = withOwnDefaults(values, defaults, opened);
  for (const name of keysOf(defaults)) changeSetting(name, filled[name]);
}

// Returns the values with other defaults, but where the address `asked` says something itself.
export function withOwnDefaults(
  given: SettingValues, defaults: Partial<SettingValues>, asked: URLSearchParams,
): SettingValues {
  const filled = { ...given };
  for (const [name, value] of entriesOf<Partial<SettingValues>>(defaults)) {
    if (value !== undefined && (!asked.has(name) || !given[name])) filled[name] = value;
  }
  return filled;
}

// Whether a switch is on.
export const isOn = (name: SwitchName): boolean => values[name] === 'on';

// Returns how long a flight takes, in milliseconds.
export function flightMilliseconds(): number {
  const seconds = Number(values.fly);
  return 1000 * (seconds >= 0 ? seconds : FLIGHT_SECONDS);
}

// Whether the address the page was opened with says something about a setting.
export const isAsked = (name: SettingName | RequestName): boolean => opened.has(name);

// Returns an address, as the text from the question mark on. Empty values are left out.
function addressOf(entries: readonly [name: string, value: string][]): string {
  const filled = entries.filter(([, value]) => value !== '');
  return `?${new URLSearchParams(filled).toString().replaceAll('%2C', ',')}`;
}

// Puts the present values in the address bar. What is not a setting (such as debug) stays.
function writeAddress(): void {
  const others = [...opened].filter(([name]) => !(name in DEFAULTS));
  const entries = entriesOf(values).filter(([name]) => name !== 'run' || !values.scene);
  history.replaceState(null, '', addressOf([...entries, ...others]));
}

// Changes a setting, and a moment later the address bar.
export function changeSetting(name: SettingName, value: string | number): void {
  if (values[name] === String(value)) return;
  values[name] = String(value);
  clearTimeout(writing);
  writing = setTimeout(writeAddress, WRITE_AFTER_MILLISECONDS);
}

// Returns the address of this same page with some settings changed, given as {name: value}.
export function addressWith(changed: Partial<SettingValues>): string {
  const entries = entriesOf<SettingValues>({ ...values, ...changed })
    .filter(([name]) => name !== 'run' || !values.scene);
  return addressOf(entries);
}

// Returns the address that opens another run or scene, given as {run} or {scene}.
export function addressOfOther(choice: Readonly<Record<string, string>>): string {
  return addressOf([...Object.entries(choice), ...keptForNextClip(values, ownDefaults)]);
}

// Returns the settings that go along to another clip. A default of this scene's own kind stays behind.
export function keptForNextClip(
  present: SettingValues, defaultsOfScene: Partial<SettingValues>,
): [name: string, value: string][] {
  return KEPT_FOR_NEXT_CLIP.map((name) => [
    name, present[name] === defaultsOfScene[name] ? DEFAULTS[name] : present[name],
  ]);
}
