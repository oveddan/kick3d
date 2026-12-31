// The row of replay angles: a picture of each at contact, and whether the run has a pose for it.
import { INTO_FRAME } from './constants.js';
import { byId, drawingOn, element, markPressed } from './page_parts.js';
import type { Angle, ShownAngle } from './scene_model.js';
import { isOn, setting } from './settings.js';
import { isClassic } from './theme.js';
import { present } from './type_helpers.js';
import { plainReason } from './verdict_words.js';

const THUMBNAIL = { width: 256, height: 144 }; // pixels, twice the size they are shown at
const NOTABLY_SLOW = 0.9; // a replay below this share of real speed is called slow motion

// Returns the words for a replay whose speed the run does not say, or ''.
export const speedNote = (angle: Angle): string => (
  angle.isSpeedKnown === false ? ', speed not known' : ''
);

// Returns what is written on an angle's picture: in the new look, only what is missing.
const captionOf = (angle: Angle) => (
  isClassic ? stateOf(angle) : angle.moments.length ? '' : 'no camera'
);

// Returns what the run has for an angle, in a few words.
function stateOf(angle: Angle): string {
  if (angle.isInMotion) {
    const timesSlowed = (1 / angle.replaySpeed).toFixed(1);
    if (angle.replaySpeed < NOTABLY_SLOW) return `pose, slowed ${timesSlowed}\u00d7`;
    return `pose${speedNote(angle)}`;
  }
  return `${angle.moments.length ? 'camera, no pose' : 'no camera'}${speedNote(angle)}`;
}

// Returns how many columns show some pictures largest beside the numbers. A whole move has the table of
// its players there too, and less room.
function columnsFor(count: number, isScene: boolean): number {
  if (count <= 4) return 2;
  if (count <= 6) return isScene ? 3 : 2;
  return count <= 9 ? 3 : 4;
}

// Returns the cell that opens the 3D, over what the angles leave free of the last row, or nothing.
function cellOf3d(free: number, onPick3d: () => void): HTMLButtonElement[] {
  if (!free) return [];
  const cell = element('button', {
    type: 'button', className: 'to-3d', title: 'Fly into the 3D', textContent: '3D', onclick: onPick3d,
  });
  cell.style.gridColumn = `span ${free}`;
  return [cell];
}

// How much narrower than the widest possible the pictures may be, as a share, to leave less of the side empty.
const NARROWER_TO_FILL = 0.15;

// Returns in how many columns the pictures stand where the numbers are hidden, and how wide each is, so that
// all fit in their area: as wide as they can be, or a little narrower where that leaves less width empty. All
// in pixels.
export function columnsToFill(
  { count, width, height, gap }: { count: number; width: number; height: number; gap: number },
): { columns: number; pictureWidth: number } {
  const PICTURE_SHAPE = THUMBNAIL.width / THUMBNAIL.height;
  const choices = Array.from({ length: Math.max(1, count) }, (_, index) => {
    const columns = index + 1;
    const rows = Math.ceil(count / columns);
    const widthForColumns = (width - (columns - 1) * gap) / columns;
    const widthForRows = ((height - (rows - 1) * gap) / rows) * PICTURE_SHAPE;
    const pictureWidth = Math.max(0, Math.min(widthForColumns, widthForRows));
    return { columns, pictureWidth, emptyWidth: Math.round(width - columns * pictureWidth - (columns - 1) * gap) };
  });
  const widest = Math.max(...choices.map(({ pictureWidth }) => pictureWidth));
  const [{ columns, pictureWidth }] = choices
    .filter((choice) => choice.pictureWidth >= widest * (1 - NARROWER_TO_FILL))
    .sort((first, second) => (
      first.emptyWidth - second.emptyWidth || second.pictureWidth - first.pictureWidth
    ));
  return { columns, pictureWidth };
}

// Keeps the columns for the page without its numbers fitted to the window. show.css uses them only there.
function keepFilled(count: number): void {
  const angles = byId('angles');
  const fit = () => {
    const { width } = angles.getBoundingClientRect();
    if (!width) return; // not on the page, as beside the tiles
    const { paddingBottom } = getComputedStyle(document.body);
    const height = innerHeight - parseFloat(paddingBottom) - byId('stage').getBoundingClientRect().top;
    const gap = parseFloat(getComputedStyle(angles).columnGap);
    const { columns, pictureWidth } = columnsToFill({ count, width, height, gap });
    document.body.style.setProperty('--angle-columns-alone', String(columns));
    document.body.style.setProperty('--angle-width-alone', `${pictureWidth}px`);
  };
  new ResizeObserver(fit).observe(angles); // its width: of the window, and with the numbers or without
  addEventListener('resize', fit); // and the window's height
}

// Fills the row. `onPick` is called with the angle that was clicked, `onHover` with the one the pointer
// is on, or null, and `onPick3d` when the 3D is wanted. The angles without a camera are left out, unless
// they are asked for behind "More" or one of them is on the page's address.
export function showAngles(angles: readonly ShownAngle[], { onPick, onHover, onPick3d, isScene }: {
  onPick: (angle: ShownAngle) => void;
  onHover: (angle: ShownAngle | null) => void;
  onPick3d: () => void;
  isScene: boolean;
}): void {
  const isShown = (angle: ShownAngle) => isClassic || isOn('no_camera') || angle.moments.length
    || angle.key === setting('shot');
  const shown = angles.filter(isShown);
  const columns = columnsFor(shown.length, isScene);
  const free = isClassic ? 0 : (columns - (shown.length % columns)) % columns;
  // on the page, as the panel over the pictures leaves room for them
  const { style } = document.body;
  style.setProperty('--angle-columns', String(columns));
  style.setProperty('--angle-rows', String(Math.ceil(shown.length / columns)));
  const buttons = shown.map((angle) => {
    const state = angle.whyNoPose ? `No pose: ${plainReason(angle.whyNoPose)}` : stateOf(angle);
    const button = element(
      'button',
      {
        type: 'button',
        className: angle.isInMotion ? 'has-pose' : '',
        title: isClassic ? state : `${angle.name}, ${angle.videoShot}: ${state}`,
        onclick: () => onPick(angle),
        onpointerenter: () => onHover(angle),
        onpointerleave: () => onHover(null),
      },
      element('canvas', { ...THUMBNAIL }),
      element('b', { textContent: angle.name }),
      element('span', { textContent: captionOf(angle) }),
      element('i', { textContent: 'video off' }),
    );
    button.dataset.angle = angle.key;
    return button;
  });
  byId('angles').replaceChildren(...buttons, ...cellOf3d(free, onPick3d));
  if (!isClassic) keepFilled(shown.length);
}

// Returns the buttons of the angles, each with the key of its angle.
const angleButtons = () => (
  [...byId('angles').querySelectorAll<HTMLButtonElement>('[data-angle]')]
    .map((button) => ({ button, key: button.dataset.angle }))
);

// Marks the angle on screen.
export function markAngle(current: ShownAngle): void {
  angleButtons().forEach(({ button, key }) => markPressed(button, key === current.key));
}

// Marks the angle that is seen without its video; null where every video shows.
export function markVideoOff(angleWithout: ShownAngle | null): void {
  angleButtons().forEach(({ button, key }) => {
    button.classList.toggle('video-off', key === angleWithout?.key);
  });
}

// Waits until a video shows the moment it was sent to.
export function seekTo(video: HTMLVideoElement, seconds: number): Promise<Event> {
  return new Promise((resolve) => {
    video.addEventListener('seeked', resolve, { once: true });
    video.currentTime = seconds;
  });
}

// Draws every angle's picture at contact, one after another, from a second copy of the video.
export async function drawThumbnails(
  angles: readonly ShownAngle[], videoAddress: string, framesPerSecond: number,
): Promise<void> {
  const video = element('video', { src: videoAddress, muted: true, preload: 'auto' });
  for (const { button, key } of angleButtons()) {
    const angle = present(angles.find((candidate) => candidate.key === key));
    await seekTo(video, (angle.contactFrame + INTO_FRAME) / framesPerSecond);
    const context = drawingOn(present(button.querySelector('canvas')));
    context.drawImage(video, 0, 0, THUMBNAIL.width, THUMBNAIL.height);
  }
  video.removeAttribute('src'); // lets the browser drop the copy
  video.load();
}
