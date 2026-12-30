// Where each card is on its way to while the run is being made. It depends on what is known of the clip now, so a card
// changes its place when its result comes; the scene moves it there softly.
import { Quaternion, Vector3 } from 'three';
import type { PerspectiveCamera } from 'three';
import type { Layouts } from './layouts.js';
import { framePose } from './layouts.js';
import type { CardPose } from './motion_math.js';
import type { Clip, StoryData } from './story_model.js';
import type { StepId } from './story_steps.js';
import { LEAVING } from './story_words.js';
import type { LiveMoment } from './teller.js';

export const LINES_FIRST = 1.4; // seconds that the pitch lines are drawn on a card before it flies to its camera
const REASON_SHOWN = 3; // seconds that a clip without a camera says why, before it leaves
const ARRIVE_EACH = 0.08; // seconds between two cards at the start
const TRAY = { off: 30, middle: -0.66, widest: 0.21, share: 0.94, gap: 0.86, oneRow: 7, rowUp: 0.3, ratio: 16 / 9 }; // parts of the view

export interface LivePlace { readonly data: StoryData; readonly layouts: Layouts; readonly live: LiveMoment; readonly id: StepId; readonly stepSeconds: number; readonly eye: PerspectiveCamera }

// Returns a place in the row along the lower edge of the view: there the clips play that wait for their camera.
function inTray(eye: PerspectiveCamera, index: number, count: number): CardPose {
  const rows = count > TRAY.oneRow ? 2 : 1;
  const columns = Math.ceil(count / rows);
  const row = Math.floor(index / columns);
  const inThisRow = Math.min(columns, count - row * columns);
  const halfHeight = TRAY.off * Math.tan(eye.fov * Math.PI / 360);
  const halfWidth = halfHeight * eye.aspect;
  const cell = Math.min(TRAY.widest, TRAY.share / columns) * 2 * halfWidth;
  const width = cell * TRAY.gap;
  const up = TRAY.middle + (rows === 2 ? (row ? -TRAY.rowUp / 2 : TRAY.rowUp / 2) : 0);
  const place = new Vector3((index % columns - (inThisRow - 1) / 2) * cell, up * halfHeight, -TRAY.off);
  const size = rows === 2 ? Math.min(1, TRAY.rowUp * 0.74 * halfHeight / (width / TRAY.ratio)) : 1;
  return { centre: place.applyQuaternion(eye.quaternion).add(eye.position), turn: new Quaternion().copy(eye.quaternion), width: width * size, height: width * size / TRAY.ratio, opacity: 1 };
}

// `isInView`: the card stands in the view and not in the scene, and goes along when the eye moves.
export function liveCardPose(clip: Clip, { data, layouts, live, id, stepSeconds, eye }: LivePlace): CardPose & { readonly isInView?: boolean } {
  const { clips, leaving, stands, kickPlace } = data;
  const first = layouts.cellOf(clip.shot, clips.length);
  const gone = layouts.steppedBack(first, 30, 0.8, 0);
  const reason = leaving.get(clip.shot);
  if (id === 'shots') {
    if (stepSeconds < clip.shot * ARRIVE_EACH) return layouts.steppedBack(first, 14, 0.9, 0);
    return reason ? layouts.steppedBack(first, 3, 0.86, 0.38) : first;
  }
  if (id === 'kicks') {
    const isKept = ({ shot }: Clip) => !leaving.has(shot) || leaving.get(shot) === LEAVING.notReached;
    const kept = clips.filter(isKept);
    return !isKept(clip) ? gone : layouts.cellOf(kept.indexOf(clip), kept.length);
  }
  if (id === 'cameras') {
    const isFlying = (other: Clip) => other.camera !== null && live.ageOf('camera', other.shot) > LINES_FIRST;
    const isWaiting = (other: Clip) => {
      const words = leaving.get(other.shot);
      if (!words || words === LEAVING.notReached) return !isFlying(other);
      return (words === LEAVING.noLines || words === LEAVING.sameAngle) && live.ageOf('camera', other.shot) < REASON_SHOWN;
    };
    if (isWaiting(clip)) { const waiting = clips.filter(isWaiting); return { ...inTray(eye, waiting.indexOf(clip), waiting.length), isInView: true }; }
    const stand = stands.find(({ shown }) => shown === clip);
    return stand ? framePose(stand.camera, kickPlace) : { ...inTray(eye, 0, 1), opacity: 0 };
  }
  const stand = stands.find(({ shown }) => shown === clip);
  return stand ? { ...framePose(stand.camera, kickPlace), opacity: 0 } : gone;
}
