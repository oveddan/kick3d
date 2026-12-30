// Draws the picture on a shot's card: the kicker near by once he is known, with what was found on him.
import { skeleton } from '../geometry.js';
import type { Box } from '../live/live_events.js';
import { between, middleOf, spanOf } from '../live/pitch_3d.js';
import { kickerBox, markSize } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import type { Pixel } from '../show/space.js';
import type { Sheet } from './canvas_tools.js';
import type { OverviewOf } from '../live/stage_choice.js';
import { bonesFor, drawRing, thickLine } from './canvas_tools.js';
import { contactMarks } from './draw_contact_picture.js';
import type { PageKit } from './page_kit.js';
import type { Still } from './use_stills.js';

// Returns what the card looks at, in pixels of the video: its middle and its height.
function aimOf(run: Run, shot: number, still: Still, shape: number, of: OverviewOf): { readonly centre: Pixel; readonly height: number } {
  const [videoWidth, videoHeight] = markSize(run);
  const whole = Math.min(videoHeight, videoWidth / shape);
  if (still.of !== 'contact' || isWholePicture(of)) return { centre: [videoWidth / 2, videoHeight / 2], height: whole };
  const joints = run.joints.get(shot)?.[still.frame]?.filter((joint) => joint !== null) ?? [];
  if (joints.length) {
    const across = joints.map((joint) => joint[0]);
    const down = joints.map((joint) => joint[1]);
    return { centre: [middleOf(across), middleOf(down)], height: Math.min(whole, Math.max(videoHeight * 0.12, 1.7 * Math.max(spanOf(down), spanOf(across) / shape))) };
  }
  const box = kickerBox(run, shot);
  if (!box) return { centre: [videoWidth / 2, videoHeight * 0.55], height: whole * 0.55 }; // in 36 of 37 stored pictures the kicker is inside this
  const [left, top, right, bottom] = box;
  return { centre: [(left + right) / 2, (top + bottom) / 2], height: Math.min(whole, 1.7 * Math.max(bottom - top, (right - left) / shape)) };
}
// Returns the part of the picture that the card shows.
function partShown(run: Run, shot: number, still: Still, shape: number, of: OverviewOf): Box {
  const [videoWidth, videoHeight] = markSize(run);
  const { centre, height } = aimOf(run, shot, still, shape, of);
  const width = height * shape;
  const left = between(0, centre[0] - width / 2, videoWidth - width);
  const top = between(0, centre[1] - height / 2, videoHeight - height);
  return [left, top, left + width, top + height];
}

const isWholePicture = (of: OverviewOf) => of !== 'contact' && of !== 'joints'; // the others show the kicker near by
// `of`: the step whose cards they are; only what that step found is drawn.
export function drawCardPicture({ drawing, width, height }: Sheet, run: Run, { shot, of, still }: { readonly shot: number; readonly of: OverviewOf; readonly still: Still }, kit: PageKit): void {
  const [left, top, right, bottom] = partShown(run, shot, still, width / height, of);
  const scale = width / (right - left);
  const pictureScale = still.picture.width / markSize(run)[0];
  drawing.imageSmoothingQuality = 'high';
  drawing.drawImage(still.picture, left * pictureScale, top * pictureScale, (right - left) * pictureScale, (bottom - top) * pictureScale, 0, 0, width, height);
  if (still.of !== 'contact') return;
  const toCard = (point: Pixel | null): Pixel | null => point && [(point[0] + 0.5 - left) * scale, (point[1] + 0.5 - top) * scale];
  const box = kickerBox(run, shot);
  if (of === 'contact' && box) {
    drawing.strokeStyle = '#fff';
    drawing.lineWidth = thickLine(width / 160);
    drawing.strokeRect((box[0] - left) * scale, (box[1] - top) * scale, (box[2] - box[0]) * scale, (box[3] - box[1]) * scale);
  }
  if (of === 'contact') for (const mark of Object.values(contactMarks(run, shot))) if (mark) drawRing(drawing, toCard(mark.centre), mark.radius * scale, 3);
  const joints = of === 'joints' ? run.joints.get(shot)?.[still.frame] : undefined;
  if (joints) skeleton(drawing, joints.map(toCard), bonesFor(joints, kit), kit.colours.joints, thickLine(width / 110));
}
