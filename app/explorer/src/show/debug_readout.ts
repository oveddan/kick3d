// The readout of ?debug=1: how far the pose is from the run's own 2D joints in every angle, and how
// far the video on the stage is from the drawing on top of it.
import { PICTURE_CORNERS, PICTURE_HEIGHT, PICTURE_WIDTH } from './camera_math.js';
import type { FitSummary } from './fit_check.js';
import { byId, drawingOn, element } from './page_parts.js';
import type { ReplayClock } from './replay_clock.js';
import type { ShownAngle } from './scene_model.js';
import type { StageView } from './stage_view.js';

// Returns how well the pose or the ball fits, as text.
function fitText(name: string, fit: FitSummary | null): string {
  if (!fit) return `${name}: nothing to compare`;
  const centimetres = Math.round(fit.middleMetres * 100);
  return `${name}: middle ${fit.middlePixels.toFixed(1)} px (${centimetres} cm), `
    + `worst ${fit.worstPixels.toFixed(1)} px, ${fit.count} points`;
}

// Returns the row of one angle.
function rowOf({ fit, name, isInMotion }: ShownAngle): string {
  const isDrawn = isInMotion ? '' : ', pose not drawn';
  return `${name}: ${fitText('pose', fit.pose)}; ${fitText('ball', fit.ball)}${isDrawn}`;
}

// Returns the largest distance, in pixels of the screen, between where the browser has put a corner of
// the video and where the drawing has the same corner.
function videoOffset({ video, canvas }: StageView): number {
  const videoMatrix = new DOMMatrix(getComputedStyle(video).transform);
  const drawingMatrix = drawingOn(canvas).getTransform();
  const distances = PICTURE_CORNERS.map(([across, down]) => {
    const inVideo = videoMatrix.transformPoint(new DOMPoint(
      (across * video.clientWidth) / PICTURE_WIDTH, (down * video.clientHeight) / PICTURE_HEIGHT,
    ));
    const inDrawing = drawingMatrix.transformPoint(new DOMPoint(across, down));
    const drawnAcross = (inDrawing.x * canvas.clientWidth) / canvas.width;
    const drawnDown = (inDrawing.y * canvas.clientHeight) / canvas.height;
    return Math.hypot(inVideo.x / inVideo.w - drawnAcross, inVideo.y / inVideo.w - drawnDown);
  });
  return Math.max(...distances);
}

// Shows the readout, and returns the function that brings it up to date.
export function showDebugReadout(clock: ReplayClock, view: StageView): () => void {
  const live = element('p');
  const rows = clock.angles.map((angle) => element('p', { textContent: rowOf(angle) }));
  byId('stage').append(element('div', { id: 'debug' }, live, ...rows));
  return () => {
    if (view.state !== 'angle') {
      live.textContent = 'No video on the stage';
      return;
    }
    const shape = (view.stage.clientWidth / view.stage.clientHeight).toFixed(3);
    live.textContent = `Frame ${clock.shownFrame}, video against drawing `
      + `${videoOffset(view).toFixed(2)} px, stage ${shape} wide (1.778 is right)`;
  };
}
