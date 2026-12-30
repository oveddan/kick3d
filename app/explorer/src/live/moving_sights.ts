// The lines of sight to the ball as it flies: from each camera through the place where its picture shows the ball.
import type { Pixel } from '../show/space.js';
import { ballAt } from './ball_path.js';
import type { SightLine } from './ball_sights.js';
import { sightThrough } from './ball_sights.js';
import { CLOCK_ROUNDING, mix } from './pitch_3d.js';
import type { Run } from './run_model.js';
import type { SourceView } from './source_views.js';
import { instantOfFrame } from './source_views.js';

interface Sighting { readonly time: number; readonly line: Omit<SightLine, 'shot' | 'isUsed'> }
export interface BallView3d { readonly shot: number; readonly isUsed: boolean; readonly sightings: readonly Sighting[] } // in the order of time
const LONGEST_GAP = 0.09; // seconds between two sightings that the line moves across

// Returns each view's lines of sight at the moments it saw the ball. They end where they pass the ball.
export function sightingsOf(run: Run, views: readonly SourceView[]): BallView3d[] {
  const { ball } = run;
  return !ball?.contact ? [] : ball.views.filter((view) => view.at_contact).flatMap((ballView) => {
    const view = views.find(({ shot }) => shot === ballView.shot);
    if (!view) return [];
    const seen: readonly { readonly frame: number | null; readonly xy: Pixel | null }[] = [ballView, ...(ball.launch?.use ? ballView.flight : [])];
    const sightings = seen.flatMap(({ frame, xy }): Sighting[] => {
      const instant = frame === null ? null : instantOfFrame(view, frame);
      const [time, camera] = instant === null ? [] : [view.times[instant], view.cameras[instant]];
      const place = time === undefined ? null : ballAt(ball, Math.max(0, time));
      return xy && camera && place && time !== undefined ? [{ time, line: sightThrough(camera, xy, place) }] : [];
    }).sort((first, second) => first.time - second.time);
    return [{ shot: view.shot, isUsed: view.why === null, sightings }];
  });
}
// Returns the lines at a moment: until contact those of the contact, and none from a view that has lost the ball.
export function sightsAt(views: readonly BallView3d[], time: number): SightLine[] {
  return views.flatMap(({ shot, isUsed, sightings }) => {
    const moment = Math.max(time, sightings[0]?.time ?? 0);
    const before = sightings.findLast((sighting) => sighting.time <= moment + CLOCK_ROUNDING);
    const after = sightings.find((sighting) => sighting.time >= moment - CLOCK_ROUNDING);
    if (!before || !after || after.time - before.time > LONGEST_GAP) return [];
    const share = after.time > before.time ? Math.max(0, Math.min(1, (moment - before.time) / (after.time - before.time))) : 0;
    return [{ shot, isUsed, from: mix(before.line.from, after.line.from, share), to: mix(before.line.to, after.line.to, share) }];
  });
}
