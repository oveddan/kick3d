// Where each shot stands on the bar at the foot of the page: along the video's time, or, for the shots of one step, side by side.
import { present } from '../show/type_helpers.js';
import type { Shot } from './live_events.js';

export interface PlaceOnBar { readonly shot: number; readonly start: number; readonly end: number; readonly firstFrame: number; readonly lastFrame: number } // start and end: shares of the bar

export function placesOnBar(shots: readonly Shot[], shown: readonly number[], frames: number): PlaceOnBar[] {
  const isTimeline = shown.length === shots.length;
  return shown.map((shot, index) => {
    const [firstFrame, lastFrame] = present(shots[shot]);
    const [start, end] = isTimeline ? [firstFrame / frames, (lastFrame + 1) / frames] : [index / shown.length, (index + 1) / shown.length];
    return { shot, start, end, firstFrame, lastFrame };
  });
}
// Returns where a frame of the video is on the bar; null where its shot is not there.
export function frameOnBar(places: readonly PlaceOnBar[], frame: number): number | null {
  const place = places.findLast(({ firstFrame }) => firstFrame <= frame);
  if (!place || frame > place.lastFrame + 1) return null;
  return place.start + (place.end - place.start) * (frame - place.firstFrame) / (place.lastFrame + 1 - place.firstFrame);
}
