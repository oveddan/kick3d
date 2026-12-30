// What every drawing needs and no event changes: the pitch, the page's colours, and whether things may move.
import type { Bone } from '../geometry.js';
import type { Place } from '../show/space.js';
import { PICTURE_HEIGHT, PICTURE_WIDTH } from '../show/camera_math.js';
import type { ServerConfig } from '../live/live_events.js';

export interface PageColours {
  readonly pitch: string; readonly joints: string; readonly track: string; readonly body: string; readonly trail: string; readonly leftOut: string;
}
export interface PageKit {
  readonly pitch: readonly (readonly Place[])[]; // the lines of the pitch, in metres
  readonly projectBones: readonly Bone[]; // for the 12 joints of the project's own runs
  readonly colours: PageColours;
  readonly isCalm: boolean; // the reader asked for less motion
  readonly config: ServerConfig;
}
export const HD: readonly [number, number] = [PICTURE_WIDTH, PICTURE_HEIGHT]; // the picture size that the motion and the ball are given in
export const DARK = '#0c0e12';
export const LINE_COLOUR = '#dfe5ee';
export const GRASS = '#1f5b36';
export const nowSeconds = () => performance.now() / 1000;

// Reads it all once, before the page is drawn.
export async function loadPageKit(): Promise<PageKit> {
  // casts, here and at the other places where JSON comes in: the types say what the server sends
  const data = await (await fetch('data.json')).json() as { readonly pitch: PageKit['pitch']; readonly bones: readonly Bone[] };
  const config = await (await fetch('api/config')).json() as ServerConfig;
  const style = getComputedStyle(document.documentElement);
  const colour = (name: string) => style.getPropertyValue(`--${name}`).trim();
  return {
    pitch: data.pitch, projectBones: data.bones, config, isCalm: matchMedia('(prefers-reduced-motion: reduce)').matches,
    colours: { pitch: colour('auto'), joints: colour('good'), track: colour('body'), body: colour('solid'), trail: colour('ball'), leftOut: colour('hand') },
  };
}
