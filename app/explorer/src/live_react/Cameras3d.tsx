// The solved cameras in 3D, each named with its shots and its distance from the ball. A click on one goes through it.
import { useMemo, useRef } from 'react';
import type { PointerEvent } from 'react';
import type { PlacedCamera } from '../live/cameras_placed.js';
import { camerasPlaced, camerasTogether, placeOfAction } from '../live/cameras_placed.js';
import type { Dispatch } from '../live/page_state.js';
import type { ToCanvas } from '../live/pitch_3d.js';
import type { Run } from '../live/run_model.js';
import type { Pixel } from '../show/space.js';
import { clearedSheet } from './canvas_tools.js';
import { CAMERAS_ORBIT, drawCameras3d } from './draw_cameras_3d.js';
import type { PageKit } from './page_kit.js';
import { useEachFrame } from './use_each_frame.js';
import { useOrbit } from './use_orbit.js';

const NEAR_ENOUGH = 40; // CSS pixels from a camera that a click still means it
const MOST_DRAG = 5; // and that the pointer may move in a click
interface Cameras3dProps { readonly run: Run; readonly lit: number | null; readonly kit: PageKit; readonly dispatch: Dispatch } // lit: the selected shot; then only its camera is named
export function Cameras3d({ run, lit, kit, dispatch }: Cameras3dProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const names = useRef(new Map<number, HTMLButtonElement>());
  const placer = useRef<ToCanvas | null>(null);
  const pressedAt = useRef<Pixel | null>(null);
  const { orbit, ...pointer } = useOrbit(canvas, '', { nearest: 0.35, farthest: 1.8 });
  const cameras = useMemo(() => camerasPlaced(run), [run.cameras, run.picks, run.ball, run.body, run.motion]);
  const groups = useMemo(() => camerasTogether(cameras).filter((group) => lit === null || group.some(({ shot }) => shot === lit)), [cameras, lit]);
  const action = placeOfAction(run);
  useEachFrame(() => {
    const sheet = clearedSheet(canvas.current);
    if (!sheet) return;
    orbit.current ??= CAMERAS_ORBIT;
    placer.current = drawCameras3d(sheet, { cameras, action, lit }, orbit.current, kit);
    placeNames(groups, names.current, placer.current, sheet.width);
  });
  const choose = (shot: number) => dispatch(shot === lit ? { type: 'shot let go' } : { type: 'shot clicked', shot }); // the lit one again: back to all of them
  const goThrough = (event: PointerEvent<HTMLCanvasElement>) => {
    const { left, top } = event.currentTarget.getBoundingClientRect();
    const from = pressedAt.current;
    if (!from || Math.hypot(event.clientX - from[0], event.clientY - from[1]) > MOST_DRAG) return;
    const nearest = cameraAt(cameras, placer.current, [event.clientX - left, event.clientY - top]);
    if (nearest !== null) choose(nearest);
  };
  return (
    <div id="cameras3d">
      <canvas
        ref={canvas} {...pointer} onPointerCancel={pointer.onPointerUp}
        onPointerDown={(event) => { pressedAt.current = [event.clientX, event.clientY]; pointer.onPointerDown(event); }}
        onPointerUp={(event) => { pointer.onPointerUp(); goThrough(event); }}
      />
      {groups.map((group) => {
        const [first] = group;
        if (!first) return null;
        const shots = group.map(({ shot }) => shot + 1);
        return (
          <button key={first.shot} type="button" ref={(element) => { if (element) names.current.set(first.shot, element); else names.current.delete(first.shot); }} onClick={() => choose(lit ?? first.shot)}>
            <b>{shots.length > 1 ? 'Shots' : 'Shot'} {shots.join(', ')}</b>{first.metresFromBall !== null && ` ${Math.round(first.metresFromBall)} m`}
          </button>
        );
      })}
    </div>
  );
}
// Puts the names over their cameras, and lifts one that would cover another.
function placeNames(groups: readonly (readonly PlacedCamera[])[], names: ReadonlyMap<number, HTMLElement>, toCanvas: ToCanvas, stageWidth: number): void {
  const taken: { readonly left: number; readonly right: number; readonly top: number }[] = [];
  for (const [first] of groups) {
    const name = first && names.get(first.shot);
    const point = first && toCanvas(first.position);
    if (!name) continue;
    name.hidden = !point;
    if (!point) continue;
    const { offsetWidth: width, offsetHeight: height } = name;
    const left = Math.max(4, Math.min(stageWidth - width - 4, point[0] - width / 2));
    const ahead = first.corners[0] && toCanvas(first.corners[0]);
    const isBelow = ahead !== undefined && ahead !== null && ahead[1] < point[1]; // on the side its pyramid leaves free
    let top = Math.max(4, isBelow ? point[1] + 14 : point[1] - height - 14);
    while (taken.some((other) => left < other.right + 6 && left + width > other.left - 6 && Math.abs(other.top - top) < height + 4)) top += isBelow ? 4 : -4;
    taken.push({ left, right: left + width, top });
    name.style.transform = `translate(${left}px, ${top}px)`;
  }
}
// Returns the shot of the camera under a point of the canvas; null where there is none.
function cameraAt(cameras: readonly PlacedCamera[], toCanvas: ToCanvas | null, [across, down]: Pixel): number | null {
  const away = cameras.flatMap(({ shot, position }) => { const point = toCanvas?.(position); return point ? [{ shot, distance: Math.hypot(point[0] - across, point[1] - down) }] : []; });
  const nearest = away.sort((first, second) => first.distance - second.distance)[0];
  return nearest && nearest.distance < NEAR_ENOUGH ? nearest.shot : null;
}
