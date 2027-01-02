// Lets the pointer and the wheel turn a 3D view. How it stands is read for every frame, so it is no React state.
import { useEffect, useRef } from 'react';
import type { PointerEvent, RefObject } from 'react';
import type { Orbit } from '../live/pitch_3d.js';
import { between } from '../live/pitch_3d.js';
import type { Pixel } from '../show/space.js';

export interface OrbitControls {
  readonly orbit: RefObject<Orbit | null>; // null: not opened yet, the drawing gives it its start
  readonly onPointerDown: (event: PointerEvent<HTMLCanvasElement>) => void;
  readonly onPointerMove: (event: PointerEvent<HTMLCanvasElement>) => void;
  readonly onPointerUp: () => void;
  readonly onDoubleClick: () => void; // back to how it opens
}
interface OrbitLimits { readonly nearest: number; readonly farthest: number; readonly isFixed?: boolean } // fixed: pointer and wheel change nothing, and how it stood is kept
// `opensAnew`: when it changes, the view goes back to how it opens.
export function useOrbit(canvas: RefObject<HTMLCanvasElement | null>, opensAnew: string, { nearest, farthest, isFixed = false }: OrbitLimits): OrbitControls {
  const orbit = useRef<Orbit | null>(null);
  const heldAt = useRef<Pixel | null>(null);
  useEffect(() => { orbit.current = null; }, [opensAnew]);
  useEffect(() => {
    const element = canvas.current;
    if (!element) return undefined;
    const zoom = (event: WheelEvent) => { // not by onWheel: React's listener cannot stop the page's own scrolling
      event.preventDefault();
      if (orbit.current && !isFixed) orbit.current = { ...orbit.current, distance: between(nearest, orbit.current.distance * Math.exp(event.deltaY * 0.0008), farthest) };
    };
    element.addEventListener('wheel', zoom, { passive: false });
    return () => element.removeEventListener('wheel', zoom);
  }, [canvas, nearest, farthest, isFixed]);
  return {
    orbit,
    onPointerDown: (event) => { heldAt.current = [event.clientX, event.clientY]; event.currentTarget.setPointerCapture(event.pointerId); },
    onPointerMove: (event) => {
      if (!heldAt.current || !orbit.current || isFixed) return;
      const { turn, tilt } = orbit.current;
      orbit.current = {
        ...orbit.current, turn: turn - (event.clientX - heldAt.current[0]) * 0.01, tilt: between(0.02, tilt + (event.clientY - heldAt.current[1]) * 0.008, 1.5),
      };
      heldAt.current = [event.clientX, event.clientY];
    },
    onPointerUp: () => { heldAt.current = null; },
    onDoubleClick: () => { if (!isFixed) orbit.current = null; },
  };
}
