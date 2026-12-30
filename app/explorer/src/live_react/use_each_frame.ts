// The one way a drawing follows the clock: a function called for every frame of the screen, outside React's render.
import { useEffect, useLayoutEffect, useRef } from 'react';

// Writes words into an element, only where they are new.
export function showWords(element: HTMLElement | null, words: string): void {
  if (element && element.textContent !== words) element.textContent = words;
}
// Calls `draw` for every frame, always the one of the latest render, so it sees the latest state.
export function useEachFrame(draw: () => void): void {
  const latest = useRef(draw);
  useLayoutEffect(() => { latest.current = draw; });
  useEffect(() => {
    let request = 0;
    const step = () => {
      request = requestAnimationFrame(step); // first: a drawing that fails once must not be the last
      latest.current();
    };
    request = requestAnimationFrame(step);
    return () => cancelAnimationFrame(request);
  }, []);
}
