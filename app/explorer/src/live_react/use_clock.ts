// The time on the page's own clock, for the parts that count seconds.
import { useEffect, useState } from 'react';
import { nowSeconds } from './page_kit.js';

// Returns the time now, and draws the component again ten times a second while `isRunning`.
export function useSecondsNow(isRunning = true): number {
  const [now, setNow] = useState(nowSeconds);
  useEffect(() => {
    if (!isRunning) return undefined;
    const timer = setInterval(() => setNow(nowSeconds()), 100);
    return () => clearInterval(timer);
  }, [isRunning]);
  return Math.max(now, nowSeconds() - 0.1);
}
