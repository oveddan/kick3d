// Where the run saw the ball in the pictures it took the joints from. The reducer in ../live keeps the joints and not
// this field, so it is read from the stored copy of the same run. Without it the ball is not marked there.
import type { Pixel } from '../show/space.js';

export interface BallSighting { readonly centre: Pixel; readonly radius: number }
export type BallSightings = ReadonlyMap<number, BallSighting>; // by shot

const LONGEST_WAIT = 8000; // milliseconds

function sightingIn(line: string): readonly [shot: number, sighting: BallSighting] | null {
  if (!line.includes('"ball_in_picture"')) return null;
  // a cast: the file is the server's own, and every field is looked at before it is used
  const event = JSON.parse(line) as { step?: string; shot?: number; ball_in_picture?: { centre?: Pixel; radius?: number; fits?: boolean } | null };
  const ball = event.ball_in_picture;
  return event.step === 'joints' && event.shot !== undefined && ball?.centre && ball.fits !== false ? [event.shot, { centre: ball.centre, radius: ball.radius ?? 8 }] : null;
}
const sightingsIn = (lines: readonly string[]): BallSightings => new Map(lines.map(sightingIn).filter((found) => found !== null));

export async function fetchBallSightings(runName: string): Promise<BallSightings> {
  try {
    const answer = await fetch(`stored/${encodeURIComponent(runName)}.jsonl`);
    // the last line of a run that is being written can be half there
    return answer.ok ? sightingsIn((await answer.text()).split('\n').slice(0, -1)) : await fromEvents(runName);
  } catch { return new Map(); }
}
// A stored run that was opened on another view has a name of its own here, with no file under it: its events are sent
// again instead. All of them are there at once, and the last is "end"; the server may keep the line open after it.
async function fromEvents(runName: string): Promise<BallSightings> {
  const stop = new AbortController();
  const answer = await fetch(`api/events?run=${encodeURIComponent(runName)}`, { signal: stop.signal });
  if (!answer.ok || !answer.body) return new Map();
  const timer = setTimeout(() => stop.abort(), LONGEST_WAIT);
  let text = '';
  try {
    for (const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader(); ;) {
      const { done, value } = await reader.read();
      text += value ?? '';
      if (done || /"step": ?"end"/.test(text.slice(-(value?.length ?? 0) - 20))) break;
    }
  } catch { /* the wait is over: what has come is used */ }
  clearTimeout(timer);
  stop.abort();
  return sightingsIn(text.split('\n').slice(0, -1).map((line) => line.replace(/^data: /, '')));
}
