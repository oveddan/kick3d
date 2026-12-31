// Which part of an angle's footage is played. Where its cameras are known is a different question, which
// isCameraKnownAt in scene_model.ts answers: footage goes on after the last known camera.
import { frameOfTime, timeOfFrame } from './scene_model.js';
import type { Angle, FrameRange, Span } from './scene_model.js';

// Returns the footage of an angle in seconds from contact.
export function footageSpan(angle: Angle, framesPerSecond: number): Span {
  return {
    start: timeOfFrame(angle, angle.footage.first, framesPerSecond),
    end: timeOfFrame(angle, angle.footage.last, framesPerSecond),
  };
}

// Whether a picture of the video belongs to an angle.
export function isInFootage({ footage }: Angle, frame: number): boolean {
  return frame >= footage.first && frame <= footage.last;
}

// Returns the picture of an angle's footage that is nearest to a frame.
export function nearestInFootage({ footage }: Angle, frame: number): number {
  return Math.min(footage.last, Math.max(footage.first, frame));
}

// Returns what is played of an angle, over and over: its footage within the part of the timeline that
// is asked for. It ends one picture early, so that nothing of the next shot is seen.
export function playedSpan(angle: Angle, wanted: Span, framesPerSecond: number): Span {
  const footage = footageSpan(angle, framesPerSecond);
  return {
    start: Math.max(wanted.start, footage.start),
    end: Math.min(wanted.end, footage.end - secondsOfPicture(angle, framesPerSecond)),
  };
}

// Whether a time is inside what is played of an angle. The first picture may be a little early.
export function isPlayedAt(
  angle: Angle, time: number, wanted: Span, framesPerSecond: number,
): boolean {
  const { start, end } = playedSpan(angle, wanted, framesPerSecond);
  return time >= start - secondsOfPicture(angle, framesPerSecond) && time < end;
}

// Returns the footage of an angle whose cuts are not known: as much as the timeline asks for and the
// video has. It may run on into the next shot.
export function footageFromTimeline(
  clock: Pick<Angle, 'contactFrame' | 'replaySpeed'>,
  timeline: Span,
  { framesPerSecond, frameCount }: { framesPerSecond: number; frameCount: number },
): FrameRange {
  return {
    first: Math.max(0, Math.floor(frameOfTime(clock, timeline.start, framesPerSecond))),
    last: Math.min(frameCount - 1, Math.ceil(frameOfTime(clock, timeline.end, framesPerSecond))),
  };
}

// Returns how many seconds of the kick one picture of an angle lasts.
function secondsOfPicture(angle: Angle, framesPerSecond: number): number {
  return angle.replaySpeed / framesPerSecond;
}
