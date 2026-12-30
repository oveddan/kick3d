// Which frame of a video is on the screen.
const FRAME_ROUNDING = 0.01; // of a frame, against rounding in the browser's seconds

// The frame on screen, and how many were put up so far.
export interface ShownFrame {
  readonly number: number;
  readonly count: number;
}

// Returns the shown frame of a video, which is kept up to date.
export function watchShownFrame(video: HTMLVideoElement, framesPerSecond: number): ShownFrame {
  const shown = { number: -1, count: 0 };
  const note: VideoFrameRequestCallback = (_, picture) => {
    shown.number = Math.round(picture.mediaTime * framesPerSecond);
    shown.count += 1;
    video.requestVideoFrameCallback(note);
  };
  video.requestVideoFrameCallback?.(note);
  video.addEventListener('seeked', () => {
    shown.number = Math.floor(video.currentTime * framesPerSecond + FRAME_ROUNDING);
  });
  return shown;
}
