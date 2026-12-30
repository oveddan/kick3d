// Whether the text inside the picture is drawn: the speeds, the distance, the players' and the cameras' names.

// In the 3D only where the viewer asks for it; on a video the switch changes nothing.
export function areLabelsShown({ isOnVideo, showsLabels }: {
  readonly isOnVideo: boolean; readonly showsLabels: boolean;
}): boolean {
  return isOnVideo || showsLabels;
}
