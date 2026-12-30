// The colours of the scene: paper, ink and grass, after the project's first page. Each means one thing all the way through.
export const COLOURS = {
  background: '#f0ece1', ink: '#17203a', grass: '#6d8958', grassGrid: '#829c6e', farGrass: '#a3b291', pitchLine: '#fbf9f2',
  foundLine: '#ff5a2e', // pitch lines seen through a solved camera
  joints: '#ffd23a', // found in a picture
  body: '#1d2b4f', kickingLeg: '#e0431f', otherLeg: '#7b4bc4', // in 3D
  sight: '#e0431f', // the line of sight that is looked at first
  otherSight: '#7b4bc4',
  mark: '#ffd23a', // on a picture of the video: the ball, and what has just arrived
  ball: '#ffffff', roughBall: '#fff3d6', path: '#ffd23a', footPath: '#ffb08f',
  frustum: '#17203a', leftOut: '#8e98a8',
  passer: '#1f55c4', goalkeeper: '#7b4bc4',
} as const;
