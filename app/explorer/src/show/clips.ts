// The clips the page knows, and which stored run of each it opens first.

// `frames` is the number of frames of the video. A stored run does not name its video, but it does
// say how many frames it read, and no two clips have the same number.
// `bestRun` was chosen by the runs' own verdicts, in this order: the ball's speed may be shown, the
// body at contact is good, the kicking foot is seen all through the swing. The menu has the others.
// `scene` is the clip's name in the names of the files in the common format, k3d-NAME.json, and
// `otherScene` a second name some of them use.
export interface Clip {
  readonly title: string;
  readonly frames: number;
  readonly scene: string;
  readonly otherScene?: string;
  readonly bestRun: string;
  readonly video: string; // its address on the server
}

export const CLIPS: readonly Clip[] = [
  {
    title: 'Pulisic, bicycle kick', frames: 5310, scene: 'pulisic',
    bestRun: 'run4-pulisic', video: '/video/pulisic-bicycle-kick.mp4',
  },
  {
    title: 'Ronaldo, bicycle kick', frames: 3699, scene: 'ronaldo',
    bestRun: 'run3-ronaldo', video: '/video/Nt8198a0acA/source.f616.mp4',
  },
  {
    title: 'Lamine Yamal', frames: 6244, scene: 'yamal',
    bestRun: 'yamal-ours', video: '/video/7fq5-PfVlCg/source.f299.mp4',
  },
  {
    title: 'Serie A shot', frames: 7519, scene: 'seriea',
    bestRun: 'run7-seriea', video: '/video/4ow3pfN9g88/source.mp4',
  },
  {
    title: 'Bellingham, bicycle kick', frames: 4743, scene: 'bellingham',
    bestRun: 'run4-bellingham', video: '/video/yfbTTmvIGG0/source.mp4',
  },
  {
    title: 'De Bruyne', frames: 1355, scene: 'debruyne',
    bestRun: 'run7-debruyne', video: '/video/RNVDMLhgVbk/source.f137.mp4',
  },
  {
    title: 'Modric clip', frames: 7754, scene: 'nqh0yhggxbq', otherScene: 'modric',
    bestRun: 'nQh0yHggxbQ', video: '/video/nQh0yHggxbQ/source.mp4',
  },
  {
    title: 'Vinícius', frames: 3687, scene: 'vinicius',
    bestRun: 'run7-vinicius', video: '/video/PfofPAS4M2I/source.mp4',
  },
];

// The scene files older than the common format, and the clip each was made from.
interface OldSceneEntry {
  readonly name: string;
  readonly title: string;
  readonly clipFrames: number;
  readonly framesPerSecond: number;
}

export const SCENES: readonly [OldSceneEntry, ...OldSceneEntry[]] = [
  { name: 'seriea-pass-all', title: 'Serie A, all players', clipFrames: 7519, framesPerSecond: 50 },
  { name: 'seriea-pass-long', title: 'Serie A, passer and scorer', clipFrames: 7519, framesPerSecond: 50 },
];

// Returns the clip whose video has this many frames, or undefined.
export function clipWithFrames(frames: number | undefined): Clip | undefined {
  return CLIPS.find((clip) => clip.frames === frames);
}

const SCENE_FILE = /^k3d-([a-z0-9]+)(?:-(.+))?$/;

// Whether a scene in the common format was made from this clip.
export function isSceneOfClip(name: string, clip: Clip): boolean {
  const clipName = name.match(SCENE_FILE)?.[1];
  return clipName !== undefined && [clip.scene, clip.otherScene].includes(clipName);
}

// Returns the name of the scene that holds only the kick of a clip, for a scene of its whole move; or
// undefined.
export function kickSceneOf(name: string, names: readonly string[]): string | undefined {
  const clip = CLIPS.find((candidate) => isSceneOfClip(name, candidate));
  const kickName = clip && `k3d-${clip.scene}`;
  return names.find((other) => other === kickName && other !== name);
}

// Scenes the menu leaves out: trials beside the real one. They still open by their address.
const NOT_IN_MENU = ['k3d-seriea-pass-all-legs'];

// Whether a scene is offered in the menu.
export const isInMenu = (name: string): boolean => !NOT_IN_MENU.includes(name);

// Titles for the menu that say more than the file's own.
const CHOSEN_TITLES: Readonly<Partial<Record<string, string>>> = {
  'k3d-seriea-pass-all': 'Serie A: Pavlovic to Pulisic, all players',
};

// Whether the menu has a title of its own for a scene.
export const hasChosenTitle = (name: string): boolean => name in CHOSEN_TITLES;

// Whether a scene is a whole move with all its players, by its name.
export function isWholeMoveScene(name: string): boolean {
  return Boolean(name.match(SCENE_FILE)?.[2]?.split('-').includes('all'));
}

// Returns the title of a scene in the common format from its name, or null for any other name. A clip
// that is not in the list above keeps its own name, so a new scene needs no change here.
export function titleOfScene(name: string): string | null {
  const [, clipName, rest] = name.match(SCENE_FILE) ?? [];
  if (!clipName) return null;
  const chosen = CHOSEN_TITLES[name];
  if (chosen !== undefined) return chosen;
  const title = CLIPS.find((clip) => isSceneOfClip(name, clip))?.title ?? clipName;
  return isWholeMoveScene(name) ? `${title}, all players` : [title, rest].filter(Boolean).join(', ');
}
