// The menus that switch between the scenes, the clips and the stored runs of one clip.
import {
  CLIPS, SCENES, clipWithFrames, hasChosenTitle, isInMenu, isSceneOfClip, isWholeMoveScene, titleOfScene,
} from './clips.js';
import { byId, element } from './page_parts.js';
import type { RunSummary, SceneDates, StoredList } from './run_events.js';
import { addressOfOther } from './settings.js';

// Returns the name of the same scene in the common format, where the server has it, else the name.
export function newestNameOf(sceneName: string, scenes: SceneDates): string {
  const inCommonFormat = `k3d-${sceneName}`;
  return inCommonFormat in scenes ? inCommonFormat : sceneName;
}

// Returns the choices of the first menu: every clip, its whole moves before its stored run; then the
// single kicks in the common format; then the older scene files that have no newer version.
function clipChoices(scenes: SceneDates): HTMLElement[] {
  const option = (value: string, textContent: string) => element('option', { value, textContent });
  const sceneOption = (name: string) => option(`scene=${name}`, titleOfScene(name) ?? '');
  const inCommonFormat = Object.keys(scenes).filter(titleOfScene).filter(isInMenu).sort();
  const singleKicks = CLIPS.map((clip) => `k3d-${clip.scene}`).filter((name) => name in scenes);
  const others = inCommonFormat.filter((name) => !singleKicks.includes(name));
  const ofNoClip = others.filter((name) => !CLIPS.some((clip) => isSceneOfClip(name, clip)));
  const older = SCENES.filter(({ name }) => name in scenes && newestNameOf(name, scenes) === name);
  const groups = {
    Clips: [
      ...CLIPS.flatMap((clip) => [
        ...others.filter((name) => isSceneOfClip(name, clip)).map(sceneOption),
        option(`run=${clip.bestRun}`, clip.title),
      ]),
      ...ofNoClip.map(sceneOption),
    ],
    'The same kicks, from scene files': singleKicks.map(sceneOption),
    'Older scene files': older.map((scene) => option(`scene=${scene.name}`, scene.title)),
  };
  return Object.entries(groups)
    .filter(([, options]) => options.length)
    .map(([label, options]) => element('optgroup', { label }, ...options));
}

// Returns the choices of the second menu: the stored runs of one clip.
function runChoices(runs: readonly RunSummary[]): HTMLElement[] {
  return runs.map((summary) => element('option', {
    value: `run=${summary.name}`,
    textContent: `${summary.name} (3D ${summary.motion_verdict}, `
      + `ball ${summary.ball_verdict ?? 'not looked for'})`,
  }));
}

// Returns the title a scene file gives itself, from its first bytes, or null.
async function titleInFile(name: string): Promise<string | null> {
  const FIRST_BYTES = 1000; // the title is among the first fields
  const headers = { Range: `bytes=0-${FIRST_BYTES}` };
  const answer = await fetch(`/scenes/${encodeURIComponent(name)}.json`, { headers });
  if (!answer.ok) return null;
  const title = (await answer.text()).match(/"title":\s*("(?:[^"\\]|\\.)*")/)?.[1];
  return title ? JSON.parse(title) : null;
}

// Gives the whole moves in the menu their files' own titles, but for those with a chosen one.
async function useOwnTitles(options: readonly HTMLOptionElement[]): Promise<void> {
  for (const option of options) {
    const name = option.value.replace(/^scene=/, '');
    if (isWholeMoveScene(name) && !hasChosenTitle(name)) {
      option.textContent = await titleInFile(name) ?? option.textContent;
    }
  }
}

// Opens another run or scene: the page's address says which, so a link always works.
function openChoiceOf(menu: HTMLSelectElement): void {
  const [kind, name] = menu.value.split('=');
  location.search = addressOfOther({ [kind]: name });
}

// Has the menu call the scene on the page by the title its file gives it.
export function useTitleInMenu(title: string): void {
  const [option] = byId('clip-menu').selectedOptions;
  if (option) option.textContent = title;
}

// The name of what is on the page: of a run or of a scene.
type Chosen = { readonly run: string; readonly scene?: undefined }
  | { readonly scene: string; readonly run?: undefined };

// Fills both menus from the server's list.
export function showMenus(chosen: Chosen, { runs, scenes }: StoredList): void {
  const clipMenu = byId('clip-menu');
  const runMenu = byId('run-menu');
  clipMenu.replaceChildren(...clipChoices(scenes));
  useOwnTitles([...clipMenu.options]);
  clipMenu.onchange = () => openChoiceOf(clipMenu);
  runMenu.onchange = () => openChoiceOf(runMenu);
  runMenu.hidden = Boolean(chosen.scene);
  if (chosen.scene) {
    clipMenu.value = `scene=${chosen.scene}`;
    if (clipMenu.selectedIndex < 0) { // it is not offered, but it is what is on the page
      const textContent = titleOfScene(chosen.scene) ?? chosen.scene;
      clipMenu.append(element('option', { value: `scene=${chosen.scene}`, textContent, selected: true }));
    }
    return;
  }
  const summary = runs.find((candidate) => candidate.name === chosen.run);
  const clip = clipWithFrames(summary?.frames);
  clipMenu.value = clip ? `run=${clip.bestRun}` : '';
  runMenu.replaceChildren(...runChoices(runs.filter((other) => other.frames === summary?.frames)));
  runMenu.value = `run=${chosen.run}`;
}
