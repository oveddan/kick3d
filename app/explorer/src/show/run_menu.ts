// The menus that switch between the scenes, the clips and the stored runs of one clip.
import { EXAMPLES, clipChoices } from './clip_menu.js';
import type { Chosen, MenuChoice } from './clip_menu.js';
import { clipWithFrames, titleOfScene } from './clips.js';
import { byId, element } from './page_parts.js';
import type { RunSummary, SceneDates, StoredList } from './run_events.js';
import { addressOfOther } from './settings.js';

// Returns the name of the same scene in the common format, where the server has it, else the name.
export function newestNameOf(sceneName: string, scenes: SceneDates): string {
  const inCommonFormat = `k3d-${sceneName}`;
  return inCommonFormat in scenes ? inCommonFormat : sceneName;
}

// Returns the choices of the second menu: the stored runs of one clip.
function runChoices(runs: readonly RunSummary[]): HTMLElement[] {
  return runs.map((summary) => element('option', {
    value: `run=${summary.name}`,
    textContent: `${summary.name} (3D ${summary.motion_verdict}, `
      + `ball ${summary.ball_verdict ?? 'not looked for'})`,
  }));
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

// Returns the line of the first menu for what is on the page.
function choiceOnPage(chosen: Chosen, runs: readonly RunSummary[]): MenuChoice {
  if (chosen.scene !== undefined) {
    return { value: `scene=${chosen.scene}`, title: titleOfScene(chosen.scene) ?? chosen.scene };
  }
  const frames = runs.find(({ name }) => name === chosen.run)?.frames;
  return { value: `run=${chosen.run}`, title: clipWithFrames(frames)?.title ?? chosen.run };
}

// Fills the first menu.
function showClipMenu(onPage: MenuChoice, scenes: SceneDates): void {
  const menu = byId('clip-menu');
  menu.replaceChildren(...clipChoices(EXAMPLES, Object.keys(scenes), onPage).map(({ value, title }) => (
    element('option', { value, textContent: title })
  )));
  menu.value = onPage.value;
  menu.onchange = () => openChoiceOf(menu);
}

// Fills the second menu, the stored runs of the clip on the page. A scene has none.
function showRunMenu(chosen: Chosen, runs: readonly RunSummary[]): void {
  const menu = byId('run-menu');
  menu.hidden = chosen.run === undefined;
  if (chosen.run === undefined) return;
  const frames = runs.find(({ name }) => name === chosen.run)?.frames;
  menu.replaceChildren(...runChoices(runs.filter((other) => other.frames === frames)));
  menu.value = `run=${chosen.run}`;
  menu.onchange = () => openChoiceOf(menu);
}

// Fills both menus from the server's list.
export function showMenus(chosen: Chosen, { runs, scenes }: StoredList): void {
  showClipMenu(choiceOnPage(chosen, runs), scenes);
  showRunMenu(chosen, runs);
}
