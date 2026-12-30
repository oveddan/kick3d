// What the menu at the top offers: a few good examples, written down here, and whatever is on the page.

// A scene the menu offers. Its file is in the common format (scene_file.ts).
export interface Example {
  readonly scene: string; // the name of its file
  readonly title: string;
}

// To change the menu, change this list and the one in app/scene_format/make_examples.py, which makes the files.
// It is shown in this order, and the page opens the first one.
export const EXAMPLES: readonly Example[] = [
  { scene: 'example-pulisic-bicycle-kick', title: 'Pulisic: bicycle kick' },
  { scene: 'example-seriea-pass-and-shot', title: 'Serie A: long pass and low shot' },
  { scene: 'example-yamal-off-the-post', title: 'Lamine Yamal: shot in off the post' },
  { scene: 'example-bellingham-bicycle-kick', title: 'Bellingham: bicycle kick' },
];

// What is on the page: a stored scene or a stored run, by its name.
export type Chosen = { readonly run: string; readonly scene?: undefined }
  | { readonly scene: string; readonly run?: undefined };

// Returns what the page opens: the scene its address asks for, else the run, else the first example
// the server has. A name that was not asked for is ''.
export function whatToOpen(
  asked: { readonly scene: string; readonly run: string },
  examples: readonly Example[],
  scenesOnServer: readonly string[],
): Chosen {
  if (asked.scene) return { scene: asked.scene };
  if (asked.run) return { run: asked.run };
  const example = examples.find(({ scene }) => scenesOnServer.includes(scene));
  if (!example) throw new Error('The server has none of the examples. Name a scene or a run in the address');
  return { scene: example.scene };
}

// One line of the menu. Its value is what the page's address says to open it: scene=NAME or run=NAME.
export interface MenuChoice {
  readonly value: string;
  readonly title: string;
}

// Returns the lines of the menu: the examples whose files the server has, then what is on the page where
// it is none of them.
export function clipChoices(
  examples: readonly Example[], scenesOnServer: readonly string[], onPage: MenuChoice,
): MenuChoice[] {
  const offered = examples
    .filter(({ scene }) => scenesOnServer.includes(scene))
    .map(({ scene, title }) => ({ value: `scene=${scene}`, title }));
  return offered.some(({ value }) => value === onPage.value) ? offered : [...offered, onPage];
}
