// The page of a comparison: several bodies of one man, drawn as they are stored. It opens on them from
// above, with their names, and with its panel, which has large captions where other scenes have speeds.
import { byId, element } from './page_parts.js';
import { useTitleInMenu } from './run_menu.js';
import type { Comparison } from './scene_model.js';
import { useOwnDefaults } from './settings.js';

export const DEFAULTS_OF_COMPARISON = {
  view: '3d', look: 'above', labels: 'on', numbers: 'on', names: 'on', smooth: 'off', repair: 'off',
};

// Sets the page up for a comparison. To be called before anything asks for a setting of the 3D.
export function setUpComparison({ figures, lines }: Comparison, title: string): void {
  useOwnDefaults(DEFAULTS_OF_COMPARISON);
  document.body.classList.add('comparison');
  useTitleInMenu(title);
  byId('speeds').replaceChildren(...figures.map(({ value, label }) => element(
    'figure', {},
    element('b', { textContent: value }), element('figcaption', { textContent: label }),
  )));
  const sentences = lines.map((textContent) => element('p', { textContent }));
  document.body.append(element('section', { id: 'captions' }, ...sentences));
}
