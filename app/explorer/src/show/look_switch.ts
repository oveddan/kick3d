// The switch between the page's two looks, and what the new one keeps folded away: the switches that
// are rarely used, behind "More", and the prose behind "About these numbers".
import { placeOfWayBack } from './numbers_shown.js';
import { byId, element, markPressed } from './page_parts.js';
import { addressWith, isOn } from './settings.js';
import { isClassic } from './theme.js';
import { entriesOf } from './type_helpers.js';

// With room for it, the switches behind "More" say what they are.
const FULL_NAMES = {
  names: 'Player names', face: 'Faces', smooth: 'Smooth poses', repair: 'Repair poses', show_weak: 'Weak joints',
  unseen: 'Fade unseen',
  lines: 'Pitch lines', footprint: 'Camera’s view', blend: 'Blend pictures',
};

// Makes a button open and close a panel; a click anywhere else closes it.
function makeFold(button: HTMLElement, panel: HTMLElement): void {
  const open = (isOpen: boolean) => button.setAttribute('aria-expanded', String(isOpen));
  button.onclick = () => open(button.getAttribute('aria-expanded') !== 'true');
  addEventListener('pointerdown', (event) => {
    const place = event.target instanceof Node ? event.target : null;
    if (!button.contains(place) && !panel.contains(place)) open(false);
  });
  addEventListener('keydown', (event) => {
    if (event.key === 'Escape') open(false);
  });
}

// Returns the switch for the angles without a camera. The page is built round its angles: it opens anew.
function noCameraSwitch(): HTMLElement {
  const button = element('button', {
    type: 'button', textContent: 'Without camera', title: 'Also the replay angles without a solved camera',
    onclick: () => { location.search = addressWith({ no_camera: isOn('no_camera') ? 'off' : 'on' }); },
  });
  markPressed(button, isOn('no_camera'));
  return button;
}

// Fills the panel behind "More", what is used most at the top.
function fillMore(styleButton: HTMLElement): void {
  const panel = byId('more-switches');
  for (const [name, text] of entriesOf(FULL_NAMES)) byId(`switch-${name}`).textContent = text;
  panel.prepend(byId('switch-sound'), byId('switch-close'));
  panel.append(noCameraSwitch());
  const runs = element('label', { className: 'wide' }, 'Stored run', byId('run-menu'));
  panel.append(byId('shots-shown'), runs, styleButton);
  byId('shots-shown').className = 'wide';
}

// Shows the panel with the numbers or hides it. The way back to the whole move never hides with it.
export function showPanel(isShown: boolean): void {
  byId('panel').hidden = !isShown;
  byId(placeOfWayBack(isShown)).after(byId('story-back'));
}

// Puts the page in the look the address asks for. The other one is a click, and a new page, away: the
// pictures on the canvas are drawn differently too.
export function setUpLook(): void {
  document.body.classList.toggle('new-look', !isClassic);
  const button = byId('style-switch');
  button.textContent = isClassic ? 'New look' : 'Classic look';
  button.onclick = () => { location.search = addressWith({ style: isClassic ? 'new' : 'classic' }); };
  if (isClassic) return;
  fillMore(button);
  makeFold(byId('more'), byId('more-switches'));
  makeFold(byId('about'), byId('notes'));
  byId('track').before(byId('story-head')); // the chart is the timeline, and its legend is in this row
  byId('stored').after(byId('display-note')); // off the picture, beside how the scene was made
}
