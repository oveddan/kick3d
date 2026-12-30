// The sound switch. It is remembered for each clip, since some clips' sound is out of step.
import { byId, markPressed } from './page_parts.js';
import type { ReplayClock } from './replay_clock.js';
import { changeSetting, setting } from './settings.js';

const OFF = 'off';
const memoryKey = (videoAddress: string) => `kick3d sound ${videoAddress}`;

// Returns the address of the copy of a video that has sound: the same pictures plus the sound.
const soundFileOf = (videoAddress: string) => videoAddress.replace(/\.mp4$/, '.sound.mp4');

// Whether the server has the copy of this video that has sound.
async function hasSoundFile(videoAddress: string): Promise<boolean> {
  return (await fetch(soundFileOf(videoAddress), { method: 'HEAD' })).ok;
}

// Shows on the button whether the sound is on.
function showSound(button: HTMLButtonElement, isOn: boolean): void {
  button.textContent = isOn ? 'Sound on' : 'Sound off';
  markPressed(button, isOn);
}

// Gives the clock the clip's sound, and ties the switch to it. It is on unless the address says off or
// it was turned off for this clip before; nothing is heard before the first click on play.
export async function setUpSound(videoAddress: string, clock: ReplayClock): Promise<void> {
  const button = byId('switch-sound');
  if (!await hasSoundFile(videoAddress)) {
    button.textContent = 'No sound in this file';
    button.disabled = true;
    return;
  }
  clock.sound.src = soundFileOf(videoAddress);
  const remembered = localStorage.getItem(memoryKey(videoAddress));
  let isOn = (setting('sound') || remembered) !== OFF;
  const apply = () => {
    showSound(button, isOn);
    changeSetting('sound', isOn ? 'on' : OFF);
    clock.setSound(isOn);
  };
  button.onclick = () => {
    isOn = !isOn;
    if (isOn) localStorage.removeItem(memoryKey(videoAddress));
    else localStorage.setItem(memoryKey(videoAddress), OFF);
    apply();
  };
  apply();
}
