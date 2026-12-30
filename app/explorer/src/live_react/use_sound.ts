// The clip's sound. The clips that the pipeline reads are silent; beside some of them the server has a copy with the same pictures
// and the sound. The page's pictures always stay silent: one sound element, made once the speaker is turned on, goes along
// with whatever is on the stage, so turning it on or off never touches the picture, and there are never two sounds.
import { useEffect, useRef } from 'react';
import type { Excerpt } from '../live/footage.js';
import { playedPart } from '../live/footage.js';
import type { Run } from '../live/run_model.js';
import type { Dispatch } from '../live/page_state.js';
import type { Stage } from '../live/stage_choice.js';
import { between } from '../live/pitch_3d.js';
import type { Player } from './playback.js';
import { useEachFrame } from './use_each_frame.js';

// The end of the name of a copy with sound: the scene page has the same rule (show/sound_switch.ts).
const SOUND_ENDING = '.sound.mp4';
export const isSoundFile = (name: string) => name.endsWith(SOUND_ENDING);

// Asks the server once for each video whether it has the copy with sound. Nothing of it is loaded yet.
export function useSoundFile(videoAddress: string | null, dispatch: Dispatch): void {
  useEffect(() => {
    if (!videoAddress?.endsWith('.mp4')) return undefined;
    if (isSoundFile(videoAddress)) { dispatch({ type: 'sound found', address: videoAddress }); return undefined; }
    const asked = new AbortController();
    const address = videoAddress.replace(/\.mp4$/, SOUND_ENDING);
    fetch(address, { method: 'HEAD', signal: asked.signal }).then(({ ok }) => {
      if (ok && !asked.signal.aborted) dispatch({ type: 'sound found', address });
    }).catch(() => undefined); // it then plays without sound
    return () => asked.abort();
  }, [videoAddress, dispatch]);
}

// What the stage plays at this moment, in seconds of the clip.
export interface SoundMoment { readonly second: number; readonly isPlaying: boolean; readonly part: Excerpt } // part: only this is heard
export const momentOfVideo = (video: HTMLVideoElement, part: Excerpt): SoundMoment => ({ second: video.currentTime, isPlaying: !video.paused && !video.seeking, part });
// A 3D view's clock counts seconds from the kick. Slowed down or sped up there is no sound.
export function momentOfClock(run: Run, player: Player, span: readonly [from: number, to: number], kickAt: number): SoundMoment {
  const { from, to } = playedPart(span, run);
  return {
    second: kickAt + (player.time ?? span[0]), isPlaying: player.plays && !player.isHeld && !player.isWaiting && player.slower === 1,
    part: { from: Math.max(0, kickAt + from), to: kickAt + to },
  };
}

const EXACT = 0.03; // seconds: so near it waits while nothing plays
const CLOSE_ENOUGH = 0.15; // so near it starts, and stays; more is set right by a seek, which can be heard
const LARGEST_NUDGE = 0.08; // a smaller drift is made up by playing so much faster or slower, at the same pitch
const FADES = 0.08; // seconds, at both ends of the part

// The one sound of the page, kept with the stage's moment.
class SoundFollower {
  private readonly sound: HTMLAudioElement;
  private seekSince = 0;
  private seekLasts = 0.08; // seconds, as the last one did: a seek aims so far ahead of a stage that plays on meanwhile
  constructor(file: string) {
    this.sound = new Audio(file);
    this.sound.preload = 'auto';
    this.sound.addEventListener('seeked', () => { this.seekLasts = Math.min(0.5, (performance.now() - this.seekSince) / 1000); });
  }
  pause(): void { if (!this.sound.paused) this.sound.pause(); }
  close(): void {
    this.sound.pause();
    this.sound.removeAttribute('src');
    this.sound.load();
  }
  // Before its part it waits at the start of it, so that it comes in at once.
  follow(moment: SoundMoment | null): void {
    const { sound } = this;
    const isHeard = moment !== null && moment.isPlaying && moment.second >= moment.part.from && moment.second < moment.part.to && !document.hidden;
    if (!isHeard) this.pause();
    if (!moment || sound.seeking || sound.readyState < 1) return;
    const { second, part: { from, to } } = moment;
    const wanted = between(from, second, to);
    const drift = wanted - sound.currentTime;
    if (Math.abs(drift) > (isHeard ? CLOSE_ENOUGH : EXACT)) {
      this.seekSince = performance.now();
      sound.currentTime = isHeard ? Math.min(to, wanted + this.seekLasts) : wanted;
    } else if (isHeard) {
      sound.volume = between(0, Math.min((second - from) / FADES, (to - second) / FADES), 1);
      sound.playbackRate = 1 + between(-LARGEST_NUDGE, drift, LARGEST_NUDGE);
      if (sound.paused) sound.play().catch(() => undefined); // paused again before it began
    }
  }
}
// `momentNow` is asked for every frame of the screen; null: nothing on the stage has sound.
export function useStageSound(file: string | null, isOn: boolean, momentNow: () => SoundMoment | null): void {
  const follower = useRef<SoundFollower | null>(null);
  useEffect(() => {
    if (!file || !isOn) return undefined;
    const opened = new SoundFollower(file);
    follower.current = opened;
    const silence = () => { if (document.hidden) opened.pause(); }; // a hidden page draws nothing, so nothing else would stop it
    document.addEventListener('visibilitychange', silence);
    return () => {
      document.removeEventListener('visibilitychange', silence);
      follower.current = null;
      opened.close();
    };
  }, [file, isOn]);
  useEachFrame(() => follower.current?.follow(momentNow()));
}

// Turns the sound on or off. An excerpt that has already ended then plays once more, so that there is something to hear.
export function switchSound(isOn: boolean, stage: Stage, video: HTMLVideoElement | null, dispatch: Dispatch): void {
  dispatch({ type: 'sound', isOn: !isOn });
  if (!isOn && stage.kind === 'video' && video?.paused && video.currentTime >= stage.excerpt.to - 0.05) dispatch({ type: 'play again' });
}
