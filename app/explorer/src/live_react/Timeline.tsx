// The slider under a 3D view: play and pause, the moments that have a name, and how fast it plays.
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { besideContact } from '../live/wording.js';
import type { Player } from './playback.js';
import { jumpTo } from './playback.js';
import { showWords, useEachFrame } from './use_each_frame.js';

export interface TimelineMark { readonly time: number; readonly name: string; readonly isMinor?: boolean } // minor: only a tick where there is no room
interface TimelineProps {
  readonly span: readonly [from: number, to: number];
  readonly marks: readonly TimelineMark[];
  readonly slowerAt?: (time: number) => number; // where it is played slower still
  readonly player: Player;
  readonly speeds: readonly number[]; // times slower than life
}
export function Timeline({ span: [from, to], marks, slowerAt, player, speeds }: TimelineProps) {
  const slider = useRef<HTMLInputElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const when = useRef<HTMLSpanElement>(null);
  const slow = useRef<HTMLElement>(null);
  const labels = useRef<HTMLDivElement>(null);
  const partOf = (time: number) => (to > from ? (time - from) / (to - from) : 0); // of one moment only: at the start
  const placeOn = (time: number) => `calc(var(--knob) / 2 + (100% - var(--knob)) * ${partOf(time)})`; // the slider's knob stops half its width from the ends
  useLayoutEffect(() => {
    const element = labels.current;
    if (!element) return undefined;
    const sizes = new ResizeObserver(() => stackLabels(element));
    sizes.observe(element);
    stackLabels(element);
    return () => sizes.disconnect();
  }, [marks, from, to]);
  useEachFrame(() => {
    const time = player.time ?? from;
    if (slider.current && !player.isHeld) slider.current.value = String(partOf(time));
    showWords(button.current, player.plays ? '\u275a\u275a' : '\u25b6');
    showWords(when.current, `${time < 0 ? '\u2212' : '+'}${Math.abs(time).toFixed(2)} s`);
    showWords(slow.current, (slowerAt?.(time) ?? 1) > 1 ? 'Slow motion' : '');
  });
  const hold = useHold(player);
  return (
    <div id="seqbar">
      <button type="button" id="playseq" ref={button} aria-label="Play or pause" onClick={() => { player.plays = !player.plays; }} />
      <div id="seqwhere">
        <div id="labels" ref={labels}>
          {marks.map(({ time, name, isMinor }) => (
            <button key={`${name} ${time}`} type="button" title={besideContact(time)} data-minor={isMinor ? '' : undefined} style={{ left: placeOn(time) }} onClick={() => jumpTo(player, time)}>
              <b>{name}</b>
            </button>
          ))}
        </div>
        <input
          type="range" id="scrub" ref={slider} min="0" max="1" step="any" defaultValue="0" aria-label="Moment"
          onPointerDown={hold} onChange={({ target }) => jumpTo(player, from + Number(target.value) * (to - from))}
        />
      </div>
      <SpeedChoice player={player} speeds={speeds} />
      <span id="when"><span ref={when} /><small ref={slow} /></span>
    </div>
  );
}

// How fast it plays. The clock itself is outside React, so the button that is pressed is remembered here.
function SpeedChoice({ player, speeds }: Pick<TimelineProps, 'player' | 'speeds'>) {
  const [slower, setSlower] = useState(player.slower);
  return (
    <div id="speeds" role="group" aria-label="Speed">
      {speeds.map((choice) => (
        <button key={choice} type="button" aria-pressed={choice === slower} onClick={() => { player.slower = choice; setSlower(choice); }}>{choice > 1 ? `1/${choice}` : `${1 / choice}\u00d7`}</button>
      ))}
    </div>
  );
}

// Returns what holds the clock while the slider is dragged. It lets go wherever the pointer is let go, and when the slider goes away.
function useHold(player: Player): () => void {
  const letGo = useRef<(() => void) | null>(null);
  useEffect(() => () => letGo.current?.(), [player]);
  return () => {
    letGo.current?.();
    const listeners = new AbortController();
    const release = () => { player.isHeld = false; listeners.abort(); };
    letGo.current = release;
    player.isHeld = true;
    for (const name of ['pointerup', 'pointercancel', 'blur']) addEventListener(name, release, { signal: listeners.signal });
  };
}

// Puts each label in the lowest row where it covers no other label and no other's line, and keeps it inside the
// slider. The ones that matter choose first; a minor one that finds no room in the lowest row is left as a tick.
function stackLabels(element: HTMLElement): void {
  const rows: { readonly start: number; readonly end: number }[][] = [[]];
  const labels = [...element.querySelectorAll('button')].sort((first, second) => Number(isMinorLabel(first)) - Number(isMinorLabel(second)) || first.offsetLeft - second.offsetLeft);
  const lines = labels.filter((label) => !isMinorLabel(label)).map((label) => label.offsetLeft);
  for (const label of labels) {
    label.classList.remove('tick');
    const width = label.offsetWidth;
    const ideal = Math.max(0, Math.min(element.offsetWidth - width, label.offsetLeft - width / 2));
    const inTheWay = rows[0]?.find((other) => ideal < other.end + 4 && other.end + 4 - ideal < MOST_SHOVE); // a little to the right is better than a row up
    const start = inTheWay ? inTheWay.end + 4 : ideal;
    const end = start + width;
    const coversLine = lines.some((line) => line !== label.offsetLeft && line > start - 4 && line < end + 4);
    const isFree = (taken: (typeof rows)[number], row: number) => !(row === 0 && coversLine) && taken.every((other) => end + 4 <= other.start || start >= other.end + 4);
    const free = rows.findIndex(isFree);
    if (isMinorLabel(label) && free !== 0) { label.classList.add('tick'); continue; }
    const row = free < 0 ? rows.length : free;
    (rows[row] ??= []).push({ start, end });
    label.style.setProperty('--shift', `${start - label.offsetLeft}px`);
    label.style.setProperty('--row', String(row));
  }
  element.style.setProperty('--rows', String(rows.length));
}
const MOST_SHOVE = 16; // CSS pixels
const isMinorLabel = (label: HTMLElement) => label.dataset.minor !== undefined;
