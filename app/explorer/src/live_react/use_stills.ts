// One picture of every shot, for its card: its middle, then the rough moment of contact, then the exact one.
import { useEffect, useRef, useState } from 'react';
import { videoSize, videoSource } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import { drawingOn } from '../show/page_parts.js';
import { pictureOf } from './canvas_tools.js';
import { FrameReader } from './frame_reader.js';

export type StillOf = 'contact' | 'rough' | 'middle';
export interface Still { readonly frame: number; readonly of: StillOf; readonly picture: HTMLCanvasElement }
export type Stills = ReadonlyMap<number, Still>;
const RANKS: Readonly<Record<StillOf, number>> = { contact: 0, rough: 1, middle: 2 };

// Returns which picture stands for a shot, from what is known of it.
function stillWanted(run: Run, shot: number): { readonly frame: number; readonly of: StillOf } {
  const contact = run.contacts.get(shot)?.frame;
  if (contact != null) return { frame: contact, of: 'contact' };
  const rough = run.roughContacts.get(shot)?.frame;
  if (rough != null && !run.contacts.has(shot)) return { frame: rough, of: 'rough' };
  const [firstFrame, lastFrame] = run.shots[shot] ?? [0, 0];
  return { frame: (firstFrame + lastFrame) >> 1, of: 'middle' };
}
function copyOfFrame(reader: HTMLVideoElement, of: StillOf, [videoWidth, videoHeight]: readonly [number, number]): HTMLCanvasElement {
  const width = Math.min(videoWidth, of === 'contact' ? 1920 : 960); // a contact picture is shown enlarged
  const picture = pictureOf(width, width * videoHeight / videoWidth);
  drawingOn(picture).drawImage(reader, 0, 0, picture.width, picture.height);
  return picture;
}

export function useStills(run: Run): Stills {
  const [stills, setStills] = useState<Stills>(new Map());
  const source = videoSource(run);
  const fps = run.video?.fps ?? 0;
  const reader = useRef<FrameReader | null>(null);
  const askedFor = useRef(new Map<number, string>());
  useEffect(() => {
    if (!source || !fps) return undefined;
    reader.current = new FrameReader(source, fps);
    askedFor.current = new Map();
    setStills(new Map());
    return () => { reader.current?.close(); reader.current = null; };
  }, [source, fps]);
  useEffect(() => {
    run.shots.forEach((_, shot) => {
      const { frame, of } = stillWanted(run, shot);
      const name = `${of} ${frame}`;
      if (!reader.current || askedFor.current.get(shot) === name) return;
      askedFor.current.set(shot, name);
      reader.current.want({
        key: String(shot), frame, rank: RANKS[of],
        take: (video) => { const picture = copyOfFrame(video, of, videoSize(run)); setStills((known) => new Map(known).set(shot, { frame, of, picture })); },
      });
    });
  }, [run, source, fps]);
  return stills;
}
