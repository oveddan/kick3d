// What the picture on the stage is, in the corner of the picture.
import type { RefObject } from 'react';
import type { PictureOf, Stage, StageNote } from '../live/stage_choice.js';

const LOOKS: Readonly<Record<PictureOf, string>> = { contact: 'contact', camera: 'solved', missed: 'missed', joints: 'joints', ball: 'ball' };
interface StageLabelProps {
  readonly stage: Stage;
  readonly label: RefObject<HTMLDivElement | null>; // hidden without React, once the video has played on out of the shot
}
export function StageLabel({ stage, label }: StageLabelProps) {
  switch (stage.kind) {
    case 'video': return stage.shot === null ? null : <div id="flash" className="cut" ref={label}>{stage.title}<Notes notes={stage.notes} /></div>;
    case 'nothing': return <div id="flash">{stage.title}<small>{stage.why}</small></div>;
    case 'picture': return <div id="flash" className={LOOKS[stage.of]}>{stage.title}<Notes notes={stage.notes} /></div>;
    default: return null;
  }
}
function Notes({ notes }: { readonly notes: readonly StageNote[] }) {
  return notes.map(({ words, tone, link }) => (
    <small key={words} className={tone === 'joints' ? 'k2d' : tone === 'body' ? 'k3d' : tone ?? ''}>{link ? <a href={link} target="_blank" rel="noreferrer">{words}</a> : words}</small>
  ));
}
