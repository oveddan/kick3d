// The shots at the foot of the page: with a step selected only those it worked on, side by side; else the video's timeline.
// A click on a shot shows it in the selected step, from just before the moment that matters; one on a mark holds the contact.
import type { Ref } from 'react';
import { frameOnBar } from '../live/bar_layout.js';
import type { Dispatch } from '../live/page_state.js';
import type { ShotOnBar } from '../live/screen.js';
import type { Credit } from '../live/footage_credit.js';
import { FootageCredit } from '../shared/FootageCredit.js';

const LOOK_CLASSES: Readonly<Record<ShotOnBar['look'], string>> = { open: '', kept: 'kick', skipped: 'no' }; // as live.css has them
interface ShotBarProps {
  readonly shots: readonly ShotOnBar[];
  readonly note: string; // how many of the shots these are
  readonly footageNote: string | null;
  readonly credit: Credit | null; // of the footage on the stage
  readonly isScanning: boolean; // the cuts are still being looked for
  readonly playhead: Ref<HTMLDivElement>; // the video moves it, without React
  readonly dispatch: Dispatch;
}
const percent = (share: number) => `${100 * share}%`;
export function ShotBar({ shots, note, footageNote, credit, isScanning, playhead, dispatch }: ShotBarProps) {
  return (
    <div id="line">
      <div id="track">
        <div id="blocks">
          {shots.map(({ shot, start, end, look, note: words, isSelected, isOnStage }) => (
            <button
              key={shot} type="button" title={words} aria-pressed={isSelected} aria-label={`Shot ${shot + 1}, ${look}`} style={{ left: percent(start), width: percent(end - start) }}
              className={`shot ${LOOK_CLASSES[look]}${isSelected ? ' now' : isOnStage ? ' onstage' : ''}`} onClick={() => dispatch({ type: 'shot clicked', shot })}
            ><b>{shot + 1}</b></button>
          ))}
          {shots.map(({ shot, contactFrame }) => {
            const place = contactFrame === null ? null : frameOnBar(shots, contactFrame);
            return place !== null && (
              <button
                key={shot} type="button" className="mark" title={`Contact in shot ${shot + 1}`} aria-label={`Contact in shot ${shot + 1}`} style={{ left: percent(place) }}
                onClick={() => dispatch({ type: 'shot clicked', shot, isAtContact: true })}
              />
            );
          })}
        </div>
        <div id="scan" className={isScanning ? 'on' : ''} />
        <div id="playhead" ref={playhead} />
      </div>
      {(note || footageNote || credit) && <div id="undernotes">{footageNote && <small className="testing">{footageNote}</small>}{note && <small>{note}</small>}<FootageCredit credit={credit} /></div>}
    </div>
  );
}
