// The few controls under the scene: play or pause, a mark for each step, start again, and the scene alone.
import type { RefObject } from 'react';
import type { Playhead } from './director.js';
import type { Teller } from './teller.js';
import type { StoryData } from './story_model.js';
import { secondsFor } from './story_scene.js';

interface StoryControlsProps {
  readonly teller: Teller;
  readonly playhead: Playhead;
  readonly data: StoryData;
  readonly scrubber: RefObject<HTMLInputElement | null>;
  readonly isAlone: boolean;
  readonly onAlone: () => void;
}
export function StoryControls({ teller, playhead, data, scrubber, isAlone, onAlone }: StoryControlsProps) {
  const step = teller.steps[playhead.step];
  const hasSlider = step !== undefined && !step.isRefused && (step.id === 'kick' || step.id === 'whole');
  const { solverSide, pace, hasTrail } = playhead;
  const isCycling = playhead.isPlaying && playhead.isAuto;
  const pin = (side: 'before' | 'after') => teller.act({ type: 'solver side', side: side });
  return (
    <div id="controls">
      <button type="button" onClick={() => teller.act({ type: 'play or pause' })}>{isCycling ? 'Pause' : 'Play'}</button>
      <span id="auto" className={isCycling ? 'on' : ''}>{isCycling ? teller.live ? 'Following' : 'Auto' : playhead.isPlaying ? 'Holding' : 'Paused'}</span>
      <div id="marks" role="group" aria-label="Steps">
        {teller.steps.map(({ id, line }, index) => (
          <button key={id} type="button" aria-label={line} aria-current={index === playhead.step} className={index < playhead.step ? 'past' : ''} onClick={() => teller.act({ type: 'go to step', step: index })}>{index + 1}</button>
        ))}
      </div>
      <input
        ref={scrubber} id="scrubber" type="range" step="any" aria-label="Moment" className={hasSlider ? '' : 'away'} disabled={!hasSlider}
        onInput={({ currentTarget }) => { if (step) teller.act({ type: 'go to seconds', seconds: secondsFor(data, teller.playhead, step.id, Number(currentTarget.value)) }); }}
      />
      {step?.id === 'kick' && data.motion && <button type="button" id="trail" aria-pressed={hasTrail} title="The kick as a trail (T)" onClick={() => teller.act({ type: 'trail', isOn: !hasTrail })}>Trail</button>}
      {step?.id === 'kick' && data.motionBefore && (
        <div id="sides" className="choice" role="group" aria-label="The body before or after the solver">
          <button type="button" className="before" aria-pressed={solverSide === 'before'} onClick={() => pin('before')}>Before</button>
          <button type="button" className="after" aria-pressed={solverSide === 'after'} onClick={() => pin('after')}>After</button>
        </div>
      )}
      {!teller.live && <div id="pace" className="choice" role="group" aria-label="Speed">
        {(['slow', 'normal'] as const).map((name) => <button key={name} type="button" aria-pressed={pace === name} onClick={() => teller.act({ type: 'pace', pace: name })}>{name === 'slow' ? 'Slow' : 'Normal'}</button>)}
      </div>}
      <button type="button" onClick={() => teller.act({ type: 'start again' })}>Restart</button>
      <button type="button" aria-pressed={isAlone} onClick={onAlone}>{isAlone ? 'Show list' : 'Scene only'}</button>
    </div>
  );
}
