// The one large stage. What it shows is the stage of the screen; it never changes its size or its place.
import { useMemo, useRef } from 'react';
import type { RefObject } from 'react';
import type { Credit } from '../live/footage_credit.js';
import { kickHeardAt } from '../live/footage.js';
import type { Dispatch } from '../live/page_state.js';
import { motionBeforeSolver } from '../live/solver_sides.js';
import { contactIn3d, contactNamer } from '../live/contact_in_3d.js';
import { isWholeRefused } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import { clipViewOf } from '../live/clip_views.js';
import type { SourceView } from '../live/source_views.js';
import { coveredBy, isStill } from '../live/source_views.js';
import { wholeMoveOf } from '../live/scene_play.js';
import type { Screen } from '../live/screen.js';
import { hasMarkings, isIn3d, isThroughCamera } from '../live/stage_choice.js';
import { present } from '../show/type_helpers.js';
import { capitalised } from '../live/wording.js';
import { momentsOf } from '../live/move_facts.js';
import { isSlowAt, SLOWER_AT_SHOT } from '../live/move_framing.js';
import { flightSpan } from './BallMeeting.js';
import { FootageCredit } from '../shared/FootageCredit.js';
import { BallViews } from './BallViews.js';
import { Cameras3d } from './Cameras3d.js';
import { ClipIn3d } from './ClipIn3d.js';
import { bodyContent, motionContent, moveContent } from './draw_clip_3d.js';
import { KickWithClips } from './KickWithClips.js';
import { Move3d } from './Move3d.js';
import { MoveWithClips } from './MoveWithClips.js';
import { Overview } from './Overview.js';
import type { PageKit } from './page_kit.js';
import { nowSeconds } from './page_kit.js';
import type { Playback, Player } from './playback.js';
import { advance, KICK_SPEEDS, WHOLE_SPEEDS } from './playback.js';
import { StageWords } from './StageWords.js';
import { ContactSwitch, MarkingsSwitch, SoundButton, StageTools } from './StageTools.js';
import type { TimelineMark } from './Timeline.js';
import { Timeline } from './Timeline.js';
import { useEachFrame } from './use_each_frame.js';
import { momentOfClock, momentOfVideo, switchSound, useStageSound } from './use_sound.js';
import { useStills } from './use_stills.js';
import { isOnVideo, VideoStage } from './VideoStage.js';

interface StageProps {
  readonly viewNumber: number; // what is made anew with it opens as on a fresh page
  readonly run: Run;
  readonly screen: Screen;
  readonly soundFile: string | null;
  readonly aimCount: number; // goes up each time a place in the video is asked for
  readonly credit: Credit | null; // of the footage on the stage
  readonly playback: Playback;
  readonly kit: PageKit;
  readonly video: RefObject<HTMLVideoElement | null>;
  readonly playhead: RefObject<HTMLDivElement | null>;
  readonly dispatch: Dispatch;
}
const NOTHING_PLACED: readonly (readonly boolean[])[] = [];
const AT_CONTACT: readonly TimelineMark[] = [{ time: 0, name: 'Contact' }];

// Everything in it belongs to one run: LivePage makes it anew for the next.
export function Stage({ viewNumber, run, screen: { stage, sound, words, tiles, shotBar, controls, isBeforeSolver, isWithClips, isThroughEyes, isOutOfCamera, isStageMaximised, footageNote }, soundFile, aimCount, credit, playback, kit, video, playhead, dispatch }: StageProps) {
  const box = useRef<HTMLDivElement>(null);
  const stills = useStills(run);
  const motion = useMemo(() => (isBeforeSolver ? motionBeforeSolver(run) : run.motion), [run, isBeforeSolver]);
  const whole = useMemo(() => wholeMoveOf(run), [run]);
  const placed = run.solved && !isBeforeSolver ? run.solved.placed_by_body : NOTHING_PLACED;
  const showsMotion = (stage.kind === 'clip in 3D' || stage.kind === 'kick in 3D') && stage.of === 'motion';
  const kickSpan = useMemo(() => (motion?.joints ? [present(motion.times[0]), present(motion.times.at(-1))] as const : null), [motion]);
  const [clipShot, clipOf] = stage.kind === 'clip in 3D' ? [stage.shot, stage.of] : [null, null];
  const clipView = useMemo(() => (clipShot === null ? null : clipViewOf(run, motion, clipShot, clipOf)), [run, motion, clipShot, clipOf]);
  const events = useMemo(() => namedMoments(run), [run]);
  const moments = useMemo(() => momentsOf(run), [run]);
  const isOfMove = stage.kind === 'whole move in 3D' || clipOf === 'whole';
  const player = isOfMove ? playback.whole : playback.kick;
  const clockSpan = clipView ? spanOfClip(clipView) : stage.kind === 'whole move in 3D' ? whole && [whole.from, whole.to] as const : stage.kind === 'ball in the views' ? flightSpan(run) : showsMotion ? kickSpan : null;
  const slowerAt = sound?.isOn || !isOfMove ? asInLife : slowerInMove; // slow motion at the shot would leave the strike silent
  const kickAt = useMemo(() => kickHeardAt(run), [run]);
  useMovingClock(player, clockSpan, slowerAt);
  useStageSound(soundFile, sound?.isOn ?? false, () => {
    if (stage.kind === 'video') return video.current && momentOfVideo(video.current, stage.excerpt);
    return clockSpan && kickAt !== null ? momentOfClock(run, player, clockSpan, kickAt) : null;
  });
  const speaker = sound && <SoundButton sound={sound} player={clockSpan && player} onSwitch={() => switchSound(sound.isOn, stage, video.current, dispatch)} />;
  const content = useMemo(() => (clipOf === 'whole' ? whole && moveContent(whole, moments, kit) : clipOf === 'motion' ? motion && motionContent(run, motion, placed, kit) : clipOf && run.body?.joints ? bodyContent(run, run.body.joints, kit) : null), [clipOf, whole, moments, motion, placed, run, kit]);
  const contact = stage.kind === 'picture' && stage.of === 'contact' ? contactIn3d(run, stage.shot) : null;
  const move = stage.kind === 'whole move in 3D' && whole && { shown: whole, moments, events, isFinished: run.whole?.scene != null, isThroughEyes: isThroughEyes === true, playback, kit };
  return (
    <div id="stagebox" ref={box} className={isStageMaximised ? 'maximised' : ''}>
      <VideoStage run={run} stage={stage} aimCount={aimCount} kit={kit} video={video} playhead={playhead} places={shotBar} onPlayAgain={() => dispatch({ type: 'play again' })} />
      {stage.kind === 'video' && speaker && <div id="stagetools">{speaker}</div>}
      {stage.kind === 'picture' && stage.of === 'camera' && hasMarkings(run, stage.shot) && <div id="stagetools"><MarkingsSwitch isOnly={stage.isLinesOnly === true} dispatch={dispatch} /></div>}
      {contact?.kind === 'moved' && <div id="stagetools"><ContactSwitch isAsNamed={stage.kind === 'picture' && stage.frame === contact.named} namer={contactNamer(run)} dispatch={dispatch} /></div>}
      {stage.kind === 'overview' && <Overview of={stage.of} tiles={tiles} run={run} stills={stills} kit={kit} dispatch={dispatch} />}
      {stage.kind === 'cameras in 3D' && <Cameras3d key={viewNumber} run={run} lit={null} kit={kit} dispatch={dispatch} />}
      {stage.kind === 'nothing' && !isOnVideo(stage) && <div id="nothing"><b>{stage.title}</b><p>{stage.why}</p></div>}
      {stage.kind === 'ball in the views' && run.ball && <BallViews key={viewNumber} run={run} ball={run.ball} playback={playback} kit={kit} dispatch={dispatch} />}
      {stage.kind === 'kick in 3D' && <KickWithClips key={`${viewNumber} ${stage.of}`} run={run} motion={stage.of === 'motion' ? motion : null} placed={placed} playback={playback} kit={kit} dispatch={dispatch} />}
      {clipView && content && <ClipIn3d key={`${viewNumber} ${clipShot} ${clipOf}`} run={run} view={clipView} content={content} player={player} slowerAt={slowerAt} isOut={isOutOfCamera} kit={kit} dispatch={dispatch} />}
      {move && (isWithClips ? <MoveWithClips key={viewNumber} {...move} run={run} slowerAt={slowerAt} dispatch={dispatch} /> : <Move3d key={viewNumber} {...move} />)}
      {isIn3d(stage) && !isThroughCamera(stage) && <StageWords words={words} />}
      {isIn3d(stage) && <StageTools speaker={speaker} stage={box} isBeforeSolver={showsMotion && run.solved && controls.has('before or after') ? isBeforeSolver : null} isWithClips={isWithClips} isThroughEyes={isThroughEyes} isOutOfCamera={stage.kind === 'clip in 3D' ? isOutOfCamera : null} canGrow={controls.has('size')} isMaximised={isStageMaximised} dispatch={dispatch} />}
      {isIn3d(stage) && !isThroughCamera(stage) && words.origin && <p id="stageorigin">{words.origin}</p>}
      {(credit || footageNote) && <p id="stagecredit">{footageNote && <small>{footageNote} </small>}<FootageCredit credit={credit} /></p>}
      {clockSpan && !isOfMove && <Timeline key={`kick ${viewNumber}`} span={clockSpan} marks={AT_CONTACT} player={player} speeds={KICK_SPEEDS} />}
      {clockSpan && isOfMove && <MoveTimeline key={`move ${viewNumber}`} slowerAt={slowerAt} events={events} span={clockSpan} player={player} />}
    </div>
  );
}

type Span = readonly [from: number, to: number]; // seconds from the kick
// Returns the stretch of the clock that a clip plays; null for one picture.
function spanOfClip(view: SourceView): Span | null {
  const { from, to } = coveredBy(view);
  return isStill(view) ? null : [from, to];
}
// Moves the clock of what is on the stage.
function useMovingClock(player: Player, span: Span | null, slowerAt: (time: number) => number): void {
  const clock = useRef(nowSeconds());
  useEachFrame(() => {
    const now = nowSeconds();
    const passed = Math.min(0.1, now - clock.current);
    clock.current = now;
    if (span) advance(player, span, passed, slowerAt);
  });
}

const asInLife = () => 1;
const slowerInMove = (time: number) => (isSlowAt(time) ? SLOWER_AT_SHOT : 1);
function MoveTimeline({ events, span: [from, to], slowerAt, player }: { readonly events: readonly TimelineMark[]; readonly span: Span; readonly slowerAt: (time: number) => number; readonly player: Player }) {
  const marks = useMemo(() => events.filter(({ time }) => time >= from && time <= to), [events, from, to]);
  return <Timeline span={[from, to]} marks={marks} slowerAt={slowerAt} player={player} speeds={WHOLE_SPEEDS} />;
}
// Returns who touched the ball when, by name, and the shot.
function namedMoments(run: Run): TimelineMark[] {
  if (!run.whole || isWholeRefused(run)) return [];
  const { passer, touches } = run.whole;
  const isAt = (time: number, other: number | null | undefined) => other != null && Math.abs(time - other) < 0.03;
  const named = touches.filter(({ time }) => !isAt(time, 0)).flatMap(({ time, kind }): TimelineMark[] => {
    if (isAt(time, passer?.time)) return [{ time, name: 'Pass' }];
    if (passer?.scorer_touches?.some((touch) => isAt(time, touch.time))) return [{ time, name: 'First touch' }];
    return kind && kind !== 'touch' ? [{ time, name: capitalised(kind) }] : []; // a touch by nobody that is known says nothing
  });
  return [...named, { time: 0, name: 'Shot' }].sort((first, second) => first.time - second.time);
}
