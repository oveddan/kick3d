// The demo page. ?scene=NAME opens a stored scene and ?run=NAME a stored run; both are turned into one
// model (show/scene_model.ts), and from there on one kick and a move of six players are the same.
import { drawThumbnails, markAngle, showAngles } from './show/angle_strip.js';
import { reloadWhenChanged } from './show/auto_reload.js';
import { EXAMPLES, whatToOpen } from './show/clip_menu.js';
import { setUpComparison } from './show/comparison_panel.js';
import { showDebugReadout } from './show/debug_readout.js';
import { showExamples } from './show/examples_page.js';
import { fitOfAngle, looseText } from './show/fit_check.js';
import { sceneNumbers } from './show/kick_numbers.js';
import { showNumbers } from './show/numbers_panel.js';
import { setUpLook } from './show/look_switch.js';
import { byId } from './show/page_parts.js';
import { PlayerChoice } from './show/player_choice.js';
import { ReplayClock } from './show/replay_clock.js';
import { newestNameOf, showMenus } from './show/run_menu.js';
import { isCameraKnownAt, isWholeMove, measuredSpan } from './show/scene_model.js';
import type { Angle, SceneEvent, SceneModel, ShownAngle } from './show/scene_model.js';
import { fetchStored, loadRun, loadScene } from './show/scene_source.js';
import { SceneWorld } from './show/scene_world.js';
import { runSelfTest } from './show/selftest.js';
import { changeSetting, isAsked, isOn, setting } from './show/settings.js';
import { setUpSound } from './show/sound_switch.js';
import { drawSpeedChart, moveChartCursor } from './show/speed_chart.js';
import { nearestDefenderOf, runnersOf } from './show/speeds.js';
import { Stories } from './show/story.js';
import { StoryChart } from './show/story_chart.js';
import { THEME, isClassic } from './show/theme.js';
import { StageView } from './show/stage_view.js';
import { TileWall } from './show/tile_wall.js';
import { Transport } from './show/transport.js';
import { messageOf } from './show/type_helpers.js';
import { NO_CAMERA_TEXT, plainReason } from './show/verdict_words.js';
import { ViewSwitch } from './show/view_switch.js';

// What differs between one kick and a whole move. The 3D of a kick lasts under a second, so its free
// view runs slowly; a whole move is seen from far off, so its ball is drawn larger than life (pixels).
interface PageStyle {
  readonly close: 'on' | 'off'; // the close-up, unless the address says
  readonly freeRate?: number;
  readonly smallestBall?: number;
}
const STYLE_OF_KICK: PageStyle = { close: 'on' };
const STYLE_OF_MOVE: PageStyle = { close: 'off', freeRate: 1, smallestBall: THEME.smallestBallInMove };

declare global {
  interface Window {
    // with ?debug=1, to be measured from outside
    demo?: { clock: ReplayClock; view: StageView; world: SceneWorld; views: ViewSwitch };
  }
}

// Returns the small remark on the stage: why there is no pose on this picture, or ''.
function remarkOnStage(clock: ReplayClock, view: StageView): string {
  if (view.isThroughEyes) return view.hasEyesNow() ? '' : 'Not measured at this moment';
  if (view.isVideoOff) return view.has3dNow() ? '' : 'No 3D at this moment';
  const isExpected = view.state === 'angle' && view.showsPose && clock.isPictureReady();
  if (!isExpected) return '';
  const { isInMotion, whyNoPose, fit } = clock.angle;
  if (!isInMotion) return `No pose for this angle: ${plainReason(whyNoPose ?? '')}`;
  if (!isCameraKnownAt(clock.angle, clock.shownFrame)) return NO_CAMERA_TEXT;
  return looseText(fit);
}

// Returns the small note on what the display does to what was measured, or ''.
function displayNote(clock: ReplayClock, view: StageView): string {
  const isOnVideo = view.state === 'angle' && !view.isVideoOff;
  const isSlow = isOnVideo && clock.picturesPerSecond < clock.framesPerSecond;
  const slowText = isOn('blend')
    ? 'Slow motion fades between the video’s real frames'
    : 'Slow motion repeats the video’s real frames';
  const changes = [isOn('smooth') && 'smoothed', isOn('repair') && 'repaired'].filter(Boolean);
  const isChanged = changes.length > 0 && view.showsPose;
  return [isChanged && `Poses ${changes.join(' and ')} for display`, isSlow && slowText]
    .filter(Boolean).join('. ');
}

// Draws the page anew for every picture the screen can show.
function keepDrawing({ clock, view, views, transport, chart }: {
  clock: ReplayClock;
  view: StageView;
  views: ViewSwitch;
  transport: Transport;
  chart: StoryChart | null; // the classic look has none
}): void {
  const updateDebug = isAsked('debug') ? showDebugReadout(clock, view) : () => {};
  let angleShown: ShownAngle | null = null;
  const drawNext = () => {
    clock.tick();
    if (views.current === 'tiles') views.wall?.draw(view);
    else view.draw();
    transport.update();
    moveChartCursor(clock.time);
    chart?.moveTo(clock.time);
    updateDebug();
    byId('stage-mark').textContent = remarkOnStage(clock, view);
    byId('display-note').textContent = displayNote(clock, view);
    if (angleShown !== clock.angle) {
      angleShown = clock.angle;
      changeSetting('shot', angleShown.key);
      markAngle(angleShown);
      transport.showCoverage();
    }
    requestAnimationFrame(drawNext);
  };
  drawNext();
}

// Returns the angles by how much there is for them (a pose, a camera, nothing), each with its fit.
function rankedAngles(model: SceneModel): ShownAngle[] {
  const rankOf = (angle: Angle) => (angle.isInMotion ? 0 : angle.moments.length ? 1 : 2);
  const ranked = [...model.angles].sort((first, second) => rankOf(first) - rankOf(second));
  return ranked.map((angle, index) => ({
    ...angle,
    // the numbers of the video's shots have gaps, as if some were missing here
    name: isClassic ? angle.name : `Angle ${index + 1}`,
    videoShot: `shot ${angle.shot} of the video`,
    fit: fitOfAngle(angle, model),
  }));
}

// Returns the clock of a scene. The sound is always that of one shot, whichever angle is shown.
function clockOf(model: SceneModel, freeRate: number | undefined): ReplayClock {
  const { framesPerSecond } = model.video;
  const angles = rankedAngles(model);
  return new ReplayClock({
    video: byId('video'),
    sound: byId('sound'),
    framesPerSecond,
    angles,
    soundAngle: angles.find((angle) => angle.shot === model.soundShot) ?? angles[0],
    axis: isWholeMove(model) ? measuredSpan(model) ?? undefined : undefined,
    freeRate,
  });
}

// Goes to the shot and the time the address asks for. A scene whose videos show next to no 3D opens
// in the 3D, unless the address asks for something else.
function goToOpening(clock: ReplayClock, model: SceneModel): void {
  const FEWEST_MOMENTS = 3; // with a camera, for an angle to be worth playing
  const asked = clock.angles.find((angle) => angle.key === setting('shot'));
  clock.showAngle(asked ?? clock.angle, Number(setting('t')) || 0);
  const isWorthPlaying = clock.angles.some((angle) => angle.moments.length >= FEWEST_MOMENTS);
  if (setting('eyes') && !isAsked('view')) changeSetting('view', '3d');
  if (isAsked('view') || isWorthPlaying || !isWholeMove(model)) return;
  changeSetting('view', '3d');
  if (!setting('look')) changeSetting('look', 'whole');
}

// Shows the chart over the whole clip, with the curves of the player who is chosen. Returns the chart.
function showStories({ stories, view, transport, marks }: {
  stories: Stories; view: StageView; transport: Transport; marks: readonly SceneEvent[];
}): StoryChart {
  const chart = new StoryChart({
    axis: transport.clock.axis, events: marks, onScrub: (time) => transport.seek(time),
  });
  const choice = new PlayerChoice({
    players: stories.model.players,
    onChange: (id) => {
      view.chosenPlayer = id;
      chart.show(stories.of(id));
    },
  });
  view.onPickPlayer = (id) => choice.pick(id);
  choice.onHover = (id) => { view.hoveredPlayer = id; };
  return chart;
}

// Puts the views and the controls round a clock and a world, and starts drawing. Returns the controls.
function startPage({ clock, world, videoAddress, marks, smallestBall, stories }: {
  clock: ReplayClock;
  world: SceneWorld;
  videoAddress: string;
  marks: readonly SceneEvent[];
  smallestBall: number | undefined;
  stories: Stories;
}): Transport {
  const view = new StageView({
    stage: byId('stage'), video: byId('video'), canvas: byId('drawing'), clock, world, smallestBall,
  });
  const onPick = (angle: ShownAngle) => views.pick(angle);
  const wall = new TileWall({ clock, world, videoAddress, onPick });
  const views = new ViewSwitch({ clock, view, wall: wall.angles.length ? wall : null });
  const transport = new Transport({ clock, view, views, marks });
  view.onPick = onPick;
  showAngles(clock.angles, {
    onPick,
    onHover: (angle) => { view.hoveredAngle = angle; },
    onPick3d: () => views.show('3d'),
    isScene: world.isWhole,
  });
  views.start(transport);
  if (isAsked('debug')) window.demo = { clock, view, world, views }; // to be measured from outside
  const hasChart = !isClassic && !world.model.comparison;
  const chart = !hasChart ? null : showStories({ stories, view, transport, marks });
  keepDrawing({ clock, view, views, transport, chart });
  return transport;
}

// Says in the header what is shown, and how and when it was made.
function showOrigin(model: SceneModel): void {
  const { how, date, byHand } = model.made;
  const hand = byHand.length ? `by hand: ${byHand.join(', ')}` : '';
  const text = [how, date, hand].filter(Boolean).join(', ');
  const steps = byHand.length === 1 ? 'one step by hand' : `${byHand.length} steps by hand`;
  const short = [how, date, byHand.length && steps].filter(Boolean).join(', ');
  byId('stored').textContent = isClassic ? text : short;
  byId('stored').title = text;
  const wholeTitle = model.comparison ? 'Compared, in 3D' : 'One move, in 3D';
  byId('title').textContent = isWholeMove(model) ? wholeTitle : 'One kick, in 3D';
  document.body.classList.toggle('scene', isWholeMove(model));
}

// Returns the model of what the address asks for, and has the menus show it.
async function loadAskedFor(): Promise<SceneModel> {
  const stored = await fetchStored();
  const asked = { scene: setting('scene'), run: setting('run') };
  const chosen = whatToOpen(asked, EXAMPLES, Object.keys(stored.scenes));
  if (chosen.scene === undefined) {
    showMenus(chosen, stored);
    return loadRun(chosen.run, stored.runs);
  }
  const name = newestNameOf(chosen.scene, stored.scenes);
  changeSetting('scene', name);
  showMenus({ scene: name }, stored);
  return loadScene(name, stored.scenes);
}

// Opens the page.
async function open(): Promise<void> {
  const model = await loadAskedFor();
  const { close, freeRate, smallestBall } = isWholeMove(model) ? STYLE_OF_MOVE : STYLE_OF_KICK;
  if (!setting('close')) changeSetting('close', close);
  const numbers = sceneNumbers(model);
  showOrigin(model);
  if (model.comparison?.examples.length) {
    await showExamples(model.comparison, model);
    return;
  }
  const runners = runnersOf(model);
  const stories = new Stories(model, numbers, runners);
  if (model.comparison) setUpComparison(model.comparison, model.title);
  else showNumbers(model, numbers, runners);
  const { address: videoAddress, framesPerSecond } = model.video;
  byId('video').src = videoAddress;
  const clock = clockOf(model, freeRate);
  goToOpening(clock, model);
  const world = new SceneWorld(model, numbers, () => clock.time);
  if (!isClassic) world.nearest = nearestDefenderOf(runners, world.kicker);
  const transport = startPage({
    clock, world, videoAddress, marks: model.events, smallestBall, stories,
  });
  drawSpeedChart(numbers, (time) => transport.seek(time));
  await setUpSound(videoAddress, clock);
  await drawThumbnails(clock.angles, videoAddress, framesPerSecond);
}

// Says on the page what went wrong.
function showProblem(problem: unknown): void {
  byId('problem').textContent = messageOf(problem);
  byId('problem').hidden = false;
}

setUpLook();
reloadWhenChanged();
const work = isAsked('selftest') ? runSelfTest() : open();
work.catch(showProblem);
