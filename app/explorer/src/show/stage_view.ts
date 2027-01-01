// The stage: the video with the 3D drawn on it, and one virtual camera that can leave the video.
// It is in one of three states: at an angle (exactly at that replay's solved camera), in flight
// between two cameras, or in the free view, where the viewer turns it by hand. At an angle the video
// can be hidden: the camera stays, and the viewer may turn away from it.
import { depthOf } from '../geometry.js';
import {
  PICTURE_CORNERS, PICTURE_HEIGHT, PICTURE_WIDTH, cameraOfRig, isInPicture, mixRigs, pointAtPixel,
  rigOfCamera, toPicture, transformOntoCorners,
} from './camera_math.js';
import type { Rig } from './camera_math.js';
import {
  CloseUp, NO_ZOOM, clearForPicture, mixedZoom, wantedZoom, zoomedPoint,
} from './close_up.js';
import type { Zoom } from './close_up.js';
import { FrameBlend } from './frame_blend.js';
import type { Blend } from './frame_blend.js';
import { CameraStands, standAtPixel } from './camera_stands.js';
import type { Stand } from './camera_stands.js';
import { drawLabels } from './labels.js';
import type { Label } from './labels.js';
import { areLabelsShown } from './labels_shown.js';
import type { PlayerBox } from './name_places.js';
import { eyeViewAt } from './eye_view.js';
import { THEME } from './theme.js';
import { framed } from './framing.js';
import { mix } from './interpolation.js';
import { drawingOn } from './page_parts.js';
import { boxesOfPlayers, playerAtPixel } from './player_under.js';
import type { DrawnPicture } from './player_under.js';
import type { ReplayClock } from './replay_clock.js';
import { flightMilliseconds } from './settings.js';
import { momentAtFrame } from './scene_model.js';
import type { Misses, SeenMoment, ShownAngle } from './scene_model.js';
import { withoutHeadOf } from './scene_world.js';
import type { SceneWorld, Viewpoint } from './scene_world.js';
import { sightingsOn } from './sighting.js';
import { eachAxis } from './space.js';
import type { Camera, Pixel, Place } from './space.js';
import { isTruthy, present } from './type_helpers.js';
import { drawAction, drawGround, drawStands } from './world_drawing.js';

const LEAVING_ENDS = 0.4; // share of the flight at which the video that is left has faded
const ARRIVING_STARTS = 0.6; // and at which the video that is met begins to show
const SHOWING_MILLISECONDS = 120; // in which it shows at the least, if it was found late
const LONGEST_WAIT = 2000; // milliseconds a flight waits at its end for that video

// The lens of the free view: `focal` in pixels, a view about 54 degrees wide.
export const FREE_LENS: Pick<Rig, 'focal' | 'edgeBend' | 'offAim'> = {
  focal: 1900, edgeBend: 0, offAim: [0, 0, 0],
};
const FIRST_FREE_VIEW = { turn: 0.6, elevation: 0.2 }; // radians, from the replay's own side
const LOWEST_ELEVATION = 0.02; // radians: stay above the grass
const HIGHEST_ELEVATION = 1.45; // and short of straight down, where the view would spin
const NEAREST_DISTANCE = 2; // metres
const FURTHEST_DISTANCE = 160;
const LARGEST_CLICK_SHIFT = 4; // pixels the pointer may move and still have clicked, not turned
const TURN_PER_PIXEL = 0.006; // radians
const ZOOM_PER_WHEEL_STEP = 0.0012;
const DRIFT_PER_SECOND = 0.06; // radians the free view turns by itself until it is touched

const FRAMING_MILLISECONDS = 450; // in which the free view goes most of the way to a new framing

const SMALLEST_BALL_IN_3D = 4; // pixels of the picture

export type StageState = 'angle' | 'flight' | 'free';

// The rig of the free view, which the viewer turns by hand.
interface FreeRig extends Rig {
  frames?: Viewpoint['frames'];
  follows?: Viewpoint['follows'];
}

// Where a flight goes: to an angle and its video, or to a place in the free view.
interface GoalAngle {
  readonly goesTo: 'angle';
  readonly angle: ShownAngle;
  readonly time: number;
}
interface GoalFree {
  readonly goesTo: 'free';
  readonly to: FreeRig;
  readonly angle?: undefined;
  readonly time?: undefined;
}
// The way of the camera, and the cameras whose videos fade on it: that of the one it leaves, where it
// leaves one, and of the one it meets.
type FlightToAngle = GoalAngle & {
  readonly from: Rig; readonly to: Rig; readonly leaves: Camera | null; readonly meets: Camera;
};
type FlightToFree = GoalFree & {
  readonly from: Rig; readonly leaves?: Camera; readonly meets?: undefined;
};
type Flight = FlightToAngle | FlightToFree;

// A flight that is under way. Times are the browser's, in milliseconds.
type RunningFlight = Flight & {
  readonly lasts: number;
  readonly startedAt: number;
  readonly wasPlaying: boolean;
  readonly startsThin: boolean; // from where the bodies are drawn as on a video
  readonly zoomFrom: Zoom;
  readonly zoomTo: Zoom;
  isSwapped?: boolean; // the video is that of the angle it goes to
  metAt?: number; // when that video began to show
};

// How to draw at one moment.
interface Look {
  readonly camera: Camera | null;
  readonly time: number;
  readonly misses?: Misses;
  readonly solidity: number; // of the ground, and of the bodies unless they have their own
  readonly bodySolidity?: number;
  readonly videoOpacity: number;
  readonly cardCamera?: Camera | null; // the video stands in the 3D before this one
  readonly eyesOf?: string; // the player it is seen through the eyes of: his own head is not drawn
}

// The last drawing, for measuring and for what is under the pointer.
interface LastDrawn extends DrawnPicture {
  readonly time: number;
  names: readonly PlayerBox[];
}

// Returns how far a value is between two edges, from 0 to 1, slow at both ends.
function smoothStep(start: number, end: number, value: number): number {
  const share = Math.min(1, Math.max(0, (value - start) / (end - start)));
  return share * share * (3 - 2 * share);
}

export class StageView {
  state: StageState = 'angle';
  showsPose = true;
  showsLabels = false; // in the 3D
  showsNames = false;
  showsLines = false;
  isCloseUp = true;
  isBlending = false;
  showsFootprint = true;
  hoveredAngle: ShownAngle | null = null; // the one whose marker or picture the pointer is on
  onPick: (angle: ShownAngle) => void = () => {}; // called with the angle whose marker was clicked
  chosenPlayer = ''; // the id of the one whose curves the chart shows
  hoveredPlayer = ''; // the id of the one the pointer is on, here or in the panel
  // called with the id of a player who was clicked, where there is a chart
  onPickPlayer: ((id: string) => void) | null = null;
  onStateChange: (state: StageState) => void = () => {};
  lastDrawn: LastDrawn | null = null;
  onVideoChange: (showsVideo: boolean) => void = () => {};
  #showsVideo = true;
  // where the viewer turned to with the video hidden; null: at the angle's camera
  #turnedRig: FreeRig | null = null;
  #flight: RunningFlight | null = null;
  #rig: FreeRig | null = null; // of the free view, once it was entered
  #eyesOf = ''; // in the free view: the id of the player whose eyes it is seen through; '': the free camera
  #driftsAlone = true;
  readonly #closeUp = new CloseUp();
  #blend: Blend | null = null; // the two pictures that are blended now
  #zoomedAngle: ShownAngle | null = null;
  #lastDraw = performance.now();
  readonly #stands: CameraStands<ShownAngle>; // the replay cameras
  #nameBoxes: readonly PlayerBox[] = []; // of the players in the last drawing, in pixels of the canvas
  // of the last drawing, or null where none are drawn
  #drawnStands: { readonly stands: readonly Stand<ShownAngle>[]; readonly camera: Camera } | null = null;
  readonly stage: HTMLElement;
  readonly video: HTMLVideoElement;
  readonly canvas: HTMLCanvasElement;
  readonly clock: ReplayClock;
  readonly world: SceneWorld;
  readonly smallestBall: number;
  readonly context: CanvasRenderingContext2D;
  readonly frameBlend: FrameBlend;

  constructor({ stage, video, canvas, clock, world, smallestBall = SMALLEST_BALL_IN_3D }: {
    stage: HTMLElement;
    video: HTMLVideoElement;
    canvas: HTMLCanvasElement;
    clock: ReplayClock;
    world: SceneWorld;
    smallestBall?: number;
  }) {
    this.stage = stage;
    this.video = video;
    this.canvas = canvas;
    this.clock = clock;
    this.world = world;
    this.smallestBall = smallestBall;
    this.context = drawingOn(canvas);
    this.frameBlend = new FrameBlend(video);
    this.#stands = new CameraStands(clock.angles);
    this.#listenForTurning();
    this.#listenForMarkers();
  }

  // ---- the video behind the 3D

  // Whether the stage is at an angle whose video is hidden.
  get isVideoOff(): boolean {
    return this.state === 'angle' && !this.#showsVideo;
  }

  // Whether the stage is at this angle, or was turned away from it by hand.
  isAt(angle: ShownAngle): boolean {
    return this.state === 'angle' && this.clock.angle === angle;
  }

  // Whether the 3D is seen through a player's eyes.
  get isThroughEyes(): boolean {
    return this.state === 'free' && this.#eyesOf !== '';
  }

  // Whether the player whose eyes it is seen through was measured at the present time.
  hasEyesNow(): boolean {
    return Boolean(eyeViewAt(this.world.model, this.#eyesOf, this.clock.time)?.isMeasured);
  }

  // Whether there is 3D to see at the present time.
  has3dNow(): boolean {
    const { players, ball } = this.world.at(this.clock.time);
    return players.length > 0 || Boolean(ball);
  }

  // Shows or hides the video; the camera, the time and the sound stay. Without a solved camera there
  // is nothing to see in its place, so the video stays.
  showVideo(isWanted: boolean): void {
    this.#showsVideo = isWanted || !this.clock.angle.moments.length;
    this.#turnedRig = null;
    this.stage.dataset.video = this.#showsVideo ? 'on' : 'off';
    this.onVideoChange(this.#showsVideo);
  }

  toggleVideo(): void {
    if (this.isVideoOff) this.bringVideoBack();
    else this.showVideo(false);
  }

  // Shows the video again: at once, or by a flight if the viewer has turned away from its camera.
  bringVideoBack(): void {
    if (!this.isVideoOff) return;
    if (this.#turnedRig) this.flyToAngle(this.clock.angle);
    else this.showVideo(true);
  }

  // Returns the present time and camera of the angle. Where the run has no camera, the nearest one is
  // held, so that the scene does not vanish; there is none in a long hole between two cameras.
  #momentWithoutVideo(): { readonly time: number; readonly camera: Camera | null } {
    const { angle, time } = this.clock;
    const moment = this.clock.momentBetweenPictures();
    return moment ?? { time, camera: this.#nearestCamera(angle) };
  }

  // Returns the camera an angle has at the present time or nearest to it, or null.
  #nearestCamera(angle: ShownAngle): Camera | null {
    return this.clock.momentOf(angle, this.#timeWithCamera(angle))?.camera ?? null;
  }

  // Returns where the hidden video is looked at from, or null where there is no camera now.
  #rigWithoutVideo(): Rig | null {
    if (this.#turnedRig) return this.#turnedRig;
    const { camera } = this.#momentWithoutVideo();
    return camera && rigOfCamera(camera, this.world.target);
  }

  // ---- moving the camera

  // Has the free view go with the head of the player a viewpoint names, if it names one.
  #lookThroughEyesOf(viewpoint?: Viewpoint): void {
    this.#eyesOf = viewpoint?.eyesOf ?? '';
    this.stage.toggleAttribute('data-eyes', this.#eyesOf !== ''); // there is nothing to drag then
  }

  // Flies from the replay angle out to the free view, or between two places of the free view.
  flyToFreeView(viewpoint?: Viewpoint): void {
    if (this.state === 'flight') return;
    this.#lookThroughEyesOf(viewpoint);
    if (this.isThroughEyes) return; // a cut: his head is nowhere near the way of a flight
    if (this.state === 'free') {
      const to = this.#rigOfViewpoint(viewpoint ?? this.world.viewpoints()[0]);
      this.#startFlight({ from: present(this.#rig), to, goesTo: 'free' });
      return;
    }
    if (this.isVideoOff) {
      const from = this.#rigWithoutVideo();
      if (!from) {
        this.#enterFreeView(this.#rigOfViewpoint(viewpoint ?? this.world.viewpoints()[0]));
        return;
      }
      const to = viewpoint ? this.#rigOfViewpoint(viewpoint) : this.#firstFreeRig(from);
      this.#startFlight({ from, to, goesTo: 'free' });
      return;
    }
    const start = this.#cameraToLeaveFrom();
    if (!start) {
      this.#enterFreeView(this.#rigOfViewpoint(viewpoint ?? this.world.viewpoints()[0]));
      return;
    }
    const from = rigOfCamera(start, this.world.target);
    const to = viewpoint ? this.#rigOfViewpoint(viewpoint) : this.#firstFreeRig(from);
    this.#startFlight({ from, to, leaves: start, goesTo: 'free' });
  }

  // Starts in the free view without a flight: at a viewpoint, or near the shot's own camera.
  showAtOnce(viewpoint?: Viewpoint): void {
    this.#lookThroughEyesOf(viewpoint);
    const { angle } = this.clock;
    const camera = this.#nearestCamera(angle);
    if (viewpoint || !camera) {
      this.#enterFreeView(this.#rigOfViewpoint(viewpoint ?? this.world.viewpoints()[0]));
      return;
    }
    this.#enterFreeView(this.#firstFreeRig(rigOfCamera(camera, this.world.target)));
  }

  // Leaves the free view for the shot without a flight.
  cutToAngle(): void {
    if (this.state === 'free') this.clock.showAngle(this.clock.angle, this.clock.time);
    this.state = 'angle';
    this.stage.dataset.state = 'angle';
    this.showVideo(true);
  }

  // Shows a replay angle with its video, at the present time: by a flight if the run has a camera at
  // both ends, else by a cut.
  flyToAngle(angle: ShownAngle): void {
    if (this.state === 'flight') return;
    const { time } = this.clock;
    const arrival = this.#nearestCamera(angle);
    const isOnVideo = this.state === 'angle' && this.#showsVideo;
    const departure = isOnVideo ? this.clock.momentOnScreen()?.camera : null;
    let from: Rig | null = null;
    if (departure) from = rigOfCamera(departure, this.world.target);
    else if (this.isVideoOff) from = this.#rigWithoutVideo();
    else if (!isOnVideo) from = this.#rig;
    if (!arrival || !from) {
      this.#cut({ angle, time, goesTo: 'angle' });
      return;
    }
    const to = rigOfCamera(arrival, this.world.target);
    this.#startFlight({ from, to, leaves: departure ?? null, meets: arrival, angle, time, goesTo: 'angle' });
  }

  // Returns the present time, or the nearest one at which this angle has a camera.
  #timeWithCamera(angle: ShownAngle): number {
    const times = angle.moments.map((moment) => moment.time);
    if (!times.length) return this.clock.time;
    return Math.min(Math.max(...times), Math.max(Math.min(...times), this.clock.time));
  }

  // Returns the camera of the picture on screen; without one, goes to a moment that has one.
  #cameraToLeaveFrom(): Camera | null {
    const moment = this.clock.momentOnScreen();
    if (moment) return moment.camera;
    const current = this.clock.angle;
    const angle = current.moments.length
      ? current : this.clock.angles.find((candidate) => candidate.moments.length);
    if (!angle) return null;
    const time = this.#timeWithCamera(angle);
    this.clock.showAngle(angle, time);
    return this.clock.momentOf(angle, time)?.camera ?? null;
  }

  // Returns the rig of a viewpoint. `follows`, where it has one, moves the target along with the time.
  #rigOfViewpoint(viewpoint: Viewpoint): FreeRig {
    const rig: FreeRig = { ...viewpoint, ...FREE_LENS };
    return rig.frames ? { ...rig, ...framed(rig, rig.frames(this.clock.time)) } : rig;
  }

  // Returns the first free view: a little round from where the replay's camera stands.
  #firstFreeRig(from: Rig): FreeRig {
    const [nearest] = this.world.viewpoints();
    return this.#rigOfViewpoint({
      ...nearest,
      azimuth: from.azimuth + FIRST_FREE_VIEW.turn,
      elevation: Math.max(nearest.elevation, FIRST_FREE_VIEW.elevation),
    });
  }

  #startFlight(flight: Flight): void {
    const lasts = flightMilliseconds();
    if (lasts === 0) {
      this.#cut(flight);
      return;
    }
    this.#flight = {
      ...flight,
      lasts,
      startedAt: performance.now(),
      wasPlaying: this.clock.isPlaying,
      startsThin: this.isVideoOff,
      zoomFrom: this.#closeUp.zoom,
      zoomTo: this.#zoomAtArrival(flight),
    };
    // the moment stands still while the camera moves
    if (this.clock.isPlaying) this.clock.pause();
    this.#setState('flight');
  }

  // Goes where a flight would end, at once.
  #cut(goal: GoalAngle | GoalFree): void {
    const wasPlaying = this.clock.isPlaying;
    if (wasPlaying) this.clock.pause();
    if (goal.goesTo === 'free') this.#enterFreeView(goal.to);
    else {
      this.clock.showAngle(goal.angle, goal.time);
      this.#land();
    }
    if (wasPlaying) this.clock.play();
  }

  // Arrives at an angle, with its video.
  #land(): void {
    this.#setState('angle');
    this.showVideo(true);
  }

  // Returns the close-up that a flight ends in.
  #zoomAtArrival(flight: Flight): Zoom {
    if (flight.goesTo === 'free' || !this.isCloseUp) return NO_ZOOM;
    const { angle, time } = flight;
    const moment = this.clock.momentOf(angle, time);
    return wantedZoom({ angle, moment, time, world: this.world, present: NO_ZOOM });
  }

  // Swaps the video once the one that is left has faded, and ends the flight when it has arrived and
  // the video it meets is there.
  #advanceFlight(flight: RunningFlight, share: number, hasMetVideo: boolean): void {
    const canSwap = !flight.leaves || share >= LEAVING_ENDS;
    if (flight.goesTo === 'angle' && canSwap && !flight.isSwapped) {
      this.clock.showAngle(flight.angle, flight.time);
      flight.isSwapped = true;
    }
    const waited = performance.now() - flight.startedAt - flight.lasts;
    if (share < 1 || (flight.meets && !hasMetVideo && waited < LONGEST_WAIT)) return;
    this.#flight = null;
    if (flight.goesTo === 'free') this.#enterFreeView(flight.to);
    else this.#land();
    if (flight.wasPlaying) this.clock.play();
  }

  #enterFreeView(rig: FreeRig): void {
    this.clock.enterFreeView();
    this.#rig = { ...rig };
    this.#driftsAlone = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.#setState('free');
    this.showVideo(true); // for the next angle
  }

  #setState(state: StageState): void {
    this.state = state;
    this.stage.dataset.state = state;
    this.onStateChange(state);
  }

  // Returns the rig the viewer may turn by hand, or null. With the video hidden, it starts at the
  // angle's own camera.
  #rigToTurn(): FreeRig | null {
    if (this.isThroughEyes) return null; // his head turns the view
    if (this.state === 'free') return this.#rig;
    if (!this.isVideoOff) return null;
    const start = this.#rigWithoutVideo();
    this.#turnedRig ??= start && { ...start };
    return this.#turnedRig;
  }

  // Turns the 3D while the pointer is held, and moves it nearer or further with the wheel.
  #listenForTurning(): void {
    const { canvas } = this;
    canvas.onpointerdown = (event) => canvas.setPointerCapture(event.pointerId);
    canvas.onpointermove = (event) => {
      const rig = event.buttons ? this.#rigToTurn() : null;
      if (!rig) return;
      this.#driftsAlone = false;
      rig.azimuth -= event.movementX * TURN_PER_PIXEL;
      const elevation = rig.elevation + event.movementY * TURN_PER_PIXEL;
      rig.elevation = Math.min(HIGHEST_ELEVATION, Math.max(LOWEST_ELEVATION, elevation));
    };
    canvas.addEventListener('wheel', (event) => {
      const rig = this.#rigToTurn();
      if (!rig) return;
      event.preventDefault();
      delete rig.frames; // from here on the viewer says how near
      const distance = rig.distance * Math.exp(event.deltaY * ZOOM_PER_WHEEL_STEP);
      rig.distance = Math.min(FURTHEST_DISTANCE, Math.max(NEAREST_DISTANCE, distance));
    }, { passive: false });
  }

  // Returns the angle whose marker the pointer is on, or null.
  #angleUnder({ offsetX, offsetY }: PointerEvent): ShownAngle | null {
    if (!this.#drawnStands) return null;
    const picturePixels = PICTURE_WIDTH / this.canvas.clientWidth;
    const pixel: Pixel = [offsetX * picturePixels, offsetY * picturePixels];
    return standAtPixel(this.#drawnStands.stands, this.#drawnStands.camera, pixel);
  }

  // Returns the id of the player the pointer is on, or whose name it is on; else null.
  #playerUnder({ offsetX, offsetY }: PointerEvent): string | null {
    if (!this.onPickPlayer || !this.lastDrawn || this.state === 'flight') return null;
    const canvasPixels = this.canvas.width / this.canvas.clientWidth;
    const [across, down] = [offsetX * canvasPixels, offsetY * canvasPixels];
    const named = this.#nameBoxes.find((box) => across >= box.left && across <= box.left + box.width
      && down >= box.top && down <= box.top + box.height);
    if (named) return named.id;
    const picturePixels = PICTURE_WIDTH / this.canvas.clientWidth;
    return playerAtPixel(this.lastDrawn, [offsetX * picturePixels, offsetY * picturePixels]);
  }

  // Marks the camera the pointer is on, and flies into it at a click. A click on a player chooses him.
  #listenForMarkers(): void {
    const { canvas } = this;
    let pressed: PointerEvent | null = null;
    canvas.addEventListener('pointermove', (event) => {
      if (event.buttons) return;
      this.hoveredAngle = this.#angleUnder(event);
      this.hoveredPlayer = (!this.hoveredAngle && this.#playerUnder(event)) || '';
      canvas.style.cursor = this.hoveredAngle || this.hoveredPlayer ? 'pointer' : '';
    });
    canvas.addEventListener('pointerleave', () => {
      this.hoveredAngle = null;
      this.hoveredPlayer = '';
    });
    canvas.addEventListener('pointerdown', (event) => { pressed = event; });
    canvas.addEventListener('pointerup', (event) => {
      if (!pressed) return;
      const shift = Math.hypot(event.clientX - pressed.clientX, event.clientY - pressed.clientY);
      pressed = null;
      if (shift > LARGEST_CLICK_SHIFT) return;
      const angle = this.#angleUnder(event);
      const player = angle ? null : this.#playerUnder(event);
      if (player) this.onPickPlayer?.(player);
      if (!angle) return;
      canvas.style.cursor = '';
      this.hoveredAngle = null;
      this.onPick(angle);
    });
  }

  // ---- drawing

  // Draws the present moment. To be called for every picture.
  draw(): void {
    const now = performance.now();
    const elapsed = now - this.#lastDraw;
    this.#lastDraw = now;
    this.#blend = this.#blendNow();
    const look = this.#presentLook(now, elapsed);
    this.#easeZoom(elapsed);
    this.#placeVideo(look);
    clearForPicture(this.context, this.#closeUp.zoom);
    this.lastDrawn = null;
    this.#nameBoxes = [];
    if (this.state === 'angle' && this.#showsVideo) this.#drawVideo();
    if (look.camera) this.#drawWorld(look.camera, look);
  }

  // Returns how to draw now.
  #presentLook(now: number, elapsed: number): Look {
    if (this.state === 'flight' && this.#flight) return this.#lookInFlight(this.#flight, now);
    const eyes = this.isThroughEyes && eyeViewAt(this.world.model, this.#eyesOf, this.clock.time);
    if (eyes) return { camera: eyes.camera, solidity: 1, videoOpacity: 0, time: this.clock.time, eyesOf: this.#eyesOf };
    if (this.state === 'free') {
      const rig = present(this.#rig);
      if (this.#driftsAlone && this.clock.isPlaying) {
        rig.azimuth += (DRIFT_PER_SECOND * elapsed) / 1000;
      }
      this.#easeFraming(rig, elapsed);
      if (rig.follows) rig.target = rig.follows(this.clock.time);
      return { camera: cameraOfRig(rig), solidity: 1, videoOpacity: 0, time: this.clock.time };
    }
    if (!this.#showsVideo) {
      // the ground takes the video's place; the pose and the ball are drawn as they were on it
      const { camera, time } = this.#momentWithoutVideo();
      const turned = this.#turnedRig && cameraOfRig(this.#turnedRig);
      return { camera: turned ?? camera, solidity: 1, bodySolidity: 0, videoOpacity: 0, time };
    }
    const moment = this.#momentOnVideo();
    return { camera: null, time: this.clock.time, ...moment, solidity: 0, videoOpacity: 1 };
  }

  // Brings a free view that frames the players part of the way to where they fill the picture.
  #easeFraming(rig: FreeRig, elapsed: number): void {
    const { frames } = rig;
    if (!frames) return;
    const wanted = framed(rig, frames(this.clock.time));
    const share = 1 - Math.exp(-elapsed / FRAMING_MILLISECONDS);
    rig.target = mix(rig.target, wanted.target, share);
    rig.distance = mix(rig.distance, wanted.distance, share);
  }

  // Returns the moment of the picture on the stage: while two are blended, between theirs.
  #momentOnVideo(): SeenMoment | null {
    if (!this.#blend) return this.clock.momentOnScreen();
    const { before, share } = this.#blend;
    return momentAtFrame(this.clock.angle, before.number + share);
  }

  // Returns the two pictures to blend now, or null.
  #blendNow(): Blend | null {
    const { clock } = this;
    const isWanted = this.isBlending && clock.isPlaying && this.state === 'angle' && this.#showsVideo;
    return isWanted ? this.frameBlend.update(clock.shown, clock.picturesPerSecond) : null;
  }

  #lookInFlight(flight: RunningFlight, now: number): Look {
    const share = Math.min(1, (now - flight.startedAt) / flight.lasts);
    const camera = cameraOfRig(mixRigs(flight.from, flight.to, smoothStep(0, 1, share)));
    const leaving = flight.leaves ? 1 - smoothStep(0, LEAVING_ENDS, share) : 0;
    const isMet = flight.meets && flight.isSwapped && this.clock.isPictureReady();
    if (isMet) flight.metAt ??= now;
    const shown = isMet ? smoothStep(0, SHOWING_MILLISECONDS, now - (flight.metAt ?? now)) : 0;
    const arriving = Math.min(shown, smoothStep(ARRIVING_STARTS, 1, share));
    const time = flight.time ?? this.clock.time;
    const solidity = 1 - Math.max(leaving, arriving);
    this.#advanceFlight(flight, share, arriving === 1);
    return {
      camera,
      time,
      solidity,
      bodySolidity: flight.startsThin ? this.#solidityFromThin(flight, share) : solidity,
      videoOpacity: Math.max(leaving, arriving),
      cardCamera: leaving > 0 ? flight.leaves : flight.meets,
    };
  }

  // Returns how solid the bodies are in a flight that starts where they are drawn thin.
  #solidityFromThin(flight: Flight, share: number): number {
    return flight.goesTo === 'free' ? smoothStep(0, 1, share) : 0;
  }

  // Puts the video where it belongs: flat on the stage at an angle, and in flight as a card that
  // stands in the 3D at the player's distance, in front of the camera that took it.
  #placeVideo({ camera, videoOpacity, cardCamera }: Look): void {
    let corners: readonly Pixel[] = PICTURE_CORNERS;
    let opacity = videoOpacity;
    if (camera && cardCamera && opacity > 0) {
      const depth = depthOf(cardCamera, this.world.target);
      const card = PICTURE_CORNERS.map((corner) => pointAtPixel(cardCamera, corner, depth));
      const seenCorners = card.map((corner) => toPicture(camera, corner));
      if (seenCorners.every(isTruthy)) corners = seenCorners;
      else opacity = 0;
    }
    this.video.style.opacity = String(opacity);
    if (opacity === 0) return;
    const { clientWidth, clientHeight } = this.stage;
    const pixelsPerPicturePixel = clientWidth / PICTURE_WIDTH;
    const placed = corners.map((corner) => (
      eachAxis(zoomedPoint(this.#closeUp.zoom, corner), (value) => value * pixelsPerPicturePixel)
    ));
    this.video.style.transform = transformOntoCorners(clientWidth, clientHeight, placed);
  }

  // Draws the video's picture under the drawing. The video itself lies behind the canvas, but the
  // browser shows its next picture a moment before or after the canvas changes: while the camera
  // swings, the pose would then be beside the player.
  #drawVideo(): void {
    if (this.video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
    const drawWhole = (picture: HTMLVideoElement | HTMLCanvasElement) => (
      this.context.drawImage(picture, 0, 0, PICTURE_WIDTH, PICTURE_HEIGHT)
    );
    if (!this.#blend) {
      drawWhole(this.video);
      return;
    }
    const { before, after, share } = this.#blend;
    drawWhole(before.canvas);
    this.context.globalAlpha = share;
    drawWhole(after.canvas);
    this.context.globalAlpha = 1;
  }

  // Draws the present moment through a camera, with the labels last.
  #drawWorld(
    camera: Camera, { solidity, bodySolidity = solidity, time, misses, videoOpacity, eyesOf }: Look,
  ): void {
    const { context, clock } = this;
    drawGround(context, camera, { solidity, showsLines: this.showsLines });
    this.#drawCameras(camera, time, bodySolidity === 1 && !eyesOf);
    const isWanted = this.showsPose && (clock.angle.isInMotion || !this.#showsVideo);
    if (!isWanted && bodySolidity === 0) return;
    const all = this.world.at(time, misses, sightingsOn(clock.angle, time, videoOpacity));
    const things = eyesOf ? withoutHeadOf(all, eyesOf) : all;
    const drawn: LastDrawn = {
      camera, time, zoom: this.#closeUp.zoom, players: things.players, names: [],
    };
    this.lastDrawn = drawn;
    drawAction(context, camera, things, { solidity: bodySolidity, smallestBall: this.smallestBall });
    if (this.#showsLabelsNow) drawn.names = this.#drawLabels(drawn, things.labels);
  }

  // Draws the replay cameras in the free 3D. The one under the pointer shows what it sees; without
  // one, it is the angle that was last on screen.
  #drawCameras(camera: Camera, time: number, isWanted: boolean): void {
    this.#drawnStands = null;
    if (!isWanted) return;
    const chosen = this.showsFootprint ? [this.hoveredAngle ?? this.clock.angle] : [];
    const stands = this.#stands.at(time, chosen);
    drawStands(this.context, camera, stands, { showsNames: this.#showsLabelsNow });
    this.#drawnStands = { stands, camera };
  }

  // Whether the picture on the stage has its labels now.
  get #showsLabelsNow(): boolean {
    const isOnVideo = this.state === 'angle' && this.#showsVideo;
    return areLabelsShown({ isOnVideo, showsLabels: this.showsLabels });
  }

  // Draws the labels whose points are on the stage: one at the edge would name nobody to be seen.
  // Returns the boxes of the names.
  #drawLabels(drawn: DrawnPicture, allLabels: readonly Label<Place>[]): readonly PlayerBox[] {
    const { camera } = drawn;
    const labels = allLabels.filter((label) => this.#isLabelWanted(label));
    const pixelsPerPicturePixel = this.canvas.width / PICTURE_WIDTH;
    const onCanvas = (place: Place): Pixel | null => {
      const pixel = depthOf(camera, place) > 0 && toPicture(camera, place);
      const point = pixel && zoomedPoint(this.#closeUp.zoom, pixel);
      return point && isInPicture(point) 
        ? eachAxis(point, (value) => value * pixelsPerPicturePixel) : null;
    };
    const seen = labels.flatMap((label): Label<Pixel>[] => {
      const point = onCanvas(label.point);
      if (!point) return [];
      if (!label.ends) return [{ ...label, point }];
      const [start, end] = [onCanvas(label.ends[0]), onCanvas(label.ends[1])];
      return start && end ? [{ ...label, point, ends: [start, end] }] : [];
    });
    const bodies = THEME.labels.avoidsPlayers ? boxesOfPlayers(drawn) : [];
    const scaled = bodies.map(({ id, left, top, width, height }) => ({
      id,
      left: left * pixelsPerPicturePixel,
      top: top * pixelsPerPicturePixel,
      width: width * pixelsPerPicturePixel,
      height: height * pixelsPerPicturePixel,
    }));
    const { chosenPlayer } = this;
    this.#nameBoxes = drawLabels(this.context, seen, { chosenPlayer, bodies: scaled });
    return this.#nameBoxes;
  }

  // Whether a label is drawn. Names only where they are switched on; in the new look only the main
  // players have theirs all the time.
  #isLabelWanted(label: Label<Place>): boolean {
    if (label.tone === 'name' && !this.showsNames) return false;
    if (label.tone !== 'name' || THEME.labels.namesEveryone || label.isMain) return true;
    return label.id === this.chosenPlayer || label.id === this.hoveredPlayer;
  }

  // Moves the close-up part of the way to where it should be; after a cut, all the way. In a flight
  // it goes along with the camera, and it stays while the viewer turns the 3D of a hidden video.
  #easeZoom(elapsed: number): void {
    if (this.#flight) {
      const { startedAt, lasts, zoomFrom, zoomTo, angle: next } = this.#flight;
      const share = smoothStep(0, 1, (performance.now() - startedAt) / lasts);
      this.#closeUp.zoom = mixedZoom(zoomFrom, zoomTo, share);
      if (next) this.#zoomedAngle = next;
      return;
    }
    if (this.#turnedRig) return;
    const { clock, world, state } = this;
    const { angle, time } = clock;
    const moment = this.isVideoOff ? clock.momentBetweenPictures() : this.#momentOnVideo();
    const isClose = state === 'angle' && this.isCloseUp;
    const wanted = isClose
      ? wantedZoom({ angle, moment, time, world, present: this.#closeUp.zoom }) : NO_ZOOM;
    const isCut = state === 'angle' && this.#zoomedAngle !== angle;
    if (state === 'angle') this.#zoomedAngle = angle;
    if (isCut) this.#closeUp.zoom = wanted;
    const isStepping = state === 'angle' && this.#showsVideo && !this.#blend;
    this.#closeUp.follow(wanted, { elapsed, picture: isStepping ? clock.shown.count : null, clock });
  }
}
