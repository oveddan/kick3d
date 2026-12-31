// What is drawn on the clips beside a 3D result: the result itself, put back onto each picture through that picture's camera.
import { projectIn } from '../geometry.js';
import { ballSeen, findersOf, outlineOf } from '../live/ball_path.js';
import type { Crop } from '../live/clip_at_time.js';
import { bodyInPicture, cropOfMove, measuredBallInPicture } from '../live/clip_at_time.js';
import { positionInPicture } from '../live/ball_sights.js';
import type { BallEvent, BodyJoints, Box, PictureJoints } from '../live/live_events.js';
import { middleOf, spanOf } from '../live/pitch_3d.js';
import { kickerBox } from '../live/run_facts.js';
import type { Run } from '../live/run_model.js';
import type { PlayedScene } from '../live/scene_play.js';
import { poseOf } from '../live/scene_play.js';
import type { SourceView } from '../live/source_views.js';
import { jointsPlacedFromBall } from '../show/placed_from_ball.js';
import type { Pixel } from '../show/space.js';
import { present } from '../show/type_helpers.js';
import { roleColour } from './draw_move_3d.js';
import type { PageKit } from './page_kit.js';
import { HD } from './page_kit.js';

export interface MarkedBody {
  readonly joints: PictureJoints;
  readonly colour: string;
  readonly faint?: ReadonlySet<number>; // placed by the ball and measured by no view: the limbs to them are faint, as in 3D
}
export interface Marks {
  readonly bodies: readonly MarkedBody[];
  readonly ball: { readonly centre: Pixel; readonly radius: number } | null;
  readonly outline?: readonly Pixel[] | null; // of the ball as its finder gave it: in place of the ring
}
export interface SourceMarks {
  readonly shape: 'tall' | 'wide'; // of a clip
  readonly cropAt: (view: SourceView, instant: number) => Crop | null;
  readonly marksAt: (view: SourceView, instant: number, frame: number) => Marks;
  readonly noteOf?: (shot: number) => string; // beside the number of the shot
}
const seenOnly = (points: PictureJoints) => points.filter((point) => point !== null);
const middleOfAll = (points: readonly Pixel[]): Pixel => [middleOf(points.map(([across]) => across)), middleOf(points.map(([, down]) => down))];
const sizeOf = (points: readonly Pixel[]) => (points.length ? [spanOf(points.map(([across]) => across)), spanOf(points.map(([, down]) => down))] as const : [0, 0] as const);

const BODY_ROOM = 1.25; // times his size in the picture
const BODY_SHAPE = 0.8; // width over height
// The kicker's body, and the ball where the view saw it.
export function bodyMarks(run: Run, bodyAt: (time: number) => BodyJoints | null, colour: string): SourceMarks {
  const heights = new Map<SourceView, number>(); // one size through the kick, so that the clip does not breathe
  const pixelsOf = (view: SourceView, instant: number): PictureJoints => {
    const camera = view.cameras[instant];
    return camera ? (bodyAt(present(view.times[instant])) ?? []).map((joint) => joint && projectIn(camera, joint, HD)) : [];
  };
  const heightFor = (view: SourceView) => {
    const sizes = view.times.map((_, instant) => sizeOf(seenOnly(pixelsOf(view, instant))));
    return BODY_ROOM * Math.max(...sizes.map(([width, height]) => Math.max(width / BODY_SHAPE, height)));
  };
  return {
    shape: 'tall',
    cropAt: (view, instant) => {
      const seen = seenOnly(pixelsOf(view, instant));
      if (!seen.length) return null;
      if (view.why !== null) return roundBoth(seen, kickerBox(run, view.shot));
      const height = heights.get(view) ?? heightFor(view);
      heights.set(view, height);
      return { centre: middleOfAll(seen), width: BODY_SHAPE * height, height };
    },
    marksAt: (view, instant, frame) => ({ bodies: [{ joints: pixelsOf(view, instant), colour }], ball: ballSeen(run.ball, view.shot, frame, view.cameras[instant] ?? null) }),
  };
}

// Returns what holds the body and the man himself: in a view that was left out they can be far apart.
function roundBoth(body: readonly Pixel[], box: Box | null): Crop {
  const all: Pixel[] = [...body, ...(box ? [[box[0], box[1]], [box[2], box[3]]] as const : [])];
  const [width, height] = sizeOf(all);
  return { centre: middleOfAll(all), width: BODY_ROOM * width, height: BODY_ROOM * height };
}

const LEAST_BALL_CROP = [170, 110] as const; // pixels of the picture
const ROUND_PATH = [110, 80] as const;
// The ball of the kick, with all of its way in the picture.
export function ballMarks(ball: BallEvent): SourceMarks {
  return {
    shape: 'wide',
    cropAt: ({ shot, cameras }) => {
      const itsView = ball.views.find((view) => view.shot === shot);
      const camera = cameras[0];
      const contact = itsView?.xy ?? (camera && positionInPicture(ball, camera)) ?? null;
      const path = seenOnly([contact, ...(ball.launch?.use && itsView?.at_contact ? itsView.flight.map(({ xy }) => xy) : [])]);
      if (!path.length) return null;
      const [width, height] = sizeOf(path);
      return { centre: middleOfAll(path), width: Math.max(LEAST_BALL_CROP[0], width + ROUND_PATH[0]), height: Math.max(LEAST_BALL_CROP[1], height + ROUND_PATH[1]) };
    },
    marksAt: (view, instant, frame) => ({ bodies: [], ball: ballSeen(ball, view.shot, frame, view.cameras[instant] ?? null), outline: outlineOf(ball, view.shot, frame) }),
    noteOf: (shot) => { const itsView = ball.views.find((view) => view.shot === shot); return itsView?.at_contact ? findersOf(ball, itsView) : ''; },
  };
}

// Everybody in the whole move and the ball, close enough to see who has it.
export const moveMarks = (shown: PlayedScene, kit: PageKit): SourceMarks => ({
  shape: 'wide', cropAt: (view, instant) => cropOfMove(shown, view, instant),
  marksAt: (view, instant) => {
    const centre = measuredBallInPicture(shown, view, instant);
    const time = present(view.times[instant]);
    const bodies = shown.players.map((player) => ({ joints: bodyInPicture(view, instant, poseOf(player, time, shown.longestStep)), colour: roleColour(player.role, kit), faint: jointsPlacedFromBall(player, time) }));
    return { bodies: bodies.filter(({ joints }) => joints.length), ball: centre && { centre, radius: 8 } };
  },
});
