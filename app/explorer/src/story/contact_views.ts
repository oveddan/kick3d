// Which part of a picture shows the contact: the kicker with the ball for the whole card, and the foot with the ball for
// the small picture in its corner. Pure. Worked out once from the joints and the ball at contact, so that nothing shakes.
import { PICTURE_HEIGHT, PICTURE_WIDTH } from '../show/camera_math.js';
import type { Pixel } from '../show/space.js';
import type { BallSightings } from './ball_sightings.js';
import type { Clip, PictureBox } from './story_model.js';

export interface Area { readonly left: number; readonly top: number; readonly width: number; readonly height: number } // in pixels of a 1920 x 1080 picture
export interface ContactView {
  readonly wide: Area; // as wide for its height as a card
  readonly foot: Area | null; // a square; null where the clip is a close-up already
}
export type ContactViews = ReadonlyMap<number, ContactView>; // by shot
export const WHOLE_PICTURE: Area = { left: 0, top: 0, width: PICTURE_WIDTH, height: PICTURE_HEIGHT };

const LEGS_IN_CARD = 2.7; // lower legs that the card is high: each is more than a third of it
const [KNEES, ANKLES] = [[13, 14], [15, 16]] as const; // among the joints
const STANDING = 0.75; // a box narrower than this for its height is a man on his feet: the ball is at its lower end
const LEAST_HEIGHT = 110; // pixels: closer in there is nothing more to see
const CLOSE_ALREADY = 480; // pixels: a kicker as tall as this needs no small picture

// Returns an area of this height round a point, as wide for it as asked, moved to lie inside the picture.
function areaRound([across, down]: Pixel, wantedHeight: number, ratio: number): Area {
  const height = Math.min(PICTURE_HEIGHT, Math.max(LEAST_HEIGHT, wantedHeight));
  const width = height * ratio;
  return { width, height, left: Math.max(0, Math.min(PICTURE_WIDTH - width, across - width / 2)), top: Math.max(0, Math.min(PICTURE_HEIGHT - height, down - height / 2)) };
}
const between = (first: Pixel, second: Pixel, share: number): Pixel => [first[0] + (second[0] - first[0]) * share, first[1] + (second[1] - first[1]) * share];
const apart = (first: Pixel, second: Pixel) => Math.hypot(first[0] - second[0], first[1] - second[1]);
const RATIO = PICTURE_WIDTH / PICTURE_HEIGHT;

// Returns the view with the leg that is at the ball.
function viewByLeg(joints: readonly (Pixel | null)[], ball: Pixel): ContactView | null {
  const legs = ANKLES.flatMap((ankle, side) => {
    const [foot, knee] = [joints[ankle], joints[KNEES[side] ?? 13]];
    return foot && knee ? [{ foot, knee, off: apart(foot, ball) }] : [];
  }).sort((first, second) => first.off - second.off);
  const leg = legs[0];
  if (!leg) return null;
  const longest = Math.max(...legs.map(({ foot, knee }) => apart(foot, knee))); // the other may be seen from its end
  const middle = between(ball, leg.foot, 0.5);
  return { wide: areaRound(between(middle, leg.knee, 0.45), Math.max(longest * LEGS_IN_CARD, leg.off * 2.2), RATIO), foot: areaRound(middle, Math.max(longest * 1.7, leg.off * 2), 1) };
}
function viewByBox({ left, top, right, bottom }: PictureBox): ContactView {
  const [width, height, middle] = [right - left, bottom - top, (left + right) / 2];
  if (width / height > STANDING) { // in the air or lying: where the foot is cannot be told from the box
    return { wide: areaRound([middle, (top + bottom) / 2], Math.max(height * 1.1, width * 1.1 / RATIO), RATIO), foot: areaRound([middle, (top + bottom) / 2], Math.max(width, height) * 1.1, 1) };
  }
  return { wide: areaRound([middle, bottom - height * 0.36], height * 0.88, RATIO), foot: areaRound([middle, bottom - height * 0.2], Math.max(height * 0.6, width), 1) };
}
const boxOf = (joints: readonly (Pixel | null)[]): PictureBox => {
  const found = joints.filter((joint) => joint !== null);
  const [across, down] = [found.map(([value]) => value), found.map(([, value]) => value)];
  return { left: Math.min(...across), right: Math.max(...across), top: Math.min(...down), bottom: Math.max(...down) };
};

export function contactViewsOf(views: readonly Clip[], balls: BallSightings): ContactViews {
  return new Map(views.flatMap(({ shot, joints, kickerBox }): [number, ContactView][] => {
    const box = joints ? boxOf(joints) : kickerBox;
    if (!box) return [];
    const ball = balls.get(shot)?.centre;
    const view = (joints && ball && viewByLeg(joints, ball)) ?? viewByBox(box);
    return [[shot, box.bottom - box.top > CLOSE_ALREADY ? { ...view, foot: null } : view]];
  }));
}
