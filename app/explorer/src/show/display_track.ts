// A player's motion as it is drawn: without the joints that fail the rule (confidence.ts), repaired
// where a joint jumps away for a moment (body_repair.ts), smoothed (smoothing.ts), and with two more
// points behind his joints: the middle of his head, and the tip of the pointer that shows where he
// faces.
import { repairedBodies } from './body_repair.js';
import { sureJoints } from './confidence.js';
import { facingOf, headCentre, pointerTip, steadyDirections } from './head.js';
import { lengthOf, minus } from './kick_numbers.js';
import { isPlacedFromBall } from './placed_from_ball.js';
import { hasMotion, isKickingLeg } from './scene_model.js';
import type { Body, Joint, Motion, Player, SceneModel } from './scene_model.js';
import { smoothedPoints } from './smoothing.js';

// Returns the bodies with every joint smoothed over time.
function smoothedBodies(times: readonly number[], bodies: readonly Body[]): Joint[][] {
  const paths = bodies[0].map((_, joint) => smoothedPoints(times, bodies.map((body) => body[joint])));
  return bodies.map((_, instant) => paths.map((path) => path[instant]));
}

// Returns a player's joints with those that fail the rule left out or, with `isRepaired`, put between
// their neighbours. His kicking leg stays as measured round the kick: it is what the page is about,
// and nothing between two instants tells where so fast a foot was. A joint that the ball placed is there as
// the ball has it, for its neighbours in time to lead to it.
function rulingBodies(player: Player, isRepaired: boolean): Body[] {
  const { times } = player;
  const sure = times.map((time, instant) => sureJoints(player, instant).map((joint, index) => (
    isPlacedFromBall(player, time, index) ? player.joints[instant][index] : joint
  )));
  if (!isRepaired) return sure;
  return repairedBodies(times, sure, (instant, joint) => (
    isKickingLeg(player, times[instant], joint) || isPlacedFromBall(player, times[instant], joint)
  ));
}

interface TrackChoices {
  readonly isSmooth: boolean;
  readonly isRepaired?: boolean;
  readonly isWhole?: boolean; // just what was measured, with the joints that fail the rule
}

// Returns the motion of a player for drawing. What the ball placed is only in the whole one: it is not drawn
// like the rest (scene_world.ts).
export function displayTrack(
  player: Player, { isSmooth, isRepaired = false, isWhole = false }: TrackChoices,
): Motion {
  if (!hasMotion(player)) return { times: [], joints: [] };
  const { times } = player;
  const measured = isWhole ? player.joints : rulingBodies(player, isRepaired);
  const bodies = isSmooth ? smoothedBodies(times, measured) : measured;
  const directions = steadyDirections(times, measured.map(facingOf), isSmooth);
  const centres = measured.map(headCentre);
  const heads = isSmooth ? smoothedPoints(times, centres) : centres;
  return {
    times,
    joints: bodies.map((body, instant) => [
      ...body.map((joint, index) => (
        !isWhole && isPlacedFromBall(player, times[instant], index) ? null : joint
      )),
      heads[instant], pointerTip(heads[instant], directions[instant]),
    ]),
  };
}

const SAME_PLACE = 0.03; // metres between two places of a joint that look like one

// Whether a joint is drawn where it was measured. Both are [x, y, z] or null.
export const isSamePlace = (drawn: Joint, measured: Joint): boolean => (
  drawn !== null && measured !== null && lengthOf(minus(drawn, measured)) < SAME_PLACE
);

// What the repair does: the instants with a joint that is moved or taken out, and the joints moved,
// filled in and taken out.
interface RepairCounts {
  readonly instants: number;
  readonly moved: number;
  readonly filled: number;
  readonly notDrawn: number;
}

// Returns what the repair does to all players of a scene.
export function repairCounts(model: SceneModel): RepairCounts {
  const counts = { instants: 0, moved: 0, filled: 0, notDrawn: 0 };
  for (const player of model.players.filter(hasMotion)) {
    const before = rulingBodies(player, false);
    rulingBodies(player, true).forEach((body, instant) => {
      const pairs = body.map((drawn, joint) => ({ drawn, measured: before[instant][joint] }));
      const isMoved = ({ drawn, measured }: { drawn: Joint; measured: Joint }) => (
        drawn !== null && measured !== null && lengthOf(minus(drawn, measured)) > 0
      );
      const moved = pairs.filter(isMoved).length;
      const notDrawn = pairs.filter(({ drawn, measured }) => measured && !drawn).length;
      counts.moved += moved;
      counts.notDrawn += notDrawn;
      counts.filled += pairs.filter(({ drawn, measured }) => drawn && !measured).length;
      counts.instants += moved + notDrawn > 0 ? 1 : 0;
    });
  }
  return counts;
}
