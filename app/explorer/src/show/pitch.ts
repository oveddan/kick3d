// The pitch in metres: origin mid goal line, x into the pitch, y along the goal line, z up.
// Sizes are the laws of the game for a 105 x 68 m pitch.
import { eachAxis } from './space.js';
import type { Place } from './space.js';

const PITCH_LENGTH = 105;
const PITCH_WIDTH = 68;
const GOAL_WIDTH = 7.32;
const GOAL_HEIGHT = 2.44;
const GOAL_DEPTH = 2; // of the net on the grass, a usual size
const PENALTY_AREA = { depth: 16.5, width: 40.32 };
const GOAL_AREA = { depth: 5.5, width: 18.32 };
const PENALTY_SPOT = 11;
const ARC_RADIUS = 9.15; // of the centre circle and the arc at the penalty area
const LINE_WIDTH = 0.12;
const HALF_LINE = LINE_WIDTH / 2; // the sizes above are to a line's outer edge, its middle is this far in
const STEP = 1; // lines are cut in pieces of about this length, so that a lens can bend them
const CIRCLE_PIECES = 48;
const STRIPES = 20; // of mown grass, along the pitch
const GRASS_MARGIN = 5; // of grass outside the lines
const NET_SPACING = 0.4; // wider than a real net, which would be a grey blur

// Returns points along a straight line, about a metre apart.
function straight(from: Place, to: Place): Place[] {
  const length = Math.hypot(...from.map((value, axis) => to[axis] - value));
  const pieces = Math.max(1, Math.round(length / STEP));
  return Array.from({ length: pieces + 1 }, (_, piece) => (
    eachAxis(from, (value, axis) => value + ((to[axis] - value) * piece) / pieces)
  ));
}

// Returns points along a circle on the grass, between two angles in radians.
function arc(
  centreX: number, centreY: number, radius: number, start: number, end: number,
): Place[] {
  return Array.from({ length: CIRCLE_PIECES + 1 }, (_, piece): Place => {
    const angle = start + ((end - start) * piece) / CIRCLE_PIECES;
    return [centreX + radius * Math.cos(angle), centreY + radius * Math.sin(angle), 0];
  });
}

// Returns the three lines of a box in front of a goal.
function box({ depth, width }: { depth: number; width: number }): Place[][] {
  const front = depth - HALF_LINE;
  const side = width / 2 - HALF_LINE;
  return [
    straight([0, -side, 0], [front, -side, 0]),
    straight([front, -side, 0], [front, side, 0]),
    straight([front, side, 0], [0, side, 0]),
  ];
}

// Returns the lines of the half in front of this goal.
function halfLines(): Place[][] {
  const side = PITCH_WIDTH / 2 - HALF_LINE;
  const halfway = PITCH_LENGTH / 2;
  const arcAngle = Math.acos((PENALTY_AREA.depth - HALF_LINE - PENALTY_SPOT) / ARC_RADIUS);
  return [
    straight([HALF_LINE, -side, 0], [HALF_LINE, side, 0]),
    straight([0, -side, 0], [halfway, -side, 0]),
    straight([0, side, 0], [halfway, side, 0]),
    ...box(PENALTY_AREA),
    ...box(GOAL_AREA),
    arc(PENALTY_SPOT, 0, ARC_RADIUS, -arcAngle, arcAngle),
    arc(PENALTY_SPOT, 0, HALF_LINE, 0, 2 * Math.PI),
  ];
}

// Returns the same lines at the other end of the pitch.
function atOtherEnd(lines: readonly (readonly Place[])[]): Place[][] {
  return lines.map((points) => (
    points.map(([along, across, up]): Place => [PITCH_LENGTH - along, across, up])
  ));
}

// Returns all painted lines, each a list of points.
function allLines(): Place[][] {
  const side = PITCH_WIDTH / 2 - HALF_LINE;
  const halfway = PITCH_LENGTH / 2;
  return [
    ...halfLines(),
    ...atOtherEnd(halfLines()),
    straight([halfway, -side, 0], [halfway, side, 0]),
    arc(halfway, 0, ARC_RADIUS - HALF_LINE, 0, 2 * Math.PI),
  ];
}

// Returns the threads of the net: down the back, along it, and over the two sides.
function netThreads(): Place[][] {
  const side = GOAL_WIDTH / 2;
  const threads: Place[][] = [];
  for (let across = -side; across <= side; across += NET_SPACING) {
    threads.push([[0, across, GOAL_HEIGHT], [-GOAL_DEPTH, across, 0]]);
  }
  for (let share = 0; share <= 1; share += NET_SPACING / GOAL_HEIGHT) {
    const behind = -GOAL_DEPTH * share;
    const height = GOAL_HEIGHT * (1 - share);
    threads.push([[behind, -side, height], [behind, side, height]]);
    for (const post of [-side, side]) threads.push([[0, post, height], [behind, post, height]]);
  }
  return threads;
}

// Returns the mown stripes of the grass, each with four corners.
function grassStripes(): Place[][] {
  const width = (PITCH_LENGTH + 2 * GRASS_MARGIN) / STRIPES;
  const side = PITCH_WIDTH / 2 + GRASS_MARGIN;
  return Array.from({ length: STRIPES }, (_, stripe) => {
    const near = -GRASS_MARGIN + stripe * width;
    return [[near, -side, 0], [near + width, -side, 0], [near + width, side, 0], [near, side, 0]];
  });
}

export const PITCH = {
  // how far the grass goes: along x from start to end, along y to `side` on both sides
  grass: {
    start: -GRASS_MARGIN, end: PITCH_LENGTH + GRASS_MARGIN, side: PITCH_WIDTH / 2 + GRASS_MARGIN,
  },
  lineWidth: LINE_WIDTH,
  lines: allLines(),
  stripes: grassStripes(),
  goalFrame: [
    straight([0, -GOAL_WIDTH / 2, 0], [0, -GOAL_WIDTH / 2, GOAL_HEIGHT]),
    straight([0, -GOAL_WIDTH / 2, GOAL_HEIGHT], [0, GOAL_WIDTH / 2, GOAL_HEIGHT]),
    straight([0, GOAL_WIDTH / 2, GOAL_HEIGHT], [0, GOAL_WIDTH / 2, 0]),
  ],
  net: netThreads(),
};
