// Where a whole move ends: with the players' 3D, and for all of them at once.
import { hasMotion, isWholeMove } from './scene_model.js';
import type { Player, SceneModel } from './scene_model.js';

// Players whose 3D stops within this long of the last one's are there to the end, and their last moments
// are loose ends. In the scenes of the menu it is up to 0.64 s (the scorer in the Serie A one). Whoever
// stops earlier left the picture during the move, which goes on without him.
const LONGEST_LOOSE_END = 0.7; // seconds

// Returns the last time at which everybody who is there to the end is still there, but never one before the
// scene's last event; or null where the scene has no 3D of anybody.
export function endOfMove({ players, events }: Pick<SceneModel, 'players' | 'events'>): number | null {
  const ends = players.filter(hasMotion).map(({ times }) => times[times.length - 1]);
  if (!ends.length) return null;
  const last = Math.max(...ends);
  const firstOfLast = Math.min(...ends.filter((end) => last - end <= LONGEST_LOOSE_END));
  return Math.max(firstOfLast, ...events.map(({ time }) => time));
}

// Returns a player without what comes after a time.
function playerUntil(player: Player, end: number): Player {
  const count = player.times.filter((time) => time <= end).length;
  return {
    ...player,
    times: player.times.slice(0, count),
    joints: player.joints.slice(0, count),
    support: player.support && player.support.slice(0, count),
  };
}

// Returns a whole move without the loose ends after its end, so that nobody disappears before it starts
// again. The timeline, the chart and the loop all follow from it. Any other scene is returned as it is.
export function withoutLooseEnds(model: SceneModel): SceneModel {
  const end = isWholeMove(model) && !model.comparison ? endOfMove(model) : null;
  if (end === null) return model;
  return {
    ...model,
    players: model.players.map((player) => playerUntil(player, end)),
    ball: model.ball && {
      ...model.ball,
      points: model.ball.points.filter(({ time }) => time <= end),
      ...(model.ball.filled && { filled: model.ball.filled.filter(({ time }) => time <= end) }),
    },
  };
}
