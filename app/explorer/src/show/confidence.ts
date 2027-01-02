// The one rule for what is sure enough to be drawn. The video, the tiles and the free 3D all go
// through it. A field a scene does not have doubts nothing: such a scene is drawn whole.
//   a joint   needs so many views that measured it. One that the ball placed has none, whatever the limit:
//             it is drawn faint (placed_from_ball.ts), like what the viewer asks to see of the rest
//   a player  on a video needs a pose close enough to his own 2D joints there, for his size in the
//             picture (picture_fit.ts)
import { isPlacedFromBall } from './placed_from_ball.js';
import { bodyAtTime } from './scene_model.js';
import type { Joint, Misses, Player, SceneModel } from './scene_model.js';
import { numberSetting } from './settings.js';

type Measured = Pick<Player, 'times' | 'joints'> & Partial<Pick<Player, 'support' | 'placedFromBall'>>;

// Whether a joint was measured in enough views at an instant.
function isSupported(player: Measured, instant: number, joint: number): boolean {
  if (isPlacedFromBall(player, player.times[instant], joint)) return false;
  const views = player.support?.[instant]?.[joint];
  return views === undefined || views === null || views >= numberSetting('min_views');
}

// Returns a player's joints at an instant, null in place of those that fail the rule.
export function sureJoints(player: Measured, instant: number): Joint[] {
  return player.joints[instant].map((joint, index) => (
    isSupported(player, instant, index) ? joint : null
  ));
}

// Whether a player's pose is close enough to him in a picture. There are no `misses` where there is no
// picture behind him.
export const fitsPicture = (misses: Misses | null | undefined, playerId: string): boolean => (
  !misses?.[playerId]
);

// Returns {pictures, joints}: the shares, from 0 to 1, that the rule hides in a scene.
export function hiddenShares(model: SceneModel): { pictures: number; joints: number } {
  const joints = { all: 0, hidden: 0 };
  const pictures = { all: 0, hidden: 0 };
  for (const player of model.players) {
    player.joints.forEach((body, instant) => {
      const sure = sureJoints(player, instant);
      joints.all += body.filter(Boolean).length;
      joints.hidden += body.filter((joint, index) => joint && !sure[index]).length;
    });
    for (const { time, misses } of model.angles.filter((angle) => angle.isInMotion)
      .flatMap((angle) => angle.moments)) {
      if (!bodyAtTime(player, time)) continue;
      pictures.all += 1;
      if (!fitsPicture(misses, player.id)) pictures.hidden += 1;
    }
  }
  const shareOf = ({ all, hidden }: { all: number; hidden: number }) => (all ? hidden / all : 0);
  return { pictures: shareOf(pictures), joints: shareOf(joints) };
}
