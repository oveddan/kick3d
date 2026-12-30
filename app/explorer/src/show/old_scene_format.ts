// The types of a scene file older than the format kick3d-scene: what old_scene.ts reads of it. Metres and
// seconds, and time 0 at the shot, as in the format.
import type { StoredCamera } from '../geometry.js';
import type { Place } from './space.js';

export interface OldScene {
  readonly players: readonly OldPlayer[];
  readonly ball: readonly { readonly t: number; readonly xyz: Place }[];
  readonly events: readonly { readonly name: string; readonly t: number }[];
  readonly cameras: {
    readonly at_pass?: readonly OldCamera[]; // only where the scene has a pass
    readonly at_shot?: readonly OldCamera[];
  };
  readonly quality?: OldQuality;
}

export interface OldPlayer {
  readonly role: string; // each role once, so it is his id as well
  readonly name?: string | null;
  readonly times: readonly number[];
  readonly joints: readonly (readonly (Place | null)[])[]; // the 17 joints for each time
}

export interface OldCamera {
  readonly shot: number;
  readonly frame: number;
  readonly camera: StoredCamera;
}

export type OldVerdict = 'good' | 'rough' | 'refused';

// The notes of the scene's checks. Which of them there are differs from scene to scene.
export interface OldQuality {
  readonly passer_joints?: { readonly verdict?: OldVerdict };
  readonly scorer?: { readonly verdict?: OldVerdict };
  readonly keeper?: { readonly verdict?: OldVerdict };
  readonly others?: { // the players by their roles, one verdict for each stretch of a player
    readonly men?: Readonly<Partial<Record<string, { readonly verdicts?: readonly OldVerdict[] }>>>;
  };
  readonly scene?: { readonly scorer_ankle_to_ball_at_shot?: { readonly ankle?: 'left' | 'right' } };
  readonly ball_trap_to_goal?: { readonly off_the_foot?: { readonly speed_ms?: number } };
}
