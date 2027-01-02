// The types of the stored scenes that live.html?scene=NAME plays: pipeline/live/out/scenes/NAME.json. Metres and
// seconds, time 0 at the shot. Only types, like live_events.ts.
import type { PointKind } from '../show/ball_kind.js';
import type { FilePlacedJoint } from '../show/placed_from_ball.js';
import type { PlacedJoint } from '../show/scene_model.js';
import type { Camera, GroundPlace, Place } from '../show/space.js';
import type { BodyJoints } from './live_events.js';

export interface StoredScene {
  readonly players: readonly ScenePlayer[];
  readonly ball: readonly SceneBall[];
  readonly events: readonly { readonly name: string; readonly t: number }[];
  readonly quality?: SceneQuality;
  readonly views?: readonly SceneView[]; // the older ones have none
}
// A shot, with its frame and its camera at each instant.
export interface SceneView {
  readonly shot: number;
  readonly used: boolean;
  readonly times: readonly number[];
  readonly frames: readonly (number | null)[];
  readonly cameras: readonly (Camera | null)[];
}

export interface ScenePlayer {
  readonly role: string;
  readonly number?: number | null; // on his shirt
  readonly times: readonly number[];
  readonly joints: readonly BodyJoints[];
  readonly track: readonly GroundPlace[];
  readonly placedFromBall?: readonly PlacedJoint[]; // left out: none
}

export interface SceneBall {
  readonly t: number;
  readonly xyz: Place;
  readonly kind: PointKind;
}

export interface FormatPlayer {
  readonly role: string;
  readonly times: readonly number[];
  readonly joints: readonly (BodyJoints | null)[];
  readonly placed_from_ball?: readonly FilePlacedJoint[] | null;
}

// A scene in the format kick3d-scene (app/scene_format/), as far as live.html reads it.
export interface FormatScene {
  readonly players: readonly FormatPlayer[];
  readonly ball: { readonly points: readonly SceneBall[] };
  readonly events: readonly { readonly name: string; readonly t: number | null }[];
  readonly quality?: { readonly note?: string } | null;
  readonly views?: readonly SceneView[];
}

// The notes of the scene's checks. Which of them there are differs from scene to scene.
export interface SceneQuality {
  readonly note?: string;
  readonly cameras?: string;
  readonly passer_joints?: { readonly verdict: string; readonly miss_cm_middle: Readonly<Record<string, number>> };
  readonly ball_before_the_pass?: BallBeforePass;
  readonly ball_pass_to_trap?: { readonly measured: number; readonly fitted: number };
  readonly ball_trap_to_goal?: BallToGoal;
  readonly touches_found_by_rule?: { readonly touches: readonly { readonly event: string; readonly named: string }[] };
  readonly scorer?: CheckedPart;
  readonly ball_at_shot?: CheckedPart;
  readonly keeper?: KeeperQuality;
  readonly others?: { readonly men?: Readonly<Record<string, OtherPlayerQuality>> };
}

export interface CheckedPart {
  readonly verdict: string;
  readonly why?: readonly string[];
}

export interface BallBeforePass {
  readonly measured: number;
  readonly by_views: Readonly<Record<string, number>>;
  readonly miss_cm: readonly [middle: number, worst: number];
}

export interface BallToGoal {
  readonly fitted: number;
  readonly parts?: Readonly<Record<string, BallStretch>>;
  readonly goal_line?: { readonly t: number; readonly xyz: Place };
}

export interface BallStretch {
  readonly instants: number;
  readonly by_views: Readonly<Record<string, number>>;
  readonly miss_cm_middle: number;
  readonly miss_cm_worst: number;
}

export interface KeeperQuality {
  readonly verdict: string;
  readonly miss_cm_middle: Readonly<Record<string, number>>;
  readonly deflection?: {
    readonly joints?: readonly (readonly [joint: string, metres: number])[];
    readonly velocity_before_ms: Place;
    readonly velocity_after_ms: Place;
  };
}

export interface OtherPlayerQuality {
  readonly number?: number | null;
  readonly seconds: number;
  readonly verdicts: readonly string[];
  readonly joints_miss_cm: readonly [middle: number, worst: number];
}
