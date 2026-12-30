// Turns a scene file older than the format kick3d-scene into the page's model (scene_model.ts). Such a
// file has cameras for two instants only, the pass and the shot, so its videos show the players in
// two pictures; the whole move is in the 3D.
import { pack } from '../geometry.js';
import { SCENES, clipWithFrames } from './clips.js';
import type { KickNumber } from './kick_numbers.js';
import type { OldCamera, OldQuality, OldScene, OldVerdict } from './old_scene_format.js';
import type { Angle, Foot, SceneModel } from './scene_model.js';
import { present } from './type_helpers.js';
import { TRUST } from './verdict_words.js';

const TOE_COUNT = 2; // the page's list of joints ends with two toes, which these files do not have

// Returns the verdict of the scene's checks on a player.
function verdictOf(role: string, quality: OldQuality | undefined): OldVerdict | null {
  const checks: Readonly<Partial<Record<string, { readonly verdict?: OldVerdict }>>> = {
    passer: quality?.passer_joints, scorer: quality?.scorer, keeper: quality?.keeper,
  };
  return checks[role]?.verdict ?? quality?.others?.men?.[role]?.verdicts?.[0] ?? null;
}

// Returns the foot nearest to the ball at the shot, as the file notes it, or null.
function kickingFootOf(role: string, quality: OldQuality | undefined): Foot | null {
  if (role !== 'scorer') return null;
  return quality?.scene?.scorer_ankle_to_ball_at_shot?.ankle ?? null;
}

// Returns the ball's speed off the foot. The file has no verdict for it, so it counts as not checked.
function speedOffFootOf(quality: OldQuality | undefined): KickNumber {
  const value = quality?.ball_trap_to_goal?.off_the_foot?.speed_ms ?? null;
  if (value === null) {
    return { value, trust: TRUST.missing, reason: 'not in this scene', details: [] };
  }
  return { value, trust: TRUST.unchecked, reason: '', details: [] };
}

// Returns the angles: every shot with a camera, at the pass, at the shot, or at both.
function anglesOf(scene: OldScene, framesPerSecond: number): Angle[] {
  const timeOf = (name: string) => scene.events.find((event) => event.name === name)?.t ?? 0;
  const momentsAt = (cameras: readonly OldCamera[] | undefined, eventName: string) => (
    (cameras ?? []).map(({ shot, frame, camera }) => ({
      shot, frame, time: timeOf(eventName), camera: pack(camera),
    }))
  );
  const all = [
    ...momentsAt(scene.cameras.at_pass, 'pass'), ...momentsAt(scene.cameras.at_shot, 'shot'),
  ];
  const shots = [...new Set(all.map((moment) => moment.shot))].sort((first, second) => first - second);
  return shots.map((shot) => {
    const moments = all.filter((moment) => moment.shot === shot);
    const first = moments[0];
    const last = moments[moments.length - 1];
    const seconds = (last.frame - first.frame) / framesPerSecond;
    const replaySpeed = seconds > 0 ? (last.time - first.time) / seconds : 1;
    return {
      shot,
      key: String(shot),
      name: `Shot ${shot}`,
      kind: '',
      description: 'The players are drawn at the pass and at the shot only',
      isUsable: true,
      firstFrame: first.frame,
      lastFrame: last.frame,
      contactFrame: last.frame - (last.time / replaySpeed) * framesPerSecond,
      replaySpeed,
      moments,
      isInMotion: true,
      whyNoPose: null,
      foundJoints: null,
      foundBalls: [],
    };
  });
}

// Returns the page's model of an old scene file.
export function modelOfOldScene(scene: OldScene, name: string, dateText: string): SceneModel {
  const about = SCENES.find((candidate) => candidate.name === name) ?? SCENES[0];
  const { framesPerSecond } = about;
  const { quality } = scene;
  const noToes: null[] = Array(TOE_COUNT).fill(null);
  return {
    name,
    title: about.title,
    made: { how: 'Stored scene, built offline', date: dateText, byHand: ['the frames of the pass'] },
    video: { address: present(clipWithFrames(about.clipFrames)).video, framesPerSecond },
    players: scene.players.map((player) => ({
      id: player.role,
      role: player.role,
      name: player.name ?? null,
      kickingFoot: kickingFootOf(player.role, quality),
      times: player.times,
      joints: player.joints.map((joints) => [...joints, ...noToes]),
      support: null,
      verdict: verdictOf(player.role, quality),
      why: [],
    })),
    ball: {
      points: scene.ball.map(({ t: time, xyz: position }) => ({ time, position })),
      speedOffFoot: speedOffFootOf(quality),
      placeTrust: TRUST.unchecked,
      why: [],
    },
    events: scene.events.map(({ name: eventName, t: time }) => ({
      name: eventName, time, player: eventName === 'shot' ? 'scorer' : null,
    })),
    angles: anglesOf(scene, framesPerSecond),
    soundShot: 0,
    remarks: ['Cameras for the pass and the shot only: elsewhere the videos show no players.'],
    gaps: ['cameras between the pass and the shot'],
  };
}
