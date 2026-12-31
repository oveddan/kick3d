// What is played of an angle, and where in it a camera is known: two questions with two answers.
import assert from 'node:assert/strict';
import test from 'node:test';
import type { OldScene } from '../../app/explorer/src/show/old_scene_format.js';
import { modelOfOldScene } from '../../app/explorer/src/show/old_scene.js';
import {
  footageFromTimeline, isInFootage, isPlayedAt, nearestInFootage, playedSpan,
} from '../../app/explorer/src/show/played_span.js';
import { frameOfTime, isCameraKnownAt } from '../../app/explorer/src/show/scene_model.js';
import type { Angle, FrameRange } from '../../app/explorer/src/show/scene_model.js';
import { modelOfSceneFile } from '../../app/explorer/src/show/scene_file.js';

const FRAMES_PER_SECOND = 50;
const TIMELINE = { start: -5, end: 4 };
const SHOT = 1;
const FOOTAGE: FrameRange = { first: 100, last: 500 };
const PASS_FRAME = 200;
const CONTACT_FRAME = 350; // three seconds after the pass
const BEFORE_PASS = -4;
const PASS = -3;
const BETWEEN = -1.5;
const AFTER_SHOT = 2;

const STORED_CAMERA = {
  position: [0, -30, 10], rotation: [[1, 0, 0], [0, 0, -1], [0, 1, 0]], focal: 2000,
} as const;
const STILL_BODY = Array.from({ length: 17 }, () => [0, 0, 1] as const);

// An old scene of one shot, with cameras at the pass and at the shot only.
const OLD_SCENE: OldScene = {
  players: ['scorer', 'passer'].map((role) => ({
    role, times: [TIMELINE.start, TIMELINE.end], joints: [STILL_BODY, STILL_BODY],
  })),
  ball: [{ t: 0, xyz: [0, 0, 0] }],
  events: [{ name: 'pass', t: PASS }, { name: 'shot', t: 0 }],
  cameras: {
    at_pass: [{ shot: SHOT, frame: PASS_FRAME, camera: STORED_CAMERA }],
    at_shot: [{ shot: SHOT, frame: CONTACT_FRAME, camera: STORED_CAMERA }],
  },
};

function oldAngle(footageOfShots: readonly FrameRange[]): Angle {
  const model = modelOfOldScene({
    scene: OLD_SCENE, name: 'seriea-pass-long', dateText: '', footageOfShots,
  });
  return model.angles[0];
}

// The angle of a scene file in the present format, with a camera for every picture of its footage.
function newAngle(): Angle {
  const frames = Array.from(
    { length: FOOTAGE.last - FOOTAGE.first + 1 }, (_, index) => FOOTAGE.first + index,
  );
  const camera = [0, -30, 10, 1, 0, 0, 0, 0, -1, 0, 1, 0, 2000, 0];
  const jointNames = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
    'right_knee', 'left_ankle', 'right_ankle',
  ];
  const model = modelOfSceneFile({
    format: 'kick3d-scene',
    version: 1,
    joint_names: jointNames,
    video: { path: 'video/clip.mp4', fps: FRAMES_PER_SECOND },
    players: [],
    views: [{
      shot: SHOT,
      first_frame: FOOTAGE.first,
      last_frame: FOOTAGE.last,
      contact_frame: CONTACT_FRAME,
      speed: 1,
      used: true,
      times: frames.map((frame) => (frame - CONTACT_FRAME) / FRAMES_PER_SECOND),
      frames,
      cameras: frames.map(() => camera),
    }],
  });
  return model.angles[0];
}

const isPlayed = (angle: Angle, time: number) => isPlayedAt(angle, time, TIMELINE, FRAMES_PER_SECOND);
const isCameraKnown = (angle: Angle, time: number) => (
  isCameraKnownAt(angle, Math.round(frameOfTime(angle, time, FRAMES_PER_SECOND)))
);

test('an old angle plays from cut to cut: the lead-up, the pass, the shot and what follows', () => {
  const angle = oldAngle([{ first: 0, last: 99 }, FOOTAGE]);
  assert.deepEqual(angle.footage, FOOTAGE);
  for (const time of [BEFORE_PASS, PASS, BETWEEN, 0, AFTER_SHOT]) {
    assert.equal(isPlayed(angle, time), true, `at ${time} s`);
  }
  assert.deepEqual(playedSpan(angle, TIMELINE, FRAMES_PER_SECOND), { start: -5, end: 2.98 });
  assert.equal(isPlayed(angle, 3), false, 'the last picture is where it starts again');
});

test('an old angle has a camera at the pass and at the shot, and nowhere else', () => {
  const angle = oldAngle([{ first: 0, last: 99 }, FOOTAGE]);
  assert.equal(isCameraKnown(angle, PASS), true);
  assert.equal(isCameraKnown(angle, 0), true);
  for (const time of [BEFORE_PASS, BETWEEN, AFTER_SHOT]) {
    assert.equal(isCameraKnown(angle, time), false, `at ${time} s`);
  }
});

test('an old angle whose cuts are not known plays the whole timeline', () => {
  const angle = oldAngle([]);
  assert.deepEqual(angle.footage, { first: 100, last: 550 });
  assert.equal(isPlayed(angle, BEFORE_PASS), true);
  assert.equal(isPlayed(angle, AFTER_SHOT), true);
});

test('footage taken from the timeline stays inside the video', () => {
  const clock = { contactFrame: 100, replaySpeed: 1 };
  const video = { framesPerSecond: FRAMES_PER_SECOND, frameCount: 180 };
  assert.deepEqual(footageFromTimeline(clock, TIMELINE, video), { first: 0, last: 179 });
});

test('a new angle plays its footage, with a camera all the way', () => {
  const angle = newAngle();
  assert.deepEqual(angle.footage, FOOTAGE);
  for (const time of [BEFORE_PASS, BETWEEN, 0, AFTER_SHOT]) {
    assert.equal(isPlayed(angle, time), true, `at ${time} s`);
    assert.equal(isCameraKnown(angle, time), true, `camera at ${time} s`);
  }
  assert.equal(isPlayed(angle, 3), false);
  assert.equal(isPlayed(angle, -5.1), false);
  assert.equal(isCameraKnown(angle, 3.1), false);
});

test('a shorter timeline cuts what is played, and never the footage', () => {
  const angle = newAngle();
  const kick = { start: -1, end: 1 };
  assert.deepEqual(playedSpan(angle, kick, FRAMES_PER_SECOND), kick);
  assert.equal(isPlayedAt(angle, 1, kick, FRAMES_PER_SECOND), false);
  assert.equal(isInFootage(angle, FOOTAGE.last), true);
  assert.equal(isInFootage(angle, FOOTAGE.last + 1), false);
  assert.equal(nearestInFootage(angle, FOOTAGE.last + 9), FOOTAGE.last);
});
