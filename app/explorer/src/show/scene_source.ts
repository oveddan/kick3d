// Finds a scene or a stored run on the server and has the right module turn it into the page's model.
import { kickSceneOf } from './clips.js';
import { MILLISECONDS } from './constants.js';
import { modelOfOldScene } from './old_scene.js';
import type { OldScene } from './old_scene_format.js';
import type { RunEvent, RunSummary, SceneDates, StoredList } from './run_events.js';
import { isSceneFile, modelOfSceneFile } from './scene_file.js';
import { modelOfRun } from './stored_run.js';
import { isWholeMove } from './scene_model.js';
import type { SceneModel } from './scene_model.js';
import { ballSpeedOf, highestOf } from './speeds.js';
import { TRUST } from './verdict_words.js';

const DATE_STYLE: Intl.DateTimeFormatOptions = { day: 'numeric', month: 'short', year: 'numeric' };

// Returns the summaries of all stored runs and the scenes' dates.
export async function fetchStored(): Promise<StoredList> {
  return (await fetch('/api/stored')).json();
}

// Returns a moment, in seconds since 1970, as text.
function dateText(seconds: number | undefined): string {
  return seconds ? new Date(seconds * MILLISECONDS).toLocaleDateString('en-GB', DATE_STYLE) : '';
}

// Whether two models are of the same kick: the shots both have meet the ball in the same picture.
function isSameKick(model: SceneModel, other: SceneModel): boolean {
  const MOST_FRAMES_APART = 4;
  const apart = model.angles.flatMap((angle) => {
    const same = other.angles.find(({ shot }) => shot === angle.shot);
    return same ? [Math.abs(same.contactFrame - angle.contactFrame)] : [];
  });
  return apart.length > 0 && Math.min(...apart) <= MOST_FRAMES_APART;
}

// Returns the model of a whole move with the ball's speed off the foot that the chain has checked for
// the same kick, where there is one. It is then the only such number on the page.
async function withCheckedBallSpeed(
  model: SceneModel, name: string, scenes: SceneDates,
): Promise<SceneModel> {
  const kickName = kickSceneOf(name, Object.keys(scenes));
  if (!model.ball || model.ball.speedOffFoot.trust === TRUST.good || !kickName) return model;
  const kick = await modelOfStoredScene(kickName, scenes);
  const checked = kick.ball?.speedOffFoot;
  if (checked?.trust !== TRUST.good || !isSameKick(model, kick)) return model;
  const remark = 'The ball\u2019s speed off the shot, and the word good, are from the run of this kick '
    + 'alone. Good means its angles agree with one another, within 15%; there is no radar figure to '
    + 'compare with.';
  return {
    ...model,
    ball: { ...model.ball, speedOffFoot: checked },
    remarks: [...model.remarks, remark],
  };
}

// Returns the model of a whole move that has no speed off the foot at all with the highest speed along
// the ball's path just after the kick in its place, which nobody has checked.
function withPathBallSpeed(model: SceneModel): SceneModel {
  const OFF_FOOT_SECONDS = 0.3;
  if (!isWholeMove(model) || !model.ball || model.ball.speedOffFoot.value !== null) return model;
  const isJustAfter = (time: number) => time > 0 && time < OFF_FOOT_SECONDS;
  const peak = highestOf(ballSpeedOf(model), isJustAfter);
  if (!peak) return model;
  const speedOffFoot = {
    value: peak.value, trust: TRUST.unchecked, reason: '', isAlongPath: true,
    details: ['The highest speed along the path of the ball just after the kick; nothing has checked it'],
  };
  return { ...model, ball: { ...model.ball, speedOffFoot } };
}

// Returns the model of a stored scene; `scenes` are the server's names and dates.
export async function loadScene(name: string, scenes: SceneDates): Promise<SceneModel> {
  const model = await modelOfStoredScene(name, scenes);
  return withPathBallSpeed(await withCheckedBallSpeed(model, name, scenes));
}

// Returns the model of a scene as its own file has it.
async function modelOfStoredScene(name: string, scenes: SceneDates): Promise<SceneModel> {
  const answer = await fetch(`/scenes/${encodeURIComponent(name)}.json`);
  if (!answer.ok) throw new Error(`There is no stored scene named "${name}" yet`);
  const file: unknown = await answer.json();
  if (isSceneFile(file)) return modelOfSceneFile(file);
  // a cast: nothing in an older file says what it is, and these are a few finished ones of our own
  return modelOfOldScene(file as OldScene, name, dateText(scenes[name]));
}

// Returns the model of a stored run; `runs` are the server's summaries.
export async function loadRun(name: string, runs: readonly RunSummary[]): Promise<SceneModel> {
  const summary = runs.find((candidate) => candidate.name === name);
  if (!summary) throw new Error(`There is no stored run named "${name}"`);
  const answer = await fetch(`/stored/${encodeURIComponent(name)}.jsonl`);
  if (!answer.ok) throw new Error(`The stored run "${name}" could not be read`);
  const lines = (await answer.text()).split('\n').filter((text) => text.trim());
  const otherRuns = runs.filter((other) => other.frames === summary.frames && other !== summary);
  return modelOfRun({
    name,
    events: lines.map((text): RunEvent => JSON.parse(text)),
    date: dateText(summary.finished),
    otherRuns,
  });
}
