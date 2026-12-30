// Where a Workflow can be looked at: one that ran on Roboflow in the app there, one that ran on this laptop as its definition on GitHub.
// Only addresses are made here; the page itself never asks for them.
const WORKSPACE = '3d-sports';
const EDITOR = `https://app.roboflow.com/${WORKSPACE}/workflows/edit`;
const LOCAL_DEFINITIONS = 'https://github.com/oveddan/kick3d/blob/main/pipeline';

// The Workflows that were saved in the workspace. A run sends its definitions along, so one that is not saved there runs as well, but has no page.
const SAVED_ON_ROBOFLOW: ReadonlySet<string> = new Set([
  'kick3d-pick', 'kick3d-contact', 'kick3d-contact-exact', 'kick3d-picture', 'kick3d-body', 'kick3d-views-to-body', 'kick3d-motion', 'kick3d-motion-joints',
  'kick3d-ball', 'kick3d-ball-pictures', 'kick3d-ball-streaks', 'kick3d-who-goalkeeper', 'kick3d-body-solver', 'kick3d-piece-cuts', 'kick3d-join-cuts',
  'kick3d-motion-further', 'kick3d-ball-looks', 'kick3d-ball-track', 'kick3d-sheets', 'kick3d-combine',
]);
// The definitions in pipeline/workflows_run/local, by the names of their files.
const IN_LOCAL_FOLDER: ReadonlySet<string> = new Set([
  'ball-crops', 'body-solver', 'contact-frames', 'contact-joints', 'contact-to-camera', 'contact-toes', 'follow-camera', 'kicker-crops', 'kicker-joints',
  'sheet-frames', 'video-to-pieces', 'view-to-numbers',
]);

export interface WorkflowLink {
  readonly name: string;
  readonly address: string | null; // null: there is no page to open
  readonly isOnLaptop: boolean;
}
// Returns the page of a definition that only this laptop runs.
function localDefinition(name: string): string | null {
  if (name === 'video-to-shots') return `${LOCAL_DEFINITIONS}/workflows_local/${name}.json`; // older than the others, and kept apart
  return IN_LOCAL_FOLDER.has(name) ? `${LOCAL_DEFINITIONS}/workflows_run/local/${name}.json` : null;
}
export const isOnGitHub = (address: string) => address.startsWith(LOCAL_DEFINITIONS);
// Returns the link of a Workflow by its name and where it ran.
export function workflowLink(name: string, isOnLaptop: boolean): WorkflowLink {
  const onRoboflow = SAVED_ON_ROBOFLOW.has(name) ? `${EDITOR}/${name}` : null;
  return { name, address: (isOnLaptop ? localDefinition(name) : null) ?? onRoboflow, isOnLaptop }; // one that is saved there can run here as well
}
// Returns a name as the page says it: nearly all on Roboflow begin the same.
export const shortName = (name: string) => name.replace(/^kick3d-/, '');
