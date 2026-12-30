// The name of a Workflow, quietly; where it has a page, as a link that opens it in a new tab.
import type { WorkflowLink } from '../live/workflow_link.js';
import { isOnGitHub, shortName } from '../live/workflow_link.js';

interface WorkflowNameProps { readonly link: WorkflowLink; readonly isInFull?: boolean }
export function WorkflowName({ link: { name, address, isOnLaptop }, isInFull = false }: WorkflowNameProps) {
  const words = isInFull ? name : shortName(name);
  if (!address) return <span className="workflow" title={isOnLaptop ? `${name}, runs on this laptop` : name}>{words}</span>;
  const opens = `${isOnLaptop ? 'runs on this laptop; ' : ''}${isOnGitHub(address) ? 'opens its definition on GitHub' : 'opens Roboflow'}`;
  return <a className="workflow" href={address} target="_blank" rel="noopener noreferrer" title={`${name}, ${opens}`}>{words} {'\u2197'}</a>;
}
