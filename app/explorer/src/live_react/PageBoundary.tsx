// What stands in for the page if drawing it fails: a plain line, never an empty screen.
import { Component } from 'react';
import type { ReactNode } from 'react';
import { messageOf } from '../show/type_helpers.js';

interface BoundaryState { readonly problem: string | null }
export class PageBoundary extends Component<{ readonly children: ReactNode }, BoundaryState> {
  override state: BoundaryState = { problem: null };
  static getDerivedStateFromError(problem: unknown): BoundaryState { return { problem: messageOf(problem) }; }
  override render(): ReactNode {
    return this.state.problem === null ? this.props.children : <PageStopped problem={this.state.problem} />;
  }
}
export function PageStopped({ problem }: { readonly problem: string }) {
  return <div id="stopped" role="alert"><b>The page stopped</b><p>Reload it to go on. A run goes on without the page, and is still at this address.</p><small>{problem}</small></div>;
}
