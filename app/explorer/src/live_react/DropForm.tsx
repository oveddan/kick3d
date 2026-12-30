// Asks for a video: drop a file anywhere, or give a link or a path.
import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type { ServerConfig } from '../live/live_events.js';
import type { RunControls } from './use_run.js';

const MODE_NAMES: Partial<Record<string, string>> = { replay: 'Stored run', 'cuts-live': 'Live, cuts only', live: 'Live', 'live-workflows': 'Live, Workflows' };
interface DropFormProps extends Pick<RunControls, 'startFrom' | 'dropFile'> {
  readonly config: ServerConfig;
  readonly isAsking: boolean; // over a run, which can be gone back to
  readonly onCancel: () => void;
}
export function DropForm({ config, isAsking, onCancel, startFrom, dropFile }: DropFormProps) {
  const [mode, setMode] = useState(config.mode);
  const [pose, setPose] = useState(config.pose ?? '');
  const source = useRef<HTMLInputElement>(null);
  const asksForPose = config.poses !== undefined && mode === 'live'; // only this one draws the joints anew
  const choice = { mode, pose: asksForPose ? pose : null };
  const isDragging = useDrop((file) => dropFile(file, choice), (link) => startFrom(link, choice));
  useEffect(() => { if (isAsking) source.current?.focus(); }, [isAsking]);
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const wanted = source.current?.value.trim() ?? '';
    if (wanted || mode === 'replay') startFrom(wanted, choice); else source.current?.focus();
  };
  return (
    <>
      <form id="drop" onSubmit={submit}>
        <strong>Drop a video</strong>
        <div><input id="source" ref={source} type="text" placeholder="YouTube link or file path" aria-label="YouTube link or file path" autoComplete="off" spellCheck={false} /><button>Go</button></div>
        <div id="setup">
          <select id="mode" aria-label="Run mode" value={mode} onChange={({ target }) => setMode(target.value)}>
            {config.modes.map((name) => <option key={name} value={name}>{MODE_NAMES[name] ?? name}</option>)}
          </select>
          {asksForPose && (
            <select id="pose" aria-label="Model that draws the joints" value={pose} onChange={({ target }) => setPose(target.value)}>
              {Object.entries(config.poses ?? {}).map(([name, words]) => <option key={name} value={name}>{words}</option>)}
            </select>
          )}
          {isAsking && <button type="button" id="cancel" onClick={onCancel}>Cancel</button>}
        </div>
      </form>
      {isDragging && <div id="over">Drop it</div>}
    </>
  );
}

// Listens for a file or a link dropped anywhere on the page. Returns whether one is held over it.
function useDrop(onFile: (file: File) => void, onLink: (link: string) => void): boolean {
  const [isDragging, setIsDragging] = useState(false);
  const handlers = useRef({ onFile, onLink });
  useEffect(() => { handlers.current = { onFile, onLink }; });
  useEffect(() => {
    let depth = 0; // a drag enters and leaves every element on its way
    const listeners = new AbortController();
    const listen = (name: 'dragenter' | 'dragover' | 'dragleave' | 'drop', handle: (event: DragEvent) => void) => addEventListener(name, handle, { signal: listeners.signal });
    listen('dragenter', (event) => { event.preventDefault(); depth++; setIsDragging(true); });
    listen('dragover', (event) => event.preventDefault());
    listen('dragleave', () => { depth = Math.max(0, depth - 1); if (!depth) setIsDragging(false); });
    listen('drop', (event) => {
      event.preventDefault();
      depth = 0;
      setIsDragging(false);
      const file = event.dataTransfer?.files[0];
      const link = (event.dataTransfer?.getData('text/uri-list') || event.dataTransfer?.getData('text/plain') || '').trim().split('\n')[0];
      if (file) handlers.current.onFile(file); else if (link) handlers.current.onLink(link);
    });
    return () => listeners.abort();
  }, []);
  return isDragging;
}
