// While the page is being worked on: reloads it when one of its files has changed.

const CHECK_EVERY_MILLISECONDS = 2000;

// Returns when a file of this page last changed, or null if the server does not answer just now.
async function lastChange(): Promise<number | null> {
  try {
    const answer = await fetch('/api/show-changed');
    return answer.ok ? await answer.json() : null;
  } catch {
    return null; // the server is being restarted
  }
}

// Starts checking; reloads on the first change.
export async function reloadWhenChanged(): Promise<void> {
  const atStart = await lastChange();
  setInterval(async () => {
    const now = await lastChange();
    if (now !== null && atStart !== null && now !== atStart) location.reload();
  }, CHECK_EVERY_MILLISECONDS);
}
