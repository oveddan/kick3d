"""The live run's events, finished or still being written."""
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

LOOK_EVERY = 0.2  # seconds
LONGEST_SILENCE = 400.0  # seconds without a new event, after which the live run is taken to be dead


def final_event(events: list[dict], step: str) -> dict | None:
    """The last event of a step that is not `provisional`: in one order of the live run a first answer
    from some of the views comes before the one that counts."""
    return next((event for event in reversed(events)
                 if event["step"] == step and not event.get("provisional")), None)


class LiveRun:
    """Reads the file as it grows."""

    def __init__(self, file: Path) -> None:
        self.file, self.lines, self.events = file, [], []
        self.read, self.rest, self.heard = 0, "", time.time()
        self.lock = threading.Lock()

    def look(self) -> None:
        """Takes in the lines that are new and whole."""
        with self.lock:
            if not self.file.exists():
                return
            with open(self.file, encoding="utf-8") as events:
                events.seek(self.read)
                *lines, self.rest = (self.rest + events.read()).split("\n")
                self.read = events.tell()
            lines = [line for line in lines if line.strip()]
            if lines:
                self.heard = time.time()
            self.lines += lines
            self.events += map(json.loads, lines)

    def last(self, step: str) -> dict | None:
        """The last event of a step so far that counts."""
        return final_event(self.events, step)

    def wait_for(self, is_there: Callable[[], object], stopped: threading.Event) -> object:
        """Waits until `is_there()` has something; None if the live run ends or falls silent."""
        while not stopped.is_set():
            self.look()
            if found := is_there():
                return found
            if self.last("done") or time.time() - self.heard > LONGEST_SILENCE:
                return None
            time.sleep(LOOK_EVERY)
        return None

    def keep(self, file: Path) -> Path:
        """Writes what is there so far, for the steps to read."""
        file.write_text("\n".join(self.lines) + "\n")
        return file
