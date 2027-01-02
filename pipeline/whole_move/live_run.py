"""The live run's events, finished or still being written."""
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

LOOK_EVERY = 0.2  # seconds
LONGEST_SILENCE = 400.0  # seconds without a new event, after which the live run is taken to be dead
# What is worked out from the contact frame of one view, and from those of all.
STEPS_OF_ONE_VIEW = ("camera", "joints", "following")
STEPS_OF_ALL_VIEWS = ("body3d", "body3d_seq", "body3d_solved", "ball", "scene")


def final_event(events: list[dict], step: str) -> dict | None:
    """The last event of a step that is not `provisional`: in one order of the live run a first answer
    from some of the views comes before the one that counts."""
    return next((event for event in reversed(events)
                 if event["step"] == step and not event.get("provisional")), None)


def without_outdated(lines: list[str], events: list[dict]) -> tuple[list[str], list[dict]]:
    """Both without what came of a contact frame that was changed since: the camera and the joints of
    that view, and every body, motion and ball. lines: the same events as text."""
    last_change, frame_by_shot = {}, {}
    for place, event in enumerate(events):
        if event["step"] == "contact":
            shot, frame = event["shot"], event.get("frame")
            if frame_by_shot.get(shot, frame) != frame:
                last_change[shot] = place
            frame_by_shot[shot] = frame
    any_change = max(last_change.values(), default=-1)

    def counts(place: int, event: dict) -> bool:
        if event["step"] in STEPS_OF_ONE_VIEW:
            return place > last_change.get(event["shot"], -1)
        return event["step"] not in STEPS_OF_ALL_VIEWS or place > any_change

    kept = [(line, event) for place, (line, event) in enumerate(zip(lines, events))
            if counts(place, event)]
    return [line for line, _ in kept], [event for _, event in kept]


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
            if not lines:
                return
            self.heard = time.time()
            new = [json.loads(line) for line in lines]
            self.lines, self.events = without_outdated(self.lines + lines, self.events + new)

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
