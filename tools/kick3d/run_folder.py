"""Reads what a run left in its folder, whichever program made it and however old it is. Changes nothing.

Four kinds of folder are known:

    the Workflow chain's   events.jsonl, scene.json, timing.json, requests.jsonl, pictures
    the older chain's      events.jsonl, pictures
    the live page's        recorded.jsonl, and for a Workflow run the chain's folder in out/
    the whole move's       summary.json, live_events.jsonl (the run it was made from), its own events.jsonl

A file that is missing or cannot be read is left empty; `unreadable` names those that could not be read.

A run can come from anywhere. So every text in its files is cleaned as it is read (clean_text.py), a file that is a
link is not followed, and a folder that a file names is looked into only if it is one of the project's own for runs.
"""
import json
from pathlib import Path
from typing import Any, NamedTuple

from clean_text import cleaned

PROJECT = Path(__file__).resolve().parents[2]
WHOLE_MOVES = "pipeline/whole_move/out"  # its folders, by the name of the run
RUNS = ("pipeline/workflows_run/out", "pipeline/live/out", "app/explorer/runs")  # where the programs put runs
MADE_FROM = "made_from.json"  # in a whole move's folder, {"run"}: for one that stopped before its state.json
FILES_OF_A_RUN = ("events.jsonl", "recorded.jsonl", "live_events.jsonl", "summary.json", "timing.json",
                  "requests.jsonl", "scene.json")

Event = dict[str, Any]  # one line of a run's file; its keys depend on its "step" (app/explorer/README.md)


class WholeMove(NamedTuple):
    """What the whole move left. `folder` is None if only its events are known."""

    folder: Path | None
    events: list[Event]
    summary: dict[str, Any]
    scene: dict[str, Any]


class RunFolder(NamedTuple):
    """A run. `pictures` is the folder its pictures are in."""

    folder: Path
    pictures: Path
    events: list[Event]  # without those of the whole move
    scene: dict[str, Any]
    timing: dict[str, Any]
    requests: list[dict[str, Any]]
    whole_move: WholeMove | None
    unreadable: list[str]


class NotARun(Exception):
    """There is nothing of a run in this folder."""


class Reader:
    """Reads files and remembers which could not be read."""

    def __init__(self) -> None:
        self.unreadable: list[str] = []

    def may_read(self, file: Path) -> bool:
        """Whether the file is there, and not a link to one elsewhere."""
        if file.is_symlink():
            self.unreadable.append(file.name + ", a link")
            return False
        return file.is_file()

    def read_object(self, file: Path) -> dict[str, Any]:
        """A JSON object, or an empty one if there is none."""
        if not self.may_read(file):
            return {}
        try:
            found = json.loads(file.read_text())
        except (ValueError, OSError):
            self.unreadable.append(file.name)
            return {}
        return cleaned(found) if isinstance(found, dict) else {}

    def read_lines(self, file: Path) -> list[dict[str, Any]]:
        """The JSON objects of a file with one a line. A run that was stopped can end in half a line."""
        if not self.may_read(file):
            return []
        found, broken = [], False
        for line in file.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                broken = True
                continue
            if isinstance(row, dict):
                found.append(cleaned(row))
        if broken:
            self.unreadable.append("some lines of " + file.name)
        return found


def is_of_whole_move(event: Event) -> bool:
    """Whether the whole move wrote this event, not the run."""
    return str(event.get("step")).startswith("whole_")


def is_folder_of_whole_move(folder: Path) -> bool:
    """Whether the whole move worked in this folder."""
    return any((folder / name).is_file() for name in ("live_events.jsonl", "summary.json", "state.json", MADE_FROM))


def read_run(folder: Path) -> RunFolder:
    """Everything a run left. Raises NotARun if the folder has none of a run's files."""
    folder, reader = folder.resolve(), Reader()
    chain_folder = folder / "out" if (folder / "out/events.jsonl").is_file() else folder
    if not any((place / name).is_file() for place in (folder, chain_folder) for name in FILES_OF_A_RUN):
        raise NotARun("no run in %s: it has none of %s" % (folder, ", ".join(FILES_OF_A_RUN)))
    if is_folder_of_whole_move(folder):
        whole_move = read_whole_move(folder, reader)
        return RunFolder(folder, folder_of_live_run(folder, reader), reader.read_lines(folder / "live_events.jsonl"),
                         {}, {}, [], whole_move, reader.unreadable)
    recorded = reader.read_lines(folder / "recorded.jsonl")
    events = reader.read_lines(chain_folder / "events.jsonl") or recorded
    of_whole_move = [event for event in recorded or events if is_of_whole_move(event)]
    whole_folder = find_whole_move(folder, chain_folder, reader)
    whole_move = (read_whole_move(whole_folder, reader) if whole_folder else
                  WholeMove(None, of_whole_move, {}, {}) if of_whole_move else None)
    return RunFolder(folder, chain_folder, [event for event in events if not is_of_whole_move(event)],
                     reader.read_object(chain_folder / "scene.json"),
                     reader.read_object(chain_folder / "timing.json"),
                     reader.read_lines(chain_folder / "requests.jsonl"), whole_move, reader.unreadable)


def read_whole_move(folder: Path, reader: Reader) -> WholeMove:
    """What the whole move left in its own folder."""
    return WholeMove(folder, reader.read_lines(folder / "events.jsonl"),
                     reader.read_object(folder / "summary.json"), reader.read_object(folder / "scene.json"))


def made_from(whole_folder: Path, reader: Reader) -> str | None:
    """The events file of the run that a whole move was made from. state.json names what it read, and that is a copy in its
    own folder if the whole move came right after the run."""
    return next((run for name in (MADE_FROM, "state.json") if (run := reader.read_object(whole_folder / name).get("run"))), None)


def folder_of_live_run(whole_folder: Path, reader: Reader) -> Path:
    """The folder of the run a whole move was made from, if it is still there, else its own."""
    events_file = made_from(whole_folder, reader)
    return Path(events_file).resolve().parent if events_file and is_of_project(Path(events_file), whole_folder) else whole_folder


def is_of_project(events_file: Path, whole_folder: Path) -> bool:
    """Whether a whole move's file names a run in the project that the whole move is in, where runs are put."""
    project = whole_folder.parents[len(Path(WHOLE_MOVES).parts)] if str(whole_folder.parent).endswith(WHOLE_MOVES) else PROJECT
    places = [(project / place).resolve() for place in RUNS]
    return events_file.is_file() and any(events_file.resolve().is_relative_to(place) for place in places)


def find_whole_move(folder: Path, chain_folder: Path, reader: Reader) -> Path | None:
    """The folder of the whole move that was made from this run, or None.

    It has the run's name. Another run can have the same name, so it counts only if it says that it read this
    run, or if the run is one of the live page's, whose names are not used twice.
    """
    for project in (PROJECT, *folder.parents):
        whole_folder = project / WHOLE_MOVES / folder.name
        if whole_folder.is_symlink() or not is_folder_of_whole_move(whole_folder):
            continue
        source = made_from(whole_folder, reader)
        if folder != chain_folder or source and Path(source).resolve().parent == chain_folder:
            return whole_folder
    return None


def parts_of_whole_move(end: Event) -> dict[str, dict[str, Any]]:
    """{part: {verdict, why, ...}} of the event or the summary a whole move ended with, the goalkeeper with them."""
    return dict(end.get("parts") or {}, **({"goalkeeper": end["goalkeeper"]} if end.get("goalkeeper") else {}))


def is_part_refused(part: dict[str, Any]) -> bool:
    """Whether a part was refused. One that had nothing to show is left out, and its verdict is then "none", as
    that of a passer whom nobody was (pipeline/whole_move/verdicts.py)."""
    return part.get("verdict") == "refused" or bool(part.get("left_out"))


def is_final(event: Event) -> bool:
    """Whether no better event of this step was still to come when it was written."""
    return not event.get("provisional") and not event.get("partial")


def last_event(events: list[Event], step: str) -> Event | None:
    """The last final event of a step, else the last one of all, else None."""
    of_step = [event for event in events if event.get("step") == step]
    return ([event for event in of_step if is_final(event)] or of_step or [None])[-1]


def last_event_of_each_shot(events: list[Event], step: str) -> dict[int, Event]:
    """The last event of a step for every shot, in the order of the shots."""
    by_shot = {event["shot"]: event for event in events
               if event.get("step") == step and isinstance(event.get("shot"), int)}
    return dict(sorted(by_shot.items()))


def shots_without_kick(events: list[Event]) -> set[int]:
    """The shots that were not picked. Work on them may have begun before that was known."""
    return {shot for shot, event in last_event_of_each_shot(events, "pick").items()
            if not event.get("picked")}


def used_shots(event: Event | None) -> list[int]:
    """The shots that a body or a motion was made from."""
    views = (event or {}).get("views") or []
    return sorted(view["shot"] for view in views if view.get("used") and "shot" in view)
