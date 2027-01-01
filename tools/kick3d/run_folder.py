"""Reads what a run left in its folder, whichever program made it and however old it is. Changes nothing.

Four kinds of folder are known:

    the Workflow chain's   events.jsonl, scene.json, timing.json, requests.jsonl, pictures
    the older chain's      events.jsonl, pictures
    the live page's        recorded.jsonl, and for a Workflow run the chain's folder in out/
    the whole move's       summary.json, live_events.jsonl (the run it was made from), its own events.jsonl

A file that is missing or cannot be read is left empty; `unreadable` names those that could not be read.
"""
import json
from pathlib import Path
from typing import Any, NamedTuple

PROJECT = Path(__file__).resolve().parents[2]
WHOLE_MOVES = "pipeline/whole_move/out"  # its folders, by the name of the run
LINK_TO_WHOLE_MOVE = "whole_move.json"  # written by `run --whole-move`: {"folder"}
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

    def read_object(self, file: Path) -> dict[str, Any]:
        """A JSON object, or an empty one if there is none."""
        if not file.is_file():
            return {}
        try:
            found = json.loads(file.read_text())
        except (ValueError, OSError):
            self.unreadable.append(file.name)
            return {}
        return found if isinstance(found, dict) else {}

    def read_lines(self, file: Path) -> list[dict[str, Any]]:
        """The JSON objects of a file with one a line. A run that was stopped can end in half a line."""
        if not file.is_file():
            return []
        found, broken = [], False
        for line in file.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                broken = True
                continue
            if isinstance(row, dict):
                found.append(row)
        if broken:
            self.unreadable.append("some lines of " + file.name)
        return found


def is_of_whole_move(event: Event) -> bool:
    """Whether the whole move wrote this event, not the run."""
    return str(event.get("step")).startswith("whole_")


def is_folder_of_whole_move(folder: Path) -> bool:
    """Whether the whole move worked in this folder."""
    return any((folder / name).is_file() for name in ("live_events.jsonl", "summary.json", "state.json"))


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


def folder_of_live_run(whole_folder: Path, reader: Reader) -> Path:
    """The folder of the run a whole move was made from, if it is still there, else its own."""
    events_file = reader.read_object(whole_folder / "state.json").get("run")
    return Path(events_file).parent if events_file and Path(events_file).is_file() else whole_folder


def find_whole_move(folder: Path, chain_folder: Path, reader: Reader) -> Path | None:
    """The folder of the whole move that was made from this run, or None.

    It has the run's name. Another run can have the same name, so it counts only if `run --whole-move`
    wrote it down, if it says that it read this run, or if the run is one of the live page's, whose
    names are not used twice.
    """
    linked = reader.read_object(chain_folder / LINK_TO_WHOLE_MOVE).get("folder")
    if linked and Path(linked).is_dir():
        return Path(linked)
    for project in (PROJECT, *folder.parents):
        whole_folder = project / WHOLE_MOVES / folder.name
        if not is_folder_of_whole_move(whole_folder):
            continue
        made_from = reader.read_object(whole_folder / "state.json").get("run")
        if folder != chain_folder or made_from and Path(made_from).resolve().parent == chain_folder:
            return whole_folder
    return None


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
