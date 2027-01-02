"""Starts the chain and the whole move as they are, in programs of their own, and hands their events on.

The settings are those the live page is started with (tools/demo/demo_setup.py). A KICK3D_... variable that is
already set wins. The address of the key helper is never guessed: it is in KICK3D_KEYHELPER.
"""
import contextlib
import itertools
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

import programs
import services
from chain_steps import CHAIN, PIPELINE, PROJECT
from clean_text import cleaned, in_one_line
from run_folder import (MADE_FROM, WHOLE_MOVES, Event, is_final, is_part_refused, last_event, parts_of_whole_move,
                        read_run)

WHOLE_MOVE = PIPELINE / "whole_move/run.py"
SCENES = PIPELINE / "live/out/scenes"
SCENES_OF_A_MOVE = ("auto-%s.json", "auto-%s-keeper.json", "auto-%s-full.json")  # as scene.py and longer_players.py name them
MADE_BY_RUNS = "sheets"  # a folder that the chain makes in its own
FINISHED, FAILED, REFUSED = 0, 1, 3  # exit status; 2 is a wrong command line
START_OF_EVENT = "EVENT "  # of a line of the whole move that is an event
NAME_OF_WHOLE_MOVE = re.compile(r"[A-Za-z0-9-]+")  # as the page server's address of a scene takes it
ONLY_FOR_THE_PAGE = ("KICK3D_WARM", "KICK3D_KEYHELPER_ROBOFLOW")
ENDS_OF_WHOLE_MOVE = ("whole_done", "whole_refused")  # the last of these counts: a late goalkeeper is told after the first
NO_PORT = 0  # of the page's key helper: that setting is left out here


class CannotStart(Exception):
    """Why a run was not started. Nothing was written and nothing paid."""


def settings_of_page() -> dict[str, str]:
    """The KICK3D_... variables the live page is started with, for the chain and the whole move."""
    sys.path.insert(0, str(PROJECT / "tools/demo"))
    import demo_setup
    switches = dict(demo_setup.page_server(NO_PORT).switches)
    return {name: value for name, value in switches.items() if name not in ONLY_FOR_THE_PAGE}


def make_environment(with_whole_move: bool) -> dict[str, str]:
    """The environment of the programs. The chain only reports whether a whole move follows."""
    return {**settings_of_page(), **os.environ, "KICK3D_WHOLE_MOVE": "1" if with_whole_move else "0"}


def check_answers(missing: str | None) -> None:
    """missing: what services.py found, None if all is there."""
    if missing:
        raise CannotStart(missing)


def check_out(out: Path) -> None:
    """The chain empties its folder first, so only a new or an empty one is taken."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise CannotStart("%s is not empty, and a run deletes what is in its folder: name a new one" % out)


def check_name(name: str) -> None:
    """The whole move overwrites its folder and its scene, so only a new name is taken."""
    if not NAME_OF_WHOLE_MOVE.fullmatch(name):
        raise CannotStart("the whole move is named after the run's folder, which may have only letters, digits"
                          " and hyphens: %s" % name)
    taken = [place for place in (PROJECT / WHOLE_MOVES / name, *(SCENES / (scene % name) for scene in SCENES_OF_A_MOVE))
             if place.exists() or place.is_symlink()]
    if taken:
        raise CannotStart("there is a whole move of this name already (%s): name another folder" % taken[0])


def check_video(video: Path, for_whole_move: bool = False) -> None:
    """The video must be there, and for the whole move inside this project: its scene names the video by its
    place in the project, and it would find out only at its end, with everything paid."""
    if not video.is_file():
        raise CannotStart("no such video: %s" % video)
    if for_whole_move and not video.resolve().is_relative_to(PROJECT):
        raise CannotStart("the whole move takes only a video inside this project: put it in %s" % (PROJECT / "video"))


@contextlib.contextmanager
def reserved_name(name: str) -> Iterator[None]:
    """Makes the folder of the whole move, which only one command can do. An empty one goes again at the end."""
    folder = PROJECT / WHOLE_MOVES / name
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        folder.mkdir()
    except FileExistsError as error:
        raise CannotStart("another command has just taken the name %s: name another folder" % name) from error
    try:
        yield
    finally:
        with contextlib.suppress(OSError):  # not empty: the whole move began
            folder.rmdir()


def reserve_out(out: Path) -> None:
    """Makes the folder of a run. Of two commands that both found it empty, only one can make a folder in it."""
    out.mkdir(parents=True, exist_ok=True)
    try:
        (out / MADE_BY_RUNS).mkdir()
    except FileExistsError as error:
        raise CannotStart("another command has just taken %s: name a new folder" % out) from error


def whole_lines(events_file: Path, signs: TextIO) -> Iterator[str]:
    """The lines of events.jsonl as they are written. The chain prints only the start of each event, after
    it is in the file: each line of `signs` is a sign to look there, and its end one more."""
    rest, place = "", 0
    for _ in itertools.chain(signs, [None]):
        if not events_file.is_file():
            continue
        with open(events_file, encoding="utf-8") as file:
            file.seek(place)
            *lines, rest = (rest + file.read()).split("\n")
            place = file.tell()
        yield from lines


def print_event(line: str) -> Event:
    """Hands an event on, with its texts cleaned: some are what a model read in the video. Returns it."""
    try:
        event = cleaned(json.loads(line))
    except ValueError:
        event = None
    if not isinstance(event, dict):
        say("not an event: " + in_one_line(line))
        return {}
    print(json.dumps(event), flush=True)
    return event


def say(text: str) -> None:
    """A word of this command among the errors of the programs."""
    print("kick3d: " + text, file=sys.stderr, flush=True)


def run_chain(video: Path, out: Path, with_whole_move: bool) -> int:
    """Video in, everything of the kick out. Returns the exit status."""
    video, out = video.resolve(), out.resolve()
    check_video(video, with_whole_move)
    check_out(out)
    if with_whole_move:
        check_name(out.name)
    check_answers(services.missing_for_a_run())
    with reserved_name(out.name) if with_whole_move else contextlib.nullcontext():
        reserve_out(out)
        environment = make_environment(with_whole_move)
        with programs.started([str(CHAIN), str(video), "--out", str(out)], environment, stdout=subprocess.PIPE) as program:
            for line in whole_lines(out / "events.jsonl", program.stdout):
                print_event(line)
            status = program.wait()
        done = last_event(read_run(out).events, "done") if (out / "events.jsonl").is_file() else None
        if status or not done or done.get("error"):
            return FAILED
        status_of_chain = REFUSED if done.get("refused") else FINISHED
        if not with_whole_move:
            return status_of_chain
        kept = "What the chain made is kept in %s" % out
        if why_not := why_no_whole_move(out):
            say("no whole move: %s. %s" % (why_not, kept))
            return REFUSED
        if missing := services.missing_for_a_run():  # the key helper can have stopped meanwhile
            say("the whole move was not started: %s. %s" % (missing, kept))
            return FAILED
        return make_whole_move(out, video) or status_of_chain


def why_no_whole_move(run_folder: Path) -> str | None:
    """Why the whole move of a run cannot succeed, or None. It pays for work on every camera before it looks at
    the body, and waits minutes for one that does not come."""
    events = read_run(run_folder).events
    done, body = last_event(events, "done"), last_event(events, "body3d")
    if not done:
        return "the run has no end: it was stopped or is still going"
    if done.get("error"):
        return "the run broke off: %s" % done["error"]
    if not body or not is_final(body):
        return "the run has no 3D body of the kicker"
    return "the 3D body of the kicker was refused" if body.get("verdict") == "refused" else None


def run_whole_move(run_folder: Path, video: Path) -> int:
    """The whole move from a run that is finished. Returns the exit status."""
    run_folder, video = run_folder.resolve(), video.resolve()
    check_video(video, for_whole_move=True)
    check_name(run_folder.name)
    if not (run_folder / "events.jsonl").is_file():
        raise CannotStart("no events.jsonl in %s" % run_folder)
    if why_not := why_no_whole_move(run_folder):
        raise CannotStart("no whole move: " + why_not)
    check_answers(services.missing_for_a_run())
    with reserved_name(run_folder.name):
        return make_whole_move(run_folder, video)


def make_whole_move(run_folder: Path, video: Path) -> int:
    """Runs the whole move, which has its folder already. Returns the exit status."""
    events_file, folder = run_folder / "events.jsonl", PROJECT / WHOLE_MOVES / run_folder.name
    SCENES.mkdir(parents=True, exist_ok=True)  # the scene goes there, and a fresh checkout does not have it
    end: Event = {}
    try:
        with programs.started([str(WHOLE_MOVE), str(events_file), str(video), run_folder.name], make_environment(True),
                              stdout=subprocess.PIPE) as program:
            for line in program.stdout:
                if not line.startswith(START_OF_EVENT):
                    print(line, end="", file=sys.stderr, flush=True)
                    continue
                event = print_event(line.removeprefix(START_OF_EVENT))
                end = event if event.get("step") in ENDS_OF_WHOLE_MOVE else end
            status = program.wait()
    finally:
        if any(folder.iterdir()):  # not before: it deletes what it finds there
            (folder / MADE_FROM).write_text(json.dumps({"run": str(events_file)}))
    if status:
        return REFUSED if end.get("step") == "whole_refused" else FAILED
    return REFUSED if any(map(is_part_refused, parts_of_whole_move(end).values())) else FINISHED
