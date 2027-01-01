"""Starts the chain and the whole move as they are, in programs of their own, and hands their events on.

The settings are those the live page is started with (tools/demo/demo_setup.py). A KICK3D_... variable that is
already set wins. The address of the key helper is never guessed: it is in KICK3D_KEYHELPER.
"""
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from chain_steps import CHAIN, PIPELINE, PROJECT
import services
from run_folder import LINK_TO_WHOLE_MOVE, WHOLE_MOVES, last_event, read_run

WHOLE_MOVE = PIPELINE / "whole_move/run.py"
SCENES = PIPELINE / "live/out/scenes"
FINISHED, FAILED, REFUSED = 0, 1, 3  # exit status; 2 is a wrong command line
START_OF_EVENT = "EVENT "  # of a line of the whole move that is an event
NAME_OF_WHOLE_MOVE = re.compile(r"[A-Za-z0-9-]+")  # as the page server's address of a scene takes it
ONLY_FOR_THE_PAGE = ("KICK3D_WARM", "KICK3D_KEYHELPER_ROBOFLOW")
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


def check_answers(*missing: str | None) -> None:
    """missing: what services.py found, None if all is there."""
    for problem in missing:
        if problem:
            raise CannotStart(problem)


def check_out(out: Path) -> None:
    """The chain empties its folder first, so only a new or an empty one is taken."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise CannotStart("%s is not empty, and a run deletes what is in its folder: name a new one" % out)


def check_name(name: str) -> None:
    """The whole move overwrites its folder and its scene, so only a new name is taken."""
    if not NAME_OF_WHOLE_MOVE.fullmatch(name):
        raise CannotStart("the whole move is named after the run's folder, which may have only letters, digits"
                          " and hyphens: %s" % name)
    taken = [place for place in (PROJECT / WHOLE_MOVES / name, SCENES / ("auto-%s.json" % name)) if place.exists()]
    if taken:
        raise CannotStart("there is a whole move of this name already (%s): name another folder" % taken[0])


def check_video(video: Path, for_whole_move: bool = False) -> None:
    """The video must be there, and for the whole move inside this project: its scene names the video by its
    place in the project, and it would find out only at its end, with everything paid."""
    if not video.is_file():
        raise CannotStart("no such video: %s" % video)
    if for_whole_move and not video.resolve().is_relative_to(PROJECT):
        raise CannotStart("the whole move takes only a video inside this project: put it in %s" % (PROJECT / "video"))


def whole_lines(events_file: Path, signs: TextIO) -> Iterator[str]:
    """The lines of events.jsonl as they are written. The chain prints only the start of each event, after
    it is in the file: each line of `signs` is a sign to look there."""
    rest, place = "", 0
    for _ in signs:
        if not events_file.is_file():
            continue
        with open(events_file, encoding="utf-8") as file:
            file.seek(place)
            *lines, rest = (rest + file.read()).split("\n")
            place = file.tell()
        yield from lines


def start(command: list[str], environment: dict[str, str]) -> "subprocess.Popen[str]":
    """A program of the pipeline, with the Python that runs this one. Its errors go where ours do."""
    return subprocess.Popen([sys.executable, "-B", "-u", *command], cwd=PROJECT, env=environment,
                            stdout=subprocess.PIPE, text=True)


def run_chain(video: Path, out: Path, with_whole_move: bool) -> int:
    """Video in, everything of the kick out. Returns the exit status."""
    video, out = video.resolve(), out.resolve()
    check_video(video, with_whole_move)
    check_out(out)
    if with_whole_move:
        check_name(out.name)
    check_answers(services.missing_key_helper(), services.missing_files_of_a_run())
    program = start([str(CHAIN), str(video), "--out", str(out)], make_environment(with_whole_move))
    try:
        for line in whole_lines(out / "events.jsonl", program.stdout):
            print(line, flush=True)
        status = program.wait()
    finally:
        program.terminate()
    done = last_event(read_run(out).events, "done") if (out / "events.jsonl").is_file() else None
    if status or not done or done.get("error"):
        return FAILED
    status_of_whole_move = run_whole_move(out, video) if with_whole_move else FINISHED
    return status_of_whole_move or (REFUSED if done.get("refused") else FINISHED)


def run_whole_move(run_folder: Path, video: Path) -> int:
    """The whole move from a run that is finished. Returns the exit status."""
    run_folder, video = run_folder.resolve(), video.resolve()
    check_video(video, for_whole_move=True)
    check_name(run_folder.name)
    events_file = run_folder / "events.jsonl"
    if not events_file.is_file():
        raise CannotStart("no events.jsonl in %s" % run_folder)
    check_answers(services.missing_key_helper(), services.missing_files_of_a_run())
    folder = PROJECT / WHOLE_MOVES / run_folder.name
    SCENES.mkdir(parents=True, exist_ok=True)  # the scene goes there, and a fresh checkout does not have it
    (run_folder / LINK_TO_WHOLE_MOVE).write_text(json.dumps({"folder": str(folder)}))
    program = start([str(WHOLE_MOVE), str(events_file), str(video), run_folder.name], make_environment(True))
    last = {}
    try:
        for line in program.stdout:
            if line.startswith(START_OF_EVENT):
                print(line.removeprefix(START_OF_EVENT), end="", flush=True)
                last = json.loads(line.removeprefix(START_OF_EVENT))
            else:
                print(line, end="", file=sys.stderr, flush=True)
        status = program.wait()
    finally:
        program.terminate()
    return FINISHED if not status else REFUSED if last.get("step") == "whole_refused" else FAILED
