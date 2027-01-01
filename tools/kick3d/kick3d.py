"""The building blocks of this project as commands, for an agent or a person.

    python tools/kick3d/kick3d.py steps                                 the steps of the chain and where each runs
    python tools/kick3d/kick3d.py run VIDEO --out DIR [--whole-move]    video in, 3D out; events on stdout
    python tools/kick3d/kick3d.py whole-move RUN_DIR VIDEO              the whole move from a finished run
    python tools/kick3d/kick3d.py report RUN_DIR [--json]               what came out of each step, and why not
    python tools/kick3d/kick3d.py pictures RUN_DIR [--all] [--json]     the few pictures to judge a run by, or all

and single blocks, which print JSON:

    python tools/kick3d/kick3d.py cuts VIDEO
    python tools/kick3d/kick3d.py camera VIDEO --frame N
    python tools/kick3d/kick3d.py joints PICTURE --box LEFT TOP RIGHT BOTTOM
    python tools/kick3d/kick3d.py body VIEWS.json
    python tools/kick3d/kick3d.py workflow NAME --inputs INPUTS.json
    python tools/kick3d/kick3d.py rerun RUN_DIR --out DIR

Exit status: 0 it is there; 1 it broke off; 2 the command is wrong, nothing was started; 3 it came to its end
but something was refused, and the output says what and why.

Use the Python of the pipeline (docs/setup.md). `steps`, `report` and `pictures` need only Python 3.10 or newer, no packages.
"""
import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import chain_steps  # noqa: E402
import run_chain  # noqa: E402
import run_folder  # noqa: E402
import run_pictures  # noqa: E402
import run_report  # noqa: E402
import services  # noqa: E402
import single_blocks  # noqa: E402

WRONG_COMMAND = 2


def read_arguments() -> tuple[argparse.Namespace, list[str]]:
    """The command line, and what `rerun` hands on to pipeline/live/run.py."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, *paths: str, as_json: bool = False) -> argparse.ArgumentParser:
        command = commands.add_parser(name)
        for path in paths:
            command.add_argument(path, type=Path)
        if as_json:
            command.add_argument("--json", action="store_true", help="for a program to read")
        return command

    add("steps", as_json=True)
    add("report", "run_folder", as_json=True)
    pictures = add("pictures", "run_folder", as_json=True)
    pictures.add_argument("--all", action="store_true", help="not only one shot for each camera position")
    run = add("run", "video")
    run.add_argument("--out", type=Path, required=True, help="a new folder")
    run.add_argument("--whole-move", action="store_true", help="then the whole move, named after the folder")
    add("whole-move", "run_folder", "video")
    add("cuts", "video")
    camera = add("camera", "video")
    camera.add_argument("--frame", type=int, required=True, help="counted from 0")
    camera.add_argument("--shot", type=int, nargs=2, metavar=("FIRST", "LAST"), help="frames; else found first")
    camera.add_argument("--drawing", type=Path, metavar="DIR", help="draw the lines on the frame, into this folder")
    joints = add("joints", "picture")
    joints.add_argument("--box", type=float, nargs=4, required=True, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="round the person, pixels of the picture at 1920 x 1080")
    add("body", "views")
    workflow = add("workflow")
    workflow.add_argument("name", help="as `steps` lists it")
    workflow.add_argument("--inputs", type=Path, required=True,
                          help='JSON object; {"picture_file": PATH} stands for a picture')
    rerun = add("rerun", "run_folder")
    rerun.add_argument("--out", type=Path, required=True, help="a new folder")
    rerun.add_argument("--video", type=Path, help="needed for --sequence and --ball")
    arguments, more = parser.parse_known_args()
    if more and arguments.command != "rerun":
        parser.error("unknown: " + " ".join(more))
    return arguments, more


def show(value: Any, text: str, as_json: bool) -> int:
    """Prints a value as JSON or as its text."""
    print(json.dumps(value, indent=1) if as_json else text)
    return run_chain.FINISHED


def run_block(arguments: argparse.Namespace) -> tuple[Any, bool]:
    """The answer of a single block, and whether it is one: a refused camera or body is not."""
    if arguments.command == "cuts":
        run_chain.check_video(arguments.video)
        return single_blocks.find_cuts(arguments.video.resolve()), True
    if arguments.command == "camera":
        run_chain.check_video(arguments.video)
        if arguments.drawing:
            arguments.drawing.mkdir(parents=True, exist_ok=True)
        found = single_blocks.solve_camera(arguments.video.resolve(), arguments.frame, arguments.shot,
                                           arguments.drawing and arguments.drawing.resolve())
        return found, found["accepted"]
    if arguments.command == "joints":
        run_chain.check_answers(services.missing_pose_service())
        found = single_blocks.find_joints(arguments.picture, arguments.box)
        return found, bool(found["people"])
    if arguments.command == "body":
        body = single_blocks.solve_body(json.loads(arguments.views.read_text()))
        return body, body["verdict"] != "refused"
    if single_blocks.is_hosted(arguments.name):
        run_chain.check_answers(services.missing_key_helper())
    return single_blocks.ask_workflow(arguments.name, json.loads(arguments.inputs.read_text())), True


def main() -> int:
    """Runs one command. Returns the exit status."""
    arguments, more = read_arguments()
    command = arguments.command
    try:
        if command == "steps":
            steps = chain_steps.list_steps()
            return show(steps, chain_steps.as_text(steps), arguments.json)
        if command == "report":
            report = run_report.make_report(run_folder.read_run(arguments.run_folder))
            return show(report, run_report.as_text(report), arguments.json)
        if command == "pictures":
            pictures = run_pictures.list_pictures(run_folder.read_run(arguments.run_folder))
            chosen = [picture for picture in pictures if arguments.all or picture["look_first"]]
            return show(chosen, run_pictures.as_text(pictures, arguments.all), arguments.json)
        if command == "run":
            return run_chain.run_chain(arguments.video, arguments.out, arguments.whole_move)
        if command == "whole-move":
            return run_chain.run_whole_move(arguments.run_folder, arguments.video)
        if command == "rerun":
            run_chain.check_out(arguments.out)
            run_chain.check_answers(services.missing_pose_service())
            return single_blocks.rerun_from_cameras(arguments.run_folder.resolve(), arguments.out.resolve(),
                                                    arguments.video and arguments.video.resolve(), more)
        with contextlib.redirect_stdout(sys.stderr):  # the engine prints too; stdout is for the answer
            answer, is_there = run_block(arguments)
    except (run_chain.CannotStart, run_folder.NotARun) as error:
        print("kick3d: %s" % error, file=sys.stderr)
        return WRONG_COMMAND
    except (single_blocks.BlockFailed, OSError, ValueError, RuntimeError) as error:
        print("kick3d: failed: %s" % error, file=sys.stderr)
        return run_chain.FAILED
    print(json.dumps(answer))
    return run_chain.FINISHED if is_there else run_chain.REFUSED


if __name__ == "__main__":
    sys.exit(main())
