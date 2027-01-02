"""The building blocks of this project as commands, for an agent or a person.

    python tools/kick3d/kick3d.py steps                                 the steps of the chain and where each runs
    python tools/kick3d/kick3d.py run VIDEO --out DIR [--whole-move]    video in, 3D out; events on stdout
    python tools/kick3d/kick3d.py whole-move RUN_DIR VIDEO              the whole move from a finished run
    python tools/kick3d/kick3d.py report RUN_DIR [--json]               what came out of each step, and why not
    python tools/kick3d/kick3d.py pictures RUN_DIR [--crops DIR]        the few pictures to judge a run by (--all: every one)

and single blocks, which print JSON:

    python tools/kick3d/kick3d.py cuts VIDEO
    python tools/kick3d/kick3d.py camera VIDEO --frame N
    python tools/kick3d/kick3d.py joints PICTURE --box LEFT TOP RIGHT BOTTOM
    python tools/kick3d/kick3d.py body VIEWS.json
    python tools/kick3d/kick3d.py workflow NAME --inputs INPUTS.json
    python tools/kick3d/kick3d.py rerun RUN_DIR --out DIR

`run`, `whole-move`, a hosted `workflow` and `rerun --ball` are paid. Before them: a key helper is up (tools/keyhelper/README.md), its
address is in KICK3D_KEYHELPER, the model files are on this machine (tools/setup/check.py), and for the whole move the
video is inside this repository's folder. Stopping a command stops all it started. The rest is in
.claude/skills/kick3d/SKILL.md.

Exit status: 0 it is there; 1 it broke off; 2 the command is wrong, nothing was started; 3 it came to its end
but something was refused, and the output says what and why.

Use the Python of the pipeline (docs/setup.md); `run`, `whole-move` and `rerun` start their programs with it in any case.
`steps`, `report` and `pictures` need only Python 3.10 or newer, no packages.
"""
import sys

if sys.version_info < (3, 10):
    print("kick3d: this is Python %d.%d, and it needs 3.10 or newer: use pipeline/workflow/.venv/bin/python" % sys.version_info[:2],
          file=sys.stderr)
    sys.exit(2)

import argparse
import contextlib
import json
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import chain_steps  # noqa: E402
import clean_text  # noqa: E402
import picture_crops  # noqa: E402
import programs  # noqa: E402
import rerun  # noqa: E402
import run_chain  # noqa: E402
import run_folder  # noqa: E402
import run_pictures  # noqa: E402
import run_report  # noqa: E402
import services  # noqa: E402
import single_blocks  # noqa: E402

WRONG_COMMAND = 2
BEFORE_A_RUN = """Video in, 3D of the kick out. Events on stdout, one JSON object a line.

Needed first: a key helper that is up (tools/keyhelper/README.md) with its address in KICK3D_KEYHELPER, the model files
on this machine (tools/setup/check.py), and for --whole-move a video inside this repository's folder. If one is missing,
nothing starts and nothing is paid.
Costs 35 to 86 paid calls to Roboflow, retries not counted, and with --whole-move 7 to 179 more (stored runs).
The rest is in .claude/skills/kick3d/SKILL.md."""


def read_arguments() -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, *paths: str, as_json: bool = False, about: str | None = None) -> argparse.ArgumentParser:
        command = commands.add_parser(name, description=about, formatter_class=argparse.RawDescriptionHelpFormatter)
        for path in paths:
            command.add_argument(path, type=Path)
        if as_json:
            command.add_argument("--json", action="store_true", help="for a program to read")
        return command

    add("steps", as_json=True)
    add("report", "run_folder", as_json=True)
    pictures = add("pictures", "run_folder", as_json=True)
    pictures.add_argument("--all", action="store_true", help="not only one shot for each camera position")
    pictures.add_argument("--crops", type=Path, metavar="DIR",
                          help="also cut the kicker out of each contact picture listed, enlarged, into this folder")
    run = add("run", "video", about=BEFORE_A_RUN)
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
    again = add("rerun", "run_folder")
    again.add_argument("--out", type=Path, required=True, help="a new folder")
    again.add_argument("--video", type=Path, help="needed for --sequence and --ball")
    again.add_argument("--sequence", action="store_true", help="also the motion through the kick")
    again.add_argument("--ball", action="store_true", help="also the ball: paid, needs the key helper")
    again.add_argument("--before", type=float, metavar="SECONDS", help="of the motion, before contact")
    again.add_argument("--after", type=float, metavar="SECONDS", help="of the motion, after contact")
    return parser.parse_args()


def show(value: Any, text: str, as_json: bool) -> int:
    """Prints a value as JSON or as its text. What is from a run's files was cleaned when it was read (run_folder.py)."""
    print(json.dumps(value, indent=1) if as_json else clean_text.without_controls(text, kept="\n"))
    return run_chain.FINISHED


def check_workflow(name: str) -> None:
    """Whether one Workflow can be asked: the key helper for a hosted one, the weights for one that runs here."""
    run_chain.check_answers(services.missing_key_helper() if single_blocks.is_hosted(name) else
                            services.missing_weights(single_blocks.weights_needed(name)))


def run_block(arguments: argparse.Namespace) -> tuple[Any, bool]:
    """The answer of a single block, and whether it is one: a refused camera or body is not."""
    if arguments.command == "cuts":
        run_chain.check_video(arguments.video)
        check_workflow("video-to-shots")
        return single_blocks.find_cuts(arguments.video.resolve()), True
    if arguments.command == "camera":
        run_chain.check_video(arguments.video)
        check_workflow("contact-to-camera")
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
    check_workflow(arguments.name)
    return single_blocks.ask_workflow(arguments.name, json.loads(arguments.inputs.read_text())), True


def main() -> int:
    """Runs one command. Returns the exit status."""
    arguments = read_arguments()
    command = arguments.command
    programs.end_orderly()
    try:
        if command == "steps":
            steps = chain_steps.list_steps()
            return show(steps, chain_steps.as_text(steps), arguments.json)
        if command == "report":
            report = run_report.make_report(run_folder.read_run(arguments.run_folder))
            return show(report, run_report.as_text(report), arguments.json)
        if command == "pictures":
            run = run_folder.read_run(arguments.run_folder)
            pictures = run_pictures.list_pictures(run)
            chosen = [picture for picture in pictures if arguments.all or picture["look_first"]]
            if arguments.crops:
                chosen = picture_crops.add_crops(run, chosen, arguments.crops)
            listed = chosen + [picture for picture in pictures if not arguments.all and not picture["look_first"]]
            return show(chosen, run_pictures.as_text(run, listed, arguments.all), arguments.json)
        if command == "run":
            return run_chain.run_chain(arguments.video, arguments.out, arguments.whole_move)
        if command == "whole-move":
            return run_chain.run_whole_move(arguments.run_folder, arguments.video)
        if command == "rerun":
            return rerun.make_again(arguments.run_folder, arguments.out, arguments.video, rerun.Wanted(
                arguments.sequence, arguments.ball, arguments.before, arguments.after))
        with contextlib.redirect_stdout(sys.stderr):  # the engine prints too; stdout is for the answer
            answer, is_there = run_block(arguments)
    except (run_chain.CannotStart, run_folder.NotARun, picture_crops.CannotCrop) as error:
        print("kick3d: %s" % error, file=sys.stderr)
        return WRONG_COMMAND
    except ImportError as error:
        print("kick3d: %s: use pipeline/workflow/.venv/bin/python (docs/setup.md)" % error, file=sys.stderr)
        return WRONG_COMMAND
    except KeyboardInterrupt:
        print("kick3d: stopped, with every program it had started", file=sys.stderr)
        return run_chain.FAILED
    except (single_blocks.BlockFailed, OSError, ValueError, RuntimeError) as error:
        print("kick3d: failed: %s" % error, file=sys.stderr)
        return run_chain.FAILED
    print(json.dumps(answer))
    return run_chain.FINISHED if is_there else run_chain.REFUSED


if __name__ == "__main__":
    sys.exit(main())
