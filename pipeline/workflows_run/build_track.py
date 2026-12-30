"""Write hosted/kick3d-ball-track.json.   python3 -B pipeline/workflows_run/build_track.py

Beside build.py, not in it: this definition is not part of the chain of run.py.
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
BLOCKS_FILE = HERE / "blocks_track.py"
DEFINITION_FILE = HERE / "hosted/kick3d-ball-track.json"
sys.dont_write_bytecode = True

# What the definition uses if a request does not say otherwise: the values of the scripts in pipeline/passer/
SETTINGS = dict(
    limit=0.12,         # metres a line of sight may miss the point (LIMIT in ball3d.py)
    rough_limit=0.25,   # metres, before the ball's speed is known (ROUGH in back_ball.py)
    gate=0.6,           # metres from where the ball should be (WILD in ball3d.py, GATE in
                        # goal_ball.py)
    fastest=30.0,       # m/s, the most a ball moves (FAST in back_ball.py)
    carry=0.02,         # seconds from the instant to a picture: one picture at 50 a second. The
                        # clocks of the views differ by up to 0.95 of one
    fill=2,             # instants in a row that a flight may fill, as ball3d.py did
    window=0.12,        # seconds before and after a touch (this and the next three: touches.py)
    change=3.5,         # m/s, the least change of speed that is a touch
    friction=0.7,       # the most a bounce changes the sideways speed, as a share of the change in
                        # upward speed
    low=0.2)            # metres: a bounce is no higher than this
TOUCH_SETTINGS = ("window", "change", "friction", "low")

Definition = dict[str, Any]     # a Workflow definition, or a part of one: JSON as Roboflow reads it


def load_build_file() -> ModuleType:
    """The build.py beside this file, with the helpers that write definitions.

    Loaded by its path, under a name of its own: this project has more files called build.py, and
    this one imports another of them by that name.
    """
    found = importlib.util.spec_from_file_location("build_run", HERE / "build.py")
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


build_run = load_build_file()
parts = build_run.base          # pipeline/workflows_hosted/build.py: the parts every definition is made of


def track() -> Definition:
    """The whole definition: sightings -> BallTrack -> BallTouches."""
    track_inputs = ["sightings", "instants", *SETTINGS]
    steps = [
        parts.step("BallTrack", "track", **from_request(track_inputs)),
        parts.step("BallTouches", "touching", ball="$steps.track.ball",
                   **from_request(TOUCH_SETTINGS))]
    outputs = {
        "ball": "$steps.track.ball",
        "flights": "$steps.track.flights",
        "touches": "$steps.touching.touches",
        "testable": "$steps.touching.testable",
        "quality": "$steps.track.quality"}
    return parts.workflow(definition_inputs(), blocks(track_inputs), steps, outputs)


def from_request(names: list[str] | tuple[str, ...]) -> dict[str, str]:
    """{input of a step: the input of the request with the same name}."""
    return {name: "$inputs." + name for name in names}


def definition_inputs() -> list[Definition]:
    """The inputs of a request: only the sightings must be given."""
    defaults = dict(instants=[], **SETTINGS)
    sightings = {"type": "WorkflowParameter", "name": "sightings"}
    optional = [{"type": "WorkflowParameter", "name": name, "default_value": default}
                for name, default in defaults.items()]
    return [sightings, *optional]


def blocks(track_inputs: list[str]) -> list[Definition]:
    """The two blocks. Both carry all of blocks_track.py, and name their own function in it."""
    code = BLOCKS_FILE.read_text()
    track_block = build_run.block(
        "BallTrack",
        "Lines of sight to the ball, from two or more camera places, met in 3D; "
        "the flights between touches.",
        track_inputs,
        {"ball": build_run.WHOLE, "flights": build_run.WHOLE, "quality": build_run.NUMBERS},
        code, "run_ball_track")
    touches_block = build_run.block(
        "BallTouches",
        "Sudden changes in the ball's path: touches and bounces.",
        ["ball", *TOUCH_SETTINGS],
        {"touches": build_run.WHOLE, "testable": build_run.WHOLE},
        code, "run_ball_touches")
    return [track_block, touches_block]


def main() -> None:
    """Write the definition beside the other hosted ones."""
    text = json.dumps(track(), indent=1) + "\n"
    DEFINITION_FILE.write_text(text)
    print("wrote hosted/kick3d-ball-track.json", len(text), "characters")


if __name__ == "__main__":
    main()
