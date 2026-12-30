"""Takes the place of pipeline/passer/clip.py for the scripts of pipeline/passer/ that pipeline/whole_move/ uses as a library.

Those scripts read everything that differs between clips from one record, `CLIP`, typed in by hand.
Here the same record is filled from out/NAME/state.json, which the steps of pipeline/whole_move/ write from
what the live run and the steps before them found. Nothing in this file is about one clip.

The folder is named by the environment variable KICK3D_WHOLE_MOVE. This file must come before
pipeline/passer/ on sys.path (step.py sees to that).
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCENES = ROOT / "live/out/scenes"
FOLDER = Path(os.environ["KICK3D_WHOLE_MOVE"])
STATE_FILE = Path(os.environ.get("KICK3D_WHOLE_STATE") or FOLDER / "state.json")

MOST_BALL_CALLS = 1500  # paid calls for the ball in one run of a step
FRAMES_PER_BALL_STEP_UNTIL = 0.3  # seconds after the shot in which every picture is looked at


def passer_module() -> Any:
    """pipeline/passer/clip.py itself, under another name: only its record type is wanted."""
    name = "passer_clip"
    if name not in sys.modules:
        found = importlib.util.spec_from_file_location(name, ROOT / "passer/clip.py")
        module = importlib.util.module_from_spec(found)
        sys.modules[name] = module
        found.loader.exec_module(module)
    return sys.modules[name]


def with_whole_numbers(by_shot: dict[str, Any]) -> dict[int, Any]:
    """JSON has text for the shots' numbers."""
    return {int(shot): tuple(value) if isinstance(value, list) else value
            for shot, value in by_shot.items()}


def clip_from_state(state: dict[str, Any]) -> Any:
    """The record, with what is known so far. What no step here reads has an empty value."""
    kick_frame = with_whole_numbers(state["kick_frame"])
    start, end = state["window"]
    return passer_module().Clip(
        video=Path(state["video"]), run=Path(state["run"]), out=FOLDER,
        frames_per_second=state["frames_per_second"],
        shots=tuple(state["shots"]), kick_frame=kick_frame,
        shot_range=with_whole_numbers(state["shot_range"]),
        clock_zero_frame=kick_frame, clock_zero_time=0.0,
        followed_players=tuple(state["followed"]),
        whole_stretches={}, parts={},
        contact_frame=None,
        launch_place=tuple(state["launch_place"]), launch_velocity=tuple(state["launch_velocity"]),
        every_frame_until=FRAMES_PER_BALL_STEP_UNTIL, last_ball_time=end,
        free_flight=(0.0, end), ball_cuts=[start, 0.0, end], most_ball_calls=MOST_BALL_CALLS,
        last_net_time=end, net_views=(), not_the_ball=None,
        keeper_stretch=(start, end), keeper_parts=[], keeper_late_views=(end, ()),
        first_instant=start, last_instant=end, earliest=start, latest=end, longest_unseen=1.0,
        most_people_calls=MOST_BALL_CALLS,
        base_scene=FOLDER / "base_scene.json", all_scene=FOLDER / "all_scene.json",
        shot_speed=with_whole_numbers(state["shot_speed"]),
        scorer_wears_white=state["scorer_wears_white"],
        # Never empty: long_follow.py would take the boxes typed in for Serie A instead.
        start_boxes={"passer": {}},
        left_right_rule="window",
    )


CLIP = clip_from_state(json.loads(STATE_FILE.read_text()))
# The scripts ask `CLIP is SERIE_A`: here never. pipeline/passer/cameras.py wants its pass pictures, which were
# picked by eye: it gets none.
SERIE_A = SimpleNamespace(clock_zero_frame={})
STORED_CLIP, CORRECTED = CLIP, None
