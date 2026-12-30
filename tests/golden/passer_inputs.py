"""Cuts the inputs of passer_scenarios.py out of the stored files in pipeline/passer/out and pipeline/live/out.

Only record.py uses this. Those files are not in git; what is kept here is numbers only.
"""
import json
import pickle
from pathlib import Path
from typing import Any

# Decoded JSON of a stored result, whose shape differs from file to file.
Json = dict[str, Any]

HIPS_AND_ANKLES = (11, 12, 15, 16)      # joint numbers; the touch rule and `known` read no others
KEEPER_WINDOW = (-0.1, 0.6)             # seconds round the keeper's touch at 0.22
PLAYER_INSTANTS = 30                    # instants of each player given to `player`


def _read(file: Path) -> Any:
    """Decoded content of a JSON file."""
    return json.loads(file.read_text())


def _fewer_joints(player: Json) -> Json:
    """One player of the scene with only his hips and ankles left."""
    joints = [[joint if number in HIPS_AND_ANKLES else None for number, joint in enumerate(body)]
              for body in player["joints"]]
    return {"role": player["role"], "times": player["times"], "joints": joints}


def scene(data_root: Path) -> Json:
    """The long Serie A scene: the ball, the events, and the players' hips and ankles."""
    stored = _read(data_root / "pipeline/live/out/scenes/seriea-pass-long.json")
    return {"ball": stored["ball"], "events": stored["events"],
            "joint_names": stored["joint_names"],
            "players": [_fewer_joints(player) for player in stored["players"]]}


def _plain_row(row: Json) -> Json:
    """One view's look at one instant: how late its picture is, and the lines of sight."""
    found = [{"pos": one["pos"].tolist(), "ray": one["ray"].tolist()} for one in row["found"]]
    return {"late": row["late"], "found": found}


def sightings(data_root: Path) -> Json:
    """Every line of sight to the ball after the shot: {instant: {shot: {late, found}}}."""
    with open(data_root / "pipeline/passer/out/ball_goal_seen.pkl", "rb") as file:
        stored = pickle.load(file)["seen"]      # noqa: S301  (written by pipeline/passer/goal_look.py)
    return {str(instant): {str(shot): _plain_row(row) for shot, row in rows.items()}
            for instant, rows in stored.items()}


def _slice_of_motion(motion: Json, keep: range) -> Json:
    """Some instants of one player's stored motion."""
    there = [n for n in keep if n < len(motion["times"])]
    return {name: [motion[name][n] for n in there] for name in ("times", "joints", "rows")}


def bodies(data_root: Path) -> Json:
    """The keeper round his touch, and the first instants of passer and scorer."""
    folder = data_root / "pipeline/passer/out"
    keeper = _read(folder / "keeper.json")["keeper_joints_upright"]["whole"]
    first, last = KEEPER_WINDOW
    near = [n for n, time in enumerate(keeper["times"]) if first <= time <= last]
    motion = _read(folder / "long_motion.json")
    start = range(PLAYER_INSTANTS)
    return {
        "keeper": _slice_of_motion(keeper, range(near[0], near[-1] + 1)),
        "passer": {"whole": _slice_of_motion(motion["passer"]["whole"], start)},
        "scorer": {part: _slice_of_motion(motion["scorer"][part], start)
                   for part in ("whole", "2.90 to 4.10")},
    }


def everything(data_root: Path) -> dict[str, Json]:
    """{fixture name: content} of all inputs of passer_scenarios.py."""
    goal = _read(data_root / "pipeline/passer/out/ball_goal.json")["ball"]
    return {
        "passer_scene": scene(data_root),
        "passer_sightings": sightings(data_root),
        "passer_bodies": bodies(data_root),
        "passer_goal_ball": {"ball": [{"t": one["t"], "xyz": one["xyz"]} for one in goal]},
        "passer_kinks": _read(data_root / "pipeline/passer/out/resync.json")["kinks"],
        "ball_track": _read(data_root / "tests/workflow_fixtures/ball_track.json")["input"],
    }
