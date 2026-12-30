"""Check only: a made move against a stored scene of the same clip. Uses nothing for the making.

    pipeline/workflow/.venv/bin/python -B pipeline/whole_move/compare_scene.py FOLDER pipeline/live/out/scenes/k3d-NAME.json
"""
import json
import sys
from pathlib import Path

import numpy as np

CLOSE, NEAR = 5, 20  # centimetres
MOST_APART = 0.03  # seconds between the instants held against each other


def percent(values: np.ndarray) -> str:
    """How many are close and near, and the middle."""
    return "%d: within %d cm %.0f%%, within %d cm %.0f%%, middle %.1f cm, worst %.0f" % (
        len(values), CLOSE, 100 * np.mean(values <= CLOSE), NEAR, 100 * np.mean(values <= NEAR),
        np.median(values), values.max())


def at_times(times: list, values: list, wanted: np.ndarray) -> np.ndarray:
    """Values in proportion between instants; nan where the nearest is too far away."""
    known = np.array(times, float)
    table = np.array(values, float).reshape(len(known), -1)
    result = np.array([np.interp(wanted, known, column) for column in table.T]).T
    result[np.abs(known[None] - wanted[:, None]).min(1) > MOST_APART] = np.nan
    return result


def main() -> None:
    """Prints the ball, the two men and the clocks."""
    folder, scene = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    ball = json.loads((folder / "ball.json").read_text())["ball"]
    times = np.array([point["t"] for point in ball])
    stored = scene["ball"]["points"]
    there = at_times([point["t"] for point in stored], [point["xyz"] for point in stored], times)
    apart = 100 * np.linalg.norm(np.array([point["xyz"] for point in ball]) - there, axis=1)
    print("ball", len(ball), "of ours;", percent(apart[~np.isnan(apart)]), "| stored",
          stored[0]["t"], stored[-1]["t"], len(stored))
    print("events stored", [(event["name"], event["t"], event.get("player"))
                            for event in scene["events"]])
    late = json.loads((folder / "clocks.json").read_text())["late"]
    state = json.loads((folder / "state.json").read_text())
    for view in scene["views"]:
        shot = str(view["shot"])
        if shot in late:
            ours = state["kick_frame"][shot] - late[shot]
            theirs = np.interp(0, view["times"], view["frames"])
            print("view", shot, "ours has the shot at %.2f, stored %.2f, %.2f late" % (
                ours, theirs, ours - theirs))
    if not (folder / "bodies.json").exists():
        return
    bodies = json.loads((folder / "bodies.json").read_text())
    for player in scene["players"]:
        if player["role"] in bodies and bodies[player["role"]]["times"]:
            compare_man(player, bodies[player["role"]])


def compare_man(player: dict, made: dict) -> None:
    """One man's joints."""
    ours = np.array([[[np.nan] * 3 if joint is None else joint for joint in body]
                     for body in made["joints"]], float)
    theirs = np.array([[[np.nan] * 3 if joint is None else joint for joint in body]
                       for body in player["joints"]], float)
    stored_times = np.array(player["times"])
    nearest = np.abs(stored_times[None] - np.array(made["times"])[:, None])
    good = nearest.min(1) <= MOST_APART
    apart = 100 * np.linalg.norm(ours[good] - theirs[nearest.argmin(1)[good]], axis=2)
    flat = apart[~np.isnan(apart)]
    hips = np.linalg.norm(ours[good][:, 11:13].mean(1) - theirs[nearest.argmin(1)[good]][:, 11:13]
                          .mean(1), axis=1) * 100
    print(player["role"], player["name"], "ours %.2f to %.2f, stored %.2f to %.2f" % (
        made["times"][0], made["times"][-1], stored_times[0], stored_times[-1]),
        "joints", percent(flat), "| hips middle %.1f cm" % np.nanmedian(hips))


if __name__ == "__main__":
    main()
