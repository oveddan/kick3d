"""Where on the rig the pose model puts its joints: one set of offsets for everybody.

    experiments/body/body_rig/.venv/bin/python -B experiments/body/body_rig/calibrate.py [--without CLIP] [--out FILE]

Fits every stored run with three views or more; carries the 3D points that at least two views agree
on into the axes of their parent joint; takes the middle over instants and both sides, then over a
clip's runs, then over clips, so that a clip with many runs counts once. Repeated, as the fit moves
with the offsets. At the end the big toe is laid on the sole. The live fit only reads the result.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

import fit
from evidence import body_from_event, views_from_motion
from names import GROUPS, MEMBERS, meet, sights_at
from rig import ANATOMY, OFFSETS_FILE, POINT_NAMES, Frames, Rig, quaternion_matrix
from runs import CASES

ROUNDS = 4
NEAR = 0.12             # metres: a point further from the rig is a mistake, not an offset
TOE_ABOVE_SOLE = 1.0    # centimetres
# Only the toe and the face are solved. Shoulder to ankle stay on the rig's own joints: solved too,
# they lay 1 to 3 cm beside them, brought 0.1 px, and let limb lengths change by 3% again.
SOLVED = ("big_toe", "nose", "eye", "ear")
FEWEST = 10             # points of one kind in a run


def points_seen(views: list, times: np.ndarray, exchanged: dict) -> np.ndarray:
    """Where the lines of sight meet, (instants, 19, 3), with the left and right of the fit; nan
    where no two views hold a point."""
    named = []
    for view in views:
        pixels, confidence = view.pixels.copy(), view.confidence.copy()
        for group, offsets in exchanged[str(view.shot)].items():
            rows, members = np.isin(view.offsets, offsets), MEMBERS[group]
            order = np.arange(19)
            order[members] = GROUPS[group][0][members]
            pixels[rows], confidence[rows] = pixels[rows][:, order], confidence[rows][:, order]
        named.append(replace(view, pixels=pixels, confidence=confidence))
    sights = sights_at(named, times)
    points, _, held = meet(np.broadcast_to(sights.centre.transpose(1, 0, 2)[:, None],
                                           (len(times), 19, len(views), 3)),
                           sights.ray.transpose(1, 2, 0, 3), sights.weight.transpose(1, 2, 0))
    return np.where(held[..., None] > 0.02, points, np.nan)


def offsets_of_run(path: Path, offsets: dict[str, list[float]]) -> dict[str, list[float]] | None:
    """The middle offset of every kind of joint in one run, centimetres of the neutral rig."""
    case = json.loads(path.read_text())
    if not case["motion"].get("joints"):
        return None
    times, chain = body_from_event(case["motion"])
    views = views_from_motion(case["given"], case["motion"])
    if len(views) < 3:
        return None
    rig = Rig(offsets)
    answer = fit.fit_views(views, times, rig=rig, chain=chain)
    pose = answer["pose"]
    frames = Frames(np.array(pose["turn"]), np.array(pose["middle"]), answer["size"])
    seen = points_seen(views, times, answer["exchanged"])
    fitted = np.array(answer["points"])[:, :19]
    seen = np.where(np.linalg.norm(seen - fitted, axis=-1, keepdims=True) < NEAR, seen, np.nan)
    state = rig.state(np.array(pose["parameters"]))[:, rig.parents[:19]]
    local = np.einsum("tpba,tpb->tpa", quaternion_matrix(state[..., 3:7]),
                      frames.to_rig(seen) - state[..., :3])
    neutral = np.einsum("pab,tpb->tpa",
                        quaternion_matrix(rig.rest_state[rig.parents[:19], 3:7]), local)
    neutral[:, [name.startswith("right_") for name in POINT_NAMES[:19]], 0] *= -1
    found = {}
    for kind in ANATOMY:
        columns = [number for number, name in enumerate(POINT_NAMES[:19]) if rig._kind(name) == kind]
        values = neutral[:, columns].reshape(-1, 3)
        values = values[~np.isnan(values[:, 0])]
        if len(values) >= FEWEST:
            found[kind] = np.median(values, 0).tolist()
    return found


def on_the_sole(offset: list[float]) -> list[float]:
    """The toe as far from the ankle as it was found, but on the sole of the neutral rig.

    The pose model's ankle and toe alone cannot tell a toe below the sole from an ankle that is
    bent; left alone, the calibration puts the toe 5 cm under the ground and bends the foot up.
    """
    rig = Rig({"big_toe": offset})
    body = rig.points(np.zeros((1, len(rig.names))))[0]
    ankle, toe = body[POINT_NAMES.index("left_ankle")], body[POINT_NAMES.index("left_big_toe")]
    outwards, down = toe[0] - ankle[0], TOE_ABOVE_SOLE - ankle[1]
    forward = np.sqrt(((toe - ankle) ** 2).sum() - outwards ** 2 - down ** 2)
    moved = [0.0, TOE_ABOVE_SOLE - toe[1], ankle[2] + forward - toe[2]]
    return np.round(np.add(offset, moved), 2).tolist()


def calibrate(without: str | None = None) -> tuple[dict[str, list[float]], dict[str, float]]:
    """The offsets, and how far clips differ from each other, centimetres."""
    offsets = {kind: list(map(float, place)) for kind, (_, place) in ANATOMY.items()}
    paths = [path for path in sorted(CASES.glob("*.json"))
             if path.stem.split("__")[0] != without]
    differ: dict[str, float] = {}
    with ProcessPoolExecutor(8) as pool:
        for _ in range(ROUNDS):
            runs = list(pool.map(partial(offsets_of_run, offsets=offsets), paths))
            for kind in SOLVED:
                clips: dict[str, list] = {}
                for path, run in zip(paths, runs):
                    if run and kind in run:
                        clips.setdefault(path.stem.split("__")[0], []).append(run[kind])
                if clips:
                    middles = np.array([np.median(own, 0) for own in clips.values()])
                    offsets[kind] = np.median(middles, 0).round(2).tolist()
                    differ[kind] = round(float(np.median(np.linalg.norm(
                        middles - offsets[kind], axis=1))), 2)
    offsets["nose"][0] = 0.0            # in the middle plane of the head
    offsets["big_toe"] = on_the_sole(offsets["big_toe"])
    return offsets, differ


def main() -> None:
    """Writes the offsets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without", help="a clip that is not looked at, to test the rest on it")
    parser.add_argument("--out", type=Path, default=OFFSETS_FILE)
    arguments = parser.parse_args()
    offsets, differ = calibrate(arguments.without)
    arguments.out.write_text(json.dumps(dict(
        what="centimetres from the parent joint, in the neutral rig's axes: outwards from the "
             "middle of the body, up, forward", without=arguments.without, offsets=offsets,
        clips_differ_by=differ), indent=1))
    for kind, place in offsets.items():
        print("%-9s %-11s %s  clips differ by %s cm" % (kind, ANATOMY[kind][0], place,
                                                        differ.get(kind)))


if __name__ == "__main__":
    main()
