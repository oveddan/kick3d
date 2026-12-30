"""Put a view with a camera solved from the body back into the triangulation: what does it change?

    pipeline/workflow/.venv/bin/python -B experiments/camera/camera_from_body/measure_circularity.py

Writes out/circularity.json with two lists of rows:
    returned    the body without a view, with it through its true camera, and with it through the
                camera solved from the body; and the same with one joint of that view put wrong
    witnessed   the same three bodies judged by yet another solved view, which none of them has
                seen: the only test here that is not circular
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np
from body_camera import BodyCamera, carry, solve_camera_from_body
from measure_held_out import Case, all_cases, look_of
from scoring import (MOST_TRUE_MISS, Heights, heights_in_pixels, middle_of, true_camera_timing,
                     true_joint_misses)
from stored import (BALL, CLIPS, JOINT_COUNT, OUT, GivenView, Look, Motion, body_without,
                    frame_rate_of, given_views, rebuild_body, solved_looks)

RESULTS = OUT / "circularity.json"
WORKERS = 14
RETURNED_SHOT = 99          # the returned view's number: last, so the clock stays another view's
FIRST_BODY_JOINT = 5        # shoulders to ankles; the face is left out
WRONG_JOINTS = {"right_wrist": 10, "left_knee": 13, "right_ankle": 16}
WRONG_BY = 0.10             # share of his height a joint is moved sideways: 18 cm at him
CENTIMETRES = 100

Row = dict[str, Any]


def main() -> None:
    """Measure every case and every witness, and write the rows."""
    with ProcessPoolExecutor(WORKERS) as pool:
        returned = [row for row in pool.map(return_view, all_cases()) if row]
        witnessed = [row for row in pool.map(ask_witness, all_witnesses()) if row]
    RESULTS.write_text(json.dumps({"returned": returned, "witnessed": witnessed}, indent=1))
    print(f"{len(returned)} returned, {len(witnessed)} witnessed in {RESULTS.name}")


# ---------------------------------------------------------------- the returned view

def view_of(clip: str, shot: int) -> GivenView:
    """One stored view, as the motion step takes it."""
    return next(view for view in given_views(clip) if view["shot"] == shot)


def with_true_camera(view: GivenView) -> GivenView:
    """The view as stored, numbered to come last."""
    return {**view, "shot": RETURNED_SHOT}


def with_solved_camera(view: GivenView, look: Look, solved: BodyCamera) -> GivenView:
    """The view with the camera solved from the body.

    The joints of every picture are carried into the contact picture, where the one solved camera
    holds for all of them; the zoom of the other pictures is then not needed."""
    contact_pixels = carry(look.pixels, np.linalg.inv(look.background))
    camera = solved.camera.packed()
    joints: dict[str, Any] = {}
    toes: dict[str, Any] = {}
    for index, offset in enumerate(look.offsets):
        if look.sureness[index, :JOINT_COUNT].any():
            sureness = look.sureness[index]
            joints[str(offset)] = [contact_pixels[index, :JOINT_COUNT].tolist(),
                                   sureness[:JOINT_COUNT].tolist()]
            toe_pixels = [[None if np.isnan(value) else float(value) for value in toe]
                          for toe in contact_pixels[index, JOINT_COUNT:BALL]]
            toes[str(offset)] = [toe_pixels, sureness[JOINT_COUNT:BALL].tolist()]
    cameras = {offset: camera for offset in joints}
    return {**view, "shot": RETURNED_SHOT, "camera": camera, "cameras": cameras,
            "joints": joints, "toes": toes}


def with_wrong_joint(look: Look, joint: int, heights: Heights) -> Look:
    """The same view with one joint moved sideways by WRONG_BY of his height in every picture."""
    pixels = look.pixels.copy()
    pixels[:, joint, 0] += WRONG_BY * heights
    return replace(look, pixels=pixels)


def joints_of(view: GivenView, look: Look) -> GivenView:
    """The stored view with the 2D joints of `look`, for a wrong joint seen by the true camera."""
    places = {offset: index for index, offset in enumerate(look.offsets)}
    joints = {offset: [look.pixels[places[int(offset)], :JOINT_COUNT].tolist(), sureness]
              for offset, (_, sureness) in view["joints"].items() if int(offset) in places}
    return {**view, "joints": joints}


# ---------------------------------------------------------------- what it changes

def apart(motion: Motion | None, other: Motion | None, joint: int | None = None) -> float | None:
    """The middle distance between two bodies at the same moments, cm: of one joint, or of all from
    the shoulders down. None where there is nothing to compare."""
    if motion is None or other is None:
        return None
    chosen = slice(FIRST_BODY_JOINT, JOINT_COUNT) if joint is None else slice(joint, joint + 1)
    difference = motion.points[:, chosen] - other.at(motion.times)[:, chosen]
    return middle_of(CENTIMETRES * np.linalg.norm(difference, axis=-1))


def return_view(case: Case) -> Row | None:
    """How far the body moves when the held-out view comes back; None if there is no body."""
    without = body_without(case.clip, case.held_out, case.body_from)
    if without is None:
        return None
    look = look_of(case.clip, case.held_out)
    view = view_of(case.clip, case.held_out)
    others = [view_of(case.clip, shot) for shot in case.body_from]
    solved = solve_camera_from_body(without, look)
    if solved is None:
        return None
    rate = frame_rate_of(case.clip)
    true = rebuild_body([*others, with_true_camera(view)], rate)
    recovered = rebuild_body([*others, with_solved_camera(view, look, solved)], rate)
    row = {"clip": case.clip, "held_out": case.held_out, "views": len(case.body_from),
           "is_pair": case.is_pair, "truth_usable": truth_is_usable(without, look),
           "true_used": is_used(true), "recovered_used": is_used(recovered),
           "without_to_true": apart(without, true),
            "without_to_recovered": apart(without, recovered),
           "recovered_to_true": apart(recovered, true)}
    heights = heights_in_pixels(look, without.middle())
    for name, joint in WRONG_JOINTS.items():
        wrong = with_wrong_joint(look, joint, heights)
        wrong_solved = solve_camera_from_body(without, wrong)
        wrong_true = rebuild_body([*others, with_true_camera(joints_of(view, wrong))], rate)
        wrong_view = with_solved_camera(view, wrong, wrong_solved)
        wrong_recovered = rebuild_body([*others, wrong_view], rate)
        row[f"{name}_true"] = apart(true, wrong_true, joint)
        row[f"{name}_recovered"] = apart(recovered, wrong_recovered, joint)
    return row


def truth_is_usable(motion: Motion, look: Look) -> bool:
    """Whether the view's true camera agrees with the body at all."""
    miss = miss_in_view(motion, look)
    return miss is not None and miss <= MOST_TRUE_MISS


def is_used(motion: Motion | None) -> bool:
    """Whether the motion step kept the returned view."""
    return motion is not None and RETURNED_SHOT in motion.timings


# ---------------------------------------------------------------- the witness

def all_witnesses() -> list[tuple[Case, int]]:
    """Every (held-out view, witness) of a kick that leaves at least two views for the body."""
    found = []
    for clip in CLIPS:
        shots = [view["shot"] for view in given_views(clip)]
        seen = [look.shot for look in solved_looks(clip)]
        for held_out, witness in itertools.permutations(seen, 2):
            others = [shot for shot in shots if shot not in (held_out, witness)]
            if len(others) >= 2:
                found.append((Case(clip, held_out, others, False), witness))
    return found


def miss_in_view(motion: Motion | None, look: Look) -> float | None:
    """The middle miss, %, of a body in a view through its true camera, with the best timing."""
    if motion is None:
        return None
    heights = heights_in_pixels(look, motion.middle())
    timing = true_camera_timing(motion, look, heights)
    return middle_of(true_joint_misses(motion, look, timing, heights))


def ask_witness(question: tuple[Case, int]) -> Row | None:
    """The three bodies judged by a view that none of them has seen."""
    case, witness = question
    without = body_without(case.clip, case.held_out, case.body_from)
    if without is None:
        return None
    look = look_of(case.clip, case.held_out)
    view = view_of(case.clip, case.held_out)
    others = [view_of(case.clip, shot) for shot in case.body_from]
    solved = solve_camera_from_body(without, look)
    if solved is None:
        return None
    rate = frame_rate_of(case.clip)
    true = rebuild_body([*others, with_true_camera(view)], rate)
    recovered = rebuild_body([*others, with_solved_camera(view, look, solved)], rate)
    judge = look_of(case.clip, witness)
    return {"clip": case.clip, "held_out": case.held_out, "witness": witness,
            "views": len(case.body_from), "without": miss_in_view(without, judge),
            "with_true": miss_in_view(true, judge),
            "with_recovered": miss_in_view(recovered, judge),
            "recovered_used": is_used(recovered), "true_used": is_used(true)}


if __name__ == "__main__":
    main()
