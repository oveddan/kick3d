"""Hold out one solved view at a time and solve its camera from the body the other views give.

    pipeline/workflow/.venv/bin/python -B experiments/camera/camera_from_body/measure_held_out.py

Writes out/held_out.json: a row for each held-out view, body and way of fitting. The body is made
from all other solved views, and once more from every pair of them (the common case is two views).
Three ways of fitting: the contact picture alone, the whole window, the window with the ball.
A fourth fits on the pictures up to contact only, so that the later ones can test it.
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from body_camera import BodyCamera, solve_camera_from_body
from scoring import (MOST_TRUE_MISS, Heights, ball_misses, body_in_view, camera_errors, draw_solved,
                     draw_true, heights_in_pixels, joint_misses, middle_of, pitch_misses, timing_of,
                     true_camera_timing)
from stored import CLIPS, OUT, Look, Motion, body_without, given_views, solved_looks

RESULTS = OUT / "held_out.json"
WORKERS = 12
FEWEST_FOR_HALF = 4         # pictures needed on each side of contact for the half test

Row = dict[str, Any]


@dataclass
class Case:
    """One held-out view and the views its body is made from."""
    clip: str
    held_out: int
    body_from: list[int]
    is_pair: bool               # True for a choice of two views out of more


def main() -> None:
    """Measure every case and write the rows."""
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [row for rows in pool.map(measure, all_cases()) for row in rows]
    OUT.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} rows in {RESULTS.name}")


def all_cases() -> list[Case]:
    """Every held-out view with all others, and with every pair of them where there are more."""
    cases = []
    for clip in CLIPS:
        shots = [view["shot"] for view in given_views(clip)]
        for look in solved_looks(clip):
            others = [shot for shot in shots if shot != look.shot]
            cases.append(Case(clip, look.shot, others, False))
            if len(others) > 2:
                cases += [Case(clip, look.shot, list(pair), True)
                          for pair in itertools.combinations(others, 2)]
    return cases


def look_of(clip: str, shot: int) -> Look:
    """One solved view of a clip."""
    return next(look for look in solved_looks(clip) if look.shot == shot)


def measure(case: Case) -> list[Row]:
    """The rows of one case: one for each way of fitting; one that says why if there is no body."""
    motion = body_without(case.clip, case.held_out, case.body_from)
    if motion is None:
        return [{**asdict(case), "way": "none", "failed": "the other views give no body"}]
    look = look_of(case.clip, case.held_out)
    truth = truth_of(motion, look)
    rows = []
    for way, fitted, tested, use_ball in ways_of_fitting(look):
        solved = solve_camera_from_body(motion, fitted, use_ball)
        row = {**asdict(case), "way": way, "views_used": sorted(motion.timings), **truth}
        rows.append({**row, **score(solved, motion, look, tested)} if solved
                    else {**row, "failed": "too few points"})
    return rows


def ways_of_fitting(look: Look) -> list[tuple[str, Look, list[int], bool]]:
    """(name, pictures fitted, places of the pictures tested, with the ball) for each way."""
    everything = list(range(len(look.offsets)))
    contact = [look.contact_index]
    before = [index for index in everything if look.offsets[index] <= 0]
    after = [index for index in everything if look.offsets[index] > 0]
    ways = [("contact", look.only(contact), [i for i in everything if i not in contact], False),
            ("window", look, everything, False), ("window and ball", look, everything, True)]
    if min(len(before), len(after)) >= FEWEST_FOR_HALF:
        ways.append(("up to contact", look.only(before), after, False))
    return ways


def truth_of(motion: Motion, look: Look) -> Row:
    """How well the body fits this view through its true camera: the floor for every other miss."""
    heights = heights_in_pixels(look, motion.middle())
    timing = true_camera_timing(motion, look, heights)
    body = body_in_view(motion, look, timing)
    drawn = draw_true(look, body)
    miss = middle_of(joint_misses(drawn, body, look, timing.naming, heights))
    ball = middle_of(ball_misses(drawn, look, heights))
    return {"true_miss": miss, "true_ball_miss": ball, "true_speed": timing.speed,
            "true_shift": timing.shift, "height_pixels": float(heights[look.contact_index]),
            "truth_usable": miss is not None and miss <= MOST_TRUE_MISS}


def score(solved: BodyCamera, motion: Motion, look: Look, tested: list[int]) -> Row:
    """Everything measured for one solved camera; joint and pitch misses on the tested pictures."""
    test_look = look.only(tested)
    middle = motion.middle()
    heights = heights_in_pixels(test_look, middle)
    body = body_in_view(motion, test_look, timing_of(solved))
    drawn = draw_solved(solved, test_look, body)
    true_contact = look.true_cameras[look.contact_index]
    pitch = pitch_misses(solved, test_look, heights)
    joints = joint_misses(drawn, body, test_look, solved.naming, heights)
    return {**asdict(camera_errors(solved.camera, true_contact, middle)),
            "fit_miss": solved.miss, "rival": solved.rival, "naming": solved.naming,
            "speed": solved.speed, "shift": solved.shift, "pitch_miss": middle_of(pitch),
            "joint_miss": middle_of(joints),
            "ball_miss": middle_of(ball_misses(drawn, test_look, heights)),
            "pitch_pixels": pixels_of(middle_of(pitch), heights),
            "joint_pixels": pixels_of(middle_of(joints), heights)}


def pixels_of(miss: float | None, heights: Heights) -> float | None:
    """A miss in % of his height as pixels, at his usual height in these pictures."""
    return None if miss is None else miss / 100 * float(np.median(heights))


if __name__ == "__main__":
    main()
