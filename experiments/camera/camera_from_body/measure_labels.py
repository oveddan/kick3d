"""Can the 3D body of the other views, drawn through the solved camera, check ViTPose's joints?

    pipeline/workflow/.venv/bin/python -B experiments/camera/camera_from_body/measure_labels.py

ViTPose's 2D joints in the held-out view are the label candidates. The body, made without that view,
is drawn through the camera solved from the same joints. Writes out/labels.json:
    joints        a row for each joint in each picture: its distance to the drawn joint (the check)
                  and to the joint drawn through the true camera (the best truth there is)
    independent   the same where the check's body and the truth's body come from different views, so
                  that they share no error (needs four other views)
    moved         one joint moved by a known amount before the camera is fitted: how much shows
    hand_marked   ankles a person marked, against ViTPose and against the drawn joints
Distances are in % of the player's height in the picture.
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np
from body_camera import NAMINGS, BodyCamera, solve_camera_from_body
from measure_circularity import WRONG_BY, WRONG_JOINTS, truth_is_usable
from measure_held_out import Case, all_cases, look_of
from numpy.typing import NDArray
from scoring import (LOST, body_in_view, draw_solved, draw_true, heights_in_pixels, joint_misses,
                     timing_of, true_camera_timing)
from stored import (BALL, JOINT_COUNT, OUT, ROOT, Look, Motion, Pixels, Sureness,
                    background_of, body_without, given_views, unpack_camera)

RESULTS = OUT / "labels.json"
WORKERS = 12
MARKS = ROOT / "handmarks/marks"
HAND_FRAMES = ROOT / "handmarks/frames.json"
MODEL_ANSWERS = ROOT / "training/pose_finetunes/v10/work/checked"     # <model>/hand/<picture>.json, crop pixels
HAND_CLIP = "pulisic"
HAND_VIEWS = {"front": 7, "side": 8}        # the hand-marked angles that are among the stored views
ANKLES = {"left_ankle": 15, "right_ankle": 16}

NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
         "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
         "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_toe",
         "right_toe"]
FIRST_PAIRED = 5            # from here on, left and right joints alternate
CLEARLY_BEHIND = 0.05       # metres further from the camera than its partner: the hidden side

Row = dict[str, Any]
SideFlags = NDArray[np.bool_]           # (pictures, BALL): on the side away from the camera


def main() -> None:
    """Measure and write the four lists."""
    whole_cases = [case for case in all_cases() if not case.is_pair]
    with ProcessPoolExecutor(WORKERS) as pool:
        joints = gather(pool.map(check_view, whole_cases))
        independent = gather(pool.map(check_with_other_body, split_cases()))
        moved = gather(pool.map(move_joints, whole_cases))
    lists = {"joints": joints, "independent": independent, "moved": moved,
             "hand_marked": hand_marked_rows()}
    RESULTS.write_text(json.dumps(lists, indent=1))
    print({name: len(rows) for name, rows in lists.items()})


def gather(lists: Any) -> list[Row]:
    """All rows of all views in one list."""
    return [row for rows in lists for row in rows]


# ---------------------------------------------------------------- the check on each joint

def true_distances(motion: Motion, look: Look) -> tuple[NDArray[np.float64], str]:
    """Each body point's distance, %, from the 2D joint, through the true camera; and the naming."""
    heights = heights_in_pixels(look, motion.middle())
    timing = true_camera_timing(motion, look, heights)
    body = body_in_view(motion, look, timing)
    return joint_misses(draw_true(look, body), body, look, timing.naming, heights), timing.naming


def check_distances(motion: Motion, look: Look, solved: BodyCamera) -> NDArray[np.float64]:
    """The same through the camera solved from the body."""
    heights = heights_in_pixels(look, motion.middle())
    body = body_in_view(motion, look, timing_of(solved))
    return joint_misses(draw_solved(solved, look, body), body, look, solved.naming, heights)


def by_picture_joint(distances: NDArray[np.float64], naming: str) -> NDArray[np.float64]:
    """Distances listed by body point, listed by the 2D joint's own name instead."""
    return distances[:, NAMINGS[naming]]        # exchanging sides twice changes nothing


def hidden_side(motion: Motion, look: Look) -> SideFlags:
    """Which joints lie further from the camera than their partner on the other side."""
    heights = heights_in_pixels(look, motion.middle())
    body = body_in_view(motion, look, true_camera_timing(motion, look, heights))
    behind = np.zeros((len(look.offsets), BALL), bool)
    for index, camera in enumerate(look.true_cameras):
        depths = (body[index, :BALL] - camera.position) @ camera.rotation[2]
        for left in range(FIRST_PAIRED, BALL, 2):
            behind[index, left] = depths[left] > depths[left + 1] + CLEARLY_BEHIND
            behind[index, left + 1] = depths[left + 1] > depths[left] + CLEARLY_BEHIND
    return behind


def rows_of_joints(look: Look, check: NDArray[np.float64], truth: NDArray[np.float64],
                   behind: SideFlags) -> list[Row]:
    """A row for each joint and toe that has both distances."""
    return [{"clip": look.clip, "shot": look.shot, "offset": look.offsets[index],
             "joint": NAMES[joint], "check": float(check[index, joint]),
             "truth": float(truth[index, joint]), "sureness": float(look.sureness[index, joint]),
             "hidden_side": bool(behind[index, joint])}
            for index, joint in itertools.product(range(len(look.offsets)), range(BALL))
            if not np.isnan(check[index, joint] + truth[index, joint])]


def check_view(case: Case) -> list[Row]:
    """The check and the truth for every joint of one held-out view; both use the same body."""
    motion = body_without(case.clip, case.held_out, case.body_from)
    look = look_of(case.clip, case.held_out)
    if motion is None or not truth_is_usable(motion, look):
        return []
    solved = solve_camera_from_body(motion, look)
    check = by_picture_joint(check_distances(motion, look, solved), solved.naming)
    truth = by_picture_joint(*true_distances(motion, look))
    return rows_of_joints(look, check, truth, hidden_side(motion, look))


def split_cases() -> list[tuple[Case, list[int]]]:
    """Held-out views with four others, split into two for the check and two for the truth."""
    found = []
    for case in all_cases():
        if case.is_pair:
            shots = [view["shot"] for view in given_views(case.clip)]
            rest = [shot for shot in shots if shot not in (case.held_out, *case.body_from)]
            if len(rest) >= 2:
                found.append((case, rest))
    return found


def check_with_other_body(question: tuple[Case, list[int]]) -> list[Row]:
    """The check from one pair of views against the truth from the others."""
    case, truth_shots = question
    motion = body_without(case.clip, case.held_out, case.body_from)
    truth_motion = body_without(case.clip, case.held_out, truth_shots)
    look = look_of(case.clip, case.held_out)
    if motion is None or truth_motion is None or not truth_is_usable(truth_motion, look):
        return []
    solved = solve_camera_from_body(motion, look)
    check = by_picture_joint(check_distances(motion, look, solved), solved.naming)
    truth = by_picture_joint(*true_distances(truth_motion, look))
    same_body = by_picture_joint(*true_distances(motion, look))
    rows = rows_of_joints(look, check, truth, hidden_side(truth_motion, look))
    places = {offset: index for index, offset in enumerate(look.offsets)}
    for row in rows:
        shared = same_body[places[row["offset"]], NAMES.index(row["joint"])]
        row.update(check_from=case.body_from, truth_from=truth_shots, truth_same_body=float(shared))
    return rows


# ---------------------------------------------------------------- how much of an error shows

def moved_look(look: Look, joint: int, pictures: list[int], pixels_moved: float) -> Look:
    """The view with one joint moved sideways in some of its pictures."""
    pixels = look.pixels.copy()
    pixels[pictures, joint, 0] += pixels_moved
    return replace(look, pixels=pixels)


def disagreement(motion: Motion, look: Look, solved: BodyCamera, joint: int) -> Pixels:
    """From the 2D joint to the drawn joint in the contact picture, pixels."""
    body = body_in_view(motion, look, timing_of(solved))
    drawn = draw_solved(solved, look, body)[look.contact_index]
    return drawn[NAMINGS[solved.naming][joint]] - look.pixels[look.contact_index, joint]


def move_joints(case: Case) -> list[Row]:
    """One joint moved by WRONG_BY of his height before the fit, three ways: how much of the move
    is left as disagreement in the contact picture, and how large the disagreement is before and
    after."""
    motion = body_without(case.clip, case.held_out, case.body_from)
    look = look_of(case.clip, case.held_out)
    if motion is None or not truth_is_usable(motion, look):
        return []
    contact = look.contact_index
    height = heights_in_pixels(look, motion.middle())[contact]
    single = look.only([contact])
    ways = {"one picture fitted": (single, [0]),
            "window fitted, wrong in one picture": (look, [contact]),
            "window fitted, wrong in every picture": (look, list(range(len(look.offsets))))}
    rows = []
    for (way, (fitted, pictures)), (name, joint) in itertools.product(ways.items(),
                                                                      WRONG_JOINTS.items()):
        before = solve_camera_from_body(motion, fitted)
        wrong = moved_look(fitted, joint, pictures, WRONG_BY * height)
        after = solve_camera_from_body(motion, wrong)
        if before is None or after is None:
            continue
        old = disagreement(motion, fitted, before, joint)
        new = disagreement(motion, wrong, after, joint)
        if np.isnan(old + new).any():
            continue
        rows.append({"clip": case.clip, "shot": case.held_out, "way": way, "joint": name,
                     "share_left": float((old - new)[0] / (WRONG_BY * height)),
                     "before": float(100 * np.linalg.norm(old) / height),
                     "after": float(100 * np.linalg.norm(new) / height)})
    return rows


# ---------------------------------------------------------------- against a person's marks

def hand_marked_rows() -> list[Row]:
    """Every ankle a person marked in a held-out view, with ViTPose's and the drawn ones."""
    rows = []
    for angle, shot in HAND_VIEWS.items():
        motion = body_without(HAND_CLIP, shot)
        if motion is None:
            continue
        frames = [row for row in json.loads(HAND_FRAMES.read_text())["frames"]
                  if row["view"] == angle]
        rows += marked_view(motion, look_of(HAND_CLIP, shot), frames)
    return rows


def picture_look(look: Look, offset: int, pixels: Pixels, sureness: Sureness) -> Look | None:
    """The view with one single picture, any that has a true camera; None if it has none."""
    view = next(view for view in given_views(look.clip) if view["shot"] == look.shot)
    background = background_of(look.clip, look.shot)
    if str(offset) not in view["cameras"] or offset not in background:
        return None
    return replace(look, offsets=[offset], clock=np.array([float(view["clock"][str(offset)])]),
                   pixels=pixels[None], sureness=sureness[None],
                   background=background[offset][None],
                   true_cameras=[unpack_camera(view["cameras"][str(offset)])])


def marked_view(motion: Motion, look: Look, frames: list[Row]) -> list[Row]:
    """The rows of one hand-marked view. The camera is fitted to the stored pictures as usual."""
    solved = solve_camera_from_body(motion, look)
    timing = true_camera_timing(motion, look, heights_in_pixels(look, motion.middle()))
    rows = []
    for frame in frames:
        marks = json.loads((MARKS / f"{frame['id']}.json").read_text())["blind"]["marks"]
        answer_path = MODEL_ANSWERS / "vitpose/hand" / f"{frame['id']}.json"
        answer = json.loads(answer_path.read_text())["body"]["people"][0]
        corner = np.array(frame["crop"][:2], float)
        joints = np.array(answer["xy"], float) + corner
        pixels = np.full((BALL + 1, 2), np.nan)
        pixels[:JOINT_COUNT] = joints
        one = picture_look(look, frame["frame"] - look.contact_frame, pixels,
                           np.append(np.array(answer["conf"]), np.zeros(BALL + 1 - JOINT_COUNT)))
        if one is None:
            continue
        drawn_solved = draw_solved(solved, one, body_in_view(motion, one, timing_of(solved)))[0]
        drawn_true = draw_true(one, body_in_view(motion, one, timing))[0]
        height = heights_in_pixels(one, motion.middle())[0]
        rows += marked_ankles(frame["id"], marks, pixels, drawn_solved, drawn_true, height)
    return rows


def marked_ankles(name: str, marks: Row, vitpose: Pixels, solved: Pixels, true: Pixels,
                  height: float) -> list[Row]:
    """A row for each ankle placed by a person: distances in % of his height."""
    rows = []
    for ankle, joint in ANKLES.items():
        mark = marks.get(ankle) or {}
        if mark.get("status") != "placed":
            continue
        place = np.array([mark["x"], mark["y"]])
        rows.append({"picture": name, "joint": ankle,
                     "vitpose": share(vitpose[joint] - place, height),
                     "drawn_solved": share(solved[joint] - place, height),
                     "drawn_true": share(true[joint] - place, height),
                     "check": share(solved[joint] - vitpose[joint], height)})
    return rows


def share(apart: Pixels, height: float) -> float | None:
    """A distance in pixels as % of his height; None where a point is not known."""
    distance = float(100 * np.linalg.norm(apart) / height)
    return None if np.isnan(distance) else min(distance, LOST)


if __name__ == "__main__":
    main()
