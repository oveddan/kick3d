"""Holds any engine's 3D against the live chain's, on prepared cases. Needs only numpy.

    row = measure_case(case, engine)
    rows = measure_all(engine_name, engine)     # every case; writes RESULTS / "ENGINE.json"

A case (made by prepare_cases.py, one JSON file a stored live run in CASES) is
    clip, run       text
    given           what the live motion step was given: for each view its cameras, clock, people and
                    toes of every picture (evidence.py reads it)
    motion          its answer, the `body3d_seq` event: times, joints, toes, views
    at_contact      its one body at contact, 17 joints
    left_out        [{shot, motion}]: its answer without one view; motion None if it refused

An engine is a function
    engine(views, times, first_points) -> dict(points=..., measured=..., seconds=..., ...)
    views           list of evidence.ViewEvidence: for each picture of the player its time, camera
                    (position, rotation, focal, bend), pixels (19, 2) and confidence (19)
    times           (instants,), seconds from contact
    first_points    (instants, 19, 3), metres: the chain's 3D, nan where it has none
    points          (instants, 19, 3), metres: 17 joints in COCO order, left toe, right toe
    measured        (instants, 19), False where the engine placed a point nobody saw; may be left out
    anything else   is kept in the row under `engine`, if it can be written as JSON

Pixels are those of a 1920x1080 picture. Both bodies are compared with the same joints of the same
pictures (those the live chain has: what it left empty counts for neither), each with the left and right, and the view's clock (up to 1.5 pictures), that suit it best.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from evidence import (MIRRORED_ARMS, MIRRORED_LEGS, ViewEvidence, body_at, body_from_event,
                      fill_over_time, points_from_json, views_from_motion)
from runs import CASES, POINTS, RESULTS, SCENE

Engine = Callable[[list[ViewEvidence], np.ndarray, np.ndarray], dict[str, Any]]

LIMBS = {"upper arm": (5, 7), "forearm": (7, 9), "thigh": (11, 13), "shin": (13, 15)}
ANKLES, TOES = (15, 16), (17, 18)
BODY, LOWER_LEGS = slice(5, 17), slice(13, 19)
STRIKE = (-0.10, 0.02)          # seconds, as STRIKE_WINDOW in pipeline/live/sequence.py
STANDING = (-0.10, 0.06)        # seconds in which the other foot stands
CHANGED = 0.10                  # metres
SHIFTS = np.arange(-4, 4.01, 0.25)      # pictures: how far the contact of a scene may be off
CLOCKS = np.arange(-1.5, 1.51, 0.25)    # pictures: how far the clock of a view may be off
FAR_OFF = 100                   # pixels: further off counts as this much where ways are compared
FEWEST_PICTURES = 4             # of a view left out, inside the shared time


def rounded(values, digits: int = 1):
    """Numbers for a table."""
    return np.round(np.asarray(values, float), digits).tolist()


def limb_variation(points: np.ndarray) -> list[float]:
    """The middle and the worst limb: how far off its middle length it is in 8 of 10 instants, %."""
    changes = []
    for upper, lower in LIMBS.values():
        for side in (0, 1):
            lengths = np.linalg.norm(points[:, upper + side] - points[:, lower + side], axis=1)
            middle = np.nanmedian(lengths)
            changes.append(np.nanpercentile(np.abs(lengths - middle), 80) / middle * 100)
    return rounded([np.median(changes), max(changes)])


def picture_distance(view: ViewEvidence, times: np.ndarray, points: np.ndarray,
                     frames_a_second: float) -> np.ndarray:
    """Pixels from every joint to where it was seen, (pictures, 19); nan where it was not seen or
    the body has none. The clock of the view is moved by up to CLOCKS to suit the body: an engine
    may have found better clocks than the live chain, and this way both are treated alike."""
    tries = [distance_on_clock(view, times, points, view.times + late / frames_a_second)
             for late in CLOCKS]
    return min(tries, key=lambda off: np.nansum(np.minimum(off[:, BODY], FAR_OFF)))


def distance_on_clock(view: ViewEvidence, times: np.ndarray, points: np.ndarray,
                      clock: np.ndarray) -> np.ndarray:
    """`picture_distance` with the pictures taken at the times `clock`."""
    in_picture = view.cameras.project(body_at(times, points, clock))
    result = np.full(in_picture.shape[:2], np.nan)
    for members, mirrored in ((np.arange(11), MIRRORED_ARMS), (np.arange(11, 19), MIRRORED_LEGS)):
        ways = []
        for names in (np.arange(19), mirrored):
            miss = np.linalg.norm(in_picture - view.pixels[:, names], axis=-1)
            ways.append(np.where(view.confidence[:, names] > 0, miss, np.nan)[:, members])
        nearer = (np.nansum(np.minimum(ways[1], FAR_OFF), 1)
                  < np.nansum(np.minimum(ways[0], FAR_OFF), 1))
        result[:, members] = np.where(nearer[:, None], ways[1], ways[0])
    return result


def middle_and_90(values: np.ndarray) -> list[float]:
    """The median and the 90th percentile."""
    return rounded([np.nanmedian(values), np.nanpercentile(values, 90)])


def peak_speed(times: np.ndarray, positions: np.ndarray) -> float:
    """The highest speed round contact, m/s."""
    speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) / np.diff(times)
    near = (times[1:] > STRIKE[0]) & (times[1:] <= STRIKE[1])
    return float(np.nanmax(speed[near])) if (near & ~np.isnan(speed)).any() else float("nan")


def jitter(times: np.ndarray, positions: np.ndarray) -> float:
    """How far a foot is from the middle of its neighbours in time while it stands, cm."""
    off = np.linalg.norm(positions[1:-1] - (positions[2:] + positions[:-2]) / 2, axis=1)
    near = (times[1:-1] >= STANDING[0]) & (times[1:-1] <= STANDING[1])
    if np.isnan(off[near]).all():
        return float("nan")
    return float(100 * np.nanmedian(off[near]))


def distance_to_contact(points: np.ndarray, times: np.ndarray, at_contact: np.ndarray) -> dict:
    """The chain's own check: cm to its one body at contact, with every naming."""
    here = points[int(np.argmin(np.abs(times)))]
    result = {}
    for name, arms, legs in (("as named", 0, 0), ("legs", 0, 1), ("arms", 1, 0), ("both", 1, 1)):
        renamed = here[MIRRORED_ARMS] if arms else here
        renamed = renamed[MIRRORED_LEGS] if legs else renamed
        off = np.linalg.norm(renamed[BODY] - at_contact[BODY], axis=1)
        result[name] = round(100 * float(np.nanmedian(off)))
    return result


def against_scene(clip: str, times: np.ndarray, before: np.ndarray,
                  after: np.ndarray) -> dict[str, Any] | None:
    """cm to the scorer of the hand-steered scene. The scene's contact may be a few pictures off
    that of the run: one shift, found with both bodies together, is used for both."""
    if clip not in SCENE or not SCENE[clip].is_file():
        return None
    scorer = next(player for player in json.loads(SCENE[clip].read_text())["players"]
                  if player["role"] == "scorer")
    scene_times = np.array(scorer["times"])
    joints = np.array([points_from_json(one) for one in scorer["joints"]])
    toes = np.stack([points_from_json(scorer["toes"][side]) for side in ("left", "right")], 1)
    scene = np.concatenate([joints, toes], 1)

    def off(points: np.ndarray, shift: float) -> np.ndarray:
        return 100 * np.linalg.norm(points - body_at(scene_times, scene, times + shift), axis=-1)

    step = times[1] - times[0]
    shift = min(SHIFTS, key=lambda one: np.nanmedian(off(before, one * step)[:, BODY])
                + np.nanmedian(off(after, one * step)[:, BODY])) * step
    found: dict[str, Any] = dict(shift_ms=round(1000 * float(shift)))
    for name, points in (("before", before), ("after", after)):
        same_time, moved = off(points, 0.0), off(points, shift)
        found[name] = dict(all_same_time=middle_and_90(same_time[:, BODY]),
                           all=middle_and_90(moved[:, BODY]),
                           ankles=middle_and_90(moved[:, list(ANKLES)]),
                           toes=middle_and_90(moved[:, list(TOES)]))
    return found


def left_out_rows(case: dict[str, Any], views: list[ViewEvidence],
                  engine: Engine) -> list[dict[str, Any]]:
    """Each view left out in turn: the chain and the engine work without it, and are held against
    its pictures."""
    fps = case["motion"]["fps"]
    timing, rows = {row["shot"]: row for row in case["motion"]["views"] if row.get("used")}, []
    for left_out in case["left_out"]:
        hidden = next((view for view in views if view.shot == left_out["shot"]), None)
        again = left_out["motion"]
        shared = [row for row in (again or {}).get("views", [])
                  if row.get("used") and row["shot"] in timing]
        if hidden is None or not shared:
            rows.append(dict(shot=left_out["shot"], why="the chain refuses without it"))
            continue
        times, points = body_from_event(again)
        try:
            after = engine(views_from_motion(case["given"], again), times, points)["points"]
        except Exception as error:  # noqa: BLE001
            rows.append(dict(shot=left_out["shot"], why=str(error)[:80]))
            continue
        # the clock of the run without it, from a view that is in both
        old, new = timing[shared[0]["shot"]], shared[0]
        reading = hidden.times * fps / old["speed"] + old["shift"]
        clock = (reading - new["shift"]) * new["speed"] / fps
        inside = (clock >= times[0]) & (clock <= times[-1])
        if inside.sum() < FEWEST_PICTURES:
            rows.append(dict(shot=left_out["shot"], why="hardly any shared time"))
            continue
        row, moved = dict(shot=left_out["shot"]), replace(hidden, times=clock)
        for name, body_there in (("before", points), ("after", where_both(points, after))):
            off = picture_distance(moved, times, body_there, fps)[inside]
            row[name], row[name + "_legs"] = (middle_and_90(off[:, BODY]),
                                              middle_and_90(off[:, LOWER_LEGS]))
        rows.append(row)
    return rows


def where_both(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The points after, but only those that were there before: both are held against the pictures
    and the scenes on the same joints and instants."""
    return np.where(np.isnan(before), np.nan, after)


def plain(value: Any) -> Any:
    """A value that can be written as JSON, or its text."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    return value.item() if isinstance(value, np.generic) else value


def measure_case(case: dict[str, Any], engine: Engine, with_left_out: bool = True,
                 ) -> tuple[dict[str, Any], np.ndarray | None]:
    """One row of the table, and the engine's points."""
    motion = case["motion"]
    row: dict[str, Any] = dict(clip=case["clip"], run=case["run"], verdict=motion["verdict"])
    if not motion.get("joints"):
        return dict(row, why=(motion.get("why") or [""])[0]), None
    times, before = body_from_event(motion)
    fps, views = motion["fps"], views_from_motion(case["given"], motion)
    answer = engine(views, times, before)
    after, filled = np.asarray(answer["points"], float), fill_over_time(times, before)
    common, measured = where_both(before, after), answer.get("measured")
    at_contact = np.concatenate([points_from_json(case["at_contact"]), np.full((2, 3), np.nan)])
    side = int(motion["kicking_foot"] == "right_ankle")
    kicking, standing, toe = ANKLES[side], ANKLES[1 - side], TOES[side]
    moved, contact = np.linalg.norm(after - filled, axis=-1), int(np.argmin(np.abs(times)))
    both = (("before", before), ("after", after))
    pixels = {}
    for view in views:
        pixels[str(view.shot)] = {
            name: middle_and_90(picture_distance(view, times, points, fps)[:, BODY])
            for name, points in (("before", before), ("after", common))}
    row.update(
        instants=len(times), views=len(views), seconds=round(answer.get("seconds", 0), 2),
        kicking=motion["kicking_foot"], limbs={name: limb_variation(points)
                                               for name, points in both},
        pixels=pixels, contact_check={name: distance_to_contact(points, times, at_contact)
                                      for name, points in both},
        scene=against_scene(case["clip"], times, before, common),
        ankle_speed=rounded([peak_speed(times, points[:, kicking]) for _, points in both]),
        toe_speed=rounded([peak_speed(times, points[:, toe]) for _, points in both]),
        jitter=rounded([jitter(times, points[:, standing]) for _, points in both], 2),
        missing_before=round(100 * float(np.isnan(before[:, 5:19, 0]).mean()), 1),
        placed=None if measured is None else round(100 * float((~measured[:, 5:19]).mean()), 1),
        placed_by_point=(None if measured is None
                         else rounded(100 * (~measured[:, 5:]).mean(0), 0)),
        changed_middle=int((np.median(moved[:, 5:19], 1) > CHANGED).sum()),
        changed_leg=int((moved[:, LOWER_LEGS].max(1) > CHANGED).sum()),
        ankle_at_contact={name: rounded(points[contact, kicking], 3) for name, points in both},
        engine=plain({key: value for key, value in answer.items()
                      if key not in ("points", "measured")}))
    if with_left_out:
        row["left_out"] = left_out_rows(case, views, engine)
    return row, after


def measure_file(path: Path, engine: Engine, with_left_out: bool = True):
    """`measure_case` of one file."""
    return measure_case(json.loads(path.read_text()), engine, with_left_out)


def measure_all(name: str, engine: Engine, with_left_out: bool = True, processes: int = 8,
                ) -> list[dict[str, Any]]:
    """Every case, in several processes. Writes RESULTS / NAME.json, and the 3D of every run to
    POINTS / NAME / CLIP__RUN.npy."""
    started, paths = time.time(), sorted(CASES.glob("*.json"))
    with ProcessPoolExecutor(processes) as pool:
        found = list(pool.map(measure_file, paths, [engine] * len(paths),
                              [with_left_out] * len(paths)))
    (POINTS / name).mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for path, (_, points) in zip(paths, found):
        if points is not None:
            np.save(POINTS / name / (path.stem + ".npy"), points)
    rows = [row for row, _ in found]
    # one run a line, so the file stays short and a changed run is one changed line
    (RESULTS / (name + ".json")).write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n")
    print(len(rows), "runs in", round(time.time() - started), "s ->", RESULTS / (name + ".json"))
    return rows
