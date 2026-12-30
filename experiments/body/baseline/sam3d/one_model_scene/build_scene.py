"""Builds the scene that compares one picture at a time with three cameras together, at Pulisic's kick.

    pipeline/workflow/.venv/bin/python -B experiments/body/baseline/sam3d/one_model_scene/build_scene.py

Reads stored answers of SAM 3D Body (../out_kick), the same answers put together through our cameras
(../tri_kick/body.json) and the solved cameras. Writes pipeline/live/out/scenes/SCENE_NAME.json and
prints the numbers that may be said of it. No network, and nothing else is written.
"""
import json
import statistics
import sys
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

SAM_FOLDER = Path(__file__).resolve().parents[1]
PROJECT = SAM_FOLDER.parents[3]
sys.path[:0] = [str(SAM_FOLDER), str(PROJECT / "app/scene_format")]
import common  # noqa: E402
import compare  # noqa: E402
from convert import write_scene  # noqa: E402
from fields import (  # noqa: E402
    AXES, FORMAT_NAME, FORMAT_VERSION, JOINT_NAMES, TIME_ZERO, UNITS, Captions, Player, Scene,
    View)
from sources import SCENES, Source  # noqa: E402

SCENE_NAME = "compare-pulisic-one-model"
TITLE = "Pulisic, one camera or three"
ANSWERS = SAM_FOLDER / "out_kick"
COMBINED = SAM_FOLDER / "tri_kick/body.json"
KICK_SCENE = SCENES / "k3d-pulisic.json"  # for the video and the shots' first and last frames

# The page calls the views "Angle 1", "Angle 2", ... in the order of the file; the figures say the same.
SHOT_BY_CAMERA = {"live": 0, "side": 8, "front": 7}
ANGLE_BY_CAMERA = {camera: number for number, camera in enumerate(SHOT_BY_CAMERA, start=1)}

FACE_JOINTS = JOINT_NAMES[:5]  # not among the 16 joints of common.py
CENTIMETRES = 100  # in a metre
LENS_DECIMALS = 6

Points = NDArray[np.float64]


def main() -> None:
    """Writes the scene and prints its numbers."""
    pictures = place_pictures()
    combined = json.loads(COMBINED.read_text())["moments"]
    numbers = numbers_of(pictures, combined)
    print(json.dumps(numbers, indent=1))
    source = Source(SCENE_NAME, TITLE, "built offline", "experiments/body/baseline/sam3d")
    write_scene(source, make_scene(source, pictures, combined, numbers))
    print("written", source.file)


# ---- one picture at a time

def place_pictures() -> dict[str, dict[int, dict[str, Any]]]:
    """{camera: {frames from contact: joints by name, hip_middle}}, in metres on the pitch.

    The placing is compare.py's: our camera's place, direction and zoom, no roll, and the model's
    own distance scaled by our focal length over its own.
    """
    summary, _, items, placed = compare.analyse(ANSWERS)
    if summary["skipped"]:
        raise SystemExit(f"pictures without an answer: {summary['skipped']}")
    convention = summary["assumed"]["convention"]
    unit = compare.UNIT[summary["assumed"]["units"]]
    pictures: dict[str, dict[int, dict[str, Any]]] = {camera: {} for camera in SHOT_BY_CAMERA}
    for picture_id, item in items.items():
        entry, kept = item["e"], placed[picture_id]
        body = kept["place"] + kept["Bw"]
        joints = dict(zip(common.OURS, body)) | face_on_pitch(item, convention, unit, kept["place"])
        pictures[entry["view"]][entry["offset"]] = {
            "joints": joints, "hip_middle": kept["place"], "reference_hip": kept["hip_ref"]}
    return pictures


def face_on_pitch(
        item: dict[str, Any], convention: str, unit: float, place: Points) -> dict[str, Points]:
    """The nose, eyes and ears, turned and placed exactly as compare.py does the other joints."""
    body, _ = compare.cam_frame(item["m"], convention, unit, None)
    hip_middle = (body[common.IDX["left_hip"]] + body[common.IDX["right_hip"]]) / 2
    signs, adds_place = compare.CONVS[convention]
    offset = item["m"]["t"] * unit if adds_place else 0
    left, top, right, bottom = item["e"]["crop"]
    turn = common.tilt(item["cam"], ((left + right) / 2, (top + bottom) / 2))
    to_world = turn.T @ np.array(item["cam"]["rotation"])
    names = [common.norm_name(name) for name in item["m"]["names"]]
    in_camera = item["m"]["kp3"] * unit * np.array(signs) + offset
    return {
        joint: place + (in_camera[names.index(joint)] - hip_middle) @ to_world
        for joint in FACE_JOINTS
    }


# ---- the numbers

def numbers_of(
        pictures: dict[str, dict[int, dict[str, Any]]], combined: dict[str, Any]) -> dict[str, Any]:
    """How far apart the one-picture bodies are, and how near the combined one is to our own."""
    offsets = sorted(pictures["live"])
    pairs = list(combinations(SHOT_BY_CAMERA, 2))

    def metres_apart(first: str, second: str, offset: int) -> float:
        places = [pictures[camera][offset]["hip_middle"] for camera in (first, second)]
        return float(np.linalg.norm(places[0] - places[1]))

    from_reference = {}
    for offset in offsets:
        joints = combined[str(offset)]["joints"]
        hip_middle = (np.array(joints["left_hip"]) + np.array(joints["right_hip"])) / 2
        from_reference[offset] = hip_middle - pictures["live"][offset]["reference_hip"]
    along_grass = [float(np.hypot(miss[0], miss[1])) for miss in from_reference.values()]
    in_height = [abs(float(miss[2])) for miss in from_reference.values()]
    return {
        "instants": len(offsets),
        "one_picture_metres_apart_at_contact": {
            f"angles {ANGLE_BY_CAMERA[first]} and {ANGLE_BY_CAMERA[second]}":
                round(metres_apart(first, second, 0), 2) for first, second in pairs},
        "one_picture_metres_apart_middle_of_all": round(statistics.median(
            metres_apart(first, second, offset) for first, second in pairs for offset in offsets), 2),
        "one_picture_metres_from_our_body_at_contact": {
            f"angle {ANGLE_BY_CAMERA[camera]}": round(float(np.linalg.norm(
                pictures[camera][0]["hip_middle"] - pictures[camera][0]["reference_hip"])), 2)
            for camera in SHOT_BY_CAMERA},
        "combined_cm_from_our_body": {
            "along the grass, middle of all": round(
                statistics.median(along_grass) * CENTIMETRES, 1),
            "in hip height, middle of all": round(statistics.median(in_height) * CENTIMETRES, 1),
            "along the grass, at contact": round(along_grass[offsets.index(0)] * CENTIMETRES, 1),
            "in hip height, at contact": round(in_height[offsets.index(0)] * CENTIMETRES, 1),
        },
    }


# ---- the scene

def make_scene(
        source: Source, pictures: dict[str, dict[int, dict[str, Any]]], combined: dict[str, Any],
        numbers: dict[str, Any]) -> Scene:
    """The whole file."""
    kick = json.loads(KICK_SCENE.read_text())
    players = [
        combined_player(combined),
        *(one_picture_player(camera, pictures[camera]) for camera in SHOT_BY_CAMERA),
    ]
    changed = max(ANSWERS.joinpath("index.json").stat().st_mtime, COMBINED.stat().st_mtime)
    return Scene(
        format=FORMAT_NAME,
        version=FORMAT_VERSION,
        name=source.name,
        title=source.title,
        kind="comparison",
        captions=captions_of(numbers),
        made=dict(
            how=source.kind, date=date.fromtimestamp(changed).isoformat(), source=source.source,
            by_hand=[
                "Where to crop each picture, and which man to outline, came from our hand-assisted "
                "body."]),
        units=UNITS,
        axes=AXES,
        time_zero=TIME_ZERO,
        video=kick["video"],
        joint_names=JOINT_NAMES,
        players=players,
        # Left out: the page would put its speed beside bodies it was not measured with.
        ball=dict(points=[], speed_off_foot=dict(
            metres_per_second=None, verdict=None, show=False,
            why=["speeds left out on purpose"])),
        events=[dict(name="contact", t=0.0, player=None)],
        views=[view_of(camera, kick["views"], players) for camera in SHOT_BY_CAMERA],
        sound_shot=SHOT_BY_CAMERA["live"],
        quality=dict(comparison=numbers),
    )


def captions_of(numbers: dict[str, Any]) -> Captions:
    """What the page shows large beside the figures."""
    apart = sorted(numbers["one_picture_metres_apart_at_contact"].values())
    near = numbers["combined_cm_from_our_body"]["along the grass, middle of all"]
    return Captions(
        figures=[
            dict(
                value=f"{apart[0]:.1f} to {apart[-1]:.1f} m",
                label="One picture at a time: how far apart the three bodies are, at contact"),
            dict(
                value=f"about {near:.0f} cm",
                label="Three cameras combined: from our hand-assisted body, on the grass "
                f"(middle of {numbers['instants']} instants)"),
        ],
        lines=[
            "Placed with our solved cameras: the model alone gives no place on the pitch. "
            "This is one kick.",
            "At contact one camera lands close, but nothing in a single picture says which.",
        ])


def combined_player(moments: dict[str, Any]) -> Player:
    """The body from all three cameras. The stored one has no face, so the page puts his head."""
    offsets = sorted(map(int, moments))
    stored = [moments[str(offset)] for offset in offsets]
    return player_of(
        "three-cameras", "kicker", "Three cameras combined", offsets,
        [moment["joints"] for moment in stored],
        support=[[moment["n_views"].get(joint, 0) for joint in JOINT_NAMES] for moment in stored],
        why=["put together from three cameras, not checked against a measured truth"])


def one_picture_player(camera: str, pictures: dict[int, dict[str, Any]]) -> Player:
    """The body from one camera's pictures alone."""
    offsets = sorted(pictures)
    number = ANGLE_BY_CAMERA[camera]
    # `support` stays unknown: the page hides joints that fewer than two views measured, and that
    # there is only one is what these figures show.
    return player_of(
        f"one-picture-{number}", f"one picture {number}", f"One picture, angle {number}", offsets,
        [pictures[offset]["joints"] for offset in offsets], support=None,
        why=["placed with one camera alone"])


def player_of(
        player_id: str, role: str, name: str, offsets: list[int], bodies: list[dict[str, Any]],
        support: list[list[int]] | None, why: list[str]) -> Player:
    """A figure of the scene. No kicking foot is named, so the page gives no foot speed."""
    def places(joint: str) -> list[list[float] | None]:
        return [None if body.get(joint) is None else rounded(body[joint]) for body in bodies]

    by_joint = [places(joint) for joint in JOINT_NAMES]
    return Player(
        id=player_id, role=role, name=name, team=None, shirt_number=None, kicking_foot=None,
        times=[round(offset / common.FPS, 4) for offset in offsets],
        joints=[list(body) for body in zip(*by_joint)],
        toes=dict(left=places("left_toe"), right=places("right_toe")),
        support=support, score=None, miss_cm=None, verdict="rough", why=why, doubtful=[])


def rounded(point: Any, decimals: int = 3) -> list[float]:
    """A point as plain rounded numbers."""
    return [round(float(value), decimals) for value in point]


def view_of(camera: str, kick_views: list[View], players: list[Player]) -> View:
    """One camera's shot, with the cameras that the bodies were placed with."""
    shot = next(view for view in kick_views if view["shot"] == SHOT_BY_CAMERA[camera])
    solved = common.load_views()[camera]
    offsets = [round(time * common.FPS) for time in players[0]["times"]]
    offsets = list(range(offsets[0], offsets[-1] + 1))
    moments = [solved[str(offset)] for offset in offsets]
    return View(
        shot=shot["shot"], title=f"Angle {ANGLE_BY_CAMERA[camera]}",
        first_frame=shot["first_frame"], last_frame=shot["last_frame"],
        contact_frame=solved["0"]["frame"], speed=1.0, used=True, why=[],
        times=[round(offset / common.FPS, 4) for offset in offsets],
        frames=[moment["frame"] for moment in moments],
        cameras=[packed(moment["camera"]) for moment in moments],
        fit_px={player["id"]: [None] * len(offsets) for player in players})


def packed(camera: dict[str, Any]) -> list[float]:
    """The 14 numbers of a camera, as in fields.py."""
    return [
        *rounded(camera["position"], 5), *rounded(np.ravel(camera["rotation"]), 7),
        round(camera["focal"], 2), round(camera["k1"], LENS_DECIMALS)]


if __name__ == "__main__":
    main()
