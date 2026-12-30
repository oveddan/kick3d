"""Cut the kicker out of the film, ask the stock pose model for his joints, and gather evidence.

The kicker was followed through every kick shot when the labels were made, with or without a
camera: training/labels/work/tracks.json holds his joints and box for each frame, and training/labels/shots.json the
stretch in which the followed man was seen, by eye, to be him. Pictures are cut by the same
function as those of training c. Everything is kept under out/ (footage, not in git).
"""
import importlib.util
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# These are scripts in a neighbouring folder, not an installed package.
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "pose"))
import build_pictures  # noqa: E402
import solved_views  # noqa: E402
from build_pictures import BODY_HEIGHT, CLIP_OF_LABEL, PixelBox, load  # noqa: E402
from descriptors import JOINT_NAMES, JointPixels, body_scale  # noqa: E402

from trust import Evidence, JointMask, JointScores, names_that_hold  # noqa: E402

OUT = HERE / "out"
PICTURES = OUT / "pictures"
# Ronaldo's 3D body has left and right the wrong way round: it kicks with the left foot, he with the
# right one, and against his marked pictures its judgement was no better than chance (README.md).
WRONG_3D_BODIES = {"ronaldo"}
# Training c has 98. One less, because the platform refuses a file that it holds already, and some
# of these frames were sent before, in training d and in the first try of this experiment.
JPEG_QUALITY = 97
WHOLE_FILM = [0, 0, *build_pictures.FRAME_SIZE]     # left, top, right, bottom

# The borrowed `ask_vitpose` keeps its answers in this folder, not among those of experiments/embeddings/pose.
build_pictures.VITPOSE_FILE = OUT / "vitpose.json"

Track = dict[int, dict[str, Any]]   # {frame: {"box": video pixels, "xy": 17 x 2 video pixels}}
Picture = NDArray[np.uint8]         # shape (height, width, 3), blue first


@dataclass(frozen=True)
class Candidate:
    """One picture of the kicker. Places are in pixels of the picture."""
    name: str
    clip: str                   # the label files' short name
    shot: str
    frame: int                  # of the clip's video, counted from 0
    path: Path
    scale: float                # pixels of the picture per pixel of the video
    box: PixelBox
    evidence: Evidence


# ---- where the kicker is
@cache
def shot_rows() -> dict[str, dict[str, Any]]:
    """{shot name: its row of training/labels/shots.json}."""
    return {row["id"]: row for row in load(ROOT / "training/labels/shots.json")["shots"]}


@cache
def track_of(shot: str) -> Track:
    """The kicker through one shot, only where he was seen by eye to be the right man."""
    followed = load(ROOT / "training/labels/work/tracks.json").get(shot, {})
    row = shot_rows()[shot]
    first, last = row.get("keep", row["range"])
    if "skip" in row:
        return {}
    return {int(frame): place for frame, place in followed.items() if first <= int(frame) <= last}


@cache
def names_along(shot: str) -> dict[int, JointMask]:
    """{frame: joints whose left and right agree with most of the shot}."""
    return names_that_hold({frame: np.array(place["xy"])
                            for frame, place in track_of(shot).items()})


# ---- the pictures
def gather(shot: str, frames: list[int]) -> list[Candidate]:
    """The candidates for these frames of one shot, in their order."""
    cuts = save_pictures(shot, frames)
    boxes = [to_picture(np.reshape(track_of(shot)[frame]["box"], (2, 2)), *cuts[frame])
             .ravel().tolist() for frame in frames]
    paths = [picture_path(shot, frame) for frame in frames]
    people = build_pictures.ask_vitpose(paths, boxes)
    return [make_candidate(shot, frame, cuts[frame], box, person)
            for frame, box, person in zip(frames, boxes, people)]


def picture_path(shot: str, frame: int) -> Path:
    """Where the kicker's picture at this frame is kept."""
    return PICTURES / f"pe_{shot}_{frame:05d}.jpg"


def save_pictures(shot: str, frames: list[int]) -> dict[int, tuple[PixelBox, float]]:
    """Cut and store the pictures; {frame: (the part of the video frame, picture scale)}."""
    PICTURES.mkdir(parents=True, exist_ok=True)
    clip = shot_rows()[shot]["clip"]
    film = build_pictures.film_shots.film(CLIP_OF_LABEL.get(clip, clip))
    cuts = {}
    for frame, whole in film.grab(frames).items():
        crop, picture = labelling_code().cut_out(whole, track_of(shot)[frame]["box"])
        cv2.imwrite(str(picture_path(shot, frame)), picture,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        cuts[frame] = crop, picture.shape[1] / (crop[2] - crop[0])
    return cuts


@cache
def labelling_code() -> ModuleType:
    """training/labels/select.py. Loaded by path: its name would hide Python's own `select`."""
    spec = importlib.util.spec_from_file_location("labels_select", ROOT / "training/labels/select.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_picture(places: Any, crop: PixelBox, scale: float) -> JointPixels:
    """Pixels of the video frame to pixels of the picture cut from it."""
    return build_pictures.frame_from_offset(places, crop, scale)


# ---- the evidence
def make_candidate(shot: str, frame: int, cut: tuple[PixelBox, float], box: PixelBox,
                   person: dict[str, Any]) -> Candidate:
    """Put together what is known about one picture. person: the stock model's answer."""
    clip = shot_rows()[shot]["clip"]
    joints = np.array(person["xy"]) + 0.5       # its pixel numbers count from a pixel's middle
    evidence = gather_evidence(shot, frame, cut, joints, np.array(person["conf"]))
    return Candidate(name=picture_path(shot, frame).stem, clip=clip, shot=shot, frame=frame,
                     path=picture_path(shot, frame), scale=cut[1], box=box, evidence=evidence)


def gather_evidence(shot: str, frame: int, cut: tuple[PixelBox, float], joints: JointPixels,
                    confidence: JointScores) -> Evidence:
    """The 3D body where one is stored for the frame, and the moments before and after."""
    projected_body, body_height = projected(shot, frame, cut)
    if body_height is None:
        body_height = body_scale(joints) * BODY_HEIGHT
    before, after = neighbours(shot, frame, cut)
    return Evidence(
        joints=joints, confidence=confidence, body_height=body_height,
        film=tuple(to_picture(np.reshape(WHOLE_FILM, (2, 2)), *cut).ravel()),
        projected_body=projected_body, before=before, after=after,
        names_hold=names_along(shot)[frame],
        refused_by_eye=refused_by_eye(shot, frame),
    )


def projected(shot: str, frame: int,
              cut: tuple[PixelBox, float]) -> tuple[JointPixels | None, float | None]:
    """The 3D body in the picture and his height in its pixels; (None, None) without a camera."""
    sighting = sightings(shot_rows()[shot]["clip"]).get(frame)
    if sighting is None:
        return None, None
    height_in_video = solved_views.solved_pixels_per_metre(sighting) * BODY_HEIGHT
    return to_picture(solved_views.body_in_picture(sighting), *cut), height_in_video * cut[1]


@cache
def sightings(clip: str) -> dict[int, solved_views.Sighting]:
    """{video frame: 3D body and camera} of one clip in the stored run."""
    if clip in WRONG_3D_BODIES:
        return {}
    by_shot_and_frame = solved_views.sightings_of_clip(CLIP_OF_LABEL.get(clip, clip))
    return {frame: sighting for (_, frame), sighting in by_shot_and_frame.items()}


def neighbours(shot: str, frame: int,
               cut: tuple[PixelBox, float]) -> tuple[JointPixels | None, JointPixels | None]:
    """His joints 1/30 s (1/25 s in slower films) before and after, in this picture's pixels."""
    frames_a_second = load(ROOT / "training/labels/shots.json")["clips"][shot_rows()[shot]["clip"]]["fps"]
    step = 2 if frames_a_second > 40 else 1     # he was followed on every second frame of these
    places = [track_of(shot).get(near) for near in (frame - step, frame + step)]
    before, after = [place and to_picture(place["xy"], *cut) for place in places]
    return before, after


def refused_by_eye(shot: str, frame: int) -> JointMask:
    """The joints that a look at the earlier multi-view labels refused, on or next to this frame.

    Their pictures are named mv_<clip>_v<number of the shot>_<frame>.
    """
    looked_at = load(ROOT / "training/labels/multiview_labels/by_eye.json")["joints"]
    refused_joints = {
        joint for name, joints in looked_at.items()
        if name[3:-6].replace("_v", "_") == shot and abs(int(name[-5:]) - frame) <= 1
        for joint in joints
    }
    return np.array([name in refused_joints for name in JOINT_NAMES])
