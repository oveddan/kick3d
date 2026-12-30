"""Make, for each way of describing a shot, its row of numbers for every film frame.

`TIMELINES` lists the ways. Reads what follow_kicker.py and embed_frames.py stored; the plain
picture change is measured here once and kept in out/change_<clip>.npy.
"""
from collections.abc import Callable
from functools import cache
from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray

import embed_frames
import follow_kicker
import kicks
import motion_features
from alignment import Sequence

SMALL_WIDTH = 160               # pixels; the picture change is measured on small grey pictures
SMALL_HEIGHT = 90
NUMBERS_KEPT = 64               # of an embedding's 512 or 1024, so that sliding stays quick


class Timeline(NamedTuple):
    """One shot described over time."""
    shot: kicks.Shot
    first_frame: int                # the film frame of row 0
    rows: Sequence
    mirrored_rows: Sequence | None  # as seen from the other side, where that makes a difference


TimelineMaker = Callable[[kicks.Shot], Timeline | None]     # None: the shot cannot be described


# ---- from the kicker's joints
def motion_timeline(shot: kicks.Shot) -> Timeline | None:
    """The six motion numbers over the narrow stretch."""
    track = narrow_track(shot)
    if not track:
        return None
    rows = motion_features.motions(track, shot.frames_per_second)
    return Timeline(shot, min(track), rows, None)


def pose_timeline(shot: kicks.Shot) -> Timeline | None:
    """The places of the joints over the narrow stretch, as seen and mirrored."""
    track = narrow_track(shot)
    if not track:
        return None
    return Timeline(shot, min(track), motion_features.poses(track, shot.frames_per_second),
                    motion_features.poses_mirrored(track, shot.frames_per_second))


def narrow_track(shot: kicks.Shot) -> follow_kicker.Track:
    """His joints inside the narrow stretch; empty if there are too few."""
    track = follow_kicker.load_track(shot)
    if not track:
        return {}
    first, last = kicks.narrow_range(shot)
    inside = {frame: joints for frame, joints in track.items() if first <= frame <= last}
    return inside if len(inside) >= follow_kicker.FEWEST_SAMPLES else {}


# ---- without a model
def narrow_change_timeline(shot: kicks.Shot) -> Timeline | None:
    """The picture change over the frames in which the kicker could be followed."""
    track = narrow_track(shot)
    return change_timeline(shot, min(track), max(track)) if track else None


def wide_change_timeline(shot: kicks.Shot) -> Timeline:
    """The picture change over the wide stretch."""
    return change_timeline(shot, *kicks.wide_range(shot))


def change_timeline(shot: kicks.Shot, first: int, last: int) -> Timeline:
    """One number a frame: how much the picture differs from the frame before."""
    # The first frame of a shot differs from another shot: the frame after it stands in.
    rows = picture_change(shot.clip)[first:last + 1].copy()
    if first == shot.first_frame:
        rows[0] = rows[1]
    return Timeline(shot, first, rows[:, None], None)


@cache
def picture_change(clip: str) -> NDArray[np.float64]:
    """Shape (frames of the video,): the mean difference to the frame before, in grey levels."""
    path = kicks.OUT / f"change_{clip}.npy"
    if not path.is_file():
        np.save(path, measure_picture_change(clip))
    return np.load(path)


def measure_picture_change(clip: str) -> NDArray[np.float64]:
    """Read the whole video once. The first frame has nothing before it and gets 0."""
    video = cv2.VideoCapture(str(kicks.ROOT / "video" / kicks.clips.FILM[clip]))
    changes = []
    before = None
    while True:
        was_read, picture = video.read()
        if not was_read:
            return np.array(changes)
        small = cv2.resize(picture, (SMALL_WIDTH, SMALL_HEIGHT), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        changes.append(0.0 if before is None else cv2.absdiff(grey, before).mean())
        before = grey


# ---- from a hosted image model
def embedding_timeline(model: str, kind: str) -> TimelineMaker:
    """The maker for one model and one kind of picture (embed_frames.WHOLE or KICKER)."""
    def make(shot: kicks.Shot) -> Timeline | None:
        """The embeddings of the shot's pictures, on straight lines between two pictures."""
        embeddings = shortened_embeddings(model, kind).get(shot.name)
        if embeddings is None:
            return None
        frames = sorted(embeddings)
        if kind == embed_frames.KICKER:
            frames = sorted(narrow_track(shot))
        if len(frames) < follow_kicker.FEWEST_SAMPLES:
            return None
        every_frame = np.arange(frames[0], frames[-1] + 1)
        sampled = np.array([embeddings[frame] for frame in frames])
        columns = [np.interp(every_frame, frames, column) for column in sampled.T]
        return Timeline(shot, frames[0], np.column_stack(columns), None)
    return make


@cache
def shortened_embeddings(model: str, kind: str) -> dict[str, dict[int, NDArray[np.float64]]]:
    """{shot name: {frame: embedding}}, each cut to the NUMBERS_KEPT directions that vary most."""
    stored = {name: embedding for name, embedding in embed_frames.load_embeddings(model).items()
              if f"_{kind}_" in name}
    shortened: dict[str, dict[int, NDArray[np.float64]]] = {}
    for name, row in zip(stored, shorten(unit_rows(np.array(list(stored.values()), float)))):
        shot_name, frame = name.split(f"_{kind}_")
        shortened.setdefault(shot_name, {})[int(frame)] = row
    return shortened


def unit_rows(rows: Sequence) -> Sequence:
    """Every row at length 1, as both models' embeddings are meant to be compared."""
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def shorten(rows: Sequence) -> Sequence:
    """The rows along their NUMBERS_KEPT main directions (principal components)."""
    changes = rows - rows.mean(axis=0)
    _, directions = np.linalg.eigh(changes.T @ changes)     # the main ones come last
    return changes @ directions[:, -NUMBERS_KEPT:]


CLIP, PERCEPTION_ENCODER = "clip", "perception_encoder"
WHOLE, KICKER = embed_frames.WHOLE, embed_frames.KICKER

MOTION = "motion"
WHOLE_CLIP = "CLIP, whole picture"
NARROW_TIMELINES: dict[str, TimelineMaker] = {
    MOTION: motion_timeline,
    "pose": pose_timeline,
    "picture change (baseline)": narrow_change_timeline,
    "CLIP, kicker": embedding_timeline(CLIP, KICKER),
    "Perception Encoder, kicker": embedding_timeline(PERCEPTION_ENCODER, KICKER),
}
WIDE_TIMELINES: dict[str, TimelineMaker] = {
    "picture change (baseline)": wide_change_timeline,
    WHOLE_CLIP: embedding_timeline(CLIP, WHOLE),
    "Perception Encoder, whole picture": embedding_timeline(PERCEPTION_ENCODER, WHOLE),
}
