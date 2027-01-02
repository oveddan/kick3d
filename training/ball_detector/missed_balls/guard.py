"""Frames that must never be labeled, uploaded or trained on, by video and frame number.

`reason_to_leave_out` is the one place that decides. mine.py, build.py and roboflow_round.py all ask it.
"""
from pathlib import Path
from typing import Iterable, NamedTuple

from places import CLIP_OF_VIDEO, DATA, read, video_name

YAMAL_VIDEO_ID = "7fq5-PfVlCg"
PULISIC_VIDEO = "pulisic-bicycle-kick.mp4"
# The Vinicius clip of the older set, not one of this round's CLIPS: versions 1 to 3 already trained on its 559 pictures. Only its
# name is let through; every rule below still applies to its frames.
KNOWN_TRAINING_VIDEOS = ("PfofPAS4M2I/source.mp4",)
NEAR = 2  # frames each side of a held-out frame


class Rules(NamedTuple):
    """What is held out. Frames are kept for each video."""

    ronaldo_test: dict[str, set[int]]
    hand_marked: dict[str, set[int]]
    label_test: dict[str, set[int]]
    pulisic_front: tuple[int, int]


def rules_from(data: Path = DATA) -> Rules:
    """Reads the lists of held-out pictures the project already has."""
    shots = read(data / "training/labels/shots.json")
    ronaldo = video_name(shots["clips"]["ronaldo"]["video"])
    ronaldo_frames = {int(frame) for frame in read(
        data / "training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"]}
    ronaldo_frames |= {int(frame) for frame in read(
        data / "training/dataset/ronaldo_test/marks_frame.json")["frames"]}
    label_test: dict[str, set[int]] = {}
    for picture in read(data / "training/labels/pictures.json")["pictures"]:
        if picture["split"] == "test":
            label_test.setdefault(video_name(picture["video"]), set()).add(int(picture["frame"]))
    marked = {int(picture["frame"]) for picture in read(data / "handmarks/frames.json")["frames"]}
    front = next(shot["range"] for shot in shots["shots"] if shot["id"] == "pulisic_front")
    return Rules({ronaldo: ronaldo_frames}, {PULISIC_VIDEO: marked}, label_test, (front[0], front[1]))


def is_near(frame: int, frames: Iterable[int], distance: int = NEAR) -> bool:
    """Whether a frame is one of these, or within `distance` of one."""
    return any(abs(frame - other) <= distance for other in frames)


def reason_to_leave_out(video: str, frame: int, rules: Rules) -> str | None:
    """The rule that holds this frame out, or None if it may be used."""
    if YAMAL_VIDEO_ID in video:
        return "yamal"
    name = video_name(video)
    if name not in CLIP_OF_VIDEO and name not in rules.ronaldo_test and name not in KNOWN_TRAINING_VIDEOS:
        return "unknown video"  # also copies of a clip under another name, whose frames could not be compared
    if is_near(frame, rules.ronaldo_test.get(name, ())):
        return "ronaldo test"
    if name == PULISIC_VIDEO and rules.pulisic_front[0] <= frame <= rules.pulisic_front[1]:
        return "pulisic front"
    if is_near(frame, rules.hand_marked.get(name, ())):
        return "hand-marked"
    if is_near(frame, rules.label_test.get(name, ())):
        return "label test picture"
    return None
