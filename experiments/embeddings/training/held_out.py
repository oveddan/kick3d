"""The frames no training set may hold, and those too near a picture that is used already."""
import sys
from functools import cache
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# These are scripts in a neighbouring folder, not an installed package.
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "pose"))
from build_pictures import label_rows, load  # noqa: E402

UNSEEN_CLIP = "yamal"           # the only kick no training has seen
# Vinícius decides when training stops. Every shot in which he could be followed holds one of
# those validation pictures, so a picture of him would let training see its own stopping test.
VALIDATION_CLIP = "pfof"
NEVER_USED_CLIPS = {UNSEEN_CLIP, VALIDATION_CLIP}
# Whole shots: test pictures lie every 2 or 3 frames through them.
NEVER_USED_SHOTS = {"pulisic_front", "ronaldo_side_slow"}
# These two replay the very frames of seriea_3 and seriea_2 (training/labels/multiview_labels/README.md):
# {shot: how many frames after the original}.
REPLAYED_SHOTS = {"seriea_6": 1002, "seriea_8": 2105}
FRAMES_TOO_NEAR = 2             # the project's rule: closer frames count as the same picture

ClipFrame = tuple[str, int]     # the label files' short clip name, and the frame of its video


@cache
def held_out_frames() -> dict[ClipFrame, str]:
    """{frame: which test it belongs to} for every scoring picture of the project."""
    hand_marked = load(ROOT / "handmarks/frames.json")["frames"]
    front_view = load(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")["images"]
    ronaldo_scored = load(ROOT / "training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"]
    ronaldo_marked = load(ROOT / "training/dataset/ronaldo_test/marks_frame.json")["frames"]
    return {
        **{(row["clip"], row["frame"]): "test picture"
           for row in label_rows().values() if row["split"] == "test"},
        **{("pulisic", image["video_frame"]): "Pulisic, front view" for image in front_view},
        **{("pulisic", row["frame"]): "hand-marked" for row in hand_marked},
        **{("ronaldo", int(frame)): "Ronaldo, marked by eye" for frame in ronaldo_marked},
        **{("ronaldo", int(frame)): "Ronaldo test set" for frame in ronaldo_scored},
    }


@cache
def training_c() -> dict[str, Any]:
    """What training c was given: its files by split, and its joint names."""
    return load(ROOT / "training/pose_finetunes/v10/manifest_c.json")


@cache
def used_frames() -> set[ClipFrame]:
    """The frames of training c's own pictures, each also as the frame it is a replay of."""
    used = set()
    for files in training_c()["files"].values():
        for file_name in files:
            row = label_rows()[Path(file_name).stem.removeprefix("copy_")]
            replayed_later = REPLAYED_SHOTS.get(row["shot"], 0)
            used |= {(row["clip"], row["frame"]), (row["clip"], row["frame"] - replayed_later)}
    return used


def why_not(clip: str, shot: str, frame: int) -> str | None:
    """Why this frame may not be added to a training set; None if it may."""
    if clip in NEVER_USED_CLIPS or shot in NEVER_USED_SHOTS:
        return "held-out clip or shot"
    if shot in REPLAYED_SHOTS:
        return "a replay of the same film"
    if is_near(clip, frame, set(held_out_frames())):
        return "near a scoring picture"
    if is_near(clip, frame, used_frames()):
        return "near a picture of training c"
    return None


def is_near(clip: str, frame: int, frames: set[ClipFrame]) -> bool:
    """Whether one of the frames lies within FRAMES_TOO_NEAR of this one."""
    reach = range(-FRAMES_TOO_NEAR, FRAMES_TOO_NEAR + 1)
    return any((clip, frame + step) in frames for step in reach)
