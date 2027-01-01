"""Where this round reads and writes, and which clips it may use.

Videos, stored runs and cut pictures are not in git. They are read from the checkout that has them:

    export KICK3D_DATA=/path/to/the/checkout/with/video/and/runs

Everything made here goes to work/ beside this file, which git ignores. Clips that may not be named
in public are listed only in work/private_clips.json:
    {"private_1": {"video": "video/...", "run": "<stored run>"}, ...}
"""
import json
import os
import sys
from pathlib import Path
from typing import Any, NamedTuple

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("KICK3D_DATA") or HERE.parents[2]).resolve()
WORK = HERE / "work"
TRAINING_C = DATA / "training/pose_finetunes/v10/work/c"

# Scripts of other folders, not an installed package.
# This folder comes first: others have a score.py and a build.py too.
sys.path[:0] = [str(HERE)] + [str(DATA / folder) for folder in (
    "experiments/embeddings/training", "experiments/embeddings/pose", "pipeline/live",
    "pipeline/workflows_hosted", "tools/keyhelper")]


class Clip(NamedTuple):
    """A match video and the stored run that found its shots and contact frames."""
    video: str
    run: str


PUBLIC_CLIPS = {
    "salah": Clip("video/iZ68OskGqow/source.f299.mp4", "20261229-203728-e56da8"),
    "ipswich_chelsea": Clip("video/WjlYe1KJY-4/source.f137.mp4", "20261230-170729-d7461e"),
    "ipswich_chelsea_2": Clip("video/g4SPwv2vW4Y/source.f137.mp4", "20261230-170543-77f64c"),
    "milan_como": Clip("video/OfxGQEaQDvc-goal/source.mp4", "20261229-174000-cross-and-finish-2-views"),
    "milan_frosinone": Clip("video/dC6DwrxLmkA-goal-trimmed/source.mp4", "20261229-203240-b5243b"),
    "brazil": Clip("video/Y1YgnpYyQfc/source.mp4", "20261229-134034-351d5c"),
}
# Training c's clips with solved cameras: {name in the old run: (video, name in c's label files)}. Their
# contact windows are used again, with labels that several cameras agree on.
OLD_RUN = "pipeline/workflows_run/out/run5"
OLD_CLIPS = {
    "bellingham": ("video/yfbTTmvIGG0/source.mp4", "yfb"),
    "debruyne": ("video/RNVDMLhgVbk/source.f137.mp4", "rnvd"),
    "pulisic": ("video/pulisic-bicycle-kick.mp4", "pulisic"),
    "ronaldo": ("video/Nt8198a0acA/source.f616.mp4", "ronaldo"),
    "seriea": ("video/4ow3pfN9g88/source.mp4", "seriea"),
}
# Whole clips kept for scoring. Never uploaded.
HELD_OUT_CLIPS = {
    "everton": Clip("video/PERsk0hw-rg/source.f137.mp4", "20261230-171004-2b4526"),
    "modric": Clip("video/nQh0yHggxbQ/source.mp4", "20261229-093257-modric-solver"),
}
UNSEEN_VIDEO = "7fq5-PfVlCg"        # the Lamine Yamal clip: never trained on


def read(path: Path) -> Any:
    """A JSON file."""
    return json.loads(path.read_text())


def write(path: Path, content: Any) -> None:
    """A JSON file, its folder made if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1))


def private_clips() -> dict[str, Clip]:
    """The clips that are used but not named in public; none if the file is missing."""
    path = WORK / "private_clips.json"
    return {name: Clip(**row) for name, row in read(path).items()} if path.is_file() else {}


def training_clips() -> dict[str, Clip]:
    """Every clip new pictures may be taken from."""
    clips = PUBLIC_CLIPS | private_clips()
    assert not any(UNSEEN_VIDEO in clip.video for clip in clips.values())
    assert not {clip.video for clip in clips.values()} & {clip.video for clip in HELD_OUT_CLIPS.values()}
    return clips


def events(clip: Clip) -> list[dict[str, Any]]:
    """What the stored run wrote, in order."""
    path = DATA / "app/explorer/runs" / clip.run / "recorded.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def solved_motion(name: str) -> dict[str, Any] | None:
    """The stored 3D motion of a clip with its cameras; None if there is none or it was refused."""
    if name in OLD_CLIPS:
        motion = read(DATA / OLD_RUN / name / "motion.json")["motion"]
    else:
        motions = [event for event in events(training_clips()[name]) if event["step"] == "body3d_seq"]
        motion = motions[-1] if motions else {}
    return motion if motion.get("joints") and motion.get("verdict") != "refused" else None


def video_of(name: str) -> str:
    """The path of a clip's video, from the data checkout."""
    return OLD_CLIPS[name][0] if name in OLD_CLIPS else training_clips()[name].video
