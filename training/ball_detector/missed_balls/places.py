"""Where this round reads and writes. The match videos, the stored runs and the older data sets are not in git, so
they are read from the checkout that has them:

    export KICK3D_DATA=/path/to/the/checkout/with/video/and/runs

Everything made here goes to work/ beside this file, which git ignores.
"""
import json
import os
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
DATA = Path(os.environ.get("KICK3D_DATA") or CODE).resolve()
WORK = HERE / "work"
FRAMES = WORK / "frames"
ROUND = "missed-balls-2026-12-30"

# short name of every clip that may be used: its video under video/
CLIPS = {
    "seriea": "4ow3pfN9g88/source.mp4",
    "bellingham": "yfbTTmvIGG0/source.mp4",
    "pulisic": "pulisic-bicycle-kick.mp4",
    "debruyne": "RNVDMLhgVbk/source.f137.mp4",
    "modric": "nQh0yHggxbQ/source.mp4",
    "salah": "iZ68OskGqow/source.f299.mp4",
    "ipswich_chelsea": "WjlYe1KJY-4/source.f137.mp4",
    "ipswich_chelsea_2": "g4SPwv2vW4Y/source.f137.mp4",
    "everton": "PERsk0hw-rg/source.f137.mp4",
    "milan_como": "OfxGQEaQDvc-goal/source.mp4",
    "milan_frosinone": "dC6DwrxLmkA-goal-trimmed/source.mp4",
    "brazil": "Y1YgnpYyQfc/source.mp4",
}
CLIP_OF_VIDEO = {video: clip for clip, video in CLIPS.items()}
# clips the version 2 model never saw
NEW_CLIPS = ("modric", "salah", "ipswich_chelsea", "ipswich_chelsea_2", "everton", "milan_como",
             "milan_frosinone", "brazil")


def read(path: Path | str) -> Any:
    """A JSON file."""
    return json.loads(Path(path).read_text())


def write(path: Path | str, content: Any) -> None:
    """A JSON file, its folder made if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(content, indent=1))


def video_name(path: str) -> str:
    """'.../video/abc/source.mp4' -> 'abc/source.mp4', the name used everywhere in this round."""
    return path.split("video/")[-1]


def picture_name(clip: str, frame: int) -> str:
    """The id of a frame of a clip."""
    return "%s_%05d" % (clip, frame)
