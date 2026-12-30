"""Video discovery and the video_id rule shared by run_detectors.py and score.py."""
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parents[1]
EXTRA_VIDEOS = ["video/pulisic-bicycle-kick.mp4"]


def video_id(path):
    """video/<id>/source*.* -> <id>; anything else -> file name without extension."""
    p = Path(path)
    return p.parent.name if p.name.startswith("source") else p.stem


def videos():
    found = [ROOT.parent / v for v in EXTRA_VIDEOS] + sorted(ROOT.parent.glob("video/*/source*.*"))
    return [p for p in found if p.is_file() and p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov")]
