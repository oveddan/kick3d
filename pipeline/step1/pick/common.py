"""Shared paths and shot loading for pipeline/step1/pick. Standard library only. Shot ranges are [start, end] with end INCLUSIVE."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SHEETS, OUT, TESTSET = HERE / "sheets", HERE / "out", ROOT / "step1" / "testset"
VIDEOS = {"pulisic-bicycle-kick": "video/pulisic-bicycle-kick.mp4", "Nt8198a0acA": "video/Nt8198a0acA/source.f616.mp4"}
MAIN_KINDS = ("live", "replay_main_action")


def video_path(video_id):
    return ROOT.parent / VIDEOS[video_id] if video_id in VIDEOS else Path(video_id).resolve()


def video_id_of(name):
    """Accept a known id, a known path, or any other video path."""
    if name in VIDEOS:
        return name
    path = Path(name).resolve()
    for vid, rel in VIDEOS.items():
        if path == ROOT.parent / rel:
            return vid
    return path.parent.name if path.stem.startswith("source") else path.stem


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(str(tmp), str(path))


def is_main(number, verdict, main_shots):
    """Does a shot count as the main action? One rule for ranking and refining: its own verdict, or membership of the
    main cluster."""
    return bool(verdict["shows_main_action"] or number in main_shots)


def inclusive_ranges(shots, end_exclusive=False):
    """[{start, end, ...}] sorted, with end inclusive. Nothing is guessed: each source says whether its ends are exclusive.
    pipeline/step1/testset is inclusive; a --shots FILE says so with a top-level "end_exclusive": true."""
    shots = sorted((dict(s) for s in shots), key=lambda s: s["start"])
    if end_exclusive:
        for s in shots:
            s["end"] -= 1
    return shots
