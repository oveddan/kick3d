"""Every stored look for the ball -> one record per video and frame, sorted by what went wrong. No network.

    python -B training/ball_detector/missed_balls/mine.py      -> work/mined.json

What is read: the `ball` event of each run (app/explorer/runs), and the looks over the whole move
(pipeline/whole_move/out: tiles_SHOT.json, sightings.json, and the 3D ball of ball.json put back into the pictures).
"""
import collections
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from guard import reason_to_leave_out, rules_from
from places import CLIP_OF_VIDEO, CLIPS, DATA, WORK, picture_name, read, video_name, write

CLOSE = 30.0  # pixels: two places are the same ball
IN_TIME = 0.045  # seconds between a frame and the 3D ball's instant
MARGIN = 8  # pixels from the picture's edge for the 3D ball to count as in view
SURE = 0.5  # confidence of an ordinary find


def middle(box: list[float]) -> list[float]:
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def far(one: list[float], other: list[float], least: float = CLOSE) -> bool:
    return float(np.hypot(one[0] - other[0], one[1] - other[1])) > least


class Records:
    """What each frame was seen to hold, over all runs."""

    def __init__(self) -> None:
        self.frames: dict[tuple[str, int], dict[str, Any]] = {}

    def at(self, video: str, frame: int, shot: int) -> dict[str, Any]:
        return self.frames.setdefault((video, frame), dict(
            video=video, frame=frame, shot=shot, looks=0, empty=0, best=[], sam3=[], path=[]))

    def look(self, video: str, frame: int, shot: int, detector: list[dict], sam3: list[dict]) -> None:
        """One look: the detector's finds and SAM 3's, each {xy, conf, box or None}."""
        record = self.at(video, frame, shot)
        record["looks"] += 1
        record["empty"] += not detector
        if detector:
            record["best"].append(max(detector, key=lambda find: find["conf"]))
        record["sam3"] += sam3


def from_live_runs(records: Records) -> None:
    for file in sorted((DATA / "app/explorer/runs").glob("*/recorded.jsonl")):
        events = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
        if not events or "video" not in events[0]:
            continue
        video = video_name(str(events[0]["video"]))
        for look in (look for event in events if event.get("step") == "ball" for look in event.get("looks") or []):
            finds = {name: [dict(xy=middle(look[name]["box"]), conf=look[name]["conf"], box=look[name]["box"])]
                     if look.get(name) else [] for name in ("detector", "sam3")}
            records.look(video, look["frame"], look["shot"], finds["detector"], finds["sam3"])


def project(camera: dict[str, Any], place: list[float]) -> list[float] | None:
    """A point on the pitch -> pixels, lens bend left out (it is under the 30 px that matter here)."""
    seen = np.array(camera["rotation"]) @ (np.array(place) - np.array(camera["position"]))
    if seen[2] <= 0:
        return None
    width, height = camera["size"]
    return [float(camera["focal"] * seen[0] / seen[2] + width / 2),
            float(camera["focal"] * seen[1] / seen[2] + height / 2)]


def from_whole_moves(records: Records) -> None:
    for file in sorted((DATA / "pipeline/whole_move/out").glob("*/state.json")):
        folder, video = file.parent, video_name(read(file)["video"])
        for tiles in folder.glob("tiles_*.json"):
            for frame, finds in read(tiles).items():
                records.look(video, int(frame), int(tiles.stem[6:]), [dict(find, box=None) for find in finds], [])
        if not (folder / "sightings.json").exists():
            continue
        times = collections.defaultdict(list)
        for sight in read(folder / "sightings.json"):
            by = {name: [dict(xy=find["xy"], conf=find["conf"], box=None) for find in sight["finds"]
                         if find["by"] == name] for name in ("detector", "sam3")}
            records.look(video, sight["frame"], sight["shot"], by["detector"], by["sam3"])
            times[sight["shot"]].append((sight["frame"], sight["t"]))
        if (folder / "ball.json").exists() and (folder / "long_cams.pkl").exists():
            add_path(records, video, folder, times)


def add_path(records: Records, video: str, folder: Path, times: dict[int, list[tuple[int, float]]]) -> None:
    """The measured 3D ball, put into every picture looked at near its instant."""
    ball = [place for place in read(folder / "ball.json")["ball"] if place["kind"] == "measured"]
    cameras = pickle.loads((folder / "long_cams.pkl").read_bytes())  # the project's own file
    if not ball:
        return
    instants = np.array([place["t"] for place in ball])
    for shot, pairs in times.items():
        if shot not in cameras or len(set(pairs)) < 2:
            continue
        slope, start = np.polyfit(*np.array(sorted(set(pairs)), float).T, 1)
        for (name, frame), record in list(records.frames.items()):
            if name != video or record["shot"] != shot or frame not in cameras[shot]["cams"]:
                continue
            nearest = int(np.argmin(abs(instants - (slope * frame + start))))
            if abs(instants[nearest] - (slope * frame + start)) > IN_TIME:
                continue
            camera = cameras[shot]["cams"][frame]
            pixel = project(camera, ball[nearest]["xyz"])
            width, height = camera["size"]
            if pixel and MARGIN < pixel[0] < width - MARGIN and MARGIN < pixel[1] < height - MARGIN:
                record["path"].append(pixel)


def kind_of(record: dict[str, Any]) -> str:
    """missed: the detector was silent though SAM 3 or the 3D ball has a place. wrong: its surest find is somewhere
    else. silent: nobody saw a ball. seen: an ordinary find."""
    places = [find["xy"] for find in record["sam3"]] + record["path"]
    if any(places and all(far(find["xy"], place) for place in places) for find in record["best"]):
        return "wrong"
    if record["empty"]:
        return "missed" if places or record["best"] else "silent"
    return "seen"


def main() -> None:
    records, rules = Records(), rules_from()
    from_live_runs(records)
    from_whole_moves(records)
    everything = sorted(records.frames.values(), key=lambda record: (record["video"], record["frame"]))
    removed, kept = collections.Counter(), []
    for record in everything:
        record["kind"] = kind_of(record)
        reason = reason_to_leave_out(record["video"], record["frame"], rules)
        if reason:
            removed[reason, video_name(record["video"]), record["kind"]] += 1
            continue
        record["clip"] = CLIP_OF_VIDEO[record["video"]]
        record["id"] = picture_name(record["clip"], record["frame"])
        kept.append(record)
    counts = collections.Counter((record["clip"], record["kind"]) for record in kept)
    write(WORK / "mined.json", kept)
    write(WORK / "guard_removed.json", [dict(rule=rule, video=video, kind=kind, frames=count)
                                        for (rule, video, kind), count in sorted(removed.items())])
    print("frames looked at", len(everything), "after the guard", len(kept))
    for (rule, video, kind), count in sorted(removed.items()):
        print("  guard", rule, video, kind, count)
    for clip in CLIPS:
        print("  %-18s" % clip, {kind: counts[clip, kind] for kind in ("missed", "wrong", "silent", "seen")})


if __name__ == "__main__":
    main()
