"""Shared: the video, the stored run and small picture helpers. Pictures go to the clip's own folder only (clip.py)."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from clip import CLIP  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = CLIP.out
OUT.mkdir(exist_ok=True)
sys.path[:0] = [str(ROOT / "live"), str(ROOT / "live" / "cam"), str(ROOT.parent / "tools" / "keyhelper")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402

RUN = CLIP.run
SOURCE = CLIP.video
FPS = CLIP.frames_per_second


def video():
    """pipeline/live/video.py's reader, with its time stamps kept from an earlier scan."""
    from video import Video
    v, f = Video(SOURCE), OUT / "pts.json"
    if f.exists():
        v.pts = json.loads(f.read_text())
    else:
        for _ in v.scan():
            pass
        f.write_text(json.dumps(v.pts))
    return v


def events():
    return [json.loads(x) for x in RUN.read_text().splitlines()]


def cameras():
    """The stored run's accepted cameras, {shot: the event}; see also `camera_from` in clip.py and hand_camera.py."""
    stored = {e["shot"]: e for e in events() if e["step"] == "camera" and e["accepted"]}
    for shot, (stored_shot, frame) in CLIP.camera_from.items():
        stored[shot] = {**stored[stored_shot], "shot": shot, "frame": frame}
    by_hand = OUT / "hand_cameras.json"
    if by_hand.exists():
        stored.update({int(shot): e for shot, e in json.loads(by_hand.read_text()).items()})
    return stored


def sheet(pics, name, cols, width=480):
    """pics: [(label, picture)]"""
    cells = []
    for label, p in pics:
        c = cv2.resize(p, (width, round(p.shape[0] * width / p.shape[1])), interpolation=cv2.INTER_AREA if p.shape[1] > width else cv2.INTER_CUBIC)
        cv2.putText(c, str(label), (6, 22), 0, 0.65, (0, 0, 0), 4)
        cv2.putText(c, str(label), (6, 22), 0, 0.65, (0, 255, 255), 2)
        cells.append(c)
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(OUT / name), np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]))
