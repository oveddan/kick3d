"""Shots, hand-found contact frames and sequential frame reading. Frame index: 0-based decode order (as experiments/ball/ball_track/common.py
CONTACT uses it; seeking gave the same pictures as sequential reading at all 11 hand frames)."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIGS, WORK = HERE / "figs", HERE / "work"
VIDEOS = {"pulisic-bicycle-kick": "video/pulisic-bicycle-kick.mp4", "Nt8198a0acA": "video/Nt8198a0acA/source.f616.mp4"}
# (name, video, cut-finder shot number in pipeline/step1/pick/out/<video>/shots.json, hand frame, real time?)
# real time: True = one frame is one real frame at contact; False = slowed; None = speed not established.
# Pulisic speeds from experiments/ball/ball_track/time_maps.json; Ronaldo replay speeds are not measured anywhere in the repo.
SHOTS = [
    ("P live", "pulisic-bicycle-kick", 0, 273, True),
    ("P front", "pulisic-bicycle-kick", 7, 2664, True),
    ("P side", "pulisic-bicycle-kick", 8, 3206, True),
    ("P low", "pulisic-bicycle-kick", 9, 3654, True),
    ("P in-goal", "pulisic-bicycle-kick", 10, 3912, False),
    ("P close-up", "pulisic-bicycle-kick", 11, 4361, None),
    ("R live", "Nt8198a0acA", 0, 431, True),
    ("R high_wide", "Nt8198a0acA", 3, 1176, None),
    ("R behind", "Nt8198a0acA", 4, 1458, None),
    ("R side_slow", "Nt8198a0acA", 7, 2704, False),
    ("R pitch_level", "Nt8198a0acA", 9, 3160, None),
]


FINE_HALF = 12   # the fine window is this many frames each side of the coarse frame


def shots():
    out = []
    for name, video, n, hand, realtime in SHOTS:
        s = json.loads((ROOT / "pipeline/step1" / "pick" / "out" / video / "shots.json").read_text())["shots"][n]
        assert s["start"] <= hand <= s["end"], (name, s)
        out.append({"name": name, "video": video, "start": s["start"], "end": s["end"], "hand": hand, "realtime": realtime})
    return out


def slug(name):
    return name.replace(" ", "_")


def read_frames(video, wanted):
    """{index: picture} by sequential decode."""
    cap = cv2.VideoCapture(str(ROOT / VIDEOS[video]))
    out, i, last = {}, 0, max(wanted)
    while i <= last and cap.grab():
        if i in wanted:
            out[i] = cap.retrieve()[1]
        i += 1
    return out
