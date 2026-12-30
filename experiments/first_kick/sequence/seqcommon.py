"""Shared constants for the sequence pipeline (frames, cameras, marking, fit)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEQ = ROOT / "experiments/first_kick/sequence"
VIDEO = ROOT / "video/pulisic-bicycle-kick.mp4"
CONTACT = {"live": 273, "side": 3206, "front": 2664, "low": 3654}
VIEWS = tuple(CONTACT)
OFFSETS = (-36, -32, -28, -24, -20, -16, -12, -8, -6, -4, -2, 0, 2, 4, 6, 8, 12)
SIZE = (1920, 1080)
# Replay speed relative to the live view: filled in by extract_frames.py, default 1.0 (all replays at the same speed).
SPEED = {"live": 1.0, "side": 1.0, "front": 1.0, "low": 1.0}


def frame_of(view, k):
    return CONTACT[view] + int(round(k * SPEED[view]))


def frame_png(view, k):
    return SEQ / "frames" / f"{view}_{k:+d}.png"


def load_players():
    """Rough player box per view and offset, set by looking at the contact sheet: players.json {view: {offset: [x, y, side]}}."""
    f = SEQ / "players.json"
    return json.load(open(f)) if f.exists() else {}

# View/frame pairs where he is not in the picture (set by eye from experiments/first_kick/sequence/early.jpg; see README): the low camera shows only crowd and defenders' legs
# until about -12, and its few pitch lines also fail the line check. Never marked, never fitted.
NOSHOT = {("low", k) for k in (-36, -32, -28, -24, -20, -16)}


def pairs(views=VIEWS, offsets=OFFSETS):
    return [(v, k) for v in views for k in offsets if (v, k) not in NOSHOT]
