"""Check the looked-up pitch size against the footage. The penalty area and goal are fixed by the laws, so they fix
each camera; the far touchline (width) and the halfway line (length) are then free to disagree.

For each trial size the camera of every frame that sees the line is refitted (rotation + focal per frame, shot position
and lens from the joint solve held) with the trial line INCLUDED, and the trial line's own error is reported.
    uv run python pipeline/ronaldo/verify_pitch.py
"""
import json

import numpy as np

import common
from common import HERE, cam_of
from solver import fit_rotation, per_feature

LW = common.LW


def frames_with(shot, name, step=3):
    tr = json.load(open(HERE / "work" / f"{shot}_track.json"))["frames"]
    so = json.load(open(HERE / "work" / f"{shot}_solved.json"))["frames"]
    fs = [f for f in sorted(tr, key=int) if name in tr[f]["features"] and so[f]["camera"]][::step]
    return [(tr[f]["features"], cam_of(so[f]["camera"])) for f in fs]


def trial(shot, name, setter, values):
    data = frames_with(shot, name)
    out = {}
    for v in values:
        setter(v)
        errs = []
        for feats, cam in data:
            c = fit_rotation(feats, cam)
            errs.append(per_feature(c, {name: feats[name]})[name])
        out[v] = round(float(np.median(errs)), 2)
    return out, len(data)


h = LW / 2
def set_width(w):
    t = w / 2 - h
    common.T.lines["touch_left"] = ((h, t, 0), (105 - h, t, 0))
def set_length(L):
    common.T.lines["halfway"] = ((L / 2, -34 + h, 0), (L / 2, 34 - h, 0))

res = {}
for shot in ("live", "high_wide"):
    r, n = trial(shot, "touch_left", set_width, [64, 66, 67, 68, 69, 70, 72])
    res[f"width_{shot}"] = dict(n_frames=n, touch_left_median_px=r)
    print(shot, "frames", n, "far touchline error by width", r)
set_width(68)
r, n = trial("pitch_level", "halfway", set_length, [100, 102, 104, 105, 106, 108, 110])
res["length_pitch_level"] = dict(n_frames=n, halfway_median_px=r)
print("pitch_level frames", n, "halfway error by length", r)
p = json.load(open(HERE / "pitch.json"))
p["verified"] = res
json.dump(p, open(HERE / "pitch.json", "w"), indent=1)
