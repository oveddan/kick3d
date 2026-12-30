"""What the Workflows of this folder are fed, from out/given (laptop.py) and the video. Reads only."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent), str(ROOT / "live"), str(ROOT.parent / "tools/keyhelper")]
import clips  # noqa: E402

OUT = HERE / "out"
QUALITY = 95        # JPEG, as the live chain sends its crops to the pose model


def pack(c):
    return [float(x) for x in (*c["position"], *np.ravel(c["rotation"]), c["focal"], c["k1"])]


def given(clip):
    return json.loads((OUT / "given" / (clip + ".json")).read_text())


def boxes(clip, shot, frames):
    """The kicker's box in each of these pictures: the live contact step boxed him in three pictures of the shot; between them in proportion, past them the nearest."""
    import joints
    trace, cuts = json.loads((clips.folder(clip) / ("trace_%d.json" % shot)).read_text()), [e for e in clips.events(clip) if e["step"] == "cuts"][-1]
    return {f: joints.box_at(trace, cuts["shots"][shot], f, cuts["fps"], (1920, 1080)) for f in frames}


def views(g, with_joints):
    """The numbers of all views with a camera at contact. with_joints: the stored ViTPose joints and toes too."""
    by, out = {v["shot"]: v for v in g["views"]}, []
    for v in g["contact_views"]:
        s = by.get(v["shot"], {})
        row = dict(shot=v["shot"], contact=v["frame"], score=v["score"], camera=pack(v["camera"]), cameras={k: pack(c) for k, c in (s.get("cameras") or {"0": v["camera"]}).items()}, clock=s.get("clock") or {"0": 0},
                   box=boxes(g["clip"], v["shot"], [v["frame"]])[v["frame"]])
        if with_joints:
            row.update(joints=s.get("joints") or {}, toes=s.get("toes") or {})
        out.append(row)
    return out


def looked(g, views_):
    """[(shot, offset)]: the pictures the pose model is to see: those the live step looked at, where there is a camera; of a view it left out as a second copy of a camera, the contact picture."""
    by = {v["shot"]: v for v in g["views"]}
    return [(v["shot"], int(k)) for v in views_ for k in (by[v["shot"]]["looked"] if v["shot"] in by else [0]) if str(k) in v["cameras"]]


def pictures(g, frames):
    """{frame: JPEG bytes of the whole picture}"""
    import finish
    video, out = finish.stored_video(ROOT.parent / g["film"]), {}
    groups = []
    for f in sorted(set(frames)):
        if groups and f - groups[-1][-1] < 60:
            groups[-1].append(f)
        else:
            groups.append([f])
    for fs in groups:
        out.update({f: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes() for f, im in video.grab(fs).items()})
    return out
