"""Shared bits for the ball track: video access, views, cameras."""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[3]
BALL = ROOT / "experiments/ball/ball_track"
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "experiments/first_kick/sequence"))
from pitchcam.camera import Camera
VIDEO = ROOT / "video/pulisic-bicycle-kick.mp4"
CONTACT = {"live": 273, "side": 3206, "front": 2664, "low": 3654, "goal": 3912}
VIEWS = tuple(CONTACT)
LO, HI = -125, 100
SIZE = (1920, 1080)
FPS = 60.0

class Video:
    def __init__(self):
        self.cap = cv2.VideoCapture(str(VIDEO)); self.pos = None; self.cache = {}
    def frame(self, n):
        if n in self.cache: return self.cache[n]
        if self.pos != n: self.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, im = self.cap.read(); self.pos = n + 1
        if len(self.cache) > 400: self.cache.clear()
        self.cache[n] = im
        return im
    def view(self, v, k): return self.frame(CONTACT[v] + k)

def cam_from_json(d):
    return Camera(float(d["focal"]), np.array(d["rotation"], float), np.array(d["position"], float), tuple(d.get("size", SIZE)), float(d["k1"]))

def load_cams():
    """{view: {offset: Camera}} for frames that passed the checks."""
    d = json.load(open(BALL / "cameras.json"))
    return {v: {int(k): cam_from_json(r["camera"]) for k, r in rows.items() if r["ok"]} for v, rows in d["views"].items()}

def time_maps(recompute=False):
    """{view: {view offset k: real frame t}}. Replays here repeat frames (in-goal view: one in 3-6, low: every other one
    after +73), which is how they are slowed down; each new picture is one real 1/60 s. So the real time of a frame is
    the number of NEW pictures since the contact frame. Repeated frames are left out (they carry no new time).
    Cached in experiments/ball/ball_track/time_maps.json."""
    f = BALL / "time_maps.json"
    if f.exists() and not recompute:
        return {v: {int(k): t for k, t in d.items()} for v, d in json.load(open(f)).items()}
    cap = cv2.VideoCapture(str(VIDEO)); out = {}
    for v, c in CONTACT.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, c + LO - 1); ok, im = cap.read(); prev = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        new = {}
        for k in range(LO, HI + 1):
            ok, im = cap.read()
            if not ok: break
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
            new[k] = float(np.percentile(np.abs(g - prev), 99.5)) > 20; prev = g
        u = 0; cnt = {}
        for k in range(LO, HI + 1):
            if k not in new: break
            if new[k]: u += 1
            cnt[k] = u
        zero = cnt[0] if new[0] else cnt[0]          # contact picture = the one shown at offset 0
        out[v] = {k: cnt[k] - zero for k in cnt if new[k] or k == LO}
    f.write_text(json.dumps(out))
    return out

def annotate_cameras(offsets, goal_scale):
    """Write into experiments/ball/ball_track/cameras.json, per view frame, the real time it shows: real_offset (frames, live clock, the
    offsets of ball.json) and repeat (the picture repeats the previous frame). Front and low repeat one frame each
    before -48, so their view frame k shows real time k+1 there; in-goal and late low repeat many. To draw the ball on
    view frame k, use ball.json at real_offset, not at k."""
    tm = time_maps(); f = BALL / "cameras.json"; d = json.load(open(f))
    for v, rows in d["views"].items():
        last = None
        for k in sorted(rows, key=int):
            ki = int(k)
            if ki in tm[v]:
                u = tm[v][ki]; last = u; rep = False
            else:
                u = last; rep = True
            if u is None: rows[k]["real_offset"] = None; continue
            if v == "goal": t = (goal_scale[0] if u >= 0 else goal_scale[1]) * u + offsets["goal"]
            else: t = u + offsets.get(v, 0.0)
            rows[k]["real_offset"] = round(float(t), 2); rows[k]["repeat"] = rep
    d["note_real_offset"] = annotate_cameras.__doc__
    f.write_text(json.dumps(d, indent=0))
