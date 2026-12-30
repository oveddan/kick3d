"""The solved 3D body drawn into a training or test picture's own frame, with his true left and right. Read only, no network. Used by sides_all.py.
Pulisic: scene/kick.json (sides settled by hand and checked, training/dataset/README) + experiments/ball/ball_track/cameras.json. Ronaldo: pipeline/ronaldo/cam2/fit/body.json + cameras_v2.json."""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; load = lambda p: json.loads((ROOT / p).read_text())
J = [s + "_" + j for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left", "right")]; SHORT = dict(shoulder="sho", elbow="elb", wrist="wri", hip="hip", knee="knee", ankle="ank")
SIDE = {("left", "leg"): "trail", ("right", "leg"): "kick", ("left", "arm"): "reach", ("right", "arm"): "other"}
K = {f["offset"]: f["joints"] for f in load("scene/kick.json")["frames"]}; BC = load("experiments/ball/ball_track/cameras.json")["views"]; PV = {v: {f["frame"]: f for f in BC[v].values()} for v in BC}
RB = load("pipeline/ronaldo/cam2/fit/body.json"); RC = load("pipeline/ronaldo/cam2/cameras_v2.json")["views"]; SP = load("pipeline/ronaldo/auto/speed.json")["adopted"]; RV = {v: {f["frame"]: f for f in RC[v]["frames"].values()} for v in RC}

def project(cam, X):
    c = (np.asarray(X) - cam["position"]) @ np.array(cam["rotation"]).T; q = c[:, :2] / c[:, 2:]; r2 = (q ** 2).sum(1, keepdims=True)
    return cam["focal"] * q * (1 + (cam.get("k1") or 0) * r2) + [960., 540.]

def body(clip, view, frame):
    """-> (12 joints in metres, camera, camera verdict) or a reason"""
    if clip == "pulisic":
        v = {"ingoal": "goal"}.get(view, view); f = PV.get(v, {}).get(frame)
        if not f or not f.get("camera"): return "no camera"
        r = f["real_offset"]; a, b = int(np.floor(r)), int(np.floor(r)) + 1; w = r - a
        if a not in K or b not in K: return "no 3D body at this moment"
        def at(n, o):
            s, p = n.split("_"); q = K[o].get(SIDE[s, "leg" if p in ("hip", "knee", "ankle") else "arm"] + "_" + SHORT[p]); return None if q is None else np.array(q["xyz"], float)
        X = [None if at(n, a) is None or at(n, b) is None else (1 - w) * at(n, a) + w * at(n, b) for n in J]
        if any(x is None for x in X): return "no 3D body at this moment"
        return np.array(X), f["camera"], f.get("verdict")
    f = RV.get(view, {}).get(frame)
    if not f or not f.get("camera") or view not in SP["rate"]: return "no camera"
    t = (frame - SP["contact_frame"][view]) * SP["rate"][view] / 25; T = RB["t"]
    if not T[0] - .01 <= t <= T[-1] + .01: return "no 3D body at this moment"
    ix = [RB["joints"].index(n) for n in J]; A = np.array(RB["xyz"])[:, ix]; X = np.array([[np.interp(t, T, A[:, j, k]) for k in range(3)] for j in range(12)]); return X, f["camera"], f.get("verdict")

def facing(X, cam):
    """1 = his chest points straight at the camera, -1 = seen exactly from behind."""
    g = lambda n: X[J.index(n)]; d = (g("left_shoulder") - g("right_shoulder")) / 2 + (g("left_hip") - g("right_hip")) / 2; m = (g("left_hip") + g("right_hip")) / 2; u = (g("left_shoulder") + g("right_shoulder")) / 2 - m
    f = np.cross(d, u); c = np.array(cam["position"]) - m; return float(f @ c / np.linalg.norm(f) / np.linalg.norm(c))
