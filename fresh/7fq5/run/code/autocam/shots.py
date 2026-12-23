"""The ten test shots, their video, contact frame and the hand-solved camera for any frame. Read only."""
import json, sys
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "ronaldo")); sys.path.insert(0, str(ROOT))
from pitchcam.camera import Camera  # noqa: E402

VID = {"pulisic": ROOT / "video/pulisic-bicycle-kick.mp4", "ronaldo": ROOT / "video/Nt8198a0acA/source.f616.mp4", "7fq5": ROOT / "video/7fq5-PfVlCg/source.f299.mp4"}
CONTACT = {("pulisic", "live"): 273, ("pulisic", "front"): 2664, ("pulisic", "side"): 3206, ("pulisic", "low"): 3654, ("pulisic", "goal"): 3912,
           ("ronaldo", "live"): 431, ("ronaldo", "high_wide"): 1176, ("ronaldo", "behind"): 1458, ("ronaldo", "side_slow"): 2704, ("ronaldo", "pitch_level"): 3160}


@lru_cache(None)
def _cams(clip):
    f = ROOT / ("ball/cameras.json" if clip == "pulisic" else "ronaldo/cam2/cameras_v2.json")
    return json.loads(f.read_text())["views"]


def offsets(clip, shot):
    v = _cams(clip)[shot]; v = v if clip == "pulisic" else v["frames"]
    return sorted(int(k) for k in v)


def hand(clip, shot, off=0):
    """(Camera, verdict) or (None, None)."""
    v = _cams(clip)[shot]; v = v if clip == "pulisic" else v["frames"]; e = v.get(str(off))
    if e is None or not e.get("camera"): return None, None
    d = e["camera"]
    return Camera(float(d["focal"]), np.array(d["rotation"], float), np.array(d["position"], float), (1920, 1080), float(d.get("k1", 0))), e.get("verdict")


def frame(clip, n):
    p = HERE / "work/frames" / f"{clip}_{n}.png"
    if not p.exists():
        cap = cv2.VideoCapture(str(VID[clip])); cap.set(cv2.CAP_PROP_POS_FRAMES, n); ok, im = cap.read(); assert ok, (clip, n)
        p.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(p), im)
    return cv2.imread(str(p))
