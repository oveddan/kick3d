"""Units of the returned covariance, and local against hosted joints. STOCK model. Needs local_stock.py running.
    pipeline/workflow/.venv/bin/python -B pipeline/live/covariance/units.py"""
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
LEGS = ["left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
BODY = [s + j for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left_", "right_")]


def ask(im, score=0.05, jpg=False):
    data = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1] if jpg else cv2.imencode(".png", im)[1]
    return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8791/?confidence=%g" % score, data.tobytes())).read())


def corners(p):
    return np.array([p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2])


def iou(a, b):
    i = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def his(ans, box):
    """The highest score among those whose box fits his (IoU 0.3): training/pose_finetunes/v3/evaluate.py's rule."""
    return max((p for p in ans["predictions"] if p["keypoints"] and iou(corners(p), box) >= 0.3), key=lambda p: p["confidence"], default=None)


def joints(p, field=None):
    k = {q["class"]: q for q in p["keypoints"]}
    return np.array([[k[n]["x"], k[n]["y"]] if field is None else k[n][field] for n in BODY], float)


def frame(i):
    cap = cv2.VideoCapture(str(ROOT.parent / "video/pulisic-bicycle-kick.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    return cap.read()[1]


def units(F):
    rows = []
    for f in F.values():
        im, b, c = frame(f["frame"]), np.array(f["box"], float), np.array(f["crop"])
        side, mid, got = c[2] - c[0], (c[:2] + c[2:]) / 2, {}
        for name, wide, zoom in (("a", 1.0, 1), ("twice as many pixels", 1.0, 2), ("more background", 1.5, 1)):
            s = min(side * wide, 1080)
            x, y = (int(np.clip(mid[k] - s / 2, 0, (1920, 1080)[k] - s)) for k in (0, 1))
            cut = im[y:y + int(s), x:x + int(s)]
            cut = cv2.resize(cut, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC) if zoom > 1 else cut
            p = his(ask(cut), (b - [x, y, x, y]) * zoom)
            if p:
                got[name] = dict(xy=joints(p) / zoom + [x, y], var=np.trace(joints(p, "cov_raw"), axis1=1, axis2=2) / 2, frac=p["width"] * p["height"] / (cut.shape[0] * cut.shape[1]))
        for name in ("twice as many pixels", "more background"):
            if name in got and "a" in got:
                a, z = got["a"], got[name]
                same = np.linalg.norm(a["xy"] - z["xy"], axis=1) < 0.05 * (b[3] - b[1])         # the same answer both times
                for r in (z["var"] / a["var"])[same]:
                    rows.append((name, float(r), float(z["frac"] / a["frac"])))
    out = {}
    for name in ("twice as many pixels", "more background"):
        r = np.array([x[1:] for x in rows if x[0] == name])
        out[name] = dict(joints=len(r), box_fraction_changes_by=round(float(np.median(r[:, 1])), 2), variance_as_returned_changes_by=round(float(np.median(r[:, 0])), 2),
                         variance_times_box_fraction_changes_by=round(float(np.median(r[:, 0] * r[:, 1])), 2), expected=4 if "twice" in name else 1)
    return out


def hosted(F):
    """Stored hosted answers for the same crops (training/pose_finetunes/v10/work/checked/stock) against this laptop."""
    P = {p["id"]: p for p in json.loads((ROOT.parent / "training/labels/pictures.json").read_text())["pictures"]}
    tall = {i: p["H_px"] for i, p in json.loads((ROOT.parent / "handmarks/score/predictions.json").read_text())["pictures"].items()}
    Q = {q["id"]: q for q in json.loads((ROOT.parent / "training/labels/proposals.json").read_text())["pictures"]}
    d = ROOT.parent / "training/pose_finetunes/v10/work/checked/stock"
    jobs = [(i, d / "hand" / (i + ".json"), ROOT.parent / "handmarks/crops" / (i + ".png"), np.subtract(f["box"], f["crop"][:2] * 2), tall[i]) for i, f in F.items()]
    for f in sorted(d.glob("*.json")):
        p = P[f.stem]
        jobs.append((f.stem, f, ROOT.parent / "training/labels/crops" / (f.stem + ".png"), ((np.array(p["box"]).reshape(2, 2) - p["crop"][:2]) * p["scale"]).ravel(), Q[f.stem]["tall"] * p["scale"]))
    e, lost, far = [], [], []
    for i, f, crop, box, H in jobs:
        a, b = his(json.loads(f.read_text()), box), his(ask(cv2.imread(str(crop)), jpg=True), box)
        if not a or not b:
            lost.append([i, bool(a), bool(b)])
            continue
        d_ = np.linalg.norm(joints(a) - joints(b), axis=1)
        e.append(np.stack([d_, 100 * d_ / H]))
        if np.median(d_ / H) > 0.05:
            far.append(i)
    e = np.concatenate(e, 1)
    return dict(pictures=len(jobs), joints=e.shape[1], px=[round(float(np.percentile(e[0], q)), 1) for q in (50, 90, 100)], percent_of_height=[round(float(np.percentile(e[1], q)), 1) for q in (50, 90, 100)],
                over_4_px=int((e[0] > 4).sum()), not_found_hosted_local=lost, pictures_with_another_answer=far)


if __name__ == "__main__":
    F = {f["id"]: f for f in json.loads((ROOT.parent / "handmarks/frames.json").read_text())["frames"]}
    r = dict(model="STOCK RF-DETR keypoint preview, rfdetr 1.13.2, this laptop", units=units(F), local_against_hosted=hosted(F))
    (HERE / "units_stock.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
