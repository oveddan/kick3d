"""Stock RF-DETR keypoint preview, offline, on the 36 marking crops: upright and turned 90 degrees clockwise. Reads no mark.
    HF_HUB_OFFLINE=1 uv run -q --offline --with rfdetr --with numpy --with opencv-python-headless python handmarks/score/rf_run.py"""
import json
from pathlib import Path
import cv2, numpy as np
from rfdetr import RFDETRKeypointPreview
HERE = Path(__file__).resolve().parent; HM = HERE.parent; S = 3
M = RFDETRKeypointPreview(); out = {}
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1]); i = max(w, 0) * max(h, 0)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
for f in json.loads((HM / "frames.json").read_text())["frames"]:
    im = cv2.imread(str(HM / "crops" / f"{f['id']}.png")); im = cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC); out[f["id"]] = {}
    for turned in (False, True):
        x = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE) if turned else im
        d = M.predict(cv2.cvtColor(x, cv2.COLOR_BGR2RGB), threshold=0.05); c = []
        for i in range(len(d.xy)):
            k = np.asarray(d.xy[i], float)
            if turned: k = np.stack([k[:, 1], im.shape[0] - k[:, 0]], 1)          # pixel edges
            k = k / S + np.array(f["crop"][:2]) - 0.5                              # frame pixel index
            c.append(dict(score=float(d.detection_confidence[i]), iou=iou([*k.min(0), *k.max(0)], f["box"]), kp=k.round(2).tolist()))
        c.sort(key=lambda z: -z["score"]); mine = [z for z in c if z["iou"] >= 0.3]
        out[f["id"]]["turned" if turned else "upright"] = dict(n=len(c), best_other=max([z["score"] for z in c if z["iou"] < 0.3], default=None), pick=mine[0] if mine else None)
    print(f["id"], {k: (v["n"], v["pick"] and (round(v["pick"]["score"], 2), round(v["pick"]["iou"], 2))) for k, v in out[f["id"]].items()}, flush=True)
(HERE / "rfdetr.json").write_text(json.dumps(out))
