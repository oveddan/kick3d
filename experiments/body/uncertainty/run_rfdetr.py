"""Stock RF-DETR keypoints on the 93 Pulisic pictures: position, confidence and covariance of the kicker. Offline. Reads no hand mark.
    HF_HUB_OFFLINE=1 uv run -q --offline --with rfdetr --with numpy --with opencv-python-headless python experiments/body/uncertainty/run_rfdetr.py
Crop and enlargement are those of handmarks/score/rf_run.py. Its pick rule (box overlap) took the defender in some live pictures, so a pick must
also have at least 3 of its 4 torso joints on the kicker's own outline. Writes detections.json here."""
import json
from pathlib import Path

import cv2
import numpy as np
from rfdetr import RFDETRKeypointPreview

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SAM = ROOT / "experiments/body/baseline/sam3d/out_kick"
S = 3                         # enlargement
MARGIN, MIN_SIDE = 2.0, 256   # handmarks/select.py


def outline(e):
    """His outline (SAM 3) in full-frame pixels, grown by 4 px."""
    m = cv2.imread(str(SAM / "crops" / f"{e['id']}_mask.png"), 0) > 127
    full = np.zeros((1080, 1920), np.uint8)
    x, y = e["crop"][:2]
    assert (e.get("zoom", 1.0) or 1.0) == 1.0
    full[y:y + m.shape[0], x:x + m.shape[1]] = m
    return cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def on_him(k, mask):
    """How many of the 4 torso joints (shoulders, hips) lie on his outline."""
    p = np.round(np.asarray(k)[[5, 6, 11, 12]]).astype(int)
    return int(sum(mask[np.clip(y, 0, 1079), np.clip(x, 0, 1919)] for x, y in p))


def player_box(e):
    """As handmarks/select.py: his outline joined with the box the crops were made from."""
    x0, y0, x1, y1 = e["person_box"]
    ys, xs = np.nonzero(cv2.imread(str(SAM / "crops" / f"{e['id']}_mask.png"), 0) > 127)
    z = e.get("zoom", 1.0) or 1.0
    cx, cy = e["crop"][:2]
    return [int(np.floor(min(x0, cx + xs.min() / z))), int(np.floor(min(y0, cy + ys.min() / z))),
            int(np.ceil(max(x1, cx + (xs.max() + 1) / z))), int(np.ceil(max(y1, cy + (ys.max() + 1) / z)))]


def crop_of(b):
    side = int(np.ceil(max(MIN_SIDE, MARGIN * max(b[2] - b[0], b[3] - b[1]))))
    x = int(np.clip((b[0] + b[2]) // 2 - side // 2, 0, 1920 - side))
    y = int(np.clip((b[1] + b[3]) // 2 - side // 2, 0, 1080 - side))
    return [x, y, x + side, y + side]


def iou(a, b):
    i = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def frames(numbers):
    want, out = set(numbers), {}
    cap = cv2.VideoCapture(str(ROOT / "video/pulisic-bicycle-kick.mp4"))
    for i in range(max(want) + 1):
        if not cap.grab():
            break
        if i in want:
            out[i] = cap.retrieve()[1]
    assert set(out) == want
    return out


def detect(model, crop, corner, box, mask, turned):
    """All detections, then his: best score among those overlapping his box with the torso on his outline. Everything returned in full-frame pixels."""
    big = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    x = cv2.rotate(big, cv2.ROTATE_90_CLOCKWISE) if turned else big
    d = model.predict(cv2.cvtColor(x, cv2.COLOR_BGR2RGB), threshold=0.05)
    A = np.array([[0.0, 1.0], [-1.0, 0.0]]) if turned else np.eye(2)    # turns a direction back to upright
    h, w = x.shape[:2]
    found = []
    for i in range(len(d.xy)):
        k = np.asarray(d.xy[i], float)
        if turned:
            k = np.stack([k[:, 1], big.shape[0] - k[:, 0]], 1)
        k = k / S + np.array(corner) - 0.5
        b = np.asarray(d.data["xyxy"][i], float)
        area = (b[2] - b[0]) * (b[3] - b[1]) / (w * h)                 # the covariance is stored per unit of this
        unit = A @ np.asarray(d.data["covariance"][i], float) @ A.T / S ** 2
        found.append(dict(score=float(d.detection_confidence[i]), iou=float(iou([*k.min(0), *k.max(0)], box)), torso_on_him=on_him(k, mask), box_area_fraction=float(area),
                          xy=k.round(3).tolist(), confidence=[float(c) for c in d.keypoint_confidence[i]], covariance=(unit * area).tolist()))
    found.sort(key=lambda z: -z["score"])
    near = [z for z in found if z["iou"] >= 0.3]
    his = [z for z in near if z["torso_on_him"] >= 3]
    return dict(n=len(found), n_his=len(his), pick=his[0] if his else None, box_only_pick_was_someone_else=bool(near and (not his or his[0] is not near[0])))


if __name__ == "__main__":
    entries = json.loads((SAM / "index.json").read_text())["entries"]
    frozen = {f["id"]: f for f in json.loads((ROOT / "handmarks/frames.json").read_text())["frames"]}
    F = frames([e["frame"] for e in entries])
    model = RFDETRKeypointPreview()
    out = {}
    for e in entries:
        box = player_box(e)
        c = crop_of(box)
        mask = outline(e)
        im = F[e["frame"]][c[1]:c[3], c[0]:c[2]]
        if e["id"] in frozen:                                          # same picture as the person marked
            assert frozen[e["id"]]["crop"] == c and frozen[e["id"]]["box"] == box
            assert np.array_equal(im, cv2.imread(str(ROOT / "handmarks/crops" / f"{e['id']}.png")))
        r = {"turned" if t else "upright": detect(model, im, c[:2], box, mask, t) for t in (False, True)}
        ok = [k for k in ("upright", "turned") if r[k]["pick"]]
        r["picked"] = max(ok, key=lambda k: r[k]["pick"]["score"]) if ok else None
        out[e["id"]] = dict(view=e["view"], offset=e["offset"], frame=e["frame"], box=box, crop=c, **r)
        print(e["id"], r["picked"], [(k, round(r[k]["pick"]["score"], 2), round(r[k]["pick"]["iou"], 2)) for k in ok], flush=True)
    (HERE / "detections.json").write_text(json.dumps(out))
