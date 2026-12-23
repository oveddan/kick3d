"""Step 5: the kicker's 17 joints in one picture. Two models to choose from: "rfdetr", Roboflow's hosted stock RF-DETR keypoint model, and
"vitpose", ViTPose+ huge, asked from live/vitpose_server.py on this machine (`look_vitpose`, at the end).

RF-DETR gets a square crop around the kicker's box, upright and in three quarter turns (a player who is upside down is often only
found in a turned picture), all at once. It answers with everybody it sees; we keep the people who could be the kicker, best first.
Which of them really is the kicker is settled in body3d.py, where the views are compared.
"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "tools" / "keyhelper"))
import client  # noqa: E402

MODEL = "microsoft/coco-pose-detection-17-rfdetr-keypoint-preview-t1"
NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
         "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
SIDE = 780                  # the crop is enlarged to this many pixels
MARGIN = 2.2                # side of the crop, in box sizes
TURNS = (0, 1, 2, 3)        # quarter turns clockwise
SCORE = 0.10                # detections below this are ignored
UPRIGHT_BONUS = 0.10        # a turned picture must beat the upright one by this much to be shown for one view alone
KEEP = 8                    # people kept per view
LABEL = {"rfdetr": "RF-DETR", "vitpose": "ViTPose+ huge"}
SERVICE = os.environ.get("KICK3D_VITPOSE", "http://127.0.0.1:8782")
WIDER = 1.2                 # ViTPose looks at the kicker's box made this much larger: the box is from other frames and may be tight


class PoseError(Exception):
    pass


def ask(picture, timeout=20, tries=2):
    """Everybody the model sees in this picture. The key stays in the helper; this address is the one its Roboflow SDK route uses."""
    base = client._base()
    if base is None:
        raise PoseError("no key helper: set KICK3D_KEYHELPER")
    url = "%s/sdk/serverless.roboflow.com/%s?confidence=%d&keypoint_confidence=0" % (base, MODEL, 100 * SCORE)
    body = base64.b64encode(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
    for k in range(tries):
        try:
            head = {"X-Keyhelper": "1", "Content-Type": "application/x-www-form-urlencoded"}
            with client._OPENER.open(urllib.request.Request(url, body, head), timeout=timeout) as r:
                return json.loads(r.read())["predictions"]
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code != 429 or k == tries - 1:
                raise PoseError("HTTP %d from the pose model" % error.code)
        except (OSError, ValueError, KeyError) as error:
            if k == tries - 1:
                raise PoseError("pose model: %s" % str(error)[:150])
        time.sleep(0.5)


def box_at(trace, shot, frame, fps, size):
    """The kicker's box (x0, y0, x1, y1, pixels) at `frame`, from the boxes the contact step asked for at frames before `centre`."""
    from contact import BOX_AT
    w, h = size
    at = sorted({max(shot[0], trace["centre"] - round(s * fps)) for s in BOX_AT})
    seen = [(f, b) for f, b in zip(at, trace["box"]) if b]
    f = [x[0] for x in seen]
    b = np.array([x[1] for x in seen], float)[:, [1, 0, 3, 2]] / 1000 * [w, h, w, h]
    return [round(float(np.interp(frame, f, b[:, k])), 1) for k in range(4)]


def look(picture, box, asker=ask):
    """-> {"people": [best first], "crop": [x0, y0, x1, y1]}. A person is {"xy": 17 x 2 full-picture pixels, "conf": 17, "score", "turn"}."""
    h, w = picture.shape[:2]
    c, tall = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]), max(box[2] - box[0], box[3] - box[1])
    half = max(MARGIN * tall / 2, 40)
    s = SIDE / (2 * half)
    M = np.array([[s, 0, SIDE / 2 - s * c[0]], [0, s, SIDE / 2 - s * c[1]]])
    crop = cv2.warpAffine(picture, M, (SIDE, SIDE), flags=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    with ThreadPoolExecutor(len(TURNS)) as pool:
        answers = list(pool.map(lambda t: asker(np.ascontiguousarray(np.rot90(crop, -t))), TURNS))
    people = []
    for turn, found in zip(TURNS, answers):
        for p in found:
            by = {q["class"]: q for q in p["keypoints"]}
            k = np.array([[by[n]["x"], by[n]["y"]] for n in NAMES], float)
            for _ in range(turn):                   # undo one clockwise turn
                k = np.stack([k[:, 1], SIDE - 1 - k[:, 0]], 1)
            xy = (k - M[:, 2]) / s
            body = xy[5:]
            far = np.linalg.norm(np.median(body, 0) - c) / tall
            size = np.linalg.norm(body.max(0) - body.min(0)) / tall
            if p["confidence"] < SCORE or far > 0.6 or not 0.45 < size < 1.9:
                continue
            people.append({"xy": xy, "conf": np.array([by[n]["confidence"] for n in NAMES]), "score": float(p["confidence"]), "turn": 90 * turn,
                           "rank": p["confidence"] - 0.8 * far + UPRIGHT_BONUS * (turn == 0)})
    people.sort(key=lambda p: -p["rank"])
    kept = []
    for p in people:
        if not any(np.abs(p["xy"][5:] - q["xy"][5:]).max() < 0.03 * tall for q in kept):
            kept.append(p)
    return {"people": kept[:KEEP], "crop": [round(float(v)) for v in (max(c[0] - half, 0), max(c[1] - half, 0), min(c[0] + half, w), min(c[1] + half, h))],
            "seen": sum(map(len, answers))}


def look_vitpose(picture, box):
    """The same answer as `look`, from the ViTPose service. It draws the one person in the box; a second entry is its answer for the crop turned
    upside down, when the two differ much. Raises PoseError if the service does not answer."""
    h, w = picture.shape[:2]
    c, size = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]), np.array([box[2] - box[0], box[3] - box[1]])
    half = max(MARGIN * size.max() / 2, 40)
    x0, y0 = (max(int(v), 0) for v in c - half)
    x1, y1 = min(int(c[0] + half) + 1, w), min(int(c[1] + half) + 1, h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise PoseError("the kicker's box is outside the picture")
    inner = np.concatenate([c - WIDER * size / 2, c + WIDER * size / 2]) - [x0, y0, x0, y0]
    image = base64.b64encode(cv2.imencode(".png", picture[y0:y1, x0:x1])[1].tobytes()).decode()
    body = json.dumps({"items": [{"image": image, "box": inner.tolist()}]}).encode()
    try:
        with client._OPENER.open(urllib.request.Request(SERVICE, body, {"Content-Type": "application/json"}), timeout=20) as r:
            answer = json.loads(r.read())
        people = [dict(p, xy=np.array(p["xy"], float) + [x0, y0], conf=np.array(p["conf"], float)) for p in answer["items"][0]["people"]]
    except (OSError, ValueError, KeyError) as error:
        raise PoseError("the ViTPose service at %s did not answer (%s)" % (SERVICE, str(error)[:100]))
    return {"people": people, "crop": [x0, y0, x1, y1], "seen": 1, "model_seconds": answer["seconds"]}


def look_with(pose, picture, box):
    """-> what `look` gives, plus "pose" (the model that answered) and "note" (why it is not the one asked for, else None)."""
    note = None
    if pose == "vitpose":
        try:
            return dict(look_vitpose(picture, box), pose="vitpose", note=None)
        except PoseError as error:
            note = "%s; RF-DETR was used instead. Start it with: vitpose/.venv/bin/python -B live/vitpose_server.py" % error
    try:
        return dict(look(picture, box), pose="rfdetr", note=note)
    except PoseError as error:
        raise PoseError("%s; RF-DETR failed too: %s" % (note.split(";")[0], error) if note else str(error))
