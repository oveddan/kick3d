"""Custom blocks of `kick3d-picture`: only the glue between stock blocks. No block here receives a picture, so no picture is re-encoded.
Same rules as pipeline/live/joints.py (`look`): build.py checks that the numbers below are still the live ones. Imports come from build.py."""

NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
         "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
MARGIN, SCORE, UPRIGHT_BONUS, KEEP = 2.2, 0.05, 0.10, 8
SIDE = 780                      # the crop is stretched to this: the hosted pose model answers in whole pixels, which is too coarse for a small player
LENGTH = {(5, 11): 0.50, (6, 12): 0.50, (11, 13): 0.43, (12, 14): 0.43, (13, 15): 0.43, (14, 16): 0.43}    # metres, a usual grown man
BALL, SMALL, LARGE, BLUR = 0.22, 0.45, 1.8, 0.15        # pipeline/live/ball.py: metres across; narrow side of a ball in balls; metres it may smear at contact
FAR = 1.0                                               # metres in the picture from the nearest ankle to the ball, at most


SIZE = np.array([[1080, 1920]])       # the hosted sandbox loses any detections that do not say how large their picture is; nothing here uses the numbers


def _area(x, y, half):
    """One square as a detection: the stock crop that takes a different place for every picture (dynamic_crop) wants detections. It clips at the picture's edge."""
    return sv.Detections(xyxy=np.array([[x - half, y - half, x + half, y + half]], float), confidence=np.array([1.0]), class_id=np.array([0]),
                         data={"class_name": np.array(["area"]), "detection_id": np.array(["area"]), "image_dimensions": SIZE})


def run_window(self, kicker_box):
    """The square round the kicker's box. No box: the whole picture."""
    if not kicker_box:
        return {"area": _area(0, 0, 1e6)}
    x0, y0, x1, y1 = kicker_box
    return {"area": _area((x0 + x1) / 2, (y0 + y1) / 2, max(MARGIN * max(x1 - x0, y1 - y0) / 2, 40))}


def _only(batch):
    """A crop's result comes one level deeper than its picture: here always a batch of one."""
    return next((x for x in batch if x is not None), None) if batch is not None else None


def _unturn(points, degrees, w, h):
    """Undo roboflow_core/image_preprocessing `rotate`: the same matrix as its code, the other way."""
    if not degrees:
        return points
    M = cv2.getRotationMatrix2D((w // 2, h // 2), degrees, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    M[0, 2] += int(h * s + w * c) / 2 - w // 2
    M[1, 2] += int(h * c + w * s) / 2 - h // 2
    return cv2.transform(points[None], cv2.invertAffineTransform(M))[0]


def _people(found, degrees, area):
    """One model answer for the crop of `area`, stretched to SIDE x SIDE and turned -> [(17 x 2 pixels of the full picture, 17 confidences, score)]"""
    out = []
    for i in range(len(found)):
        names = [str(n) for n in found.data["keypoints_class_name"][i]]
        at = [names.index(n) for n in NAMES]
        H, W = [int(v) for v in found.data["root_parent_dimensions"][i]]
        x0, y0, x1, y1 = np.clip(np.round(area.xyxy[0]), 0, [W, H, W, H])       # as dynamic_crop cuts it
        xy = _unturn(np.asarray(found.data["keypoints_xy"][i], float)[at], degrees, SIDE, SIDE)
        out.append((xy * [(x1 - x0) / SIDE, (y1 - y0) / SIDE] + [x0, y0], np.asarray(found.data["keypoints_confidence"][i], float)[at], float(found.confidence[i])))
    return out


def run_pick(self, upright, turned_90, turned_180, turned_270, kicker_box):
    """The people who could be the kicker, best first, and the square to look for the ball in."""
    box, people = list(kicker_box or []), []
    for degrees, found in ((0, upright), (90, turned_90), (180, turned_180), (270, turned_270)):
        found = _only(found)
        for xy, conf, score in _people(found, degrees, run_window(None, box)["area"]) if found is not None else []:
            size = float(np.linalg.norm(np.ptp(xy[5:], axis=0)))
            far, tall = 0.0, size
            if box:
                tall = max(box[2] - box[0], box[3] - box[1])
                far = float(np.linalg.norm(np.median(xy[5:], 0) - [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]) / tall)
            if score < SCORE or far > 0.6 or box and not 0.45 < size / tall < 1.9:
                continue
            # without a box: the largest person, which is not a rule of the live chain
            rank = score - 0.8 * far + UPRIGHT_BONUS * (degrees == 0) if box else size * score * (1.1 if degrees == 0 else 1)
            people.append({"xy": xy, "conf": conf, "score": score, "turn": degrees, "rank": float(rank), "tall": tall})
    people.sort(key=lambda p: -p["rank"])
    kept = []
    for p in people:
        if not any(np.abs(p["xy"][5:] - q["xy"][5:]).max() < 0.03 * p["tall"] for q in kept):
            kept.append(p)
    kept = kept[:KEEP]
    out = [{"xy": np.round(p["xy"], 1).tolist(), "conf": np.round(p["conf"], 3).tolist(), "score": round(p["score"], 3), "turn": p["turn"]} for p in kept]
    if not out:
        area = _area((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(box[2] - box[0], box[3] - box[1])) if box else _area(0, 0, 1e6)
        return {"people": [], "kicker": {}, "skeleton": sv.Detections.empty(), "pixels_per_metre": 0.0, "foot_area": area}
    xy, conf = kept[0]["xy"], kept[0]["conf"]
    # a limb looks at most as long as it is: the third largest of six is near the true scale unless he is seen end on
    ppm = float(sorted(np.linalg.norm(xy[a] - xy[b]) / m for (a, b), m in LENGTH.items())[-3])
    feet = xy[[15, 16]]
    half = max(100.0, 2 * ppm) + float(np.linalg.norm(feet[0] - feet[1])) / 2      # 2 m round either foot: which one kicks is not known from one picture
    shown = sv.Detections(xyxy=np.array([[*xy.min(0), *xy.max(0)]], float), confidence=np.array([kept[0]["score"]]), class_id=np.array([0]),
                          data={"class_name": np.array(["kicker"]), "detection_id": np.array(["kicker"]), "image_dimensions": SIZE, "keypoints_xy": xy[None], "keypoints_confidence": conf[None],
                                "keypoints_class_name": np.array([NAMES]), "keypoints_class_id": np.arange(17)[None]})
    return {"people": out, "kicker": {**out[0], "names": NAMES}, "skeleton": shown, "pixels_per_metre": round(ppm, 1),
            "foot_area": _area(*feet.mean(0), half)}


def run_ball(self, kicker, pixels_per_metre, detector, sam3=None):
    """The ball: of the finds of a ball's size, the surest one near an ankle. SAM 3 is only looked at when the detector found nothing."""
    detector, sam3 = _only(detector), _only(sam3)
    ppm, by = pixels_per_metre or 0, "detector" if detector is not None and len(detector) else "sam3"
    found, out = detector if by == "detector" else sam3, []
    feet = np.array(kicker["xy"], float)[[15, 16]] if kicker else None
    for i in range(0 if found is None else len(found)):
        x0, y0, x1, y1 = np.asarray(found.xyxy[i], float) + np.tile(np.asarray(found.data["root_parent_coordinates"][i], float)[:2], 2)
        xy, short, long = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), min(x1 - x0, y1 - y0), max(x1 - x0, y1 - y0)
        far = float(np.linalg.norm(feet - xy, axis=1).min() / ppm) if kicker and ppm else None
        fits = far is None or bool(far < FAR and SMALL * BALL * ppm <= short <= LARGE * BALL * ppm + 1 and long <= (LARGE * BALL + BLUR) * ppm + 1)
        out.append({"centre": [round(float(v), 1) for v in xy], "radius": round(float(short) / 2, 1), "confidence": round(float(found.confidence[i]), 3), "from_ankle_m": far and round(far, 2), "fits": fits, "found_by": by})
    out.sort(key=lambda b: -(b["fits"] * 10 + b["confidence"] - 0.5 * (b["from_ankle_m"] or 0)))
    ball = out[0] if out and out[0]["fits"] else {}
    shown = sv.Detections.empty()
    if ball:
        (x, y), r = ball["centre"], ball["radius"]
        shown = sv.Detections(xyxy=np.array([[x - r, y - r, x + r, y + r]]), confidence=np.array([ball["confidence"]]), class_id=np.array([0]), data={"class_name": np.array(["ball"]), "detection_id": np.array(["ball"]), "image_dimensions": SIZE})
    return {"ball": ball, "candidates": out, "shown": shown, "asked_sam3": sam3 is not None}
