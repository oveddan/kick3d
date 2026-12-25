def run_people(self, upright, turned_90, turned_180, turned_270, kicker_box):
    """Everybody the pose model saw in one picture, in pixels of that picture. Who is the kicker is settled later, over the whole window (`kick3d-motion`)."""
    out = []
    for degrees, found in ((0, upright), (90, turned_90), (180, turned_180), (270, turned_270)):
        found = _only(found)
        for xy, conf, score in _people(found, degrees, run_window(None, kicker_box)["area"]) if found is not None else []:
            if score >= SCORE:
                out.append({"xy": np.round(xy, 2).tolist(), "conf": np.round(conf, 4).tolist(), "score": round(score, 4), "turn": degrees})
    return {"people": out}


def run_area(self, crop):
    """A given place (x0, y0, x1, y1) as a detection, for the stock crop."""
    return {"area": sv.Detections(xyxy=np.array([crop], float), confidence=np.array([1.0]), class_id=np.array([0]), data={"class_name": np.array(["area"]), "detection_id": np.array(["area"]), "image_dimensions": SIZE})}


def run_ask(self, detector, sam3_rule, crop):
    """The same place again if SAM 3 is to look too, else nothing. sam3_rule: "never", "always" or "if nothing"."""
    found = _only(detector)
    wanted = sam3_rule == "always" or sam3_rule == "if nothing" and (found is None or not len(found))
    return run_area(None, crop) if wanted else {"area": sv.Detections.empty()}


def run_outlines(self, found, crop):
    """A box's four corners, or a mask's largest ring, in pixels of the whole picture. `crop` only says which picture this is about. Nothing if the model was not asked."""
    found, out = _only(found), []
    if found is None:
        return {"outlines": None}
    for i in range(len(found)):
        at = np.asarray(found.data["root_parent_coordinates"][i], float)[:2]
        x0, y0, x1, y1 = (float(v) for v in found.xyxy[i])
        ring = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        if found.mask is not None:
            rings = cv2.findContours(np.asarray(found.mask[i]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            rings = [r[:, 0].astype(float) for r in rings if len(r) >= 3]
            if not rings:
                continue
            ring = max(rings, key=lambda r: cv2.contourArea(r.astype(np.float32)))
        out.append({"ring": np.round(ring + at, 2).tolist(), "conf": round(float(found.confidence[i]), 4)})
    return {"outlines": out}
