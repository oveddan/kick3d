"""Reading and joining the two models' answers. No network, no picture is opened here. Used by propose.py."""
import numpy as np

from pose import COCO

EXTRA = ["left_big_toe", "right_big_toe", "left_heel", "right_heel"]
FEET = ["left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel"]      # points 17 to 22 of the whole-body model
NAMES = COCO + EXTRA                       # corrected by hand; neck is computed
swap = lambda n: n.replace("left", "@").replace("right", "left").replace("@", "right")
HEAD_TO_ANKLE = 1.15                       # bones end to end are 1.15 times the project's "height" (head centre to ankles), median of the 36 marked pictures

# thresholds, % of his height. APART was tuned once on the 36 hand-marked Pulisic pictures (propose.py check); the foot ones were set beforehand:
# a boot is about 17% of this height long and the ankle sits over its back third, so with room for error a toe or heel can be this far from the ankle
APART, LOW_CONF, FOOT_APART, TOE_REACH, HEEL_REACH = 8.0, 0.5, 5.0, 22.0, 14.0


def read_sam(result, corner, scale, width, centre, mirrored=False):
    """-> {"xy": {joint: [x, y]}, "tall": pixels} in video pixels, or None. corner: of the sent crop, scale: sent pixels per video pixel,
    width: of the sent picture, centre: of the kicker's box in video pixels (picks him if several people came back)."""
    meta = result.get("metadata") or {}
    names = [n.replace("-", "_") for n in meta.get("keypoint_names") or []]
    best = None
    for p in meta.get("people") or []:
        k = np.array(p["keypoints_2d"], float)[:, :2]
        if mirrored:
            k[:, 0] = width - 1 - k[:, 0]
        k = (k + 0.5) / scale - 0.5 + corner
        far = np.linalg.norm(np.median(k[:21], 0) - centre)
        if best is None or far < best[0]:
            best = (far, p, k)
    if best is None or not names:
        return None
    _, p, k = best
    at = {names[i]: i for i in range(len(names))}
    k3 = np.array(p["keypoints_3d"], float)[:, :3]
    xy = {}
    for n in NAMES:
        s = swap(n) if mirrored else n
        xy[n] = k[at[s + "_tip" if s.endswith("big_toe") else s]]
    # his standing height in pixels: the model's own bone lengths (metres) at its own distance; does not change when he bends or falls
    g = lambda *a: np.mean([k3[at[x]] for x in a], axis=0)
    d = lambda a, b: float(np.linalg.norm(a - b))
    leg = np.mean([d(g(s + "_hip"), g(s + "_knee")) + d(g(s + "_knee"), g(s + "_ankle")) for s in ("left", "right")])
    metres = d(g("left_ear", "right_ear"), g("neck")) + d(g("neck"), g("left_hip", "right_hip")) + leg
    return dict(xy=xy, tall=metres / HEAD_TO_ANKLE * float(np.ravel(p["focal_length"])[0]) / float(p["pred_cam_t"][2]) / scale)


def sides(a, b, joints, tall):
    """mean distance of two answers, % of height, with the same names and with left and right exchanged"""
    n = [f"{s}_{j}" for s in ("left", "right") for j in joints]
    f = lambda g: 100 * float(np.mean([min(np.linalg.norm(a[x] - b[g(x)]) / tall, .5) for x in n]))
    return f(lambda x: x), f(swap)


def height(xy):
    """his standing height in pixels from the 17 points alone: the longest leg, trunk and neck as drawn. Too small when he points at the camera.
    0.93: its median against read_sam's height on the 113 pictures that have both."""
    d = lambda a, b: float(np.linalg.norm(np.asarray(xy[a], float) - np.asarray(xy[b], float)))
    mid = lambda j: (np.asarray(xy["left_" + j], float) + np.asarray(xy["right_" + j], float)) / 2
    leg = max(d(s + "_hip", s + "_knee") + d(s + "_knee", s + "_ankle") for s in ("left", "right"))
    return (leg + float(np.linalg.norm(mid("hip") - mid("shoulder"))) + float(np.linalg.norm(mid("shoulder") - mid("ear")))) / HEAD_TO_ANKLE / 0.93


def join(vit, conf, sam, tall, feet, sure):
    """The proposal. vit: {17 joints: xy}, conf: {17: 0..1}; sam: {21 joints: xy} or None; feet, sure: the 23 whole-body points and confidences.
    -> joints {name: {xy, source, conf, flags}}, small toes, picture flags"""
    v, c, pic = {n: np.array(p, float) for n, p in vit.items()}, conf, []
    pct = lambda p, q: 100 * float(np.linalg.norm(np.asarray(p) - np.asarray(q))) / tall
    if sam:
        for group, part, text in ((["knee", "ankle"], ["hip", "knee", "ankle", "big_toe", "heel"], "legs"),
                                  (["shoulder", "elbow", "hip"], ["eye", "ear", "shoulder", "elbow", "wrist"], "upper body")):
            same, other = sides(v, sam, group, tall)
            if other < same - 2:                           # ViTPose's names win (3 misses of 69 ankles against 5 with SAM's); he is asked
                pic.append("sides: " + text)
                sam = {n: sam[swap(n) if n.split("_", 1)[-1] in part else n] for n in sam}
    f = dict(zip(["left_ankle", "right_ankle"] + FEET, zip(np.asarray(feet, float)[15:23], sure[15:23])))
    same = sum(pct(f[s + "_ankle"][0], v[s + "_ankle"]) for s in ("left", "right"))
    if sum(pct(f[swap(s + "_ankle")][0], v[s + "_ankle"]) for s in ("left", "right")) < same:      # the feet take the side names of the 17-joint body
        f = {n: f[swap(n)] for n in f}
    out = {}
    for n in COCO:
        fl = []
        if c[n] < LOW_CONF:
            fl.append("unsure")
        if sam and n.split("_")[-1] not in ("eye", "ear", "nose") and pct(v[n], sam[n]) > APART:      # the face is drawn differently by the two
            fl.append("models apart")
        out[n] = dict(xy=v[n], source="vitpose", conf=c[n], flags=fl, apart=pct(v[n], sam[n]) if sam else None)
    for n in EXTRA:
        xy, s = f[n]
        own, reach = n.split("_")[0] + "_ankle", TOE_REACH if n.endswith("toe") else HEEL_REACH
        fl, apart = [], pct(xy, sam[n]) if sam else None
        if sam and apart > FOOT_APART:
            fl.append("models apart")
        if not sam and s < LOW_CONF:
            fl.append("unsure")
        if not sam and pct(xy, v[own]) > reach:
            fl.append("far from the ankle")
        if not sam and pct(xy, v[swap(own)]) < pct(xy, v[own]) and pct(v[own], v[swap(own)]) > 5:      # ankles on top of each other tell nothing
            fl.append("nearer the other ankle")
        out[n] = dict(xy=xy, source="wholebody", conf=s, flags=fl, apart=apart)
    small = {n: dict(xy=f[n][0], source="wholebody", conf=f[n][1]) for n in FEET if "small" in n}
    if sam and np.median([q["apart"] for q in out.values() if q["source"] == "vitpose"]) > 20:
        pic.append("the models see two different players, or one is lost")
    if "sides: legs" in pic:
        for n in out:
            if n.split("_")[-1] in ("knee", "ankle", "toe", "heel"):
                out[n]["flags"].append("left or right?")
    return out, small, pic
