"""Build the Pulisic keypoint dataset (COCO keypoints) from the 3D reconstruction.   uv run python training/dataset/build_pulisic.py

Candidates: every distinct video frame (no repeats) of every view with a solved camera where he is in the picture.
Joints come from scene/kick.json (interpolated to the frame's true time, real_offset), projected with the solved camera.
Thinned by pose change, cropped around him, split by time. Writes training/dataset/pulisic/{train,valid}, check.jpg, views.json.
Nothing is uploaded; images are broadcast footage and stay local (gitignored).
"""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training/dataset" / "pulisic"
VIDEO = ROOT / "video" / "pulisic-bicycle-kick.mp4"
CONTACT = {"live": 273, "side": 3206, "front": 2664, "low": 3654, "goal": 3912}
MOVE_FRAC = 0.06          # keep a frame when mean joint movement >= 6% of projected body size
BOX_PAD = 0.15            # label bbox = visible joint box padded 15%
SEED = 20261218
VARIANTS = ["tight", "window"]
TIGHT_PAD, TIGHT_SHIFT, TIGHT_SCALE = 0.25, 0.08, (0.9, 1.2)   # detector-like box: pad 25% each side, shift up to 8%, scale 0.9-1.2
WIN_MIN, WIN_H, WIN_SHIFT = 576, 1.5, 0.15                      # native square window: side = max(576, 1.5 x joint-box height), shift up to 15%
GAP = 3                   # frames dropped each side of a validation block
MIN_BOX = 90              # px: smaller than this (max side of joint box) = not usable
MIN_IN = 12               # joints that must fall inside the picture
SD_MAX_M = 9.9            # filter OFF for now: the 3D sd is mostly depth along the camera line, which does not move a 2D label. Recorded per picture; cutoff to be set from the hand check.
SD_MAX_FRAC = 9.9         # see SD_MAX_M
MAX_UNSURE = 3            # more than this many unsure joints -> picture dropped
MIN_HEIGHT_PX = 100       # his projected body height (native px) below this -> picture dropped
KNEEL_FROM = 75           # offsets >= this: kneeling, left/right test fails -> dropped
ARM_DOUBT = (-39, -34)    # offsets where the six arm joints are written as not labelled (left/right unclear mid-turn)
ARM_JOINTS = ("reach_sho", "other_sho", "reach_elb", "other_elb", "reach_wri", "other_wri")
LABEL_OK = ("good",)      # camera verdicts (experiments/ball/ball_track/cameras.json, per view frame, from the paint check in that frame) allowed to supply labels
# a view supplies labels only if its labels were measured against by-eye marks in that view and the
# measured player error (experiments/ball/ball_track/perframe/player_check.json, median % of his height) is under this limit; the in-goal view is at about 6%
MAX_PLAYER_ERR_PCT = 4.0

# his own sides (see README for the evidence): kick/trail and reach/other -> left/right. He scores with his RIGHT foot; since the left/right fix of
# 2026-12-18 (evening) scene/kick.json keeps kick = his right leg and reach = his left arm in every frame (the first upload had left and right exchanged).
SIDE = {"kick": "right", "trail": "left", "reach": "left", "other": "right"}
RAW = ["head", "neck", "reach_sho", "other_sho", "reach_elb", "other_elb", "reach_wri", "other_wri",
       "kick_hip", "trail_hip", "kick_knee", "trail_knee", "kick_ank", "trail_ank", "kick_toe", "trail_toe"]
JOINT_ORDER = ["head", "neck", "sho", "elb", "wri", "hip", "knee", "ank", "toe"]


def load_sides():
    p = OUT.parent / "sides.json"
    if p.exists():
        return json.loads(p.read_text())
    return SIDE


def names_and_order(side):
    """Return (names, raw_name per keypoint) in the fixed output order."""
    inv = {}
    for raw in RAW:
        if raw in ("head", "neck"):
            inv[raw] = raw; continue
        pre, part = raw.split("_")
        inv[f"{side[pre]}_{ {'sho':'shoulder','elb':'elbow','wri':'wrist','hip':'hip','knee':'knee','ank':'ankle','toe':'toe'}[part]}"] = raw
    order = ["head", "neck"] + [f"{s}_{p}" for p in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toe") for s in ("left", "right")]
    return order, [inv[n] for n in order]


def project(cam, X):
    R = np.array(cam["rotation"]); c = R @ (np.asarray(X, float) - np.array(cam["position"]))
    if c[2] < 0.05:
        return None
    xy = c[:2] / c[2]; r2 = float(xy @ xy)
    return cam["focal"] * xy * (1 + cam.get("k1", 0) * r2 + cam.get("k2", 0) * r2 * r2) + np.array([960.0, 540.0])


def depth(cam, X):
    return float((np.array(cam["rotation"]) @ (np.asarray(X, float) - np.array(cam["position"])))[2])


def joints_at(frames, r):
    lo = int(np.floor(r)); hi = lo + 1; w = r - lo
    a, b = frames.get(lo), frames.get(hi)
    if a is None and b is None: return None
    if a is None or b is None:
        a = b = a or b; w = 0
    out = {}
    for n in RAW:
        ja, jb = a.get(n), b.get(n)
        if ja is None and jb is None: return None
        if ja is None or jb is None: ja = jb = ja or jb
        out[n] = ((1 - w) * np.array(ja["xyz"]) + w * np.array(jb["xyz"]), ja["status"] if w < 0.5 else jb["status"],
                  (1 - w) * ja.get("sd", 0.0) + w * jb.get("sd", 0.0))
    return out


def box(pts):
    P = np.array(pts); lo, hi = P.min(0), P.max(0); return lo, hi


def main():
    kick = json.loads((ROOT / "scene/kick.json").read_text())
    frames = {f["offset"]: f["joints"] for f in kick["frames"]}
    bcams = json.loads((ROOT / "experiments/ball/ball_track/cameras.json").read_text())["views"]
    side = load_sides()
    pchk = json.loads((ROOT / "experiments/ball/ball_track/perframe/player_check.json").read_text())["after"]
    view_ok = {v: (v in pchk and pchk[v]["median_pct"] < MAX_PLAYER_ERR_PCT) for v in CONTACT}
    print("views allowed by the player check:", view_ok)
    names, raws = names_and_order(side)
    lo_off, hi_off = min(frames), max(frames)
    cap = cv2.VideoCapture(str(VIDEO))
    stats = {}; cands = {}; filt = {}
    for view, c0 in CONTACT.items():
        d = bcams[view]; rows = []
        ncand = 0
        for ks in sorted(d, key=int):
            q = d[ks]; k = int(ks)
            r = q.get("real_offset")
            if not view_ok[view] or q.get("verdict") not in LABEL_OK: continue   # gate: checked view, and this frame's camera passed its paint check
            if q.get("camera") is None or r is None or q.get("repeat") or not q.get("ok", True): continue
            if not (lo_off <= r <= hi_off - 1e-6): continue
            J = joints_at(frames, r)
            if J is None: continue
            P = {n: project(q["camera"], J[n][0]) for n in RAW}
            if any(v is None for v in P.values()): continue
            ins = sum(1 for p in P.values() if 0 <= p[0] < 1920 and 0 <= p[1] < 1080)
            lo, hi = box(list(P.values()))
            if ins < MIN_IN or max(hi - lo) < MIN_BOX: continue
            ncand += 1
            # pixels per metre at each joint (focal / depth); his height = that scale at the hips x 3D head-to-ankle chain length
            sc = {n: q["camera"]["focal"] / depth(q["camera"], J[n][0]) for n in RAW}
            X = {n: J[n][0] for n in RAW}; hm = (X["kick_hip"] + X["trail_hip"]) / 2
            leg = np.mean([np.linalg.norm(X[f"{a}_knee"] - X[f"{a}_hip"]) + np.linalg.norm(X[f"{a}_ank"] - X[f"{a}_knee"]) for a in ("kick", "trail")])
            h3d = np.linalg.norm(X["head"] - X["neck"]) + np.linalg.norm(X["neck"] - hm) + leg
            hpx = float(q["camera"]["focal"] / depth(q["camera"], hm) * h3d)
            sd = {n: float(J[n][2]) for n in RAW}; pu = {n: sd[n] * sc[n] for n in RAW}
            rows.append(dict(view=view, k=k, r=float(r), o=int(round(r)), P=P, S={n: J[n][1] for n in RAW}, sd=sd, pu=pu, hpx=hpx))
        # thin
        keep = []; last = None
        contact = min(rows, key=lambda x: abs(x["r"])) if rows else None
        takeoff = min(rows, key=lambda x: abs(x["r"] + 16)) if rows else None
        for i, x in enumerate(rows):
            arr = np.array([x["P"][n] for n in RAW]); lo, hi = arr.min(0), arr.max(0); size = float(max(hi - lo))
            x["size"] = size
            force = i in (0, len(rows) - 1) or x is contact or x is takeoff
            if last is None: move = 1e9
            else: move = np.linalg.norm(arr - last[0], axis=1).mean() / max(size, 1)
            if force or move >= MOVE_FRAC:
                keep.append(x); last = (arr, size)
        n_thin = len(keep)
        keep1 = [x for x in keep if x["o"] < KNEEL_FROM]
        keep2 = [x for x in keep1 if x["hpx"] >= MIN_HEIGHT_PX]
        for x in keep2:
            x["unsure"] = {n for n in RAW if x["sd"][n] > SD_MAX_M or x["pu"][n] > SD_MAX_FRAC * x["hpx"]}
        keep3 = [x for x in keep2 if len(x["unsure"]) <= MAX_UNSURE]
        stats[view] = (len(keep3), ncand)
        filt[view] = dict(candidates=ncand, thinned=n_thin, removed_kneeling=len(keep) - len(keep1), removed_small=len(keep1) - len(keep2),
                          removed_unsure=len(keep2) - len(keep3), kept=len(keep3))
        cands[view] = keep3
        print(f"{view}: kept {len(keep3)} / {ncand} candidates (thinned {n_thin}; -{filt[view]['removed_kneeling']} kneeling, -{filt[view]['removed_small']} small, -{filt[view]['removed_unsure']} unsure)")

    # split by time: two validation blocks, ~15% of kept images
    allk = [x for v in cands.values() for x in v]
    total = len(allk); target = 0.075 * total
    def grow(centre):
        w = 0
        while True:
            n = sum(1 for x in allk if abs(x["o"] - centre) <= w)
            if n >= target: return centre - w, centre + w
            w += 1
    blocks = [grow(-60), grow(32)]
    def side_of(o):
        for a, b in blocks:
            if a <= o <= b: return "valid"
            if a - GAP <= o < a or b < o <= b + GAP: return None
        return "train"
    print("validation blocks (offsets):", blocks)

    for s in ("train", "valid"): shutil.rmtree(OUT / s, ignore_errors=True)     # old flat layout
    (OUT / "check.jpg").unlink(missing_ok=True)
    cats = [{"id": 1, "name": "player", "supercategory": "person", "keypoints": names,
             "skeleton": [[names.index(a) + 1, names.index(b) + 1] for a, b in SKEL(names)]}]
    coco = {}
    for v in VARIANTS:
        for s in ("train", "valid"):
            shutil.rmtree(OUT / v / s, ignore_errors=True); (OUT / v / s).mkdir(parents=True)
        coco[v] = {s: {"images": [], "annotations": [], "categories": cats} for s in ("train", "valid")}
    per_view = {}; n_unl = {}
    for vi, (view, c0) in enumerate(CONTACT.items()):
        kept = {x["k"]: x for x in cands[view]}
        if not kept: continue
        ks = sorted(kept)
        cap.set(cv2.CAP_PROP_POS_FRAMES, c0 + ks[0])
        for k in range(ks[0], ks[-1] + 1):
            ok, img = cap.read()
            if not ok: break
            if k not in kept: continue
            x = kept[k]; s = side_of(x["o"])
            if s is None: continue
            pts = np.array([x["P"][n] for n in raws])
            lo, hi = pts.min(0), pts.max(0); w, h = hi - lo
            name = f"{view}_{k:+04d}_o{x['o']:+04d}.jpg"
            per_view.setdefault(view, {"train": [], "valid": []})[s].append(name)
            n_unl[view] = n_unl.get(view, 0) + len(x["unsure"])
            for ci, var in enumerate(VARIANTS):
                rng = np.random.default_rng([SEED, vi, k + 1000, ci])
                if var == "tight":     # imitate a player detector: padded, shifted, rescaled box
                    sw, sh = w * (1 + 2 * TIGHT_PAD), h * (1 + 2 * TIGHT_PAD)
                    cx, cy = (lo[0] + hi[0]) / 2 + rng.uniform(-TIGHT_SHIFT, TIGHT_SHIFT) * sw, (lo[1] + hi[1]) / 2 + rng.uniform(-TIGHT_SHIFT, TIGHT_SHIFT) * sh
                    sc = rng.uniform(*TIGHT_SCALE); sw, sh = max(sw * sc, 32), max(sh * sc, 32)
                    X0, Y0 = int(max(0, np.floor(cx - sw / 2))), int(max(0, np.floor(cy - sh / 2)))
                    X1, Y1 = int(min(1920, np.ceil(cx + sw / 2))), int(min(1080, np.ceil(cy + sh / 2)))
                else:                  # native-resolution square window, shifted rather than shrunk at the edges
                    side = int(round(min(1080, max(WIN_MIN, WIN_H * h))))
                    cx, cy = (lo[0] + hi[0]) / 2 + rng.uniform(-WIN_SHIFT, WIN_SHIFT) * side, (lo[1] + hi[1]) / 2 + rng.uniform(-WIN_SHIFT, WIN_SHIFT) * side
                    X0 = int(np.clip(round(cx - side / 2), 0, 1920 - side)); Y0 = int(np.clip(round(cy - side / 2), 0, 1080 - side))
                    X1, Y1 = X0 + side, Y0 + side
                crop = img[Y0:Y1, X0:X1]; H, W = crop.shape[:2]
                cv2.imwrite(str(OUT / var / s / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                kp = []; vis_pts = []
                for n in raws:
                    px, py = x["P"][n][0] - X0, x["P"][n][1] - Y0
                    if n in x["unsure"] or (n in ARM_JOINTS and ARM_DOUBT[0] <= x["o"] <= ARM_DOUBT[1]):
                        kp += [0, 0, 0]       # not labelled (unsure or left/right in doubt): NOT occluded
                    elif 0 <= px < W and 0 <= py < H:
                        kp += [round(float(px), 2), round(float(py), 2), 2 if x["S"][n] == "seen" else 1]; vis_pts.append((px, py))
                    else:
                        kp += [0, 0, 0]
                vp = np.array(vis_pts); blo, bhi = vp.min(0), vp.max(0); bw, bh = bhi - blo
                bx0, by0 = max(0, blo[0] - BOX_PAD * bw), max(0, blo[1] - BOX_PAD * bh)
                bx1, by1 = min(W, bhi[0] + BOX_PAD * bw), min(H, bhi[1] + BOX_PAD * bh)
                c = coco[var][s]; iid = len(c["images"]) + 1
                c["images"].append({"id": iid, "file_name": name, "width": W, "height": H, "view": view, "offset": x["o"], "real_offset": round(x["r"], 2),
                    "player_height_px": round(x["hpx"], 1), "max_joint_uncertainty_px": round(max(x["pu"].values()), 1), "n_unsure": len(x["unsure"])})
                c["annotations"].append({"id": iid, "image_id": iid, "category_id": 1, "keypoints": kp,
                    "num_keypoints": sum(1 for i in range(2, 48, 3) if kp[i] > 0), "bbox": [round(float(bx0), 2), round(float(by0), 2), round(float(bx1 - bx0), 2), round(float(by1 - by0), 2)],
                    "area": round(float((bx1 - bx0) * (by1 - by0)), 1), "iscrowd": 0})
    for var in VARIANTS:
        for s in ("train", "valid"):
            (OUT / var / s / "_annotations.coco.json").write_text(json.dumps(coco[var][s]))
        make_check(coco[var], OUT / var)
    (OUT / "views.json").write_text(json.dumps(per_view, indent=1))
    checks = run_checks(frames)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1))
    make_review(coco["tight"], cands)
    (OUT / "build_summary.json").write_text(json.dumps({"kept_candidates": stats, "blocks": blocks, "gap": GAP,
        "counts": {v: {s: len(n) for s, n in d.items()} for v, d in per_view.items()}, "filters": filt, "unsure_joints_unlabelled": n_unl,
        "filter_settings": dict(sd_max_m=SD_MAX_M, sd_max_frac=SD_MAX_FRAC, max_unsure=MAX_UNSURE, min_height_px=MIN_HEIGHT_PX, kneel_from=KNEEL_FROM, arm_doubt=ARM_DOUBT), "names": names, "variants": VARIANTS,
        "left_right_pairs": [[names.index(f"left_{p}"), names.index(f"right_{p}")] for p in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toe")]}, indent=1))
    for v, d in per_view.items(): print(v, {s: len(n) for s, n in d.items()}, "unsure joints unlabelled:", n_unl.get(v, 0))
    print("filters:", json.dumps(filt))


def run_checks(frames):
    """Alarms on the 3D data (scene/kick.json); they filter nothing."""
    offs = sorted(frames); fps = 60.0
    X = {o: {n: np.array(frames[o][n]["xyz"]) for n in RAW if frames[o].get(n)} for o in offs}
    SD = {o: {n: frames[o][n]["sd"] for n in RAW if frames[o].get(n)} for o in offs}
    unit = lambda v: v / max(np.linalg.norm(v), 1e-9)
    out = {}
    # (a) anatomical side: sign of (left_hip - right_hip) . (up x forward) must be positive. left = trail_hip, right = kick_hip.
    fails = []; tested = 0
    for o in offs:
        x = X[o]
        if len(x) < 16 or x["kick_ank"][2] >= 0.35 or x["trail_ank"][2] >= 0.35: continue
        tested += 1
        up = unit(x["neck"] - (x["kick_hip"] + x["trail_hip"]) / 2)
        fw = (x["kick_toe"] - x["kick_ank"]) + (x["trail_toe"] - x["trail_ank"]); fw = unit(fw - (fw @ up) * up)
        if (x["trail_hip"] - x["kick_hip"]) @ np.cross(up, fw) <= 0: fails.append(o)
    out["a_side"] = dict(frames_tested=tested, failures=len(fails), offsets=fails)
    # (b) hinge angle of knee/elbow about the hip/shoulder axis (left = left minus right); knee hyperextension = shin forward of thigh, elbow = forearm backward of upper arm
    def hinge(t, s, h):
        return float(np.degrees(np.arctan2(np.cross(t, s) @ h, t @ s)))
    kn, el = {}, {}
    for o in offs:
        x = X[o]
        if len(x) < 16: continue
        hh = unit(x["trail_hip"] - x["kick_hip"]); sh = unit(x["reach_sho"] - x["other_sho"])
        for leg in ("kick", "trail"):
            a = hinge(x[f"{leg}_knee"] - x[f"{leg}_hip"], x[f"{leg}_ank"] - x[f"{leg}_knee"], hh)
            if a < -10: kn.setdefault(leg, []).append(o)
        for arm in ("reach", "other"):
            a = hinge(x[f"{arm}_elb"] - x[f"{arm}_sho"], x[f"{arm}_wri"] - x[f"{arm}_elb"], sh)
            if a > 10: el.setdefault(arm, []).append(o)
    out["b_knee_hyperextension"] = {k: dict(count=len(v), offsets=v) for k, v in kn.items()}
    out["b_elbow_hyperextension"] = {k: dict(count=len(v), offsets=v) for k, v in el.items()}
    # (c) left and right ankle (or wrist) closer than 0.25 m while either accelerates above that joint pair's 95th percentile
    def acc(n):
        a = {}
        for i in range(1, len(offs) - 1):
            o0, o1, o2 = offs[i - 1], offs[i], offs[i + 1]
            if n in X[o0] and n in X[o1] and n in X[o2]: a[o1] = float(np.linalg.norm(X[o2][n] - 2 * X[o1][n] + X[o0][n]) * fps ** 2)
        return a
    for key, (l, r) in dict(c_ankles=("trail_ank", "kick_ank"), c_wrists=("reach_wri", "other_wri")).items():
        al, ar = acc(l), acc(r); p95 = float(np.percentile(list(al.values()) + list(ar.values()), 95)); hit = []
        for o in al:
            if o in ar and np.linalg.norm(X[o][l] - X[o][r]) < 0.25 and max(al[o], ar[o]) > p95: hit.append(o)
        out[key] = dict(p95_accel_m_s2=round(p95, 1), count=len(hit), offsets=hit)
    # (d) uncertainty of a foot joint (ankle, toe) more than doubles compared with the lowest value in the previous 10 frames
    hit = {}
    for n in ("kick_ank", "trail_ank", "kick_toe", "trail_toe"):
        for i in range(1, len(offs)):
            prev = [SD[offs[j]][n] for j in range(max(0, i - 10), i) if n in SD[offs[j]]]
            if prev and n in SD[offs[i]] and SD[offs[i]][n] > 2 * min(prev): hit.setdefault(n, []).append(offs[i])
    out["d_foot_uncertainty_doubling"] = {n: dict(count=len(v), offsets=v) for n, v in hit.items()}
    # table
    print("\nchecks (alarms only):")
    rows = [("a side test fails", out["a_side"]["failures"], out["a_side"]["offsets"], f"of {tested} frames")]
    for k, d in out["b_knee_hyperextension"].items(): rows.append((f"b knee hyperext. {k}", d["count"], d["offsets"], ""))
    for k, d in out["b_elbow_hyperextension"].items(): rows.append((f"b elbow hyperext. {k}", d["count"], d["offsets"], ""))
    for k in ("c_ankles", "c_wrists"): rows.append((f"{k[2:]} close + fast", out[k]["count"], out[k]["offsets"], ""))
    for n, d in out["d_foot_uncertainty_doubling"].items(): rows.append((f"d sd doubles {n}", d["count"], d["offsets"], ""))
    for name, c, offs_, extra in rows:
        txt = ",".join(map(str, offs_)) if len(offs_) <= 14 else ",".join(map(str, offs_[:14])) + ",..."
        print(f"  {name:28s} {c:4d}  {extra} {txt}")
    return out


def make_review(coco, cands):
    """40 stratified pictures from the tight variant -> review_sample.json + review_sample.jpg"""
    rng = np.random.default_rng(SEED + 7)
    items = [dict(split=s, im=im, a=a) for s in coco for im, a in zip(coco[s]["images"], coco[s]["annotations"])]
    chosen = []; used = set()
    def pick(pool, n, reason):
        pool = [t for t in pool if t["im"]["file_name"] not in used]
        for _ in range(n):
            if not pool: break
            vc = {}; sc = {"train": 0, "valid": 0}
            for c in chosen: vc[c["im"]["view"]] = vc.get(c["im"]["view"], 0) + 1; sc[c["split"]] += 1
            key = lambda t: (vc.get(t["im"]["view"], 0) - (2 if t["split"] == "valid" and sc["valid"] < 10 else 0), rng.random())
            t = min(pool, key=key); pool.remove(t); used.add(t["im"]["file_name"]); chosen.append(dict(t, reason=reason))
    o = lambda t: t["im"]["offset"]
    pick([t for t in items if -80 <= o(t) <= -56], 8, "foot crossover (-80..-56)")
    pick([t for t in items if -20 <= o(t) <= 4], 8, "jump and contact (-20..+4)")
    pick([t for t in items if 5 <= o(t) <= 40], 6, "fall (+5..+40)")
    top = sorted((t for t in items if t["im"]["file_name"] not in used), key=lambda t: -t["im"]["max_joint_uncertainty_px"])[:6]
    for t in top: used.add(t["im"]["file_name"]); chosen.append(dict(t, reason="highest max joint uncertainty px"))
    pick([t for t in items if ARM_DOUBT[0] - 6 <= o(t) <= ARM_DOUBT[1] + 4 and -45 <= o(t) <= -30], 4, "arm-doubt neighbours (-45..-30)")
    pick(items, 8, "random from the rest")
    (OUT / "review_sample.json").write_text(json.dumps([dict(file=t["im"]["file_name"], split=t["split"], view=t["im"]["view"], offset=o(t), reason=t["reason"],
        max_joint_uncertainty_px=t["im"]["max_joint_uncertainty_px"], n_unsure=t["im"]["n_unsure"]) for t in chosen], indent=1))
    names = coco["train"]["categories"][0]["keypoints"]; sk = coco["train"]["categories"][0]["skeleton"]
    C, COLS = 300, 6; cells = []
    for t in chosen:
        img = cv2.imread(str(OUT / "tight" / t["split"] / t["im"]["file_name"]))
        sc = (C - 4) / max(img.shape[:2]); img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        kp = np.array(t["a"]["keypoints"]).reshape(-1, 3)
        pt = lambda i: (int(kp[i, 0] * sc), int(kp[i, 1] * sc))
        col = lambda n: (0, 255, 255) if n in ("head", "neck") else ((0, 0, 255) if n.startswith("left") else (255, 80, 0))   # BGR: left red, right blue
        for i, j in sk:
            if kp[i - 1, 2] > 0 and kp[j - 1, 2] > 0:
                n = names[i - 1] if names[i - 1] == names[j - 1] else names[j - 1]
                cv2.line(img, pt(i - 1), pt(j - 1), col(names[j - 1] if names[i - 1] in ("head", "neck") else names[i - 1]), 1, cv2.LINE_AA)
        for i, n in enumerate(names):
            if kp[i, 2] > 0: cv2.circle(img, pt(i), 3, col(n), -1, cv2.LINE_AA)
        cell = np.zeros((C, C, 3), np.uint8); cell[:img.shape[0], :img.shape[1]] = img
        cv2.putText(cell, f"{t['im']['view']} {t['im']['offset']:+d} {t['split'][0]} u{t['im']['n_unsure']}", (4, C - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        cells.append(cell)
    while len(cells) % COLS: cells.append(np.zeros((C, C, 3), np.uint8))
    cv2.imwrite(str(OUT / "review_sample.jpg"), np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"review sample: {len(chosen)} pictures")


def SKEL(names):
    L = lambda p: f"left_{p}"; R = lambda p: f"right_{p}"
    b = [("head", "neck"), ("neck", L("shoulder")), ("neck", R("shoulder")), (L("shoulder"), L("hip")), (R("shoulder"), R("hip")), (L("hip"), R("hip"))]
    for s in (L, R):
        b += [(s("shoulder"), s("elbow")), (s("elbow"), s("wrist")), (s("hip"), s("knee")), (s("knee"), s("ankle")), (s("ankle"), s("toe"))]
    return b


def make_check(coco, vdir):
    rng = np.random.default_rng(3)
    items = [(s, im, a) for s in coco for im, a in zip(coco[s]["images"], coco[s]["annotations"])]
    views = sorted({i[1]["view"] for i in items})
    # spread: sort by (view, offset), pick evenly while guaranteeing valid ones
    items.sort(key=lambda t: (t[1]["view"], t[1]["offset"]))
    valid = [t for t in items if t[0] == "valid"]; train = [t for t in items if t[0] == "train"]
    pick = [train[int(i)] for i in np.linspace(0, len(train) - 1, 16)] + [valid[int(i)] for i in np.linspace(0, len(valid) - 1, 8)]
    names = coco["train"]["categories"][0]["keypoints"]; sk = coco["train"]["categories"][0]["skeleton"]
    C = 300; cells = []
    for s, im, a in pick:
        img = cv2.imread(str(vdir / s / im["file_name"]))
        sc = (C - 4) / max(img.shape[:2]); img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        kp = np.array(a["keypoints"]).reshape(-1, 3)
        def pt(i): return (int(kp[i, 0] * sc), int(kp[i, 1] * sc))
        for i, j in sk:
            if kp[i - 1, 2] > 0 and kp[j - 1, 2] > 0:
                cv2.line(img, pt(i - 1), pt(j - 1), (255, 255, 255), 1, cv2.LINE_AA)
        for i, n in enumerate(names):
            if kp[i, 2] == 0: continue
            col = (0, 255, 255) if n.startswith("head") or n == "neck" else ((255, 120, 0) if n.startswith("left") else (0, 0, 255))
            cv2.circle(img, pt(i), 3, col, -1 if kp[i, 2] == 2 else 1, cv2.LINE_AA)
        cell = np.zeros((C, C, 3), np.uint8); cell[:img.shape[0], :img.shape[1]] = img
        cv2.putText(cell, f"{im['view']} {im['offset']:+d} {s[0]}", (4, C - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        cells.append(cell)
    rows = [np.hstack(cells[i:i + 6]) for i in range(0, 24, 6)]
    cv2.imwrite(str(vdir / "check.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
