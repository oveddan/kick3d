"""Which fitted-body joints could be training labels today, and why the others cannot.  Read only outside training/.

    PYTHONDONTWRITEBYTECODE=1 uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python training/inventory.py

Re-runs the two adopted fits in memory (their folders are not touched), draws the body into every picture and applies
the rules in recipe.md. Writes training/exclusions.csv (one line per excluded picture-joint, all its reasons joined by ";")
and training/counts.json.
The thresholds are choices, not validated values. No network, no images written.
"""
import collections, csv, json, os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_k, "2")
sys.dont_write_bytecode = True
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pipeline/ronaldo/auto")); sys.path.insert(1, str(ROOT / "experiments/body/baseline/sam3d"))
import tri_fit as TF            # noqa: E402
import fit_kick as FK           # noqa: E402
import common as C              # noqa: E402

NAMES = C.OURS
FEET = {"left_ankle", "right_ankle", "left_toe", "right_toe"}
OFF_OUTLINE = 0.03              # label further than this (x his pixel height) outside his own outline
FAST = 3.0                      # foot label crosses more than this many of his heights per second of real time (about 5.5 m/s)
TOE_PUSH = 0.15                 # label the boot tip: toe moved this much of ankle->toe further out, in 3D (recipe.md section 1)
NEAR_S = 0.0201                 # "same moment" across Ronaldo's shots
SLOW = ("side_slow", "pitch_level")


def boot_tip(X):
    """Fitted 3D joints (..., 16, 3) with each toe pushed from the big toe to the tip of the boot.  The fit is not changed."""
    X = X.copy()
    for side in ("left", "right"):
        a, t = NAMES.index(f"{side}_ankle"), NAMES.index(f"{side}_toe")
        X[..., t, :] += TOE_PUSH * (X[..., t, :] - X[..., a, :])
    return X


def outside_px(mask_file, uv_crop):
    """Distance of each point outside the outline, in crop pixels (0 inside). nan if there is no outline."""
    m = cv2.imread(str(mask_file), 0)
    if m is None or not (m > 127).any(): return np.full(len(uv_crop), np.nan)
    d = cv2.distanceTransform((m <= 127).astype(np.uint8), cv2.DIST_L2, 5); h, w = d.shape
    out = []
    for x, y in uv_crop:
        cx, cy = int(np.clip(round(float(x)), 0, w - 1)), int(np.clip(round(float(y)), 0, h - 1))
        off = float(np.hypot(x - cx, y - cy))      # up to 0.71 by rounding alone; more only if the point is beyond the mask image
        out.append(0.0 if d[cy, cx] == 0 and off < 0.75 else float(d[cy, cx]) + off)
    return np.array(out)


def other_players(e, root, shape, scale):
    """Outlines of everyone else in a Ronaldo picture, in the pixels of his own mask (crop x zoom; polygons are in frame pixels)."""
    s = json.loads((root / "seg" / f"{e['id']}.json").read_text()); x0, y0 = e["crop"][:2]; rx, ry = s["region"][:2]
    own = cv2.imread(str(root / "crops" / f"{e['id']}_mask.png"), 0) > 127; inst = []
    for q in s["instances"]:
        z = np.zeros(shape, np.uint8); cv2.fillPoly(z, [np.round((np.array(g, float) + [rx - x0, ry - y0]) * scale).astype(np.int32) for g in q["polygons"] if len(g) > 2], 1); inst.append(z > 0)
    mine = max(range(len(inst)), key=lambda i: (inst[i] & own).sum()) if inst else -1
    z = np.zeros(shape, bool)
    for i, m in enumerate(inst):
        if i != mine: z |= m
    return z


def decide(joint, in_picture, kept_here, others, off, fast, realtime, slow_support):
    """-> every reason the joint is left out (empty: label it). others = OTHER shots/views that keep this joint at this moment.
    off = distance outside the outline / his height (0 inside, or on another player); nan if there is no outline."""
    foot = joint in FEET; why = []
    if not in_picture: why.append("outside_picture")
    if others < 2 and not kept_here: why.append("depth_unobserved")
    if foot and not kept_here: why.append("fit_overrides_this_view")
    if foot and others < 1: why.append("foot_no_second_shot")
    if foot and np.isnan(off): why.append("no_outline")
    if foot and off > OFF_OUTLINE: why.append("off_outline")
    if foot and fast and realtime: why.append("blurred_pending_39" if slow_support else "blurred_no_sharp_view")
    return why


def ronaldo(rows, pics):
    P, _ = TF.load(); use = [i for i, p in enumerate(P) if p["usable"]]
    F = TF.Fit(P, use).run(*TF.start(P, use), verbose="ronaldo")
    test = {int(f) for f in json.loads((ROOT / "training/dataset/ronaldo_test/marks_frame.json").read_text())["frames"]}
    pos = {i: k for k, i in enumerate(use)}
    t = np.array([p["t"] for p in F.P]); S = F.S
    uv = F.cam.proj(boot_tip(F.at(t)))[0]
    step = np.array([TF.RATE[TF.SHOTS[s]] / 25 for s in S])
    # one video frame later, same camera: image motion of the body alone
    nxt = F.cam.proj(boot_tip(F.at(t + step)))[0]; prv = F.cam.proj(boot_tip(F.at(t - step)))[0]
    speed = np.maximum(np.linalg.norm(nxt - uv, axis=-1), np.linalg.norm(uv - prv, axis=-1)) / F.H[:, None] * 25        # heights per second (25 fps)
    for i, p in enumerate(P):
        e = p["e"]; shot = TF.SHOTS[p["s"]]; pic = dict(clip="ronaldo", shot=shot, id=e["id"], frame=e["frame"], verdict=p["verdict"])
        pics.append(pic)
        drop = [r for r, hit in (("test_set_frame", e["frame"] in test), ("camera_fail", i not in pos)) if hit]
        if drop: pic["drop"] = ";".join(drop)
        if i not in pos: continue
        k = pos[i]; x0, y0 = e["crop"][:2]; scale = e.get("zoom", 1.0) or 1.0
        out = outside_px(TF.root(shot) / "crops" / f"{e['id']}_mask.png", (uv[k] - [x0, y0]) * scale) / scale / F.H[k]
        near = np.abs(t - t[k]) <= NEAR_S
        own = cv2.imread(str(TF.root(shot) / "crops" / f"{e['id']}_mask.png"), 0)
        oth = np.zeros((0, 0), bool) if own is None else other_players(e, TF.root(shot), own.shape, scale)
        for j, n in enumerate(NAMES):
            shots = set(S[near & F.on[:, j]].tolist())
            cx, cy = np.round((uv[k, j] - [x0, y0]) * scale).astype(int)
            hidden = bool(out[j] > 0 and 0 <= cy < oth.shape[0] and 0 <= cx < oth.shape[1] and oth[cy, cx])      # off his outline, on someone else's
            why = decide(n, bool(((uv[k, j] >= 0) & (uv[k, j] <= [1920, 1080])).all()), bool(F.on[k, j]), len(shots - {int(S[k])}),
                         0.0 if hidden else out[j], speed[k, j] > FAST, shot not in SLOW,
                         any(TF.SHOTS[s] in SLOW for s in shots))
            rows.append(dict(pic, joint=n, x=round(float(uv[k, j, 0]), 1), y=round(float(uv[k, j, 1]), 1), reasons=why, occluded=hidden, override=not bool(F.on[k, j])))


def pulisic(rows, pics):
    D = FK.load(); R = FK.fit(D, verbose=True); X, on = R["X"], R["on"]
    X = boot_tip(X)
    uv = R["fit"].proj(X)[0]; offs = D["offs"]; H = D["H"]
    for i, o in enumerate(offs):
        for v, view in enumerate(FK.VIEWS):
            e = D["ents"][view, o]; pic = dict(clip="pulisic", shot=view, id=e["id"], frame=e["frame"], verdict=e["verdict"])
            pics.append(pic)
            x0, y0 = e["crop"][:2]; scale = e.get("zoom", 1.0) or 1.0
            out = outside_px(ROOT / "experiments/body/baseline/sam3d/out_kick/crops" / f"{e['id']}_mask.png", (uv[i, v] - [x0, y0]) * scale) / scale / H[i, v]
            # moments are 2 video frames apart: half the step is one video frame
            nb = [k for k in (i - 1, i + 1) if 0 <= k < len(offs)]
            for j, n in enumerate(NAMES):
                sp = max(float(np.linalg.norm(uv[k, v, j] - uv[i, v, j])) for k in nb) / 2 / H[i, v] * 60
                why = decide(n, bool(((uv[i, v, j] >= 0) & (uv[i, v, j] <= [1920, 1080])).all()), bool(on[i, v, j]),
                             int(on[i, :, j].sum() - on[i, v, j]), out[j], sp > FAST, True, False)
                # named in issue #40: no weighting recovers these, and agreement between views cannot detect the toe at -2
                if o in (-4, -2) and n in ("right_ankle", "right_toe"): why.append("known_wrong_or_no_depth")
                rows.append(dict(pic, joint=n, x=round(float(uv[i, v, j, 0]), 1), y=round(float(uv[i, v, j, 1]), 1), reasons=why, occluded=False, override=not bool(on[i, v, j])))


def main():
    rows, pics = [], []
    ronaldo(rows, pics); pulisic(rows, pics)
    dropped = {(p["clip"], p["id"]) for p in pics if p.get("drop")}
    live = [r for r in rows if (r["clip"], r["id"]) not in dropped]
    with open(HERE / "exclusions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["clip", "shot", "picture", "video_frame", "joint", "reason"])
        for p in pics:
            if p.get("drop"): w.writerow([p["clip"], p["shot"], p["id"], p["frame"], "*", p["drop"]])
        for r in live:
            if r["reasons"]: w.writerow([r["clip"], r["shot"], r["id"], r["frame"], r["joint"], ";".join(r["reasons"])])
    out = {"thresholds": {"off_outline": OFF_OUTLINE, "fast": FAST, "toe_push": TOE_PUSH},
           "note": "a joint can have several reasons, so reason counts add to more than joints_left_out; only_reason counts joints with just that one"}
    for clip in ("pulisic", "ronaldo"):
        ps = [p for p in pics if p["clip"] == clip]; rs = [r for r in live if r["clip"] == clip]
        bad = collections.Counter(r["id"] for r in rs if r["reasons"])
        ids = {r["id"] for r in rs}
        shots = {}
        for s in dict.fromkeys(p["shot"] for p in ps):
            q = [r for r in rs if r["shot"] == s]
            shots[s] = dict(pictures=sum(p["shot"] == s for p in ps), usable=len({r["id"] for r in q}),
                            joints_labelled=sum(not r["reasons"] for r in q), joints_left_out=sum(bool(r["reasons"]) for r in q),
                            feet_labelled=sum(not r["reasons"] and r["joint"] in FEET for r in q), feet_total=sum(r["joint"] in FEET for r in q))
        out[clip] = dict(pictures=len(ps), dropped=dict(collections.Counter(p["drop"] for p in ps if p.get("drop"))), usable_pictures=len(ids),
                         joints_labelled=sum(not r["reasons"] for r in rs), joints_left_out=sum(bool(r["reasons"]) for r in rs),
                         reasons=dict(collections.Counter(w for r in rs for w in r["reasons"])),
                         only_reason=dict(collections.Counter(r["reasons"][0] for r in rs if len(r["reasons"]) == 1)),
                         reasons_by_group={g: dict(collections.Counter(w for r in rs if (r["joint"] in FEET) == (g == "feet") for w in r["reasons"])) for g in ("feet", "body")},
                         labelled_hidden_behind_player=sum(not r["reasons"] and r["occluded"] for r in rs),
                         labelled_where_fit_overrides_model=sum(not r["reasons"] and r["override"] for r in rs),
                         by_joint={n: sum(not r["reasons"] and r["joint"] == n for r in rs) for n in NAMES},
                         pictures_with_left_out={str(k): sum(bad[i] == k for i in ids) for k in range(17) if any(bad[i] == k for i in ids)},
                         shots=shots)
    (HERE / "counts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
