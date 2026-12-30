"""Outline check (issue #12): score candidate bodies against the player's SAM 3 outline.

  uv run -q --with matplotlib --with scipy --with opencv-python-headless python experiments/checks/outline/outline_check.py

Reads (never writes) experiments/body/baseline/sam3d/{out_kick,tri_kick,fit_kick}, scene/kick.json, experiments/ball/ball_track/cameras.json. Writes results.json, summary.md,
sheet.jpg beside this file. No network.

NOT fully independent: the outline was sent to SAM 3D Body as mask_url (all 93 calls), so the automatic bodies (mesh, 2D, triangulated,
fitted) were told this shape. Which SAM 3 instance is "him" was chosen with a point at the hand body's projected hip.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SAM = ROOT / "experiments/body/baseline/sam3d"
sys.dont_write_bytecode = True   # leave nothing behind in experiments/body/baseline/
sys.path.insert(0, str(SAM))
import common as C  # noqa: E402
import compare as K  # noqa: E402

OUT = SAM / "out_kick"
DILATE = 2                  # px; the mask is grown by this before "inside" tests
REACH = 3                   # px; coverage counts outline pixels this close to the drawn figure
FLAG_INSIDE = 0.5           # a limb with less than this share of its centre line inside is flagged
N_SAMPLE = 41               # points along each bone
BLOCK = 5                   # bootstrap: blocks of this many consecutive moments (all cameras of a moment stay together)
MIN_BLOCKS = 5              # with fewer blocks than this no interval is given

# capsule radii in metres, typical adult male limb girths / 2pi (rounded). Same for every skeleton body. Not tuned.
RADIUS = {"upper_arm": 0.050, "forearm": 0.040, "hand": 0.040, "thigh": 0.085, "shank": 0.058, "foot": 0.048,
          "torso": 0.125, "neck": 0.060, "head": 0.100}
HAND_LEN = 0.10             # skeleton bodies have no hands: the forearm is carried on this far (drawing only, not scored)

# scored segments: name -> (group, joint a, joint b, end joint). "mid_hip" is computed.
SEGMENTS = {}
for s in ("left", "right"):
    SEGMENTS[f"{s}_upper_arm"] = ("upper_arm", f"{s}_shoulder", f"{s}_elbow", f"{s}_elbow")
    SEGMENTS[f"{s}_forearm"] = ("forearm", f"{s}_elbow", f"{s}_wrist", f"{s}_wrist")
    SEGMENTS[f"{s}_thigh"] = ("thigh", f"{s}_hip", f"{s}_knee", f"{s}_knee")
    SEGMENTS[f"{s}_shank"] = ("shank", f"{s}_knee", f"{s}_ankle", f"{s}_ankle")
    SEGMENTS[f"{s}_foot"] = ("foot", f"{s}_ankle", f"{s}_toe", f"{s}_toe")
SEGMENTS["torso"] = ("torso", "neck", "mid_hip", "mid_hip")
SEGMENTS["head"] = ("head", "neck", "head", "head")
GROUPS = ["upper_arm", "forearm", "thigh", "shank", "foot", "torso", "head"]
ROLL = {"arms": ["upper_arm", "forearm"], "legs": ["thigh", "shank"], "feet": ["foot"]}
BODIES = ["sam_2d", "hand", "tri", "fit"]
NAMES = {"sam_mesh": "SAM 3D Body mesh", "sam_2d": "SAM 3D Body 2D joints", "hand": "hand-marked", "tri": "triangulated", "fit": "fitted"}

# Judged by eye by the author of this check (all 93 overlays, the doubtful ones again larger). A judgement, not a measurement.
BAD_MASKS = {
    "live_-010": "one arm broken into fragments", "live_+018": "includes a patch of the defender's shirt",
    "live_-006": "blurred kicking boot and shin missing", "front_-008": "part of an arm missing", "front_-006": "blurred kicking boot and shin missing",
    "front_-004": "blurred kicking boot and shin missing", "front_-002": "blurred kicking boot and shin missing",
    "front_+020": "an arm missing", "front_+022": "an arm missing, boot in fragments", "front_+024": "an arm missing, boot in fragments",
    "front_+026": "blurred boot and arm missing", "front_+028": "blurred boot missing", "side_+000": "ball merged with the boot"}


def points(J2):
    d = {n: J2[i] for i, n in enumerate(C.OURS)}
    d["mid_hip"] = (d["left_hip"] + d["right_hip"]) / 2
    return d


def capsule(img, a, b, r):
    a = tuple(int(round(float(v) * 8)) for v in a); b = tuple(int(round(float(v) * 8)) for v in b)
    cv2.line(img, a, b, 255, max(1, int(round(2 * r))), cv2.LINE_8, 3)
    for p in (a, b):
        cv2.circle(img, p, int(round(r * 8)), 255, -1, cv2.LINE_8, 3)


def trunk_mask(P, pxm, shape):
    m = np.zeros(shape, np.uint8)
    quad = [P["left_shoulder"], P["right_shoulder"], P["right_hip"], P["left_hip"]]
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(np.array(quad)).astype(np.int32)), 255)
    capsule(m, P["neck"], P["mid_hip"], RADIUS["torso"] * pxm)
    for s in ("left", "right"):
        capsule(m, P[f"{s}_shoulder"], P[f"{s}_hip"], RADIUS["upper_arm"] * pxm)
    capsule(m, P["head"], P["head"], RADIUS["head"] * pxm)
    return m


def figure_mask(P, pxm, shape):
    m = trunk_mask(P, pxm, shape)
    capsule(m, P["neck"], P["head"], RADIUS["neck"] * pxm)
    for s in ("left", "right"):
        for part, a, b in (("upper_arm", "shoulder", "elbow"), ("forearm", "elbow", "wrist"), ("thigh", "hip", "knee"),
                           ("shank", "knee", "ankle"), ("foot", "ankle", "toe")):
            capsule(m, P[f"{s}_{a}"], P[f"{s}_{b}"], RADIUS[part] * pxm)
        v = P[f"{s}_wrist"] - P[f"{s}_elbow"]; n = np.linalg.norm(v)
        if n > 1e-6:
            capsule(m, P[f"{s}_wrist"], P[f"{s}_wrist"] + v / n * HAND_LEN * pxm, RADIUS["hand"] * pxm)
    return m


def sample(mask, pts):
    q = np.round(pts).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < mask.shape[1]) & (q[:, 1] < mask.shape[0])
    v = np.zeros(len(q), bool)
    v[ok] = mask[q[ok, 1], q[ok, 0]] > 0
    return v


def limb_scores(P, grown, dist, pxm):
    out = {}
    t = np.linspace(0, 1, N_SAMPLE)[:, None]
    H, W = dist.shape
    for name, (_, a, b, end) in SEGMENTS.items():
        line = P[a] * (1 - t) + P[b] * t
        e = P[end]
        x, y = (int(round(float(v))) for v in e)
        if 0 <= x < W and 0 <= y < H:
            d = float(dist[y, x])
        else:  # outside the crop: straight to the nearest outline pixel, not by way of the crop edge
            ys, xs = np.nonzero(grown)
            d = float(np.hypot(xs - e[0], ys - e[1]).min())
        out[name] = {"inside": round(float(sample(grown, line).mean()), 3), "end_px": round(d, 1), "end_cm": round(100 * d / pxm, 1)}
    return out


def iou(a, b):
    a, b = a > 0, b > 0
    u = (a | b).sum()
    return round(float((a & b).sum() / u), 3) if u else 0.0


def coverage(fig, mask):
    reach = cv2.dilate(fig, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * REACH + 1,) * 2))
    return round(float(((mask > 0) & (reach > 0)).sum() / (mask > 0).sum()), 3)


def read_ply(path):
    b = path.read_bytes()
    h = b.index(b"end_header\n") + 11
    head = b[:h].decode()
    nv = int(head.split("element vertex ")[1].split()[0]); nf = int(head.split("element face ")[1].split()[0])
    vt = np.dtype([("p", "<f4", 3), ("c", "u1", 4)]); ft = np.dtype([("n", "u1"), ("i", "<i4", 3)])
    v = np.frombuffer(b, vt, nv, h)["p"].astype(float)
    f = np.frombuffer(b, ft, nf, h + nv * vt.itemsize)
    assert (f["n"] == 3).all()
    return v, f["i"].copy()


def mesh_mask(path, focal, shape):
    """The exported vertices are already translated; turned 180 degrees about x they are in the model's camera frame."""
    v, f = read_ply(path)
    P = v * np.array([1, -1, -1])
    q = focal * P[:, :2] / P[:, 2:] + np.array([shape[1], shape[0]]) / 2
    tri = np.round(q[f] * 8).astype(np.int32)
    m = np.zeros(shape, np.uint8)
    for t in tri:
        cv2.fillConvexPoly(m, t, 255, cv2.LINE_8, 3)
    return m, q


def score_picture(e, ref, views, tri, fit):
    mask = cv2.imread(str(OUT / "crops" / f"{e['id']}_mask.png"), 0)
    assert mask.shape[::-1] == tuple(e["sent"]) and e["zoom"] == 1.0
    cam = views[e["view"]][str(e["offset"])]["camera"]
    x0, y0 = e["crop"][:2]; off = e["offset"]
    proj = lambda J: np.array([C.project(cam, J[n]) for n in C.OURS]) - [x0, y0]
    bodies = {"hand": proj(ref[off]), "tri": proj(tri[str(off)]["joints"]), "fit": proj(fit[str(off)]["joints"])}
    raw = json.loads((OUT / "raw" / f"{e['id']}.json").read_text())
    m, why = K.read_person(raw, bodies["hand"].mean(0), off)
    assert m is not None, why
    (k2,), _ = C.map_model(m["names"], [m["kp2"]])
    bodies["sam_2d"] = k2
    # one scale per picture for all bodies: pixels per metre at the hand body's hip
    pxm = cam["focal"] / C.cam_z(cam, C.hip_mid(ref[off]))
    grown = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE + 1,) * 2))
    dist = cv2.distanceTransform((grown == 0).astype(np.uint8), cv2.DIST_L2, 5)
    row = {"id": e["id"], "view": e["view"], "offset": off, "phase": C.phase(ref[off]), "px_per_m": round(float(pxm), 1),
           "bad_mask": BAD_MASKS.get(e["id"]), "bodies": {}}
    for b in BODIES:
        P = points(bodies[b]); fig = figure_mask(P, pxm, mask.shape)
        row["bodies"][b] = {"iou": iou(fig, mask), "coverage": coverage(fig, mask), "limbs": limb_scores(P, grown, dist, pxm)}
        # self-occlusion: share of each forearm's line that lies over this body's own trunk, head or thighs
        over = trunk_mask(P, pxm, mask.shape)
        for s in ("left", "right"):
            capsule(over, P[f"{s}_hip"], P[f"{s}_knee"], RADIUS["thigh"] * pxm)
        t = np.linspace(0, 1, N_SAMPLE)[:, None]
        row["bodies"][b]["forearm_over_body"] = {s: round(float(sample(over, P[f"{s}_elbow"] * (1 - t) + P[f"{s}_wrist"] * t).mean()), 3)
                                                 for s in ("left", "right")}
    mm, q = mesh_mask(OUT / "mesh" / f"{e['id']}_0.ply", m["f"], mask.shape)
    row["bodies"]["sam_mesh"] = {"iou": iou(mm, mask), "coverage": coverage(mm, mask)}
    # projection check: the model's own 3D keypoints, projected the same way, against its own 2D keypoints
    P3 = m["kp3"] + m["t"]
    r = m["f"] * P3[:, :2] / P3[:, 2:] + np.array(mask.shape[::-1]) / 2
    row["reproj_px"] = round(float(np.linalg.norm(r - m["kp2"], axis=1).max()), 3)  # the worst joint of this picture
    nose_to_mesh = np.linalg.norm(q[None] - k2[:, None], axis=2).min(1)
    row["joint_to_mesh_px"] = round(float(np.median(nose_to_mesh)), 2)
    return row, {"mask": mask, "grown": grown, "dist": dist, "bodies": bodies, "pxm": pxm, "mesh": mm}


def sensitivity(rows, keeps):
    """Move the hand body's wrist or ankle sideways (in the picture plane) by a known amount and see whether the limb's score notices."""
    out = {}
    for joint_kind, seg in (("wrist", "forearm"), ("ankle", "shank"), ("toe", "foot")):
        for cm in (10, 20, 40):
            drop, flag, n = 0, 0, 0
            for r in rows:
                k = keeps[r["id"]]
                for s in ("left", "right"):
                    base = r["bodies"]["hand"]["limbs"][f"{s}_{seg}"]["inside"]
                    for ang in np.arange(8) * np.pi / 4:
                        J = k["bodies"]["hand"].copy()
                        J[C.IDX[f"{s}_{joint_kind}"]] += cm / 100 * k["pxm"] * np.array([np.cos(ang), np.sin(ang)])
                        v = limb_scores(points(J), k["grown"], k["dist"], k["pxm"])[f"{s}_{seg}"]["inside"]
                        n += 1; drop += v <= base - 0.25; flag += v < FLAG_INSIDE <= base
            out[f"{joint_kind}_{cm}cm"] = {"n": n, "score_drops_0.25": round(drop / n, 3), "newly_flagged": round(flag / n, 3)}
    return out


def group_value(row, body, segs, key):
    L = row["bodies"][body]["limbs"]
    return float(np.mean([L[n][key] for n, s in SEGMENTS.items() if s[0] in segs]))


def block_boot(rows, diffs, n=4000, seed=0):
    offs = sorted({r["offset"] for r in rows})
    by = {o: [d for r, d in zip(rows, diffs) if r["offset"] == o] for o in offs}
    blocks = [sum((by[o] for o in offs[i:i + BLOCK]), []) for i in range(0, len(offs), BLOCK)]
    if len(blocks) < MIN_BLOCKS:
        return None
    rng = np.random.default_rng(seed)
    sums = np.array([sum(b) for b in blocks]); cnt = np.array([len(b) for b in blocks])
    idx = rng.integers(0, len(blocks), (n, len(blocks)))
    means = sums[idx].sum(1) / cnt[idx].sum(1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def paired(rows, a, b):
    """b against a. inside: positive = b more inside. end_cm: positive = b's end joints further outside."""
    out = {}
    for g, segs in list(ROLL.items()) + [(g, [g]) for g in GROUPS]:
        d = {"n_pictures": len(rows)}
        for key in ("inside", "end_cm"):
            va = [group_value(r, a, segs, key) for r in rows]; vb = [group_value(r, b, segs, key) for r in rows]
            diff = [y - x for x, y in zip(va, vb)]
            tie = 0.02 if key == "inside" else 0.5
            better = sum((x > tie) if key == "inside" else (x < -tie) for x in diff)
            worse = sum((x < -tie) if key == "inside" else (x > tie) for x in diff)
            d[key] = {f"{a}_mean": round(float(np.mean(va)), 3), f"{b}_mean": round(float(np.mean(vb)), 3),
                      "diff_mean": round(float(np.mean(diff)), 4), "ci95": block_boot(rows, diff),
                      f"{b}_better": better, f"{a}_better": worse, "tie": len(rows) - better - worse}
        out[g] = d
    return out


def table(rows):
    out = {}
    for body in BODIES + ["sam_mesh"]:
        d = {}
        for view in ("all", "live", "side", "front"):
            for ph in ("all", "upright", "airborne_inverted", "ground"):
                rs = [r for r in rows if view in ("all", r["view"]) and ph in ("all", r["phase"])]
                if not rs:
                    continue
                c = {"n": len(rs), "iou": round(float(np.median([r["bodies"][body]["iou"] for r in rs])), 3),
                     "coverage": round(float(np.median([r["bodies"][body]["coverage"] for r in rs])), 3)}
                if body != "sam_mesh":
                    for g in GROUPS:
                        L = [r["bodies"][body]["limbs"][n] for r in rs for n, s in SEGMENTS.items() if s[0] == g]
                        c[g] = {"n": len(L), "inside": round(float(np.mean([x["inside"] for x in L])), 3),
                                "end_cm": round(float(np.mean([x["end_cm"] for x in L])), 2),
                                "flagged": sum(x["inside"] < FLAG_INSIDE for x in L)}
                d[f"{view}/{ph}"] = c
        out[body] = d
    return out


def sheet(rows, keeps, path):
    pick = ["live_-026", "front_-026", "side_-026", "live_-006", "front_-004", "side_-004", "live_-004", "front_-002", "live_-002",
            "live_+020", "front_+020", "side_+014"]
    by = {r["id"]: r for r in rows}
    H = 560; tiles = []
    green, blue = (60, 255, 60), (255, 140, 30)
    for i in pick:
        r = by[i]; k = keeps[i]
        im = cv2.imread(str(OUT / "crops" / f"{i}.jpg"))
        allq = np.vstack([np.argwhere(k["mask"] > 0)[:, ::-1], k["bodies"]["hand"], k["bodies"]["fit"]])
        lo, hi = allq.min(0), allq.max(0); c = (lo + hi) / 2; half = int(max(hi - lo) / 2 + 8)
        pad = 500
        big = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        x0, y0 = (np.round(c).astype(int) - half + pad)
        s = H / (2 * half)
        a = cv2.resize(big[y0:y0 + 2 * half, x0:x0 + 2 * half], (H, H), interpolation=cv2.INTER_CUBIC)
        tr = lambda q: tuple(int(v) for v in np.round((np.asarray(q) + pad - [x0, y0]) * s))
        cs, _ = cv2.findContours(k["mask"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cn in cs:
            cv2.polylines(a, [np.array([tr(p[0] + 0.0) for p in cn])], True, (0, 255, 255), 1, cv2.LINE_AA)
        for body, col in (("hand", green), ("fit", blue)):
            J = k["bodies"][body]
            for u, v in C.SKEL:
                cv2.line(a, tr(J[C.IDX[u]]), tr(J[C.IDX[v]]), col, 2, cv2.LINE_AA)
            for n in ("left_wrist", "right_wrist", "right_toe", "right_ankle"):
                cv2.circle(a, tr(J[C.IDX[n]]), 5 if n.startswith("right") else 3, col, -1, cv2.LINE_AA)
        panel = np.zeros((172, H, 3), np.uint8)
        text = lambda t, x, y, col=(230, 230, 230): cv2.putText(panel, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)
        text(f"{i}  ({r['phase'].replace('_', ' ')})" + (f"  MASK DOUBTFUL: {r['bad_mask']}" if r["bad_mask"] else ""), 6, 16,
             (80, 180, 255) if r["bad_mask"] else (255, 255, 255))
        text("share of bone inside outline (end joint cm outside)", 6, 34)
        text("limb", 6, 52); text("hand L", 100, 52, green); text("fit L", 210, 52, blue); text("hand R", 320, 52, green); text("fit R", 430, 52, blue)
        for n, g in enumerate(["upper_arm", "forearm", "thigh", "shank", "foot"]):
            y = 70 + 18 * n; text(g.replace("_", " "), 6, y)
            for x, body, side in ((100, "hand", "left"), (210, "fit", "left"), (320, "hand", "right"), (430, "fit", "right")):
                v = r["bodies"][body]["limbs"][f"{side}_{g}"]
                text(f"{v['inside']:.2f} ({v['end_cm']:.0f})", x, y, (60, 60, 255) if v["inside"] < FLAG_INSIDE else (230, 230, 230))
        text(f"IoU hand {r['bodies']['hand']['iou']:.2f}  fit {r['bodies']['fit']['iou']:.2f}  SAM mesh {r['bodies']['sam_mesh']['iou']:.2f}", 6, 166)
        tiles.append(np.vstack([a, panel]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def write_md(path, S):
    f = lambda v: f"{v:+.3f}"
    ci = lambda c, g="+.3f": f"[{c[0]:{g}}, {c[1]:{g}}]" if c else "[too few]"
    px = [r["px_per_m"] for r in S["frames"]]
    grow_cm = [100 * DILATE / v for v in (float(np.median(px)), max(px), min(px))]
    L = ["# Outline check: bodies against the player's SAM 3 outline", "",
         "93 pictures (31 moments x live, side, front). Regenerate: `uv run -q --with matplotlib --with scipy --with opencv-python-headless python experiments/checks/outline/outline_check.py`.", "",
         "## Read this first", "",
         "- **The outline is not independent of the automatic body.** All 93 SAM 3D Body calls were sent this outline as `mask_url`, so its mesh and 2D joints, and the triangulated and fitted bodies built from them, were told the shape they are scored against. This favours the automatic bodies. The outline is independent of the hand marks' joint positions, except that *which person* was picked used the hand body's projected hip (the shape did not).",
         "- These are the same three cameras the automatic bodies were triangulated from, not held-out views.",
         "- The check sees only the picture plane. Depth errors along the line of sight, left/right label swaps and twisted limbs that stay inside the shape are invisible.",
         "- **Inside is not right.** A forearm in front of the trunk is inside wherever it is put (counts below).",
         "- The outline itself is wrong in places (below).", "",
         "## Mesh projection", "",
         f"93/93 meshes present. Turned 180 degrees about x and projected with `focal_length` about the crop centre, they land on the model's own 2D joints (median distance from a joint to the nearest mesh vertex: {S['projection']['joint_to_mesh_px_median']} px; the model's 3D joints reproject to its 2D joints within {S['projection']['reproj_px_max']} px for the worst single joint of any picture). Mesh IoU with the outline: median {S['table']['sam_mesh']['all/all']['iou']}.", "",
         "## Overall (IoU and coverage: medians. inside: mean share of bone centre line inside the outline grown by 2 px)", "",
         f"Coverage is the share of the outline within {REACH} px of the body's drawn figure.", "",
         "| body | IoU | coverage | " + " | ".join(g.replace('_', ' ') for g in GROUPS) + " |", "|---|" + "---|" * (2 + len(GROUPS))]
    for b in BODIES:
        c = S["table"][b]["all/all"]
        L.append(f"| {NAMES[b]} | {c['iou']} | {c['coverage']} | " + " | ".join(f"{c[g]['inside']:.3f} ({c[g]['end_cm']:.1f} cm)" for g in GROUPS) + " |")
    L += [f"| {NAMES['sam_mesh']} | {S['table']['sam_mesh']['all/all']['iou']} | {S['table']['sam_mesh']['all/all']['coverage']} |" + " - |" * len(GROUPS), "",
          f"In brackets: mean distance of the limb's far joint outside the outline grown by {DILATE} px. {DILATE} px is about {grow_cm[0]:.1f} cm here ({grow_cm[1]:.1f} to {grow_cm[2]:.1f} by picture), so every `cm outside` in this file starts that far out from the outline itself. Samples: {S['table']['hand']['all/all']['forearm']['n']} per limb group (torso, head: 93).",
          "IoU depends on the chosen radii and the skeletons have no hair or clothing; compare bodies, not the absolute value.", "",
          "## Paired, same picture: fitted automatic minus hand-marked", "",
          f"95% intervals: bootstrap over blocks of {BLOCK} consecutive moments (neighbouring frames are not independent; with only 7 blocks the intervals are rough; the outline favouring the automatic body is not in them). Fewer than {MIN_BLOCKS} blocks: no interval (too few). Win counts need a difference above 0.02 (inside) or 0.5 cm. cm is distance outside the outline grown by {DILATE} px.", ""]
    for label, key in (("All 93 pictures", "all"), (f"Without the {S['mask_quality']['n_bad']} doubtful outlines", "clean_masks")):
        L += [f"### {label}", "", "| limbs | n | hand inside | fit inside | difference [95%] | fit better / hand better / tie | end joint cm, fit minus hand [95%] |", "|---|---|---|---|---|---|---|"]
        for g in ["arms", "upper_arm", "forearm", "legs", "thigh", "shank", "feet", "torso", "head"]:
            d = S["paired_fit_vs_hand"][key][g]; i = d["inside"]; e = d["end_cm"]
            L.append(f"| {g.replace('_', ' ')} | {d['n_pictures']} | {i['hand_mean']:.3f} | {i['fit_mean']:.3f} | {f(i['diff_mean'])} {ci(i['ci95'])} | {i['fit_better']} / {i['hand_better']} / {i['tie']} | {e['diff_mean']:+.1f} {ci(e['ci95'], '+.1f')} |")
        L.append("")
    L += ["## Paired, split by camera and phase (all pictures; inside, fit minus hand [95%])", "",
          f"Upright is only 8 consecutive moments, airborne inverted 18 and ground 5: under {MIN_BLOCKS} blocks each, so no interval is given.", "",
          "| subset | n | arms | forearm | legs | feet |", "|---|---|---|---|---|---|"]
    for k, d in S["paired_fit_vs_hand_by"].items():
        cell = lambda g: f"{f(d[g]['inside']['diff_mean'])} {ci(d[g]['inside']['ci95'])}"
        L.append(f"| {k.split('=')[1].replace('_', ' ')} | {d['arms']['n_pictures']} | {cell('arms')} | {cell('forearm')} | {cell('legs')} | {cell('feet')} |")
    L += ["", "## Arms by camera and phase (mean inside, hand / fit)", "", "| camera / phase | n pictures | upper arm | forearm | wrist cm outside (grown outline) | foot |", "|---|---|---|---|---|---|"]
    for k, h in S["table"]["hand"].items():
        if k != "all/all":
            t = S["table"]["fit"][k]
            L.append(f"| {k.replace('_', ' ')} | {h['n']} | {h['upper_arm']['inside']:.2f} / {t['upper_arm']['inside']:.2f} | {h['forearm']['inside']:.2f} / {t['forearm']['inside']:.2f} | {h['forearm']['end_cm']:.1f} / {t['forearm']['end_cm']:.1f} | {h['foot']['inside']:.2f} / {t['foot']['inside']:.2f} |")
    L += ["", "## Sanity test: right foot at -6..-2 (inside share / toe cm outside the grown outline)", "",
          "The triangulated boot is known to be badly off at -6 and -4 (84 and 101 cm from the hand body), and both automatic bodies at -4 and/or -2.", "",
          "| picture | outline doubtful | toe cm from hand body: tri / fit | SAM 2D | hand | tri | fit |", "|---|---|---|---|---|---|---|"]
    for r in S["right_foot"]:
        L.append(f"| {r['id']} | {'yes' if r['bad_mask'] else ''} | {r['tri_toe_cm_from_hand']:.0f} / {r['fit_toe_cm_from_hand']:.0f} | " + " | ".join(f"{r[b]['inside']:.2f} / {r[b]['end_cm']:.0f}" for b in BODIES) + " |")
    L += ["", S["right_foot_verdict"], "",
          "## Sensitivity: how big an error does it notice?", "",
          "The hand body's far joint moved sideways in the picture by a known amount, 8 directions, both sides, all pictures. This is the easy case (no depth component).", "",
          "| moved | tries | limb score drops by 0.25 or more | limb newly flagged (< 0.5 inside) |", "|---|---|---|---|"]
    for k, v in S["sensitivity"].items():
        L.append(f"| {k.replace('_', ' ')} | {v['n']} | {100 * v['score_drops_0.25']:.0f}% | {100 * v['newly_flagged']:.0f}% |")
    so = S["self_occlusion"]
    L += ["", "## Forearms over the body in the picture", "",
          "Forearms whose line lies more than half over the same body's trunk, head or thighs, where the check can say little: "
          + ", ".join(f"{NAMES[b]} {v['n']}/{v['of']}" for b, v in so.items()) + ". This is overlap in the picture: which part is in front is not known, and overlap with the other arm or shanks is not counted.", "",
          "## How good are the outlines?", "",
          f"By eye on all 93 (a judgement): {S['mask_quality']['n_bad']} have a visible fault, {S['mask_quality']['by_view']}. Mostly motion-blurred boots and arms left out, worst in the front camera around the kick. No case of the defender being merged wholesale. The faults sit where the errors we care about are (blurred, fast limbs). Small edge errors were not counted.", ""]
    L += [f"- {k}: {v}" for k, v in BAD_MASKS.items()]
    L += ["", "## Flag list: limbs less than half inside", "",
          "For looking at, not for automatic rejection (a flag can be the outline's fault; those are marked `*`).", "",
          "| body | limbs flagged | pictures with a flag |", "|---|---|---|"]
    for b in BODIES:
        fl = [x for x in S["flags"] if x["body"] == b]
        L.append(f"| {NAMES[b]} | {len(fl)} | {len({x['id'] for x in fl})} |")
    for b in ("hand", "fit"):
        by = {}
        for x in S["flags"]:
            if x["body"] == b:
                by.setdefault(x["id"], []).append(f"{x['limb'].replace('_', ' ')} {x['inside']:.2f}")
        L += ["", f"**{NAMES[b]}**", ""] + [f"- {i}{' *' if i in BAD_MASKS else ''}: {', '.join(v)}" for i, v in by.items()]
    path.write_text("\n".join(L) + "\n")


def main():
    ref, views = C.load_reference(), C.load_views()
    tri = json.loads((SAM / "tri_kick/body.json").read_text())["moments"]
    fit = json.loads((SAM / "fit_kick/body.json").read_text())["moments"]
    entries = json.loads((OUT / "index.json").read_text())["entries"]
    rows, keeps = [], {}
    for e in sorted(entries, key=lambda e: (e["view"], e["offset"])):
        r, k = score_picture(e, ref, views, tri, fit)
        rows.append(r); keeps[r["id"]] = k
    clean = [r for r in rows if not r["bad_mask"]]
    S = {"settings": {"dilate_px": DILATE, "flag_inside": FLAG_INSIDE, "radius_m": RADIUS, "hand_len_m": HAND_LEN, "block_moments": BLOCK},
         "projection": {"reproj_px_max": max(r["reproj_px"] for r in rows),
                        "joint_to_mesh_px_median": round(float(np.median([r["joint_to_mesh_px"] for r in rows])), 2)},
         "table": table(rows),
         "paired_fit_vs_hand": {"all": paired(rows, "hand", "fit"), "clean_masks": paired(clean, "hand", "fit")},
         "paired_fit_vs_hand_by": {f"{k}={v}": paired([r for r in rows if r[k] == v], "hand", "fit")
                                   for k, v in [("view", "live"), ("view", "side"), ("view", "front"), ("phase", "upright"),
                                                ("phase", "airborne_inverted"), ("phase", "ground")]},
         "paired_tri_vs_hand": {"all": paired(rows, "hand", "tri")},
         "paired_sam2d_vs_hand": {"all": paired(rows, "hand", "sam_2d")},
         "sensitivity": sensitivity(rows, keeps),
         "self_occlusion": {b: {"n": sum(v > 0.5 for r in rows for v in r["bodies"][b]["forearm_over_body"].values()), "of": 2 * len(rows)} for b in BODIES},
         "mask_quality": {"n_bad": len(BAD_MASKS), "bad": BAD_MASKS,
                          "by_view": ", ".join(f"{v} {sum(k.startswith(v) for k in BAD_MASKS)}/31" for v in ("live", "side", "front"))},
         "flags": [{"id": r["id"], "body": b, "limb": n, "inside": x["inside"], "end_cm": x["end_cm"]}
                   for r in rows for b in BODIES for n, x in r["bodies"][b]["limbs"].items() if x["inside"] < FLAG_INSIDE]}
    S["right_foot"] = []
    for r in sorted(rows, key=lambda r: (r["offset"], r["view"])):
        if r["offset"] in (-6, -4, -2):
            o = str(r["offset"])
            d = {"id": r["id"], "bad_mask": r["bad_mask"],
                 "tri_toe_cm_from_hand": round(100 * float(np.linalg.norm(np.array(tri[o]["joints"]["right_toe"]) - ref[r["offset"]]["right_toe"])), 1),
                 "fit_toe_cm_from_hand": round(100 * float(np.linalg.norm(np.array(fit[o]["joints"]["right_toe"]) - ref[r["offset"]]["right_toe"])), 1)}
            for b in BODIES:
                d[b] = r["bodies"][b]["limbs"]["right_foot"]
            S["right_foot"].append(d)
    # the verdict below quotes these numbers: stop if a rerun no longer gives them
    foot = {d["id"]: d for d in S["right_foot"]}
    ins = lambda i, b: foot[i][b]["inside"]
    for i, b, want in (("live_-006", "hand", 0.05), ("side_-006", "tri", 0.44), ("side_-006", "hand", 1.0), ("side_-002", "tri", 0.0),
                       ("side_-002", "fit", 0.0), ("side_-002", "hand", 1.0), ("side_-004", "fit", 0.34), ("side_-004", "tri", 0.51)):
        assert round(ins(i, b), 2) == want, ("the right-foot verdict is out of date", i, b, ins(i, b))
    assert all(ins("live_-006", b) >= 0.9 for b in ("tri", "sam_2d")), "the right-foot verdict is out of date"
    assert [round(foot[f"side_{o:+04d}"]["tri_toe_cm_from_hand"]) for o in (-6, -4)] == [84, 101], "the sanity-test text is out of date"
    n = {b: sum(d[b]["inside"] < FLAG_INSIDE for d in S["right_foot"]) for b in BODIES}
    S["right_foot_verdict"] = ("Right foot less than half inside, out of 9 pictures: " + ", ".join(f"{NAMES[b]} {n[b]}" for b in BODIES) + ".\n\n"
        "**Verdict: the check does not reliably catch this known error.** It flags the hand body about as often, because in the live and front views "
        "the outline often leaves out the blurred kicking leg, so the right position scores as outside. Worse, at live -6 the triangulated (and SAM 2D) "
        "right foot sits on the OTHER boot and scores 0.90-1.00 while the hand body, on the blurred leg, scores 0.05. Only the side view behaves: "
        "-6 flags triangulated (0.44, hand 1.00), -2 flags triangulated and fitted (0.00, hand 1.00), -4 flags fitted (0.34) and barely passes triangulated (0.51). "
        "(Which leg is which in these pictures was judged by eye.)")
    S["frames"] = rows
    (HERE / "results.json").write_text(json.dumps(S, indent=1))
    write_md(HERE / "summary.md", S)
    sheet(rows, keeps, HERE / "sheet.jpg")
    print((HERE / "summary.md").read_text()[:9000])


if __name__ == "__main__":
    main()
