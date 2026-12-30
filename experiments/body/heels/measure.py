"""Are SAM 3D Body's heel and toe points good enough to be labels? Plan and rules: experiments/body/heels/plan.md. Run from the project folder:

    pipeline/workflow/.venv/bin/python experiments/body/heels/measure.py      # writes experiments/body/heels/results.json, sharp_vs_blurred.jpg, agreement.jpg

Reads only: experiments/body/baseline/sam3d, experiments/ball/ball_track/cameras.json, handmarks, ronaldo. Writes only experiments/body/heels/. No network, no hand mark is changed.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_k, "1")
sys.dont_write_bytecode = True
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in ("experiments/body/bodyfit/harness", "experiments/body/baseline/sam3d"): sys.path.insert(0, str(ROOT / p))
import harness as HN  # noqa: E402
import common as C, compare as K  # noqa: E402,E401

PTS = ["ankle", "big_toe", "small_toe", "heel"]
KEY = {"ankle": "ankle", "big_toe": "big_toe_tip", "small_toe": "small_toe_tip", "heel": "heel"}
SIDES = ["left", "right"]                    # the right leg kicks in both clips
FOOT = {"left": "standing", "right": "kicking"}
PCT_BOX, FAST, NEAR_S, BLOCK, DRAWS, SEED = .30, 5.0, .1001, 3, 2000, 20261223
RVIEWS = ["live", "high_wide", "behind", "side_slow", "pitch_level"]
RATE = {"live": 1., "high_wide": 1., "behind": 1., "side_slow": 1 / 3, "pitch_level": 1 / 3}
J = lambda p: json.loads((ROOT / p).read_text())
hyp = lambda a: float(np.hypot(*a))


# ------------------------------------------------------------------ reading
def answer(folder, e, centre):
    """-> 2D in the video frame and 3D (metres), both (2 sides, 4 points, k); all 16 project joints in 2D; the raw translation"""
    raw = J(f"{folder}/raw/{e['id']}.json")
    m, why = K.read_person(raw, K.to_sent(np.array(centre, float), e), 0)
    assert m is not None, (e["id"], why)
    ix = {C.norm_name(n): i for i, n in enumerate(m["names"])}
    sel = [[ix[f"{s}_{KEY[p]}"] for p in PTS] for s in SIDES]
    k2 = K.to_frame(m["kp2"], e)
    (j16,), _ = C.map_model(m["names"], [m["kp2"]])
    return k2[sel], np.array(m["kp3"], float)[sel], K.to_frame(j16, e), m["t"], sel


def crop_of(folder, e, mask=False):
    im = cv2.imread(str(ROOT / folder / "crops" / (e["id"] + ("_mask.png" if mask else ".jpg"))), 0 if mask else 1)
    assert im is not None and im.shape[0] == e["crop"][3] - e["crop"][1], e["id"]
    return im


def sharpness(folder, e, centre, H):
    g = cv2.cvtColor(crop_of(folder, e), cv2.COLOR_BGR2GRAY).astype(np.float64)
    x, y = np.array(centre) - e["crop"][:2]; r = PCT_BOX * H / 2
    x0, x1, y0, y1 = int(max(0, x - r)), int(min(g.shape[1], x + r + 1)), int(max(0, y - r)), int(min(g.shape[0], y + r + 1))
    if x1 - x0 < 8 or y1 - y0 < 8: return np.nan
    return float(cv2.Laplacian(g, cv2.CV_64F)[y0:y1, x0:x1].var() / g[y0:y1, x0:x1].var())


def pulisic():
    clip = HN.load_clip(); offs = [int(o) for o in clip["offsets"]]
    ents = {(e["view"], e["offset"]): e for e in J("experiments/body/baseline/sam3d/out_kick/index.json")["entries"]}
    ex = HN.name_sides(clip["xy"], clip["cams"])[0][..., 0]                                   # legs only
    feetless = clip["xy"].copy(); feetless[:, :, HN.FJ] = np.nan
    ex2 = HN.name_sides(feetless, clip["cams"])[0][..., 0]
    body = J("experiments/body/baseline/sam3d/fit_kick/body.json")["moments"]
    foot = lambda o, s, cam: (C.project(cam, body[str(o)]["joints"][f"{s}_ankle"]) + C.project(cam, body[str(o)]["joints"][f"{s}_toe"])) / 2
    pics = {}
    for t, o in enumerate(offs):
        for v, vn in enumerate(HN.VIEWS):
            e = ents[vn, o]; k2, k3, _, tr, sel = answer("experiments/body/baseline/sam3d/out_kick", e, np.array(e["person_box"]).reshape(2, 2).mean(0))
            if ex[t, v]: k2, k3, sel = k2[::-1], k3[::-1], sel[::-1]
            H, cam = clip["H"][t, v], clip["cams"][t][v]
            sh, sp = [], []
            for s in SIDES:
                sh.append(sharpness("experiments/body/baseline/sam3d/out_kick", e, foot(o, s, cam), H))
                a, b = max(0, t - 1), min(len(offs) - 1, t + 1)
                sp.append(100 * hyp(foot(offs[b], s, clip["cams"][b][v]) - foot(offs[a], s, clip["cams"][a][v])) / (offs[b] - offs[a]) / H)
            pics[t, vn] = dict(e=e, folder="experiments/body/baseline/sam3d/out_kick", cam=cam, H=H, k2=k2, k3=k3, t3=tr, sel=sel, sharp=sh, speed=sp, sec=o / 60, exchanged=bool(ex[t, v]))
    marks = [dict(m, view=HN.VIEWS[m["v"]]) for m in clip["marks"]]
    return dict(name="Pulisic", views=HN.VIEWS, pics=pics, obs=pics, times=[o / 60 for o in offs], offs=offs, marks=marks,
                naming=dict(pictures=len(offs) * 3, legs_exchanged=int(ex.sum()), differ_if_feet_not_used=int((ex != ex2).sum())))


def ronaldo():
    ents = J("pipeline/ronaldo/auto/index.json")["entries"]; cams = J("pipeline/ronaldo/cam2/cameras_v2.json")["views"]; body = J("pipeline/ronaldo/auto/fit/body.json")
    B, bt = np.array(body["xyz"]), np.array(body["t"]); I = C.IDX; legs = [I[n] for n in C.LEGS]; mir = [I[n.replace("left", "@").replace("right", "left").replace("@", "right")] for n in C.LEGS]
    at = lambda t: np.array([[np.interp(t, bt, B[:, j, k]) for k in range(3)] for j in range(16)])
    cam_of = {v: {int(e["frame"]): e for e in cams[v]["frames"].values()} for v in RVIEWS}
    pics, notes = {}, dict(failed_camera=0, exchanged=0)
    for e in ents:
        v, f = e["view"], e["frame"]; c = cam_of[v][f]
        if c["verdict"] == "fail" or not c["camera"]: notes["failed_camera"] += 1; continue
        cam = c["camera"]; k2, k3, j16, tr, sel = answer("pipeline/ronaldo/auto", e, e["mask_centroid"])
        H = cam["focal"] * 1.87 / C.cam_z(cam, np.array([11.3, -2.2, 1.0]))                   # as pipeline/ronaldo/auto/tri_fit.py
        uv = np.array([C.project(cam, x) for x in at(e["t"])])
        cost = lambda q: np.minimum(np.linalg.norm(uv[legs] - j16[q], axis=1) / H, .3).sum()
        flip = bool(cost(mir) < cost(legs)); notes["exchanged"] += flip
        if flip: k2, k3, sel = k2[::-1], k3[::-1], sel[::-1]
        ok = lambda k: cam_of[v].get(k, {}).get("camera") and cam_of[v][k]["verdict"] != "fail"; n = f + 1 if ok(f + 1) else f - 1; assert ok(n); cn = cam_of[v][n]["camera"]; dt = (n - f) * RATE[v] / 25
        sh, sp = [], []
        for s in SIDES:
            foot = lambda t, cc: sum(C.project(cc, at(t)[I[f"{s}_{q}"]]) for q in ("ankle", "toe")) / 2
            sh.append(sharpness("pipeline/ronaldo/auto", e, foot(e["t"], cam), H)); sp.append(100 * hyp(foot(e["t"] + dt, cn) - foot(e["t"], cam)) / H)
        pics[f, v] = dict(e=e, folder="pipeline/ronaldo/auto", cam=cam, H=H, k2=k2, k3=k3, t3=tr, sel=sel, sharp=sh, speed=sp, sec=e["t"], exchanged=flip)
    times = sorted(p["sec"] for (f, v), p in pics.items() if v == "live"); obs = {}
    for i, t in enumerate(times):
        for v in RVIEWS:
            q = sorted((p for (f, w), p in pics.items() if w == v), key=lambda p: p["sec"])
            lo = [p for p in q if p["sec"] <= t + 1e-9]; hi = [p for p in q if p["sec"] >= t - 1e-9]
            if not lo or not hi or hi[0]["sec"] - lo[-1]["sec"] > .045: continue
            a, b = lo[-1], hi[0]; w = 0. if a is b else (t - a["sec"]) / (b["sec"] - a["sec"]); near = a if w < .5 else b
            # rays, not pixels: move both pictures' points into the nearer picture's camera (the camera only turns and zooms), then go straight between them
            mv = lambda p: p["k2"] if p is near else np.array([[C.project(near["cam"], np.array(p["cam"]["position"]) + 50 * C.unproject_dir(p["cam"], u)) for u in s] for s in p["k2"]])
            obs[i, v] = dict(near, k2=(1 - w) * mv(a) + w * mv(b), gap=min(w, 1 - w) * (b["sec"] - a["sec"]))
    return dict(name="Ronaldo", views=RVIEWS, pics=pics, obs=obs, times=times, notes=notes)


# ------------------------------------------------------------------ statistics
def q(a, d=2):
    a = np.asarray([x for x in a if np.isfinite(x)], float)
    return dict(n=0) if not len(a) else dict(n=len(a), median=round(float(np.median(a)), d), p90=round(float(np.percentile(a, 90)), d))


def boot(rows, stat):
    """90% interval of stat(rows), resampling runs of BLOCK neighbouring moments"""
    by = {}
    for r in rows: by.setdefault(r["i"] // BLOCK, []).append(r)
    ks = sorted(by); rng = np.random.default_rng(SEED); out = []
    if len(ks) < 3: return None
    for _ in range(DRAWS):
        s = stat([r for k in rng.integers(0, len(ks), len(ks)) for r in by[ks[k]]])
        if np.isfinite(s): out.append(s)
    return [round(float(x), 2) for x in np.percentile(out, [5, 95])]


med = lambda R, k: float(np.median([r[k] for r in R])) if R else np.nan


# ------------------------------------------------------------------ B
def magnification(cams, cam_h, X, Hs, Hh):
    """rms miss of the prediction / rms error of one picture, if every picture has the same independent error in % of height"""
    def jac(c):
        return np.array([(C.project(c, X + d) - C.project(c, X - d)) / 2e-4 for d in np.eye(3) * 1e-4]).T
    A = np.vstack([jac(c) for c in cams]); S = np.repeat(np.array(Hs), 2); P = np.linalg.pinv(A); Jh = jac(cam_h)
    cov = Jh @ P @ np.diag(S ** 2) @ P.T @ Jh.T + np.eye(2) * Hh ** 2
    return float(np.sqrt(np.trace(cov) / (2 * Hh ** 2)))


def agreement(clip):
    rows = []
    for i in range(len(clip["times"])):
        vs = [v for v in clip["views"] if (i, v) in clip["obs"]]
        if len(vs) < 3: continue
        for hv in vs:
            o = clip["obs"][i, hv]; others = [clip["obs"][i, v] for v in vs if v != hv]
            for s, side in enumerate(SIDES):
                pr, ax = {}, {}
                for p, pt in enumerate(PTS):
                    X = HN.triangulate([x["cam"] for x in others], [x["k2"][s, p] for x in others])
                    pr[pt] = C.project(o["cam"], X); ax[pt] = X
                m = magnification([x["cam"] for x in others], o["cam"], ax["ankle"], [x["H"] for x in others], o["H"])
                r = dict(i=i, sec=clip["times"][i], view=hv, foot=FOOT[side], side=side, H=o["H"], sharp=o["sharp"][s], speed=o["speed"][s], mag=m, n_other=len(others))
                for p, pt in enumerate(PTS):
                    e = pr[pt] - o["k2"][s, p]; r[pt + "_px"] = hyp(e); r[pt] = 100 * hyp(e) / o["H"]; r[pt + "_dem"] = r[pt] / m
                    r[pt + "_dx"] = float(e[0]); r[pt + "_rel"] = 100 * hyp(e - (pr["ankle"] - o["k2"][s, 0])) / o["H"]; r[pt + "_off"] = 100 * hyp(o["k2"][s, p] - o["k2"][s, 0]) / o["H"]
                rows.append(r)
    return rows


def blur_labels(clip, rows):
    cut = {v: float(np.nanmedian([x for (_, w), p in clip["pics"].items() if w == v for x in p["sharp"]])) for v in clip["views"]}
    for p in ((v, p) for (_, v), p in clip["pics"].items()): p[1]["is_sharp"] = [bool(x > cut[p[0]]) for x in p[1]["sharp"]]
    for r in rows: r["is_sharp"] = bool(r["sharp"] > cut[r["view"]]); r["fast"] = bool(r["speed"] > FAST); r["near"] = bool(abs(r["sec"]) <= NEAR_S)
    return cut


GROUPS = {"all": lambda r: True, "sharper": lambda r: r["is_sharp"], "blurrier": lambda r: not r["is_sharp"], "slow_foot": lambda r: not r["fast"], "fast_foot": lambda r: r["fast"],
          "sharper_and_slow": lambda r: r["is_sharp"] and not r["fast"], "blurrier_and_fast": lambda r: not r["is_sharp"] and r["fast"],
          "near_contact": lambda r: r["near"], "away_from_contact": lambda r: not r["near"]}


def verdict(R, pt, key=""):
    a, h = q([r["ankle" + key] for r in R]), q([r[pt + key] for r in R]); n = len({r["i"] for r in R})
    if n < 8: return dict(moments=n, verdict="cannot tell")
    ratio = h["median"] / a["median"]; ci = boot(R, lambda S: med(S, pt + key) / med(S, "ankle" + key))
    v = "good enough to try" if ratio <= 1.1 and ci[1] <= 1.5 and h["p90"] <= 10 else "not good enough" if h["p90"] > 15 or (ratio > 1.5 and ci[0] > 1.1) else "cannot tell"
    return dict(moments=n, ratio_to_ankle=round(ratio, 2), ratio_90=ci, p90=h["p90"], verdict=v)


def table_B(rows):
    out = {}
    for g, f in GROUPS.items():
        for foot in ("both", "kicking", "standing"):
            R = [r for r in rows if f(r) and foot in ("both", r["foot"])]
            d = dict(cases=len(R), moments=len({r["i"] for r in R}))
            if not R: continue
            for pt in PTS:
                d[pt] = dict(pct=q([r[pt] for r in R]), px=q([r[pt + "_px"] for r in R], 1), pct_one_picture=q([r[pt + "_dem"] for r in R]), over_10pct=round(float(np.mean([r[pt] > 10 for r in R])), 3))
                if foot == "both": d[pt]["median_90"] = boot(R, lambda S: med(S, pt))
                if pt != "ankle": d[pt].update(relative_to_ankle_pct=q([r[pt + "_rel"] for r in R]), distance_from_ankle_in_picture_pct=q([r[pt + "_off"] for r in R]))
                if pt != "ankle" and foot == "both": d[pt].update(rule=verdict(R, pt), rule_magnification_removed=verdict(R, pt, "_dem"))
            out[f"{g}/{foot}"] = d
    out["by_predicted_angle"] = {v: {pt: q([r[pt] for r in rows if r["view"] == v]) for pt in PTS} | dict(magnification=round(med([r for r in rows if r["view"] == v], "mag"), 2),
                                 sideways_shift_px={pt: round(med([r for r in rows if r["view"] == v], pt + "_dx"), 1) for pt in PTS}) for v in sorted({r["view"] for r in rows})}
    return out


# ------------------------------------------------------------------ A
def read_ply(p):
    b = p.read_bytes(); h = b.index(b"end_header\n") + 11; n = int([l for l in b[:h].decode().split("\n") if l.startswith("element vertex")][0].split()[-1])
    return np.frombuffer(b, np.dtype([("p", "<f4", 3), ("c", "u1", 4)]), n, h)["p"].astype(float)


def foot_frame(k):
    """k (4,3) ankle, big, small, heel -> forward, up, heel-from-ankle behind/below, cm"""
    a, b, s, h = k; f = (b + s) / 2 - h; f /= np.linalg.norm(f); u = np.cross(b - h, s - h); u /= np.linalg.norm(u); u = u if u @ (a - h) > 0 else -u
    return f, u, 100 * float((a - h) @ f), 100 * float((a - h) @ u)


def shape(clip):
    R = []
    for (i, v), p in clip["pics"].items():
        for s, side in enumerate(SIDES):
            a, b, _, h = p["k3"][s]; f, u, behind, below = foot_frame(p["k3"][s]); c = (h - a) @ (b - a) / np.linalg.norm(h - a) / np.linalg.norm(b - a)
            R.append(dict(i=i, view=v, side=side, foot=FOOT[side], is_sharp=p["is_sharp"][s], near=abs(p["sec"]) <= NEAR_S, sec=p["sec"], heel_ankle_cm=100 * float(np.linalg.norm(h - a)), heel_toe_cm=100 * float(np.linalg.norm(h - b)), ankle_toe_cm=100 * float(np.linalg.norm(a - b)),
                          angle_deg=float(np.degrees(np.arccos(c))), heel_behind_ankle_cm=behind, heel_below_ankle_cm=below))
    M = ["heel_ankle_cm", "heel_toe_cm", "ankle_toe_cm", "angle_deg", "heel_behind_ankle_cm", "heel_below_ankle_cm"]; out = {}
    sp = lambda S: {m: dict(median=round(float(np.median([r[m] for r in S])), 2), p5=round(float(np.percentile([r[m] for r in S], 5)), 2), p95=round(float(np.percentile([r[m] for r in S], 95)), 2)) for m in M} | dict(n=len(S))
    for g, f in {"all": lambda r: 1, "kicking": lambda r: r["foot"] == "kicking", "standing": lambda r: r["foot"] == "standing", "sharper": lambda r: r["is_sharp"], "blurrier": lambda r: not r["is_sharp"], "near_contact": lambda r: r["near"], "away_from_contact": lambda r: not r["near"]}.items(): out[g] = sp([r for r in R if f(r)])
    d = {m: [] for m in M}; w = {m: [] for m in M}; tm = {}
    for r in R: tm.setdefault((r["view"], r["side"]), []).append(r)
    for S in tm.values():
        S.sort(key=lambda r: r["sec"])
        for x, y in zip(S, S[1:]): [d[m].append(abs(x[m] - y[m])) for m in M]
    if clip["name"] == "Pulisic":
        mo = {}
        for r in R: mo.setdefault((r["i"], r["side"]), []).append(r)
        for S in mo.values(): [w[m].append(max(r[m] for r in S) - min(r[m] for r in S)) for m in M]
        out["largest_minus_smallest_over_angles_same_moment"] = {m: q(w[m]) for m in M}
    out["change_between_neighbouring_pictures"] = {m: q(d[m]) for m in M}
    return out


def mesh(clip):
    """Where the heel point sits on the model's own surface. Foot = vertices whose nearest of the foot's own points is within reach and below the ankle."""
    S = dict(to_surface_cm=[], ankle_to_surface_cm=[], big_toe_to_surface_cm=[], rearmost_beyond_heel_cm=[], lowest_beyond_heel_cm=[], foot_length_cm=[], foremost_beyond_toe_cm=[], heel_height_in_foot_pct=[])
    for (i, v), p in clip["pics"].items():
        V = read_ply(ROOT / p["folder"] / "mesh" / f"{p['e']['id']}_0.ply") * [1, -1, -1] - p["t3"]
        T = cKDTree(V)
        for s in range(2):
            k = p["k3"][s]; a, b, sm, h = k; f, u, _, _ = foot_frame(k); lat = np.cross(f, u); rel = (V - h) @ np.array([f, u, lat]).T; L = np.linalg.norm((b + sm) / 2 - h); ha = (a - h) @ u
            m = (rel[:, 0] > -.05) & (rel[:, 0] < L + .05) & (rel[:, 1] < ha) & (rel[:, 1] > -.06) & (abs(rel[:, 2]) < .07)
            F = rel[m] * 100; S["to_surface_cm"].append(100 * T.query(h)[0]); S["ankle_to_surface_cm"].append(100 * T.query(a)[0]); S["big_toe_to_surface_cm"].append(100 * T.query(b)[0])
            S["rearmost_beyond_heel_cm"].append(-F[:, 0].min()); S["lowest_beyond_heel_cm"].append(-F[F[:, 0] < 6][:, 1].min()); S["foot_length_cm"].append(F[:, 0].max() - F[:, 0].min()); S["foremost_beyond_toe_cm"].append(F[:, 0].max() - 100 * L)
            S["heel_height_in_foot_pct"].append(100 * -F[F[:, 0] < 6][:, 1].min() / (100 * ha - F[F[:, 0] < 6][:, 1].min()))
    return {k: q(x) for k, x in S.items()}


# ------------------------------------------------------------------ C
def truth(clip, rows, fix=True):
    B = {(r["i"], r["view"], r["side"]): r for r in rows}; out = []
    for m in clip["marks"]:
        side, kind = m["joint"].split("_")
        if fix and m["id"] in HN.EXCHANGED: side = "right" if side == "left" else "left"
        p = clip["pics"][m["t"], m["view"]]; pt = "ankle" if kind == "ankle" else "big_toe"; s = SIDES.index(side); xy = np.array(m["xy"], float); r = B[m["t"], m["view"], side]
        k = p["k2"][s]; e = 100 * hyp(k[PTS.index(pt)] - xy) / p["H"]; tip = k[1] + .15 * (k[1] - k[0])
        out.append(dict(i=m["t"], kind="ankle" if kind == "ankle" else "toe", hand=e, hand_px=e * p["H"] / 100, hand_pushed=100 * hyp(tip - xy) / p["H"] if kind == "toe" else e, cross=r[pt], cross_dem=r[pt + "_dem"], is_sharp=r["is_sharp"], fast=r["fast"], near=r["near"], id=m["id"], foot=FOOT[side]))
    return out


def table_C(T):
    out = {}
    for g, f in GROUPS.items():
        for k in ("ankle", "toe", "both"):
            R = [r for r in T if f(r) and k in ("both", r["kind"])]
            if len(R) < 5: out[f"{g}/{k}"] = dict(n=len(R)); continue
            rat = lambda S: med(S, "hand") / med(S, "cross")
            out[f"{g}/{k}"] = dict(n=len(R), pictures=len({r["id"] for r in R}), hand_miss_pct=q([r["hand"] for r in R]), hand_miss_px=q([r["hand_px"] for r in R], 1), hand_miss_toe_pushed_15pct=q([r["hand_pushed"] for r in R]), cross_angle_miss_pct=q([r["cross"] for r in R]), hand_over_10pct=round(float(np.mean([r["hand"] > 10 for r in R])), 3),
                                   rank_correlation=round(float(spearmanr([r["hand"] for r in R], [r["cross"] for r in R])[0]), 2), rank_correlation_90=boot(R, lambda S: float(spearmanr([r["hand"] for r in S], [r["cross"] for r in S])[0]) if len(S) > 4 else np.nan),
                                   ratio_of_medians_hand_to_cross=round(rat(R), 2), ratio_90=boot(R, rat), median_of_ratios=round(float(np.median([r["hand"] / r["cross"] for r in R])), 2))
    return out


def infer(tB, tC):
    out = {}
    for g in ("all", "sharper", "blurrier", "sharper_and_slow", "blurrier_and_fast", "near_contact", "away_from_contact"):
        h = tB[f"{g}/both"]["heel"]["pct"]; o = dict(cross_angle_heel=h)
        for k in ("ankle", "toe"):
            c = tC[f"{g}/{k}"]
            if "ratio_90" not in c: continue
            o[f"heel_if_like_{k}"] = dict(median=round(h["median"] * c["ratio_of_medians_hand_to_cross"], 1), low_high=[round(h["median"] * x, 1) for x in c["ratio_90"]] if c["ratio_90"] else None, marks=c["n"])
        out[g] = o
    return out


# ------------------------------------------------------------------ E
def outline(clip):
    R = []
    for (i, v), p in clip["pics"].items():
        M = crop_of(p["folder"], p["e"], True) > 127; pad = 400; M = np.pad(M, pad); din = cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 5); dout = cv2.distanceTransform((~M).astype(np.uint8), cv2.DIST_L2, 5)
        for s in range(2):
            k = p["k2"][s] - p["e"]["crop"][:2] + pad; r = dict(is_sharp=p["is_sharp"][s], near=abs(p["sec"]) <= NEAR_S, foot=FOOT[SIDES[s]])
            for n, x in zip(PTS, k):
                c = tuple(np.clip(np.round(x).astype(int), 0, np.array(M.shape[::-1]) - 1)[::-1]); r[n + "_in"] = bool(M[c]); r[n + "_edge"] = 100 * float(din[c] if M[c] else dout[c]) / p["H"]
            d = k[3] - (k[1] + k[2]) / 2; L = np.linalg.norm(d); r["beyond"] = np.nan
            if r["heel_in"] and 100 * L / p["H"] > 8:                      # a foot pointing at the camera has no back edge to look for
                n = 0.
                while M[tuple(np.round(k[3] + d / L * n).astype(int)[::-1])]: n += .5
                r["beyond"] = 100 * n / p["H"]
            R.append(r)
    out = {}
    for g, f in {"all": lambda r: 1, "sharper": lambda r: r["is_sharp"], "blurrier": lambda r: not r["is_sharp"], "near_contact": lambda r: r["near"]}.items():
        S = [r for r in R if f(r)]
        out[g] = dict(n=len(S), inside_share={n: round(float(np.mean([r[n + "_in"] for r in S])), 3) for n in PTS}, distance_to_edge_when_inside_pct={n: q([r[n + "_edge"] for r in S if r[n + "_in"]]) for n in PTS},
                      distance_outside_when_outside_pct={n: q([r[n + "_edge"] for r in S if not r[n + "_in"]]) for n in PTS}, outline_left_behind_heel_pct=q([r["beyond"] for r in S]))
    return out


# ------------------------------------------------------------------ F, G
def ai_marks(clip):
    D = J("pipeline/ronaldo/feet/marks_side.json"); R = []
    for v in ("side_slow", "pitch_level"):
        for f, d in D[v].items():
            p = clip["pics"].get((int(f), v))
            if p is None: continue
            for n, xy in d["marks"].items():
                if xy is None: continue
                side, kind = n.split("_"); s = SIDES.index(side)
                R.append(dict(kind=kind, view=v, is_sharp=p["is_sharp"][s], e=100 * hyp(p["k2"][s, 0 if kind == "ankle" else 1] - np.array(xy, float)) / p["H"]))
    return {f"{k}/{g}": q([r["e"] for r in R if r["kind"] == k and f(r)]) for k in ("ankle", "toe") for g, f in list(GROUPS.items())[:3]}


def marks_needed(T):
    """Median of n heel marks, to say 5% or 10%: cut at the geometric mean 7.07%. Errors have the shape of SAM's own misses on hand marks."""
    rng = np.random.default_rng(SEED); out = {}
    for g in ("all", "sharper", "blurrier"):
        x = np.array([r["hand"] for r in T if GROUPS[g](r)]); x = x / np.median(x); cut = 50 ** .5
        for n in range(3, 200, 2):
            m = np.median(rng.choice(x, (20000, n)), axis=1)
            if (5 * m < cut).mean() >= .95 and (10 * m > cut).mean() >= .95: break
        m = np.median(rng.choice(x, (20000, 23)), axis=1)
        out[g] = dict(marks_for_95pct_right_if_independent=n, shape_from_n_marks=len(x), right_with_23_marks_if_5=round(float((5 * m < cut).mean()), 2), right_with_23_marks_if_10=round(float((10 * m > cut).mean()), 2))
    return out


def pictures_to_mark(clip, rows, views):
    """Per angle one sharper and one blurrier picture (mean of its two feet); within a clip the three take the 25th, 50th and 90th percentile of heel miss."""
    out = []
    for sharp in (True, False):
        for v, pc in zip(views, (25, 50, 90)):
            by = {}
            for r in rows:
                if r["view"] == v: by.setdefault(r["i"], []).append(r)
            c = []
            for i, R in by.items():
                if len(R) == 2 and all(r["is_sharp"] == sharp for r in R): c.append((float(np.mean([r["heel"] for r in R])), i))
            x = np.array([a for a, _ in c]); c.sort(key=lambda z: (abs(z[0] - np.percentile(x, pc)), z[1]))
            for a, i in c[:4]:
                p = clip["obs"][i, v]; out.append(dict(clip=clip["name"], angle=v, blur="sharper" if sharp else "blurrier", id=p["e"]["id"], video_frame=p["e"]["frame"], from_contact_s=round(p["sec"], 3), heel_miss_pct=round(a, 1)))
    return out


# Chosen by eye from the candidates and a few neighbours: at least one heel can be seen, and "sharp"/"blurred" is what the eye says, not the weak score.
CHOSEN = {"sharp": ["live_-022", "side_-020", "front_-020", "side_slow_2684", "pitch_level_3170", "high_wide_1172"],
          "blurred": ["live_+012", "side_-010", "front_-028", "live_430", "pitch_level_3143", "behind_1455"]}


def chosen(clips):
    out = []
    for eye, ids in CHOSEN.items():
        for i in ids:
            c, p = [(c, p) for c in clips for p in c["pics"].values() if p["e"]["id"] == i][0]
            out.append(dict(clip=c["name"], angle=p["e"]["view"], video_frame=p["e"]["frame"], seconds_from_contact=round(p["sec"], 3), by_eye=eye, score_left_right=["sharper" if x else "blurrier" for x in p["is_sharp"]]))
    return out


def main():
    P, R = pulisic(), ronaldo(); res = dict(points_used={f"{s}-{KEY[p].replace('_', '-')}": i for s, a in zip(SIDES, ((13, 15, 16, 17), (14, 18, 19, 20))) for p, i in zip(PTS, a)})
    for c in (P, R):
        n = sorted({tuple(map(tuple, sorted(p["sel"]))) for p in c["pics"].values()}); assert n == [((13, 15, 16, 17), (14, 18, 19, 20))], n
        rows = agreement(c); cut = blur_labels(c, rows); c["rows"] = rows
        d = dict(pictures=len(c["pics"]), moments=len(c["times"]), sharpness_cut={k: round(x, 4) for k, x in cut.items()}, feet_fast=int(sum(r["fast"] for r in rows)), feet=len(rows))
        d["speed_sharper_blurrier_pct_per_frame"] = [round(med([r for r in rows if r["is_sharp"] == b], "speed"), 2) for b in (True, False)]
        d["rank_correlation_sharpness_speed"] = {v: round(float(spearmanr([r["sharp"] for r in rows if r["view"] == v], [r["speed"] for r in rows if r["view"] == v])[0]), 2) for v in c["views"]}
        d["A_shape"] = shape(c); d["B_agreement"] = table_B(rows); d["E_outline"] = outline(c); res[c["name"]] = d
    res["Pulisic"].update(naming=P["naming"], A_mesh=mesh(P))
    T = truth(P, P["rows"]); T0 = truth(P, P["rows"], fix=False); tc = table_C(T)
    res["Pulisic"].update(C_truth=tc, C_truth_as_marked={k: v for k, v in table_C(T0).items() if k.startswith("all/")}, C_heel_INFERRED=infer(res["Pulisic"]["B_agreement"], tc))
    res["Ronaldo"].update(notes=R["notes"], angles_per_moment=[sum((i, v) in R["obs"] for v in RVIEWS) for i in range(len(R["times"]))], AI_marks_not_truth=ai_marks(R))
    res["G_marks_needed"] = marks_needed(T); res["G_candidates"] = pictures_to_mark(P, P["rows"], ["live", "side", "front"]) + pictures_to_mark(R, R["rows"], ["side_slow", "pitch_level", "behind"])
    res["G_pictures"] = chosen((P, R))
    (HERE / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    return P, R, res


if __name__ == "__main__":
    P, R, res = main()
    sys.path.insert(0, str(HERE)); import figures; figures.draw(P, R, res)
