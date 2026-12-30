"""SAM 3D Body as a per-camera 2D joint finder, plus OUR cameras for the 3D.

  uv run --offline -q --with matplotlib python experiments/body/baseline/sam3d/triangulate.py

Reads (never writes) experiments/body/baseline/sam3d/out and out_zoom4 (index.json, raw/*.json), scene/kick.json, experiments/ball/ball_track/cameras.json, experiments/first_kick/marks/bicycle/*_dense.json,
video/pulisic-bicycle-kick.mp4. Writes only experiments/body/baseline/sam3d/tri/ (results.json, summary.md, tri.jpg). No network.

Per moment (20) and run (native, zoom4): model 2D keypoints of our 16 joints in the live and side crops -> frame pixels (compare.to_frame) -> rays
through OUR cameras (common.cam_dir inverts the k1/k2 radial term) -> midpoint of the two rays -> nonlinear refinement of the pixel reprojection
error in both views. Left/right: per chain (legs = 8 joints, arms = 6 joints) the side view's labels are tried straight and swapped and the lower summed
reprojection residual wins (purely geometric, ours not used). Then, only to NAME the sides, each chain is compared with our reference body and relabelled
(both views together) if the swapped naming is closer; every such relabel is counted and reported.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import compare as K  # noqa: E402

ROOT = C.ROOT
sys.path.insert(0, str(ROOT / "experiments/ball/ball_track"))
import playercheck as PC  # noqa: E402

OUT = HERE / "tri"
RUNS = {"native": HERE / "out", "zoom4": HERE / "out_zoom4"}
FLAG_FRAC = 0.25
AMBIG_PX = 3.0      # summed residual margin (px, over a chain, both views) below which straight/swapped is a tie
PHASES = ["upright", "airborne_inverted", "ground"]
GROUPS = {"head_neck": ["head", "neck"], "shoulders": ["left_shoulder", "right_shoulder"], "elbows": ["left_elbow", "right_elbow"],
          "wrists": ["left_wrist", "right_wrist"], "hips": ["left_hip", "right_hip"], "knees": ["left_knee", "right_knee"],
          "ankles": ["left_ankle", "right_ankle"], "toes": ["left_toe", "right_toe"]}
ROLLUPS = {"arms (sho+elb+wri)": ["shoulders", "elbows", "wrists"], "legs/feet (knee+ank+toe)": ["knees", "ankles", "toes"]}
CHAINS = {"legs": C.LEGS, "arms": C.ARMS}
INV = {v: k for k, v in C.RAW.items()}           # kick.json name -> our name


def mirror(n):
    return n.replace("left", "right") if n.startswith("left") else n.replace("right", "left")


MIRROR_IDX = np.array([C.IDX[mirror(n)] if (n.startswith("left") or n.startswith("right")) else C.IDX[n] for n in C.OURS])


def swap_chain(arr, chain):
    out = arr.copy()
    for n in chain:
        out[C.IDX[n]] = arr[C.IDX[mirror(n)]]
    return out


# ------------------------------------------------------------------------------------------------ triangulation
def tri_one(camA, uA, camB, uB):
    """-> X (3), resA px, resB px. Midpoint of the two undistorted rays, then pixel-reprojection least squares."""
    if np.isnan(uA).any() or np.isnan(uB).any():
        return np.full(3, np.nan), np.nan, np.nan
    cs, ds = [], []
    for cam, u in ((camA, uA), (camB, uB)):
        cs.append(np.array(cam["position"], float)); ds.append(C.unproject_dir(cam, u))
    A = np.zeros((3, 3)); b = np.zeros(3)
    for c, d in zip(cs, ds):
        M = np.eye(3) - np.outer(d, d); A += M; b += M @ c
    X0 = np.linalg.solve(A, b)

    def res(X):
        r = []
        for cam, u in ((camA, uA), (camB, uB)):
            p = C.project(cam, X)
            r.extend((p - u) if p is not None else [1e3, 1e3])
        return np.array(r)
    sol = least_squares(res, X0, method="lm")
    r = sol.fun
    return sol.x, float(np.hypot(r[0], r[1])), float(np.hypot(r[2], r[3]))


def tri_all(camA, kA, camB, kB):
    X = np.zeros((16, 3)); rA = np.zeros(16); rB = np.zeros(16)
    for j in range(16):
        X[j], rA[j], rB[j] = tri_one(camA, kA[j], camB, kB[j])
    return X, rA, rB


# ------------------------------------------------------------------------------------------------ loading
def moment_inputs(run_dir, ref, views, href):
    idx = json.loads((run_dir / "index.json").read_text())
    by = {}
    for e in idx["entries"]:
        f = run_dir / "raw" / f"{e['id']}.json"
        if not f.exists():
            continue
        raw = json.loads(f.read_text())
        if not raw.get("ok"):
            by.setdefault(e["offset"], {})[e["view"]] = {"error": "call failed", "e": e}; continue
        cam = views[e["view"]][str(e["offset"])]["camera"]
        J = np.array([ref[e["offset"]][n] for n in C.OURS])
        ref2 = np.array([C.project(cam, x) for x in J])
        m, why = K.read_person(raw, K.to_sent(ref2.mean(0), e), e["offset"])
        if m is None:
            by.setdefault(e["offset"], {})[e["view"]] = {"error": why, "e": e}; continue
        (k2,), _ = C.map_model(m["names"], [m["kp2"]])
        mod2 = K.to_frame(k2, e)
        depth = C.cam_z(cam, (J[C.IDX["left_hip"]] + J[C.IDX["right_hip"]]) / 2)
        hpx = cam["focal"] * href / depth
        d = np.linalg.norm(mod2 - ref2, axis=1)
        core = [C.IDX[n] for n in C.OURS if n not in C.ARMS]        # arms excluded: ours is known to be short there
        by.setdefault(e["offset"], {})[e["view"]] = {
            "e": e, "cam": cam, "J": J, "ref2": ref2, "mod2": mod2, "hpx": hpx, "n_people": m["n_people"],
            "d_core_pct": float(d[core].mean() / hpx * 100), "d_all_pct": float(d.mean() / hpx * 100)}
    return by


def process_run(name, run_dir, ref, views, href):
    by = moment_inputs(run_dir, ref, views, href)
    moments = {}
    for o in sorted(by):
        v = by[o]
        rec = {"offset": o, "phase": C.phase(ref[o])}
        if "live" not in v or "side" not in v or "error" in v["live"] or "error" in v["side"]:
            rec["skip"] = "missing/failed answer"; moments[o] = rec; continue
        L, S = v["live"], v["side"]
        if np.isnan(L["mod2"]).any() or np.isnan(S["mod2"]).any():
            rec["skip"] = "some joints have no model counterpart"; moments[o] = rec; continue
        rec.update(core_pct_live=round(L["d_core_pct"], 1), core_pct_side=round(S["d_core_pct"], 1),
                   n_people_live=L["n_people"], n_people_side=S["n_people"])
        flagged = [w for w, d in (("live", L), ("side", S)) if d["d_core_pct"] > FLAG_FRAC * 100]
        rec["flagged_views"] = flagged
        rec["_L"], rec["_S"] = L, S
        if flagged:
            rec["skip"] = "picked person is not him in " + "+".join(flagged); moments[o] = rec; continue
        camL, camS = L["cam"], S["cam"]
        kL, kS = L["mod2"].copy(), S["mod2"].copy()
        # relative left/right between the views, by reprojection residual only
        rel = {}
        for cn, chain in CHAINS.items():
            ii = [C.IDX[n] for n in chain]
            costs = {}
            for opt, kS_try in (("straight", kS), ("swapped", swap_chain(kS, chain))):
                X, rA, rB = tri_all(camL, kL, camS, kS_try)
                costs[opt] = float((rA[ii] + rB[ii]).sum())
            pure = "swapped" if costs["swapped"] < costs["straight"] else "straight"
            amb = abs(costs["swapped"] - costs["straight"]) < AMBIG_PX      # a tie: the two options cannot be told apart by reprojection
            pick = "straight" if amb else pure                              # on a tie keep the model's own labels
            rel[cn] = {"pick": pick, "pure_rule_pick": pure, "ambiguous": bool(amb), "cost_straight_px": round(costs["straight"], 1), "cost_swapped_px": round(costs["swapped"], 1),
                       "margin_px": round(abs(costs["swapped"] - costs["straight"]), 1)}
            if pick == "swapped":
                kS = swap_chain(kS, chain)
        X, rA, rB = tri_all(camL, kL, camS, kS)
        J = L["J"]
        # naming of sides against ours (3D, whole chain, both views together)
        fix = {}
        for cn, chain in CHAINS.items():
            ii = [C.IDX[n] for n in chain]
            straight = np.linalg.norm(X[ii] - J[ii], axis=1).sum(); sw = np.linalg.norm(swap_chain(X, chain)[ii] - J[ii], axis=1).sum()
            fix[cn] = bool(sw < straight)
            if fix[cn]:
                X, rA, rB = swap_chain(X, chain), swap_chain(rA[:, None], chain)[:, 0], swap_chain(rB[:, None], chain)[:, 0]
                kL, kS = swap_chain(kL, chain), swap_chain(kS, chain)
            rel[cn]["relabelled_vs_ours"] = fix[cn]
            rel[cn]["ours_dist_straight_cm"] = round(float(straight / len(ii) * 100), 1); rel[cn]["ours_dist_swapped_cm"] = round(float(sw / len(ii) * 100), 1)
        hip = (J[C.IDX["left_hip"]] + J[C.IDX["right_hip"]]) / 2
        dA = (hip - np.array(camL["position"])); dB = (hip - np.array(camS["position"]))
        dA /= np.linalg.norm(dA); dB /= np.linalg.norm(dB)
        u = dA + dB; u /= np.linalg.norm(u)
        rec.update(X=X, J=J, resL=rA, resS=rB, kL=kL, kS=kS, u=u, cam_angle_deg=float(np.degrees(np.arccos(np.clip(dA @ dB, -1, 1)))), lr=rel)
        rec["swap_between_views"] = [cn for cn in CHAINS if rel[cn]["pick"] == "swapped"]
        rec["relabelled_vs_ours"] = [cn for cn in CHAINS if fix[cn]]
        moments[o] = rec
    return moments


# ------------------------------------------------------------------------------------------------ stats
def st(v, p90=True):
    v = np.array([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return None
    d = {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean())}
    if p90:
        d["p90"] = float(np.percentile(v, 90))
    return d


def joint_rows(moments):
    rows = []
    for o, r in moments.items():
        if "X" not in r:
            continue
        for j, n in enumerate(C.OURS):
            e = r["X"][j] - r["J"][j]
            al = float(e @ r["u"])
            rows.append({"offset": o, "phase": r["phase"], "joint": n, "res": [float(r["resL"][j]), float(r["resS"][j])],
                         "err_cm": float(np.linalg.norm(e) * 100), "along_cm": al * 100, "across_cm": float(np.linalg.norm(e - al * r["u"]) * 100),
                         "dz_cm": float(e[2] * 100), "d2_px": float(np.mean([np.linalg.norm(r["kL"][j] - r["_L"]["ref2"][j]), np.linalg.norm(r["kS"][j] - r["_S"]["ref2"][j])]))})
    return rows


def group_stats(rows):
    out = {}
    names = {**GROUPS, **{k: sum((GROUPS[g] for g in v), []) for k, v in ROLLUPS.items()}}
    for gname, joints in names.items():
        for ph in PHASES + ["all"]:
            sel = [r for r in rows if r["joint"] in joints and (ph == "all" or r["phase"] == ph)]
            res = [x for r in sel for x in r["res"]]
            out[f"{gname}|{ph}"] = {"resid_px": st(res), "err_cm": st([r["err_cm"] for r in sel]), "along_cm": st([abs(r["along_cm"]) for r in sel]),
                                    "across_cm": st([r["across_cm"] for r in sel]), "d2_px": st([r["d2_px"] for r in sel])}
    return out


def bone_len(X, a, b):
    return float(np.linalg.norm(X[C.IDX[a]] - X[C.IDX[b]]))


def bone_table(moments):
    ms = [r for r in moments.values() if "X" in r]
    out = {}
    specs = dict(C.BONES)
    specs["spine (neck-hip mid)"] = None
    specs["head-neck"] = [("head", "neck")]
    for name, pairs in specs.items():
        res = {}
        for who in ("ours", "tri"):
            sds, means, rels = [], [], []
            plist = pairs if pairs else [("neck", "mid")]
            for p in plist:
                if pairs:
                    ln = [bone_len(r["J" if who == "ours" else "X"], *p) for r in ms]
                else:
                    ln = [float(np.linalg.norm(r["J" if who == "ours" else "X"][C.IDX["neck"]] - (r["J" if who == "ours" else "X"][C.IDX["left_hip"]] + r["J" if who == "ours" else "X"][C.IDX["right_hip"]]) / 2)) for r in ms]
                ln = np.array(ln); sds.append(ln.std() * 100); means.append(ln.mean() * 100); rels.append(ln.std() / ln.mean() * 100)
            res[who] = {"std_cm": float(np.mean(sds)), "mean_cm": float(np.mean(means)), "rel_std_pct": float(np.mean(rels))}
        out[name] = res
    return out


def hip_rows(moments):
    out = []
    for o, r in sorted(moments.items()):
        if "X" not in r:
            continue
        ht, ho = (r["X"][C.IDX["left_hip"]] + r["X"][C.IDX["right_hip"]]) / 2, C.hip_mid(dict(zip(C.OURS, r["J"])))
        e = ht - ho; al = float(e @ r["u"])
        out.append({"offset": o, "phase": r["phase"], "hip_z_ours": float(ho[2]), "hip_z_tri": float(ht[2]), "dz_cm": float(e[2] * 100),
                    "xy_cm": float(np.linalg.norm(e[:2]) * 100), "along_cm": al * 100, "across_cm": float(np.linalg.norm(e - al * r["u"]) * 100),
                    "ours_xy": ho[:2].round(2).tolist(), "tri_xy": ht[:2].round(2).tolist()})
    return out


# ------------------------------------------------------------------------------------------------ independent marks
def load_marks_avg():
    """{(view, k, joint): xy} averaged over duplicates in different mark files."""
    acc = {}
    for f in sorted(glob.glob(str(ROOT / "experiments/first_kick/marks/bicycle/*_dense.json"))):
        if "before" in f:
            continue
        for m in json.load(open(f))["marks"]:
            acc.setdefault((m["view"], int(m["offset"] if "offset" in m else m["k"]), m["joint"]), []).append(np.array(m["xy"], float))
    return {k: np.mean(v, axis=0) for k, v in acc.items()}, {k: len(v) for k, v in acc.items()}


PAIRS3 = {"hip": ("right_hip", "left_hip"), "ank": ("right_ankle", "left_ankle")}   # kick = right leg; order only matters for a/b assignment
MARK_GROUP = {"head": "head_neck", "neck": "head_neck", "reach_sho": "shoulders", "other_sho": "shoulders", "reach_elb": "elbows", "other_elb": "elbows",
              "reach_wri": "wrists", "other_wri": "wrists", "kick_hip": "hips", "trail_hip": "hips", "kick_knee": "knees", "trail_knee": "knees",
              "kick_ank": "ankles", "trail_ank": "ankles", "kick_toe": "toes", "trail_toe": "toes"}


def mark_errors(runs_moments, views, ref, marks, tol=0.6):
    """List of per-mark records with the pixel error of ours, each triangulated run and (live/side) the model's own 2D."""
    mom_offs = sorted(runs_moments["native"])
    recs = []
    for (v, k, j), xy in sorted(marks.items()):
        r = views.get(v, {}).get(str(k))
        if not r or r.get("real_offset") is None or not r.get("camera"):
            continue
        o = min(mom_offs, key=lambda o: abs(r["real_offset"] - o))
        if abs(r["real_offset"] - o) > tol:
            continue
        cam = r["camera"]
        Jo = ref[o]
        Xk = {C.RAW[n]: Jo[n] for n in C.OURS}
        hpx = PC.height_px(cam, Xk)
        rec = {"view": v, "k": k, "moment": o, "joint": j, "phase": C.phase(Jo), "hpx": float(hpx), "xy": xy.tolist()}

        def body_of(rn):
            rr = runs_moments[rn][o]
            return None if "X" not in rr else rr

        def proj_name(J3, name):
            """-> pixel of joint 'name' (kick name or head/neck) from a dict {our name: xyz}; None if behind camera."""
            on = INV[name] if name in INV else name
            p = C.project(cam, J3[on]); return p

        def err_for(J3, pix_fn):
            if j in INV or j in ("head", "neck"):
                p = pix_fn(j)
                return None if p is None else float(np.linalg.norm(p - xy))
            return None

        # joint names of pair marks (camcheck): hip_a/hip_b/ank_a/ank_b
        base, side = (j[:-2], j[-1]) if j[-2:-1] == "_" and j[:-2] in PAIRS3 and j[-1] in "ab" else (None, None)
        recs.append(rec)
        sources = {"ours": {n: Jo[n] for n in C.OURS}}
        for rn in runs_moments:
            rr = body_of(rn)
            if rr is not None:
                sources[f"tri_{rn}"] = {n: rr["X"][C.IDX[n]] for n in C.OURS}
        errs = {}
        for sname, J3 in sources.items():
            if base is None:
                if j not in INV and j not in ("head", "neck"):
                    continue
                p = C.project(cam, J3[INV.get(j, j)])
                errs[sname] = None if p is None else float(np.linalg.norm(p - xy))
            else:
                errs[sname] = ("pair", [C.project(cam, J3[n]) for n in PAIRS3[base]], side)
        rec["errs"] = errs
        rec["_pairs"] = base
        # model's own 2D in this view (only live/side and only the moment's exact view)
        if v in ("live", "side") and base is None:
            for rn in runs_moments:
                rr = body_of(rn)
                if rr is not None and abs(r["real_offset"] - o) <= tol and k == o:
                    idx = C.IDX[INV.get(j, j)]
                    rec["errs"][f"model2d_{rn}"] = float(np.linalg.norm((rr["kL"] if v == "live" else rr["kS"])[idx] - xy))
    return recs


def finalize_pair_errors(recs, marks):
    """camcheck-style a/b marks: left/right not asserted, so take the better pairing of the two projected joints against the two marks
    (as experiments/ball/ball_track/playercheck.py does); a single a-or-b mark uses the nearer projected joint."""
    by = {}
    for rec in recs:
        if rec["_pairs"] is None:
            continue
        by.setdefault((rec["view"], rec["k"], rec["_pairs"]), {})[rec["joint"][-1]] = rec
    for (v, k, base), d in by.items():
        for sname in d[next(iter(d))]["errs"]:
            if sname.startswith("model2d"):
                continue
            P = [None if x is None else x for x in d[next(iter(d))]["errs"][sname][1]]
            if any(p is None for p in P):
                continue
            if len(d) == 2:
                xa, xb = np.array(d["a"]["xy"]), np.array(d["b"]["xy"])
                e1 = np.linalg.norm(P[0] - xa) + np.linalg.norm(P[1] - xb); e2 = np.linalg.norm(P[1] - xa) + np.linalg.norm(P[0] - xb)
                pa, pb = (P[0], P[1]) if e1 <= e2 else (P[1], P[0])
                d["a"]["errs"][sname] = float(np.linalg.norm(pa - xa)); d["b"]["errs"][sname] = float(np.linalg.norm(pb - xb))
            else:
                (s, rec), = d.items()
                rec["errs"][sname] = float(min(np.linalg.norm(P[0] - np.array(rec["xy"])), np.linalg.norm(P[1] - np.array(rec["xy"]))))
    for rec in recs:
        rec["errs"] = {k: v for k, v in rec["errs"].items() if not isinstance(v, tuple)}


def mark_group(j):
    if j in MARK_GROUP:
        return MARK_GROUP[j]
    if j.startswith("hip_"):
        return "hips"
    if j.startswith("ank_"):
        return "ankles"
    return None


def mark_tables(recs):
    out = {}
    for cls, sel_v in (("other views (front, low, goal)", lambda v: v not in ("live", "side")), ("in-view (live, side)", lambda v: v in ("live", "side"))):
        for g in list(GROUPS) + list(ROLLUPS):
            gset = {g} if g in GROUPS else set(ROLLUPS[g])
            sel = [r for r in recs if sel_v(r["view"]) and mark_group(r["joint"]) in gset and r["errs"].get("ours") is not None]
            if not sel:
                continue
            d = {"n": len(sel), "n_moments": len({r["moment"] for r in sel}), "marks_per_view": {v: sum(1 for r in sel if r["view"] == v) for v in sorted({r["view"] for r in sel})}}
            d["ours_px"] = st([r["errs"]["ours"] for r in sel]); d["ours_pct"] = st([100 * r["errs"]["ours"] / r["hpx"] for r in sel])
            for rn in ("native", "zoom4"):
                key = f"tri_{rn}"
                both = [r for r in sel if r["errs"].get(key) is not None]
                d[key] = {"n": len(both), "px": st([r["errs"][key] for r in both]), "pct": st([100 * r["errs"][key] / r["hpx"] for r in both]),
                          "ours_px_same": st([r["errs"]["ours"] for r in both]),
                          "tri_closer": int(sum(1 for r in both if r["errs"][key] < r["errs"]["ours"])),
                          "ours_closer": int(sum(1 for r in both if r["errs"][key] > r["errs"]["ours"]))}
                m2 = [r for r in sel if r["errs"].get(f"model2d_{rn}") is not None]
                if m2:
                    d[f"model2d_{rn}"] = {"n": len(m2), "px": st([r["errs"][f"model2d_{rn}"] for r in m2]), "ours_px_same": st([r["errs"]["ours"] for r in m2])}
            out[f"{cls}|{g}"] = d
    return out


# ------------------------------------------------------------------------------------------------ report
def fmt(d, key=None, p90=True, nd=1):
    if not d:
        return "-"
    s = f"{d['median']:.{nd}f}"
    if p90 and "p90" in d:
        s += f" ({d['p90']:.{nd}f})"
    return s + f" [{d['n']}]"


def table(gs, metric, p90=True, nd=1):
    names = list(GROUPS) + list(ROLLUPS)
    L = ["| group | upright | airborne inverted | ground | all |", "|---|---|---|---|---|"]
    for g in names:
        L.append(f"| {g} | " + " | ".join(fmt(gs[f"{g}|{ph}"][metric], p90=p90, nd=nd) for ph in PHASES + ["all"]) + " |")
    return "\n".join(L)


def write_summary(S):
    L = ["# SAM 3D Body 2D joints + our cameras -> 3D (two views, live + side)", "",
         "Cells show median (p90) [n] unless noted. n counts joint-moments (or residuals: two per joint-moment). 'ours' = scene/kick.json via common.load_reference, "
         "which is NOT ground truth, least of all for arms. The two cameras are only about "
         f"{S['cam_angle_median_deg']:.0f} degrees apart at the hips (median over moments; range {S['cam_angle_min_deg']:.0f}-{S['cam_angle_max_deg']:.0f}), so depth along "
         "their shared direction is weak.", ""]
    L += ["## 0. Person picking and moments used", ""]
    for rn, ms in S["moments"].items():
        L.append(f"**{rn}**: " + ", ".join(f"{o:+d}" for o in S["used"][rn]) + f"  ({len(S['used'][rn])} of 20 triangulated). Skipped: " +
                 ("; ".join(f"{o:+d} ({m['skip']}; core 2D distance to ours live {m.get('core_pct_live', '?')}% / side {m.get('core_pct_side', '?')}% of height; people in crop live {m.get('n_people_live', '?')} / side {m.get('n_people_side', '?')})"
                             for o, m in ms.items() if "skip" in m) or "none") + ".")
    L += ["", "Flag rule: mean distance of the picked person's 2D joints (head, neck, hips, knees, ankles, toes; arms excluded because ours is short there) to ours, "
          f"above {int(FLAG_FRAC * 100)}% of his projected height, in either view. Per-moment values are in the table in section 5.", ""]
    for rn in S["moments"]:
        gs = S["group_stats"][rn]
        L += [f"## 1-2. Run: {rn}", "", "### (a) Reprojection residual of the triangulated point, px (both views pooled)", table(gs, "resid_px"), "",
              "### (b) 3D distance to our reference body, cm", table(gs, "err_cm"), "",
              "Split of that error (absolute value along the cameras' shared viewing direction / magnitude across it), median cm:", "",
              "| group | along (all phases) | across (all phases) | along upright | along airborne | along ground |", "|---|---|---|---|---|---|"]
        for g in list(GROUPS) + list(ROLLUPS):
            L.append(f"| {g} | {fmt(gs[f'{g}|all']['along_cm'], p90=False)} | {fmt(gs[f'{g}|all']['across_cm'], p90=False)} | " +
                     " | ".join(fmt(gs[f'{g}|{ph}']['along_cm'], p90=False) for ph in PHASES) + " |")
        L += ["", "Single-view agreement for reference: median pixel distance between the model's own 2D joints and ours' projection (the two views averaged):", "",
              table(gs, "d2_px", p90=False), ""]
        L += [f"### (c) Bone-length constancy over the {len(S['used'][rn])} moments ({rn})",
              "std across moments, cm (and as % of the mean length); mean length cm. Ours was fitted with SHARED bone lengths (left=right, soft prior sigma 3 cm, see experiments/first_kick/sequence/fit.py), "
              "so its constancy is partly by construction; the triangulated body has no bone prior at all.", "",
              "| bone | ours std cm (rel %) | tri std cm (rel %) | ours mean cm | tri mean cm |", "|---|---|---|---|---|"]
        for b, d in S["bones"][rn].items():
            L.append(f"| {b} | {d['ours']['std_cm']:.1f} ({d['ours']['rel_std_pct']:.1f}%) | {d['tri']['std_cm']:.1f} ({d['tri']['rel_std_pct']:.1f}%) | {d['ours']['mean_cm']:.1f} | {d['tri']['mean_cm']:.1f} |")
        L += ["", f"### (d) Hip midpoint: height and position on the pitch ({rn})", "",
              "| moment | phase | hip z ours m | hip z tri m | dz cm | horizontal xy offset cm | along cm | across cm |", "|---|---|---|---|---|---|---|---|"]
        for h in S["hips"][rn]:
            L.append(f"| {h['offset']:+d} | {h['phase']} | {h['hip_z_ours']:.2f} | {h['hip_z_tri']:.2f} | {h['dz_cm']:+.0f} | {h['xy_cm']:.0f} | {h['along_cm']:+.0f} | {h['across_cm']:.0f} |")
        hs = S["hips"][rn]
        L += ["", f"Hip height |dz| median {np.median([abs(h['dz_cm']) for h in hs]):.0f} cm (signed median {np.median([h['dz_cm'] for h in hs]):+.0f}); horizontal offset median "
              f"{np.median([h['xy_cm'] for h in hs]):.0f} cm; along {np.median([abs(h['along_cm']) for h in hs]):.0f} / across {np.median([h['across_cm'] for h in hs]):.0f} cm (medians of absolute values).", ""]
    L += ["## 3. Left/right", ""]
    for rn in S["moments"]:
        L.append(f"**{rn}**:")
        for o, r in S["moments"][rn].items():
            if "lr" not in r:
                continue
            bits = []
            for cn, d in r["lr"].items():
                tag = []
                if d["ambiguous"]:
                    tag.append(f"TIE between straight/swapped by reprojection (margin {d['margin_px']} px summed); kept the model's labels (the pure lowest-residual rule would have picked {d['pure_rule_pick']})")
                if d["pick"] == "swapped":
                    tag.append(f"SWAPPED between views (residual {d['cost_swapped_px']} vs {d['cost_straight_px']} px summed)")
                if d["relabelled_vs_ours"]:
                    tag.append(f"relabelled to match ours (3D mean {d['ours_dist_swapped_cm']} vs {d['ours_dist_straight_cm']} cm)")
                if tag:
                    bits.append(f"{cn}: " + "; ".join(tag))
            if bits:
                L.append(f"- {o:+d} ({r['phase']}): " + " | ".join(bits))
        n_sw = sum(1 for r in S["moments"][rn].values() if "lr" in r and r["swap_between_views"]); n_rl = sum(1 for r in S["moments"][rn].values() if "lr" in r and r["relabelled_vs_ours"])
        L.append(f"- totals: {n_sw} moments with a chain swapped between the views; {n_rl} moments with a chain relabelled against ours.")
        marg = [d["margin_px"] for r in S["moments"][rn].values() if "lr" in r for d in r["lr"].values()]
        L.append(f"- residual margin between the straight and swapped options (px, summed over the chain): median {np.median(marg):.0f}, min {min(marg):.0f}.")
        L.append("")
    L += ["## 4. Independent check: by-eye marks (experiments/first_kick/marks/bicycle/*_dense.json)", "",
          "Both bodies projected through that view's own solved camera at the moment's time; error = pixels to the mark (and % of his projected height). Marks are matched to a moment when the "
          "view's real_offset is within 0.6 frame of the moment. Several mark files holding the same (view, frame, joint) are averaged. 'tri closer' counts marks where the triangulated body "
          "is nearer the mark than ours. The 'in-view' rows use marks in the same two views the model saw (live, side) so are NOT independent of the model's picture, and ours was "
          "built from hand marks of this kind, so they are likely to favour ours; they are listed because they are the only place wrists/elbows are covered.", ""]
    for cls in ("other views (front, low, goal)", "in-view (live, side)"):
        L += [f"### {cls}", "", "| group | n marks (views) | moments | ours px median [mean] | tri native px | tri zoom4 px | tri closer than ours (native / zoom4) | model's own 2D (native) px vs ours on same marks |", "|---|---|---|---|---|---|---|---|"]
        for g in list(GROUPS) + list(ROLLUPS):
            d = S["marks"].get(f"{cls}|{g}")
            if not d:
                continue
            m2 = d.get("model2d_native")
            L.append(f"| {g} | {d['n']} ({', '.join(f'{v}:{c}' for v, c in d['marks_per_view'].items())}) | {d['n_moments']} | {d['ours_px']['median']:.1f} [{d['ours_px']['mean']:.1f}] | "
                     + " | ".join((f"{d[f'tri_{rn}']['px']['median']:.1f} [{d[f'tri_{rn}']['px']['mean']:.1f}] (n={d[f'tri_{rn}']['n']}, ours on those {d[f'tri_{rn}']['ours_px_same']['median']:.1f})" if d[f"tri_{rn}"]["n"] else "-") for rn in ("native", "zoom4"))
                     + f" | {d['tri_native']['tri_closer']}/{d['tri_native']['n']} ; {d['tri_zoom4']['tri_closer']}/{d['tri_zoom4']['n']} | "
                     + (f"{m2['px']['median']:.1f} vs {m2['ours_px_same']['median']:.1f} (n={m2['n']})" if m2 else "-") + " |")
        L.append("")
    L += ["Arms: " + S["arms_note"], ""]
    L += ["## 5. Per-moment overview (native run)", "", "| moment | phase | core 2D dist to ours % height live / side | skip | median joint 3D err cm | median resid px | swaps between views | relabelled vs ours |", "|---|---|---|---|---|---|---|---|"]
    for o, r in S["moments"]["native"].items():
        if "X" in r:
            e = np.linalg.norm(r["X"] - r["J"], axis=1) * 100
            L.append(f"| {o:+d} | {r['phase']} | {r['core_pct_live']} / {r['core_pct_side']} | - | {np.median(e):.1f} | {np.median(np.r_[r['resL'], r['resS']]):.1f} | {','.join(r['swap_between_views']) or '-'} | {','.join(r['relabelled_vs_ours']) or '-'} |")
        else:
            L.append(f"| {o:+d} | {r['phase']} | {r.get('core_pct_live', '?')} / {r.get('core_pct_side', '?')} | {r['skip']} | - | - | - | - |")
    L += ["", "## 6. Zoom effect (per-joint 3D error to ours, all joints, moments used in both runs)", S["zoom_note"], ""]
    (OUT / "summary.md").write_text("\n".join(L))


# ------------------------------------------------------------------------------------------------ figure
def figure(runs_moments, ref, views):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nat = runs_moments["native"]
    ok = [o for o in nat if "X" in nat[o]]
    air = [o for o in ok if nat[o]["phase"] == "airborne_inverted"]
    ground = [o for o in ok if nat[o]["phase"] == "ground"]
    pick = [o for o in [-26] + air[:3] + ground[:1] + [-78] if o in ok]
    cap = cv2.VideoCapture(str(ROOT / "video/pulisic-bicycle-kick.mp4"))
    fig = plt.figure(figsize=(19, 17)); gs = fig.add_gridspec(4, 6, height_ratios=[1.15, 1.15, 0.9, 0.9], hspace=0.12, wspace=0.12)

    def draw(ax, P, col, lw=1.6, ms=3.5):
        for a, b in C.SKEL:
            ax.plot([P[C.IDX[a]][0], P[C.IDX[b]][0]], [P[C.IDX[a]][1], P[C.IDX[b]][1]], color=col, lw=lw)
        ax.scatter(P[:, 0], P[:, 1], s=ms ** 2, color=col, zorder=3)
    for n, o in enumerate(pick):
        r = nat[o]; L = r["_L"]; e = L["e"]; cam = L["cam"]
        cap.set(1, e["frame"]); ok_, fr = cap.read()
        ours = L["ref2"]; model = r["kL"]; tri = np.array([C.project(cam, x) if C.project(cam, x) is not None else [np.nan, np.nan] for x in r["X"]])
        allp = np.vstack([ours, model, tri]); lo = np.nanmin(allp, 0) - 22; hi = np.nanmax(allp, 0) + 22
        ax = fig.add_subplot(gs[n // 3, (n % 3) * 2:(n % 3) * 2 + 2])
        ax.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), interpolation="lanczos"); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1])
        draw(ax, ours, "#2fd04a"); draw(ax, model, "#e8322a", lw=3.2, ms=5); draw(ax, tri, "#2b6df5", lw=1.1, ms=2.5)
        ax.set_title(f"live {o:+d}  ({r['phase'].replace('_', ' ')})   median 3D diff {np.median(np.linalg.norm(r['X'] - r['J'], axis=1) * 100):.0f} cm", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    p3 = [o for o in [-26, air[1] if len(air) > 1 else None, ground[0] if ground else None] if o in ok]
    for n, o in enumerate(p3):
        r = nat[o]; u = r["u"].copy(); uh = np.array([u[0], u[1], 0]); uh /= np.linalg.norm(uh); sv = np.array([-uh[1], uh[0], 0])
        c0 = (r["J"][C.IDX["left_hip"]] + r["J"][C.IDX["right_hip"]]) / 2
        for col, (nm, a) in enumerate((("across the cameras' view direction", sv), ("along the view direction (weak)", uh))):
            ax = fig.add_subplot(gs[2:, n * 2 + col])
            for P, c, lab in ((r["J"], "#2fd04a", "ours"), (r["X"], "#2b6df5", "triangulated")):
                Q = np.c_[(P - c0) @ a, P[:, 2]]
                for p, q in C.SKEL:
                    ax.plot([Q[C.IDX[p], 0], Q[C.IDX[q], 0]], [Q[C.IDX[p], 1], Q[C.IDX[q], 1]], color=c, lw=2, label=lab if (p, q) == C.SKEL[0] else None)
                ax.scatter(Q[:, 0], Q[:, 1], s=10, color=c)
            ax.set_aspect("equal", adjustable="datalim"); ax.set_title(f"{o:+d}: {nm}", fontsize=9); ax.grid(alpha=0.25); ax.set_xlabel("m from our hip"); ax.set_ylabel("height m") if col == 0 else None
            if n == 0 and col == 0:
                ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Top: live crop. green = ours, red = SAM 3D Body 2D (this view), blue = triangulated from live+side with our cameras, reprojected here (native crops).\nBottom: ours (green) vs triangulated (blue), seen across and along the cameras' shared direction.", fontsize=12, y=0.93)
    tmp = OUT / "_tri.png"
    fig.savefig(tmp, dpi=100, bbox_inches="tight")
    im = cv2.imread(str(tmp)); cv2.imwrite(str(OUT / "tri.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88]); tmp.unlink()


# ------------------------------------------------------------------------------------------------ main
def main():
    OUT.mkdir(exist_ok=True)
    ref = C.load_reference(); views = C.load_views()
    href = float(np.median([K.height_of(np.array([ref[o][n] for n in C.OURS])) for o in ref if C.phase(ref[o]) == "upright"]))
    runs = {rn: process_run(rn, d, ref, views, href) for rn, d in RUNS.items()}
    S = {"href_m": href, "moments": {}, "used": {}, "group_stats": {}, "bones": {}, "hips": {}}
    angles = []
    for rn, ms in runs.items():
        rows = joint_rows(ms)
        S["moments"][rn] = ms; S["used"][rn] = [o for o, r in ms.items() if "X" in r]
        S["group_stats"][rn] = group_stats(rows); S["bones"][rn] = bone_table(ms); S["hips"][rn] = hip_rows(ms)
        angles += [r["cam_angle_deg"] for r in ms.values() if "X" in r]
    S["cam_angle_median_deg"], S["cam_angle_min_deg"], S["cam_angle_max_deg"] = float(np.median(angles)), float(min(angles)), float(max(angles))
    marks, cnt = load_marks_avg()
    recs = mark_errors({rn: {o: r for o, r in ms.items()} for rn, ms in runs.items()}, views, ref, marks)
    finalize_pair_errors(recs, marks)
    S["marks"] = mark_tables(recs)
    arm = [r for r in recs if mark_group(r["joint"]) in ("elbows", "wrists", "shoulders")]
    S["arms_note"] = ("arm marks (elbow/wrist/shoulder) that fall on a moment: " + (", ".join(f"{r['view']} {r['moment']:+d} {r['joint']}" for r in arm) or "none") +
                      f". That is {len(arm)} marks, all in live/side (the model's own views) and none in front/low/goal; arms are NOT independently covered, "
                      "and a handful of marks cannot settle which arm is better.")
    # zoom effect
    both = [o for o in S["used"]["native"] if o in S["used"]["zoom4"]]
    de = []
    for o in both:
        a = np.linalg.norm(runs["native"][o]["X"] - runs["native"][o]["J"], axis=1) * 100; b = np.linalg.norm(runs["zoom4"][o]["X"] - runs["zoom4"][o]["J"], axis=1) * 100
        de.append((o, float(np.median(a)), float(np.median(b)), float(np.median(np.linalg.norm(runs["native"][o]["X"] - runs["zoom4"][o]["X"], axis=1) * 100))))
    S["zoom_note"] = ("| moment | median err native cm | median err zoom4 cm | median native-vs-zoom4 triangulated difference cm |\n|---|---|---|---|\n" +
                      "\n".join(f"| {o:+d} | {a:.1f} | {b:.1f} | {d:.1f} |" for o, a, b, d in de) +
                      f"\n\nOver {len(de)} moments: native median {np.median([x[1] for x in de]):.1f} cm, zoom4 median {np.median([x[2] for x in de]):.1f} cm.")
    S["zoom_pairs"] = de
    write_summary(S)
    figure({rn: ms for rn, ms in runs.items()}, ref, views)
    # json (drop big arrays / camera dicts)
    def clean(ms):
        o = {}
        for k, r in ms.items():
            o[str(k)] = {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in r.items() if not kk.startswith("_")}
        return o
    J = {"href_m": href, "moments": {rn: clean(ms) for rn, ms in S["moments"].items()}, "group_stats": S["group_stats"], "bones": S["bones"], "hips": S["hips"],
         "marks_tables": S["marks"], "mark_records": [{k: v for k, v in r.items() if not k.startswith("_")} for r in recs], "zoom_pairs": S["zoom_pairs"]}
    (OUT / "results.json").write_text(json.dumps(J, indent=1, default=float))
    print((OUT / "summary.md").read_text()[:6000])


if __name__ == "__main__":
    main()
