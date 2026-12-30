"""N-view (2 or 3) triangulation of SAM 3D Body's 2D joints with OUR solved cameras, compared with our reference body.

  uv run -q --with matplotlib python experiments/body/baseline/sam3d/triangulate_n.py [--out experiments/body/baseline/sam3d/out_kick] [--dest experiments/body/baseline/sam3d/tri_kick]

Reads (never writes) <out>/index.json, <out>/raw/*.json, <out>/crops/*.jpg, scene/kick.json, experiments/ball/ball_track/cameras.json. Writes only <dest>/.
No network.

Per moment, with whatever raw answers exist: each view's model 2D joints (our 16) -> frame pixels -> rays through that view's camera (radial k1/k2 undone,
common.cam_dir) -> linear least-squares point -> soft-L1 reprojection refinement over all views that have the joint.
Left/right: anatomical sides are labelled per view by the model. Per chain (legs 8 joints, arms 6 joints) every per-view flip assignment (first view fixed) is
scored by the summed reprojection residual of the consensus point; lowest wins; if it beats the all-as-labelled option by less than TIE_PX_PER_VIEW*n_views
the model's labels are kept (tie rule of triangulate.py). The global orientation (all views flipped together has the same cost) is taken from the
labels of the majority of views (fewest flips); with two views that is a tie, so those chains are named against our reference body, exactly as
triangulate.py does, and counted.
Outliers: with 3 views at a joint, the culprit is the view whose removal leaves the other two agreeing best; it is dropped if its 2D is further from their point
than DROP_ABS_FRAC of his pixel height AND DROP_Z expected standard deviations (2D noise propagated through the two views' geometry). At most one per joint.
Timing: every view uses common.load_views()[view][str(offset)] (the frame of that view's replay nearest the moment); entries carry real_offset (sub-frame
time of that frame). It is NOT corrected for (moment offset is used as the time for all views and for the speed); the magnitude is reported in summary.md.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import compare as K  # noqa: E402

FPS = C.FPS
FLAG_FRAC = 0.25            # picked person's core 2D joints further than this fraction of height from ours -> view dropped (as triangulate.py)
TIE_PX_PER_VIEW = 1.5       # left/right tie margin: 3 px for two views (as triangulate.py), 4.5 px for three
F_SCALE = 2.0               # soft-L1 scale, px
DROP_ABS_FRAC = 0.06        # outlier view: held-out error above this fraction of the person's pixel height ...
DROP_Z = 5.0                # ... and more than this many expected standard deviations (propagated from SIGMA_PX through the other views' geometry)
SIGMA_PX = 3.0              # assumed 2D noise of the model's joints, px (about its median distance to our projected body)
GROUPS = {"head_neck": ["head", "neck"], "shoulders": ["left_shoulder", "right_shoulder"], "elbows": ["left_elbow", "right_elbow"],
          "wrists": ["left_wrist", "right_wrist"], "hips": ["left_hip", "right_hip"], "knees": ["left_knee", "right_knee"],
          "ankles": ["left_ankle", "right_ankle"], "toes": ["left_toe", "right_toe"]}
ROLLUPS = {"arms (sho+elb+wri)": ["shoulders", "elbows", "wrists"], "legs/feet (knee+ank+toe)": ["knees", "ankles", "toes"]}
CHAINS = {"legs": C.LEGS, "arms": C.ARMS}
VIEWS = ["live", "side", "front"]


def mirror(n):
    return n.replace("left", "right") if n.startswith("left") else n.replace("right", "left")


def swap_chain(arr, chain):
    out = arr.copy()
    for n in chain:
        out[C.IDX[n]] = arr[C.IDX[mirror(n)]]
    return out


# ------------------------------------------------------------------------------------------------ triangulation
def tri_point(cams, us, robust=True):
    """cams/us: lists (>=2) of camera dicts and full-frame pixels. -> X (3), per-view residual px (list)."""
    cs = [np.array(c["position"], float) for c in cams]
    ds = [C.unproject_dir(c, u) for c, u in zip(cams, us)]
    A = np.zeros((3, 3)); b = np.zeros(3)
    for c, d in zip(cs, ds):
        M = np.eye(3) - np.outer(d, d); A += M; b += M @ c
    X0 = np.linalg.solve(A, b)

    def res(X):
        r = []
        for cam, u in zip(cams, us):
            p = C.project(cam, X)
            r.extend((p - u) if p is not None else [1e3, 1e3])
        return np.array(r)
    sol = least_squares(res, X0, loss="soft_l1" if robust else "linear", f_scale=F_SCALE)
    r = res(sol.x).reshape(-1, 2)
    return sol.x, [float(np.hypot(*q)) for q in r]


def pred_sigma_px(cams_o, us_o, X, cam_h, sigma):
    """Std (px, 2-D, largest axis) of where the other views' point lands in the held-out view, given sigma px noise per 2D joint, plus the held-out view's own noise."""
    def stack(Xp):
        r = []
        for cam, u in zip(cams_o, us_o):
            p = C.project(cam, Xp); r.extend(p if p is not None else [1e3, 1e3])
        return np.array(r)
    Jm = np.zeros((2 * len(cams_o), 3)); eps = 1e-4
    for k in range(3):
        dx = np.zeros(3); dx[k] = eps
        Jm[:, k] = (stack(X + dx) - stack(X - dx)) / (2 * eps)
    try:
        covX = sigma ** 2 * np.linalg.inv(Jm.T @ Jm)
    except np.linalg.LinAlgError:
        return np.inf
    ph = lambda Xp: C.project(cam_h, Xp)
    if ph(X) is None:
        return np.inf
    Jh = np.zeros((2, 3))
    for k in range(3):
        dx = np.zeros(3); dx[k] = eps
        Jh[:, k] = (ph(X + dx) - ph(X - dx)) / (2 * eps)
    cov = Jh @ covX @ Jh.T + sigma ** 2 * np.eye(2)
    return float(np.sqrt(np.linalg.eigvalsh(cov).max()))


def tri_body(cams, K_, view_ids, joints=range(16)):
    """K_: {view: (16,2)}. Each joint uses every view in view_ids where it is finite. -> X (16,3), res {view: (16,)} (nan where unused), nviews (16,)"""
    X = np.full((16, 3), np.nan); res = {v: np.full(16, np.nan) for v in view_ids}; nv = np.zeros(16, int)
    for j in joints:
        vs = [v for v in view_ids if np.isfinite(K_[v][j]).all()]
        nv[j] = len(vs)
        if len(vs) < 2:
            continue
        x, r = tri_point([cams[v] for v in vs], [K_[v][j] for v in vs])
        X[j] = x
        for v, q in zip(vs, r):
            res[v][j] = q
    return X, res, nv


# ------------------------------------------------------------------------------------------------ input
def load_inputs(out_dir, ref, views, href):
    idx = json.loads((out_dir / "index.json").read_text())
    by = {}; counts = {"entries": len(idx["entries"]), "answered": 0, "failed": 0, "no_person": 0}
    for e in idx["entries"]:
        f = out_dir / "raw" / f"{e['id']}.json"
        if not f.exists():
            continue
        counts["answered"] += 1
        raw = json.loads(f.read_text())
        if not raw.get("ok"):
            counts["failed"] += 1; continue
        v, o = e["view"], e["offset"]
        if v not in views or str(o) not in views[v] or o not in ref:
            continue
        ent = views[v][str(o)]; cam = ent["camera"]
        J = np.array([ref[o][n] for n in C.OURS])
        ref2 = np.array([C.project(cam, x) for x in J])
        m, why = K.read_person(raw, K.to_sent(ref2.mean(0), e), o)
        if m is None:
            counts["no_person"] += 1; by.setdefault(o, {})[v] = {"error": why}; continue
        (k2,), _ = C.map_model(m["names"], [m["kp2"]])
        mod2 = K.to_frame(k2, e)
        hpx = cam["focal"] * href / C.cam_z(cam, (J[C.IDX["left_hip"]] + J[C.IDX["right_hip"]]) / 2)
        core = [C.IDX[n] for n in C.OURS if n not in C.ARMS]
        d = min((np.linalg.norm(m_ - ref2, axis=1) for m_ in (mod2, swap_chain(mod2, C.LEGS))), key=lambda x: np.nanmean(x[core]))   # a leg swap must not look like 'wrong person'
        by.setdefault(o, {})[v] = {"e": e, "cam": cam, "J": J, "ref2": ref2, "kp": mod2, "hpx": float(hpx), "n_people": m["n_people"],
                                   "core_pct": float(np.nanmean(d[core]) / hpx * 100), "real_offset": ent.get("real_offset"), "repeat": ent.get("repeat")}
    return by, counts


# ------------------------------------------------------------------------------------------------ per moment
def resolve_lr(cams, K0, vids, J):
    """-> flips {chain: {view: bool}}, info {chain: {...}}. Flip = that view's labels for the chain are swapped to match the consensus."""
    V = len(vids); flips = {}; info = {}
    for cn, chain in CHAINS.items():
        ii = [C.IDX[n] for n in chain]
        costs = {}
        for f in itertools.product((0, 1), repeat=V - 1):
            f = (0,) + f
            Kt = {v: (swap_chain(K0[v], chain) if fl else K0[v]) for v, fl in zip(vids, f)}
            _, res, _ = tri_body(cams, Kt, vids, joints=ii)
            costs[f] = float(np.nansum([res[v][ii] for v in vids]))
        straight = (0,) * V
        best = min(costs, key=costs.get)
        margin = costs[straight] - costs[best]
        amb = best != straight and margin < TIE_PX_PER_VIEW * V      # the lowest-residual option differs from the labels but not convincingly
        pick = straight if amb else best
        named_by = "model labels (majority)"
        comp = tuple(1 - x for x in pick)
        if sum(comp) < sum(pick):
            pick = comp
        elif sum(comp) == sum(pick) and pick != straight:      # two views, one swapped relative to the other: orientation unknown -> name vs ours
            Kt = {v: (swap_chain(K0[v], chain) if fl else K0[v]) for v, fl in zip(vids, pick)}
            X, _, _ = tri_body(cams, Kt, vids, joints=ii)
            d_a = np.linalg.norm(X[ii] - J[ii], axis=1).sum(); d_b = np.linalg.norm(swap_chain(X, chain)[ii] - J[ii], axis=1).sum()
            if d_b < d_a:
                pick = comp
            named_by = "ours (two views cannot orient the pair)"
        flips[cn] = dict(zip(vids, [bool(x) for x in pick]))
        info[cn] = {"flips": flips[cn], "tie": bool(amb), "margin_px": round(margin, 1), "best_cost_px": round(min(costs.values()), 1),
                    "straight_cost_px": round(costs[straight], 1), "named_by": named_by, "n_options": len(costs)}
    return flips, info


def process_moment(o, vd, ref, tie_stats):
    rec = {"offset": o, "phase": C.phase(ref[o])}
    ok = {v: d for v, d in vd.items() if "error" not in d}
    flagged = [v for v, d in ok.items() if d["core_pct"] > FLAG_FRAC * 100 or np.isnan(d["kp"]).all()]
    rec["flagged_views"] = flagged
    rec["core_pct"] = {v: round(d["core_pct"], 1) for v, d in ok.items()}
    rec["n_people"] = {v: d["n_people"] for v, d in ok.items()}
    use = [v for v in VIEWS if v in ok and v not in flagged]
    rec["views"] = use
    if len(use) < 2:
        rec["skip"] = f"fewer than 2 usable views (answers for {sorted(vd)}; flagged {flagged}; errors {[v for v in vd if 'error' in vd[v]]})"
        return rec
    cams = {v: ok[v]["cam"] for v in use}; J = ok[use[0]]["J"]
    K0 = {v: ok[v]["kp"].copy() for v in use}
    flips, info = resolve_lr(cams, K0, use, J)
    K1 = {}
    for v in use:
        a = K0[v]
        for cn, chain in CHAINS.items():
            if flips[cn][v]:
                a = swap_chain(a, chain)
        K1[v] = a
    # diagnostic only: would a global flip of the consensus be closer to ours? (not applied)
    X, res, nv = tri_body(cams, K1, use)
    glob = {}
    for cn, chain in CHAINS.items():
        ii = [C.IDX[n] for n in chain]
        a = np.linalg.norm(X[ii] - J[ii], axis=1).sum(); b = np.linalg.norm(swap_chain(X, chain)[ii] - J[ii], axis=1).sum()
        glob[cn] = bool(b < a); info[cn]["ours_prefers_global_flip"] = glob[cn]
    # outliers
    dropped = {}
    if len(use) >= 3:
        for j in range(16):
            vs = [v for v in use if np.isfinite(K1[v][j]).all()]
            if len(vs) < 3:
                continue
            cand = []
            for v in vs:
                others = [w for w in vs if w != v]
                xo, ro = tri_point([cams[w] for w in others], [K1[w][j] for w in others])
                p = C.project(cams[v], xo)
                held = np.inf if p is None else float(np.linalg.norm(p - K1[v][j]))
                sg = pred_sigma_px([cams[w] for w in others], [K1[w][j] for w in others], xo, cams[v], SIGMA_PX)
                cand.append((held / sg, held, v, float(np.mean(ro)), sg))
            # with one bad view every leave-one-out predicts badly; the culprit is the view whose removal leaves the other two agreeing best
            z, held, v, agree, sg = min(cand, key=lambda c: c[3])
            if z > DROP_Z and held > DROP_ABS_FRAC * ok[v]["hpx"]:
                dropped[C.OURS[j]] = {"view": v, "held_out_px": round(held, 1), "expected_sd_px": round(sg, 1), "z": round(z, 1), "others_agree_px": round(agree, 1)}
        Kd = {v: K1[v].copy() for v in use}
        for n, d in dropped.items():
            Kd[d["view"]][C.IDX[n]] = np.nan
        Xf, resf, nvf = tri_body(cams, Kd, use)
        # residual of the dropped view's 2D against the final point
        for n, d in dropped.items():
            j = C.IDX[n]; p = C.project(cams[d["view"]], Xf[j])
            resf[d["view"]][j] = np.nan if p is None else float(np.linalg.norm(p - K1[d["view"]][j]))
        X, res, nv = Xf, resf, nvf
    rec.update(X=X, J=J, res=res, nviews=nv, K1=K1, K0=K0, cams=cams, flips=flips, lr=info, dropped=dropped, ok=ok,
               hpx={v: ok[v]["hpx"] for v in use})
    for cn in CHAINS:
        tie_stats.append(info[cn]["tie"])
    return rec


def lovo(rec):
    """Held-out view checks for a moment with >=3 usable views. -> list of rows."""
    use = rec["views"]
    if len(use) < 3:
        return []
    rows = []
    for h in use:
        others = [v for v in use if v != h]
        X, _, nv = tri_body(rec["cams"], rec["K1"], others)
        for j in range(16):
            u = rec["K1"][h][j]
            if not np.isfinite(u).all():
                continue
            pt = C.project(rec["cams"][h], X[j]) if np.isfinite(X[j]).all() else None
            po = C.project(rec["cams"][h], rec["J"][j])
            if pt is None or po is None:
                continue
            rows.append({"offset": rec["offset"], "phase": rec["phase"], "held": h, "joint": C.OURS[j], "hpx": rec["hpx"][h],
                         "tri_px": float(np.linalg.norm(pt - u)), "ours_px": float(np.linalg.norm(po - u))})
    return rows


def own_rows(rec):
    """Ours projected into each used view vs the model's 2D there (all joints, all moments with >=2 views) - and the 3-view tri reprojection."""
    rows = []
    for v in rec["views"]:
        for j in range(16):
            u = rec["K1"][v][j]
            po = C.project(rec["cams"][v], rec["J"][j])
            if not np.isfinite(u).all() or po is None:
                continue
            rows.append({"offset": rec["offset"], "view": v, "joint": C.OURS[j], "hpx": rec["hpx"][v], "ours_px": float(np.linalg.norm(po - u))})
    return rows


# ------------------------------------------------------------------------------------------------ stats & report
def st(v):
    v = np.array([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return None
    return {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90))}


def fmt(d, nd=1, p90=True):
    if not d:
        return "-"
    s = f"{d['median']:.{nd}f}"
    if p90:
        s += f" ({d['p90']:.{nd}f})"
    return s + f" [{d['n']}]"


def group_sets():
    names = dict(GROUPS)
    for k, v in ROLLUPS.items():
        names[k] = sum((GROUPS[g] for g in v), [])
    return names


def foot_speed(series_by_off, joint):
    """Speed m/s at midpoints between consecutive moments (2 frames apart). -> {mid_offset: speed}"""
    out = {}
    offs = sorted(series_by_off)
    for a, b in zip(offs, offs[1:]):
        if b - a == 2:
            out[(a + b) / 2] = float(np.linalg.norm(series_by_off[b][C.IDX[joint]] - series_by_off[a][C.IDX[joint]]) / ((b - a) / FPS))
    return out


def bone_stats(bodies):
    """bodies: list of (16,3). -> {bone: {mean_cm, std_cm, rel_pct}} averaged over left/right where there are two"""
    out = {}
    specs = dict(C.BONES); specs["head-neck"] = [("head", "neck")]
    for name, pairs in list(specs.items()) + [("spine (neck-hip mid)", None)]:
        sds, ms, rs = [], [], []
        for p in (pairs or [None]):
            if p:
                ln = np.array([np.linalg.norm(B[C.IDX[p[0]]] - B[C.IDX[p[1]]]) for B in bodies])
            else:
                ln = np.array([np.linalg.norm(B[C.IDX["neck"]] - (B[C.IDX["left_hip"]] + B[C.IDX["right_hip"]]) / 2) for B in bodies])
            ln = ln[np.isfinite(ln)]
            sds.append(ln.std() * 100); ms.append(ln.mean() * 100); rs.append(ln.std() / ln.mean() * 100)
        out[name] = {"mean_cm": float(np.mean(ms)), "std_cm": float(np.mean(sds)), "rel_pct": float(np.mean(rs))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "out_kick"))
    ap.add_argument("--dest", default=str(HERE / "tri_kick"))
    a = ap.parse_args()
    out_dir = Path(a.out); dest = Path(a.dest)
    if not out_dir.is_absolute():
        out_dir = C.ROOT / out_dir
    if not dest.is_absolute():
        dest = C.ROOT / dest
    dest.mkdir(parents=True, exist_ok=True)
    ref = C.load_reference(); views = C.load_views()
    href = float(np.median([K.height_of(np.array([ref[o][n] for n in C.OURS])) for o in ref if C.phase(ref[o]) == "upright"]))
    by, counts = load_inputs(out_dir, ref, views, href)
    tie_stats = []
    recs = {o: process_moment(o, by[o], ref, tie_stats) for o in sorted(by)}
    good = {o: r for o, r in recs.items() if "X" in r}
    skipped = {o: r["skip"] for o, r in recs.items() if "skip" in r}
    nviews_hist = {}
    for r in good.values():
        nviews_hist[len(r["views"])] = nviews_hist.get(len(r["views"]), 0) + 1
    print(f"{out_dir.name}: {counts}; moments with any answer {len(recs)}; triangulated {len(good)} ({nviews_hist}); skipped {len(skipped)}")
    if not good:
        (dest / "summary.md").write_text(f"# no triangulable moments yet\n\n{counts}\n{skipped}\n")
        return
    offs = sorted(good)
    # ---------------- distances to ours
    gs = group_sets(); dist = {}          # offset -> (16,) cm
    for o in offs:
        dist[o] = np.linalg.norm(good[o]["X"] - good[o]["J"], axis=1) * 100
    gstat = {}
    for g, js in gs.items():
        ii = [C.IDX[j] for j in js]
        for ph in ("upright", "airborne_inverted", "ground", "all"):
            vals = [dist[o][i] for o in offs for i in ii if ph == "all" or good[o]["phase"] == ph]
            gstat[f"{g}|{ph}"] = st(vals)
    gcurve = {g: {o: float(np.nanmean([dist[o][C.IDX[j]] for j in js])) for o in offs} for g, js in GROUPS.items()}
    # ---------------- residuals
    rstat = {}
    for g, js in gs.items():
        ii = [C.IDX[j] for j in js]
        rstat[g] = {v: st([good[o]["res"][v][i] for o in offs if v in good[o]["res"] for i in ii]) for v in VIEWS}
        rstat[g]["all"] = st([good[o]["res"][v][i] for o in offs for v in good[o]["res"] for i in ii])
    # ---------------- left/right & outliers
    lr = {"moments": len(good), "per_chain": {}, "ties": int(sum(tie_stats)), "chain_decisions": len(tie_stats)}
    for cn in CHAINS:
        d = {"flipped_view_count": {v: 0 for v in VIEWS}, "views_seen": {v: 0 for v in VIEWS}, "named_by_ours": 0, "moments_with_any_flip": 0,
             "ours_prefers_global_flip": 0, "margins": []}
        for o in offs:
            r = good[o]; i = r["lr"][cn]
            for v in r["views"]:
                d["views_seen"][v] += 1; d["flipped_view_count"][v] += int(i["flips"][v])
            d["moments_with_any_flip"] += int(any(i["flips"].values()))
            d["named_by_ours"] += int(i["named_by"].startswith("ours")); d["ours_prefers_global_flip"] += int(i["ours_prefers_global_flip"])
            d["margins"].append(i["margin_px"])
        lr["per_chain"][cn] = d
    n3 = [o for o in offs if len(good[o]["views"]) >= 3]
    drop_list = [(o, n, d) for o in n3 for n, d in good[o]["dropped"].items()]
    # ---------------- held-out checks
    lv = [x for o in offs for x in lovo(good[o])]
    ow = [x for o in offs for x in own_rows(good[o])]
    lovo_stat = {}
    for g, js in gs.items():
        for h in VIEWS + ["any"]:
            sel = [x for x in lv if x["joint"] in js and (h == "any" or x["held"] == h)]
            if not sel:
                continue
            lovo_stat[f"{g}|{h}"] = {"n": len(sel), "tri_px": st([x["tri_px"] for x in sel]), "ours_px": st([x["ours_px"] for x in sel]),
                                     "tri_pct": st([100 * x["tri_px"] / x["hpx"] for x in sel]), "ours_pct": st([100 * x["ours_px"] / x["hpx"] for x in sel]),
                                     "tri_closer": int(sum(x["tri_px"] < x["ours_px"] for x in sel)), "ours_closer": int(sum(x["tri_px"] > x["ours_px"] for x in sel))}
    own_stat = {}
    for g, js in gs.items():
        for v in VIEWS + ["any"]:
            sel = [x for x in ow if x["joint"] in js and (v == "any" or x["view"] == v)]
            if sel:
                own_stat[f"{g}|{v}"] = {"ours_px": st([x["ours_px"] for x in sel]), "ours_pct": st([100 * x["ours_px"] / x["hpx"] for x in sel])}
    # ---------------- body-level series
    Xs = {o: good[o]["X"] for o in offs}; Js = {o: good[o]["J"] for o in offs}
    hip = lambda B: (B[C.IDX["left_hip"]] + B[C.IDX["right_hip"]]) / 2
    hipz = {o: (float(hip(Js[o])[2]), float(hip(Xs[o])[2])) for o in offs}
    hipxy = {o: float(np.linalg.norm(hip(Xs[o])[:2] - hip(Js[o])[:2]) * 100) for o in offs}
    speeds = {}
    for jn in ("right_ankle", "right_toe"):
        speeds[jn] = {"tri": foot_speed(Xs, jn), "ours": foot_speed(Js, jn)}
    peak = {}
    for jn, d in speeds.items():
        for who, s in d.items():
            near = {t: v for t, v in s.items() if abs(t) <= 6}
            peak[f"{jn}|{who}"] = {"peak_near_contact_ms": (max(near.values()) if near else None), "at": (max(near, key=near.get) if near else None),
                                   "peak_all_ms": (max(s.values()) if s else None), "at_all": (max(s, key=s.get) if s else None), "n_intervals": len(s)}
    # a foot position is suspect if a view was dropped or any view sits further than DROP_ABS_FRAC of his height from the point
    extra = {}
    for jn in ("right_ankle", "right_toe"):
        j = C.IDX[jn]
        bad = [o for o in offs if jn in good[o]["dropped"] or any(good[o]["res"][v][j] > DROP_ABS_FRAC * good[o]["hpx"][v] for v in good[o]["views"])]
        clean = {who: [v for t, v in speeds[jn][who].items() if (t - 1) not in bad and (t + 1) not in bad] for who in ("tri", "ours")}
        chord = None
        if -10 in offs and 0 in offs:
            chord = {who: float(np.linalg.norm(B[0][j] - B[-10][j]) / (10 / FPS)) for who, B in (("tri", Xs), ("ours", Js))}
        extra[jn] = {"suspect_offsets": bad, "peak_clean_ms": {w: (max(v) if v else None) for w, v in clean.items()}, "n_clean": len(clean["tri"]), "mean_speed_m10_to_0": chord}
    marks_file = C.ROOT / "experiments/first_kick/marks/bicycle/foot_dense.json"
    mk = []
    if marks_file.exists():
        for m in json.loads(marks_file.read_text())["marks"]:
            o = int(m.get("offset", m.get("k"))); v = m["view"]; jn = {"kick_ank": "right_ankle", "kick_toe": "right_toe"}.get(m["joint"])
            if jn and o in good and v in good[o]["views"]:
                r = good[o]; u = r["K1"][v][C.IDX[jn]]; po = C.project(r["cams"][v], r["J"][C.IDX[jn]])
                mk.append({"offset": o, "view": v, "joint": jn, "model_px": float(np.linalg.norm(u - m["xy"])), "ours_px": float(np.linalg.norm(po - m["xy"])), "hpx": r["hpx"][v]})
    bones = {"ours": bone_stats([Js[o] for o in offs]), "tri": bone_stats([Xs[o] for o in offs])}
    # timing skew
    skew = {v: [abs(good[o]["ok"][v]["real_offset"] - o) for o in offs if v in good[o]["views"] and good[o]["ok"][v]["real_offset"] is not None] for v in VIEWS}
    rep = {v: sum(1 for o in offs if v in good[o]["views"] and good[o]["ok"][v]["repeat"]) for v in VIEWS}
    # camera angles
    # ---------------- write files
    write_body(dest, good, offs)
    write_results(dest, counts, skipped, nviews_hist, gstat, gcurve, rstat, lr, drop_list, lovo_stat, own_stat, hipz, hipxy, speeds, peak, bones, skew, rep, good, offs, dist)
    write_summary(dest, out_dir, counts, skipped, nviews_hist, good, offs, gstat, rstat, lr, drop_list, n3, lovo_stat, own_stat, hipz, hipxy, speeds, peak, bones, skew, rep, lv, ow)
    L = ["", "", "## 10. Can the kicking-foot speed be trusted?", "",
         "A foot position is marked suspect if a view was dropped, or any view's 2D is further than 6% of his height from the triangulated point. Raw peaks in section 7 include suspect positions.", "",
         "| joint | suspect offsets | peak over clean intervals tri / ours m/s | clean intervals | mean speed -10 to 0 (straight-line) tri / ours m/s |", "|---|---|---|---|---|"]
    for jn, d in extra.items():
        pk, ch = d["peak_clean_ms"], d["mean_speed_m10_to_0"]
        L.append(f"| {jn} | {', '.join(f'{o:+d}' for o in d['suspect_offsets'])} | {pk['tri'] or float('nan'):.1f} / {pk['ours'] or float('nan'):.1f} | {d['n_clean']} | " + (f"{ch['tri']:.1f} / {ch['ours']:.1f} |" if ch else "- |"))
    if mk:
        L += ["", "Model 2D and our body against the by-eye kicking-foot marks (experiments/first_kick/marks/bicycle/foot_dense.json; ours was fitted to these, so its column is not independent), px:", "",
              "| offsets | marks | model median / max | ours median / max |", "|---|---|---|---|"]
        for lab, f in (("-6 to -2", lambda o: -6 <= o <= -2), ("all other marked", lambda o: not -6 <= o <= -2)):
            sel = [x for x in mk if f(x["offset"])]
            if sel:
                L.append(f"| {lab} | {len(sel)} | {np.median([x['model_px'] for x in sel]):.0f} / {max(x['model_px'] for x in sel):.0f} | {np.median([x['ours_px'] for x in sel]):.0f} / {max(x['ours_px'] for x in sel):.0f} |")
    with open(dest / "summary.md", "a") as fh:
        fh.write("\n".join(L) + "\n")
    res_ = json.loads((dest / "results.json").read_text()); res_["foot_speed_reliability"] = extra; res_["foot_marks_check"] = mk
    (dest / "results.json").write_text(json.dumps(res_, indent=1, default=float))
    figures(dest, good, offs, gcurve, speeds, hipz)
    print((dest / "summary.md").read_text()[:5000])


# ------------------------------------------------------------------------------------------------ writers
def write_body(dest, good, offs):
    B = {}
    for o in offs:
        r = good[o]
        B[str(o)] = {"views": r["views"], "phase": r["phase"],
                     "joints": {n: [round(float(x), 4) for x in r["X"][j]] for j, n in enumerate(C.OURS)},
                     "resid_px": {n: {v: (None if not np.isfinite(r["res"][v][j]) else round(float(r["res"][v][j]), 2)) for v in r["views"]} for j, n in enumerate(C.OURS)},
                     "n_views": {n: int(r["nviews"][j]) for j, n in enumerate(C.OURS)},
                     "dropped_view": {n: d["view"] for n, d in r["dropped"].items()},
                     "lr_flipped_views": {cn: [v for v, f in r["flips"][cn].items() if f] for cn in CHAINS}}
    (dest / "body.json").write_text(json.dumps({"units": "metres, world axes of scene/kick.json", "moments": B}, indent=1))


def sec(d):
    return {str(k): v for k, v in d.items()}


def write_results(dest, counts, skipped, nviews_hist, gstat, gcurve, rstat, lr, drop_list, lovo_stat, own_stat, hipz, hipxy, speeds, peak, bones, skew, rep, good, offs, dist):
    J = {"counts": counts, "skipped": sec(skipped), "views_per_moment": sec(nviews_hist), "offsets": offs, "group_dist_cm": gstat,
         "group_dist_curve_cm": {g: sec(c) for g, c in gcurve.items()}, "resid_px": rstat,
         "left_right": {"ties": lr["ties"], "chain_decisions": lr["chain_decisions"], "per_chain": lr["per_chain"],
                        "per_moment": {str(o): good[o]["lr"] for o in offs}},
         "dropped_outliers": [{"offset": o, "joint": n, **d} for o, n, d in drop_list],
         "held_out": lovo_stat, "ours_vs_model2d": own_stat, "hip_z_ours_tri": sec(hipz), "hip_xy_diff_cm": sec(hipxy),
         "foot_speed_ms": {jn: {w: sec(s) for w, s in d.items()} for jn, d in speeds.items()}, "peak_speed": peak, "bones": bones,
         "timing_skew_frames": {v: {"max": (max(s) if s else None), "median": (float(np.median(s)) if s else None), "n": len(s)} for v, s in skew.items()},
         "repeat_frames": rep, "joint_dist_cm_per_moment": {str(o): dict(zip(C.OURS, dist[o].round(2).tolist())) for o in offs}}
    (dest / "results.json").write_text(json.dumps(J, indent=1, default=float))


def write_summary(dest, out_dir, counts, skipped, nviews_hist, good, offs, gstat, rstat, lr, drop_list, n3, lovo_stat, own_stat, hipz, hipxy, speeds, peak, bones, skew, rep, lv, ow):
    names = list(GROUPS) + list(ROLLUPS)
    L = [f"# N-view triangulation of SAM 3D Body 2D joints with our cameras ({out_dir.name})", "",
         "Cells: median (p90) [n]. 'ours' = scene/kick.json reference body, which is NOT ground truth (its arms were seen to be worse than the model's in at least one frame). "
         "Triangulation: undistorted rays through our solved cameras, linear point, soft-L1 refinement (scale 2 px).", "", "## 0. What was used", "",
         f"- raw answers present: {counts['answered']} of {counts['entries']} index entries ({counts['failed']} failed, {counts['no_person']} with no usable person).",
         f"- moments triangulated: {len(good)} (views per moment: " + ", ".join(f"{k} views x {v}" for k, v in sorted(nviews_hist.items())) + f"); skipped moments: {len(skipped)}.",
         f"- views dropped for picking the wrong person (core 2D > {int(FLAG_FRAC * 100)}% of height from ours): " +
         (", ".join(f"{o:+d}:{'+'.join(r['flagged_views'])}" for o, r in good.items() if r["flagged_views"]) or "none among triangulated moments") + ".",
         "- skipped: " + ("; ".join(f"{o:+d} ({s})" for o, s in skipped.items()) or "none"), "",
         "Timing: each view uses its own replay frame for the moment (experiments/ball/ball_track/cameras.json views[view][offset]), the offset being the nominal time for all. Entries carry real_offset "
         "(sub-frame time of that frame) and repeat. I did NOT correct for it. Skew |real_offset - offset| in frames: " +
         "; ".join(f"{v} max {max(s):.2f} median {np.median(s):.2f} (n={len(s)}, repeat frames {rep[v]})" for v, s in skew.items() if s) +
         ". 0.13 frame is 2 ms, so about 5 cm for a 25 m/s foot, and only matters near contact.", ""]
    L += ["## 1. Reprojection residual of the triangulated point (px, per view-joint)", "",
          "| group | " + " | ".join(VIEWS) + " | all |", "|---|" + "---|" * 4]
    for g in names:
        L.append(f"| {g} | " + " | ".join(fmt(rstat[g][v], p90=True) for v in VIEWS + ["all"]) + " |")
    L += ["", "Two-view moments fit almost exactly (1 degree of freedom), so the residual is only informative where three views are present.", "",
          "## 2. 3D distance to our reference body, cm", "", "| group | upright | airborne inverted | ground | all |", "|---|---|---|---|---|"]
    for g in names:
        L.append(f"| {g} | " + " | ".join(fmt(gstat[f"{g}|{ph}"]) for ph in ("upright", "airborne_inverted", "ground", "all")) + " |")
    L += ["", "## 3. Left/right", "",
          f"Chain decisions: {lr['chain_decisions']} (2 chains x {lr['moments']} moments); ties (kept model labels): {lr['ties']}.", "",
          "| chain | flipped relative to the model's labels, per view (flipped / moments where the view was used) | moments with any flip | named by ours (2-view orientation) | ours would prefer the opposite global naming (not applied) | min / median swap margin px |", "|---|---|---|---|---|---|"]
    for cn, d in lr["per_chain"].items():
        L.append(f"| {cn} | " + ", ".join(f"{v} {d['flipped_view_count'][v]}/{d['views_seen'][v]}" for v in VIEWS if d["views_seen"][v]) +
                 f" | {d['moments_with_any_flip']} | {d['named_by_ours']} | {d['ours_prefers_global_flip']} | {min(d['margins']):.0f} / {np.median(d['margins']):.0f} |")
    L += ["", "Per-moment detail (moments with a flip or a tie): "]
    for o in offs:
        bits = []
        for cn in CHAINS:
            i = good[o]["lr"][cn]; fl = [v for v, f in i["flips"].items() if f]
            if fl or i["tie"]:
                bits.append(f"{cn}: " + (f"flipped {'+'.join(fl)}" if fl else "kept") + f" (margin {i['margin_px']} px{', TIE' if i['tie'] else ''}; named by {i['named_by']})")
        if bits:
            L.append(f"- {o:+d}: " + " | ".join(bits))
    L += ["", "## 4. Outlier views dropped (>= 3 views only)", "",
          f"Rule: held-out error of the joint's view against the point from the other two > {DROP_ABS_FRAC:.0%} of his pixel height and > {DROP_Z:.0f} expected sd (2D noise {SIGMA_PX:.0f} px per joint propagated through the other two views' geometry, which is weak in depth). "
          f"Sample: {len(n3)} three-view moments x 16 joints = {len(n3) * 16} joint-moments; dropped {len(drop_list)}.", ""]
    by_j = {}
    for o, n, d in drop_list:
        by_j.setdefault(n, []).append(f"{o:+d} ({d['view']}, {d['held_out_px']} px vs sd {d['expected_sd_px']})")
    for n, v in by_j.items():
        L.append(f"- {n}: " + ", ".join(v))
    L += ["", "## 5. Leave-one-view-out (three-view moments only)", ""]
    anyc = lovo_stat.get("head_neck|any")
    if anyc:
        L += [f"Sample: {len(n3)} moments, {len(lv)} joint-view cases ({len(lv) // 3 if lv else 0} per held-out view on average). Left/right labels come from the all-view consensus (so the held-out view has a say in the labelling, not in the positions). "
              "For each held-out view h: triangulate from the other two views, project into h, distance to the model's 2D in h ('tri from 2'). Same joints, same view: our reference body projected into h, distance to the model's 2D in h ('ours'). "
              "Caveats: the model's 2D is itself noisy, so both columns have a floor; 'tri from 2' also pays for the weak depth of two cameras (it extrapolates); ours was fitted from hand marks in these same replays (including front-view marks for the feet), so it is not independent of the pictures either. Camera angles at the hips are about 30 degrees (live-side), 53 (live-front) and 83 (side-front), so holding out front leaves the weakest pair and holding out live the best.", "",
              "px, median (p90) [n]; and as % of his pixel height.", "", "| group | held-out view | tri from 2 (px) | ours (px) | tri from 2 (% height) | ours (% height) | tri closer / ours closer |", "|---|---|---|---|---|---|---|"]
        for g in names:
            for h in VIEWS + ["any"]:
                d = lovo_stat.get(f"{g}|{h}")
                if d:
                    L.append(f"| {g} | {h} | {fmt(d['tri_px'])} | {fmt(d['ours_px'])} | {fmt(d['tri_pct'], p90=False)} | {fmt(d['ours_pct'], p90=False)} | {d['tri_closer']} / {d['ours_closer']} |")
    else:
        L.append("No three-view moments yet; not available.")
    L += ["", "### Ours projected into each view vs the model's 2D there (all moments with that view, no triangulation involved)", "",
          "| group | " + " | ".join(VIEWS) + " |", "|---|" + "---|" * 3]
    for g in names:
        L.append(f"| {g} | " + " | ".join((fmt(own_stat.get(f"{g}|{v}", {}).get("ours_px")) + " px / " + fmt(own_stat.get(f"{g}|{v}", {}).get("ours_pct"), p90=False).split(" [")[0] + " %") for v in VIEWS) + " |")
    L += ["", "## 6. Hip: height and position on the pitch", ""]
    hs = [(o, *hipz[o], hipxy[o]) for o in offs]
    L += ["| moment | phase | hip z ours m | hip z tri m | dz cm | xy offset cm |", "|---|---|---|---|---|---|"]
    for o, zo, zt, xy in hs[::max(1, len(hs) // 16)]:
        L.append(f"| {o:+d} | {good[o]['phase']} | {zo:.2f} | {zt:.2f} | {(zt - zo) * 100:+.0f} | {xy:.0f} |")
    L += ["", f"Over {len(hs)} moments: hip height |dz| median {np.median([abs(h[2] - h[1]) * 100 for h in hs]):.0f} cm (signed median {np.median([(h[2] - h[1]) * 100 for h in hs]):+.0f}); horizontal offset median {np.median([h[3] for h in hs]):.0f} cm, p90 {np.percentile([h[3] for h in hs], 90):.0f} cm. "
          f"Max hip height: ours {max(h[1] for h in hs):.2f} m, tri {max(h[2] for h in hs):.2f} m.", "",
          "## 7. Kicking foot speed (right ankle / right toe), m/s", "",
          "Speed from consecutive moments 2 frames apart (1/30 s), assigned to the midpoint. Position noise of 3-5 cm per moment gives roughly 1.5-2.5 m/s of noise per interval, so single-interval peaks are optimistic; look at the curves figure.", "",
          "| joint | body | peak within +-6 frames of contact (m/s, at offset) | peak anywhere (m/s, at offset) | intervals |", "|---|---|---|---|---|"]
    for jn in ("right_ankle", "right_toe"):
        for who in ("ours", "tri"):
            p = peak[f"{jn}|{who}"]
            L.append(f"| {jn} | {who} | " + (f"{p['peak_near_contact_ms']:.1f} @ {p['at']:+.0f}" if p["peak_near_contact_ms"] is not None else "-") + " | " +
                     (f"{p['peak_all_ms']:.1f} @ {p['at_all']:+.0f}" if p["peak_all_ms"] is not None else "-") + f" | {p['n_intervals']} |")
    L += ["", "## 8. Bone-length constancy over the moments", "",
          "std across moments in cm (% of the mean); mean cm. Ours was fitted with shared bone lengths (experiments/first_kick/sequence/fit.py), so its constancy is partly by construction; the triangulated body has no bone prior at all.", "",
          "| bone | ours std cm (rel %) | tri std cm (rel %) | ours mean cm | tri mean cm |", "|---|---|---|---|---|"]
    for b in bones["ours"]:
        o, t = bones["ours"][b], bones["tri"][b]
        L.append(f"| {b} | {o['std_cm']:.1f} ({o['rel_pct']:.1f}%) | {t['std_cm']:.1f} ({t['rel_pct']:.1f}%) | {o['mean_cm']:.1f} | {t['mean_cm']:.1f} |")
    L += ["", "## 9. Per-moment overview", "", "| moment | phase | views | median joint 3D diff cm | median resid px | dropped | flips (legs/arms) |", "|---|---|---|---|---|---|---|"]
    for o in offs:
        r = good[o]
        rr = np.nanmedian(np.concatenate([r["res"][v] for v in r["views"]]))
        fl = "/".join("+".join(v for v, f in r["flips"][cn].items() if f) or "-" for cn in CHAINS)
        L.append(f"| {o:+d} | {r['phase']} | {'+'.join(r['views'])} | {np.median(np.linalg.norm(r['X'] - r['J'], axis=1) * 100):.1f} | {rr:.1f} | {len(r['dropped']) or '-'} | {fl} |")
    (dest / "summary.md").write_text("\n".join(L))


# ------------------------------------------------------------------------------------------------ figures
def figures(dest, good, offs, gcurve, speeds, hipz):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # ---- sheet: 8 moments, three crops each (two moments per row)
    full = [o for o in offs if len(good[o]["views"]) >= 3] or offs
    pick = [full[int(round(i))] for i in np.linspace(0, len(full) - 1, min(8, len(full)))]
    pick = list(dict.fromkeys(pick))
    S = 2; T = 256 * S
    rows = []
    run_dir = None
    for pair in range(0, len(pick), 2):
        tiles = []
        for o in pick[pair:pair + 2]:
            r = good[o]
            for v in VIEWS:
                if v not in r["views"]:
                    t = np.zeros((T, T, 3), np.uint8); cv2.putText(t, f"{v} {o:+d}: none", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2); tiles.append(t); continue
                e = r["ok"][v]["e"]
                img = cv2.imread(str(RUN_DIR / "crops" / f"{e['id']}.jpg"))
                t = cv2.resize(img, (T, T), interpolation=cv2.INTER_CUBIC) if img is not None else np.zeros((T, T, 3), np.uint8)
                cam = r["cams"][v]; org = np.array(e["crop"][:2], float)

                def px(p):
                    return None if p is None else tuple(int(round(x)) for x in (np.asarray(p) - org) * (T / (e["crop"][2] - e["crop"][0])))
                ours = [px(C.project(cam, x)) for x in r["J"]]; tri = [px(C.project(cam, x)) if np.isfinite(x).all() else None for x in r["X"]]
                mod = [px(u) if np.isfinite(u).all() else None for u in r["K1"][v]]
                for pts, col, th in ((ours, (74, 208, 47), 2), (tri, (245, 109, 43), 2)):
                    for a_, b_ in C.SKEL:
                        pa, pb = pts[C.IDX[a_]], pts[C.IDX[b_]]
                        if pa and pb:
                            cv2.line(t, pa, pb, col, th, cv2.LINE_AA)
                    for p in pts:
                        if p:
                            cv2.circle(t, p, 3, col, -1, cv2.LINE_AA)
                for p in mod:
                    if p:
                        cv2.circle(t, p, 4, (40, 40, 230), 1, cv2.LINE_AA)
                cv2.putText(t, f"{v} {o:+d}  ({r['phase'].replace('_', ' ')})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(t)
        while len(tiles) < 6:
            tiles.append(np.zeros((T, T, 3), np.uint8))
        rows.append(np.hstack(tiles))
    sheet = np.vstack(rows)
    cv2.putText(sheet, "green = ours, blue = triangulated (all views), red rings = model 2D (after left/right fix)", (8, sheet.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(dest / "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # ---- curves
    fig, ax = plt.subplots(2, 2, figsize=(16, 10))
    cm = plt.get_cmap("tab10")
    for i, (g, c) in enumerate(gcurve.items()):
        ax[0, 0].plot(list(c), list(c.values()), color=cm(i), label=g, lw=1.5)
    ax[0, 0].set_title("3D distance triangulated vs ours, mean of the group's joints (cm)"); ax[0, 0].legend(ncol=2, fontsize=8); ax[0, 0].set_ylabel("cm")
    for jn, ls in (("right_ankle", "-"), ("right_toe", "--")):
        for who, col in (("ours", "#2fa04a"), ("tri", "#2b6df5")):
            s = speeds[jn][who]
            ax[0, 1].plot(list(s), list(s.values()), ls, color=col, label=f"{jn} {who}")
    ax[0, 1].set_title("kicking foot speed (m/s), 2-frame differences"); ax[0, 1].legend(fontsize=8); ax[0, 1].set_ylabel("m/s")
    ax[1, 0].plot(offs, [hipz[o][0] for o in offs], color="#2fa04a", label="ours"); ax[1, 0].plot(offs, [hipz[o][1] for o in offs], color="#2b6df5", label="triangulated")
    ax[1, 0].set_title("hip midpoint height (m)"); ax[1, 0].legend()
    nv = [len(good[o]["views"]) for o in offs]
    medres = [float(np.nanmedian(np.concatenate([good[o]["res"][v] for v in good[o]["views"]]))) for o in offs]
    ax[1, 1].plot(offs, medres, color="#aa3377", label="median reprojection residual px"); ax[1, 1].set_ylabel("px")
    a2 = ax[1, 1].twinx(); a2.step(offs, nv, color="gray", where="mid", label="views"); a2.set_ylim(0, 4); a2.set_ylabel("views")
    ax[1, 1].set_title("residual and views per moment"); ax[1, 1].legend(loc="upper left", fontsize=8)
    for a_ in ax.ravel():
        a_.axvline(0, color="k", lw=0.5, alpha=0.4); a_.grid(alpha=0.25); a_.set_xlabel("offset from ball contact (frames, 60 fps)")
    fig.tight_layout(); tmp = dest / "_c.png"; fig.savefig(tmp, dpi=90); plt.close(fig)
    cv2.imwrite(str(dest / "curves.jpg"), cv2.imread(str(tmp)), [cv2.IMWRITE_JPEG_QUALITY, 88]); tmp.unlink()


RUN_DIR = None


if __name__ == "__main__":
    import sys as _s
    _a = argparse.ArgumentParser(add_help=False); _a.add_argument("--out", default=str(HERE / "out_kick"))
    _k, _ = _a.parse_known_args()
    RUN_DIR = Path(_k.out) if Path(_k.out).is_absolute() else C.ROOT / _k.out
    main()
