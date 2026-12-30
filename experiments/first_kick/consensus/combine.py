"""Consensus of the model marks (rule frozen in experiments/first_kick/consensus/README.md) and the 3D comparison.

Run (offline, no model calls):  uv run -q python experiments/first_kick/consensus/combine.py [--draws N]
Writes experiments/first_kick/marks/bicycle/joints_consensus.json, experiments/first_kick/results/bicycle/skeleton_consensus.json, experiments/first_kick/results/bicycle/consensus_comparison.json,
       experiments/first_kick/results/bicycle/consensus_marks.jpg
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "experiments/first_kick"))
sys.path.insert(0, str(ROOT / "experiments/first_kick/consensus"))

FLOOR_FACTOR = 1.0     # F in max(3*MAD, 12*F) grid units
DROP_FLOOR = 12.0      # grid units
SIGMA_FLOOR = 10.0     # grid units
MIN_VOTERS = 3
MODELS = ["argon", "neon", "astra", "sol", "opus"]
VIEWS = ("live", "side", "front", "low")
CROPS = {"live": (395, 465, 240), "side": (900, 395, 220), "front": (400, 510, 300), "low": (760, 300, 600)}
JOINTS = ["head", "reach_sho", "reach_elb", "reach_wri", "kick_hip", "kick_knee", "kick_ank", "kick_toe",
          "trail_hip", "trail_knee", "trail_ank", "trail_toe", "ball"]


def consensus_point(points, factor=FLOOR_FACTOR, min_voters=MIN_VOTERS):
    """points: {voter: (x, y)} in crop-grid units. Returns dict(xy, kept, dropped, rms) or None when fewer than min_voters remain."""
    names = list(points)
    if len(names) < min_voters:
        return None
    p = np.array([points[n] for n in names], float)
    med = np.median(p, axis=0)
    d = np.linalg.norm(p - med, axis=1)
    mad = float(np.median(d))
    limit = max(3 * mad, DROP_FLOOR * factor)
    keep = d <= limit
    if keep.sum() < min_voters:
        return None
    xy = np.median(p[keep], axis=0)
    dk = np.linalg.norm(p[keep] - xy, axis=1)
    return dict(xy=xy.tolist(), kept=[n for n, k in zip(names, keep) if k], dropped=[n for n, k in zip(names, keep) if not k],
                rms=float(np.sqrt(np.mean(dk ** 2))), limit=float(limit))


def sigma_px(view, rms_grid, floor=SIGMA_FLOOR):
    """Per-axis sigma in frame pixels: max(floor, rms/sqrt(2))."""
    return float(max(floor, rms_grid / np.sqrt(2)) * CROPS[view][2] / 1000.0)


def to_frame(view, g):
    ox, oy, s = CROPS[view]
    return [ox + g[0] / 1000 * s, oy + g[1] / 1000 * s]


def to_grid(view, xy):
    ox, oy, s = CROPS[view]
    return [(xy[0] - ox) / s * 1000, (xy[1] - oy) / s * 1000]


def model_points(root=ROOT):
    """{model: {view: {joint: (grid xy, [variant grids], statuses)}}} - a model's point is the mean of its available variants."""
    out = {}
    for m in MODELS:
        out[m] = {}
        for v in VIEWS:
            vars_ = []
            for rot in (0, 90):
                f = root / f"experiments/first_kick/consensus/raw/{m}__{v}__{rot}.json"
                if f.exists():
                    vars_.append(json.load(open(f))["points"])
            d = {}
            for n in JOINTS:
                pts = [(p[n]["xy_grid"], p[n]["status"]) for p in vars_ if n in p and p[n].get("xy_grid") is not None]
                if pts:
                    d[n] = dict(xy=np.mean([q for q, _ in pts], axis=0).tolist(), variants=[q for q, _ in pts], status=[s for _, s in pts])
            out[m][v] = d
    return out


def build_consensus(mp, v3=None):
    """Per view and joint. If v3 is given (joints_v3 dict), it is one extra voter."""
    res = {}
    for v in VIEWS:
        res[v] = {}
        for n in JOINTS:
            votes = {m: mp[m][v][n]["xy"] for m in MODELS if n in mp[m][v]}
            if v3 is not None and n in v3.get(v, {}):
                votes["v3"] = to_grid(v, v3[v][n]["xy"])
            c = consensus_point(votes)
            if c:
                res[v][n] = dict(xy=[round(a, 2) for a in to_frame(v, c["xy"])], sigma=round(sigma_px(v, c["rms"]), 2),
                                 kept=c["kept"], dropped=c["dropped"], votes={k: [round(a, 1) for a in g] for k, g in votes.items()},
                                 rms_grid=round(c["rms"], 2))
    return res


# ------------------------------------------------------------------ 3D

def uniform_sigma(view):
    return SIGMA_FLOOR * CROPS[view][2] / 1000.0


def make_set(src, joints_by_view, uniform=True):
    return {v: {n: dict(xy=m["xy"], sigma=uniform_sigma(v) if uniform else m["sigma"]) for n, m in d.items() if n in joints_by_view[v]}
            for v, d in src.items()}


def analyse(joints, cams, all_cams, alts, draws, rng_seed=0):
    import skeleton_v3 as s3
    from skeleton import angles, lengths, reprojection, sigma_scale, triangulate_all
    s3.RNG = np.random.default_rng(rng_seed)
    fit = s3.FIT
    scale = sigma_scale(joints, cams, fit)
    r1 = triangulate_all(joints, cams, fit, scale)
    L = lengths(r1)
    rp = reprojection(joints, cams, r1, fit)
    rms = {v: float(np.sqrt(np.mean([e ** 2 for e, _ in d.values()]))) for v, d in rp.items()}
    lo = s3.loo(joints, cams, triangulate_all, scale)
    loo_rows = [r for rows in lo.values() for r in rows]
    loo_view = {v: float(np.median([r[2] for r in rows])) for v, rows in lo.items() if rows}
    ang = angles(r1)
    out = []
    for _ in range(draws):
        j, cc = s3.perturb(joints, cams, scale, alts, {}, ("pixel", "camera"), all_cams)
        out.append(angles(triangulate_all(j, cc, fit, scale)))
    rng = {k: s3.band(np.array([a[k] for a in out if k in a])) for k in ang}
    return dict(points={n: x.tolist() for n, x in r1.items()}, lengths=L, loo_median_cm=float(np.median([r[2] for r in loo_rows])),
                loo_by_view_cm=loo_view, reproj_rms_px=rms, knee_deg=ang, knee_range=rng, sigma_scale=scale, n_joints=len(r1))


def main():
    draws = int(sys.argv[sys.argv.index("--draws") + 1]) if "--draws" in sys.argv else 200
    import os
    os.chdir(ROOT)
    from skeleton import alternative_cameras, cams_from
    import skeleton_v3 as s3
    v3 = {v: d for v, d in json.load(open("experiments/first_kick/marks/bicycle/joints_v3.json")).items() if not v.startswith("_") and v in VIEWS}
    mp = model_points()
    prim = build_consensus(mp)
    sec = build_consensus(mp, v3)

    def fmt(res, note):
        out = {"_meta": {"method": note, "rule": "experiments/first_kick/consensus/README.md", "frames": json.load(open("experiments/first_kick/marks/bicycle/joints_v3.json"))["_meta"]["frames"]}}
        for v in VIEWS:
            out[v] = {n: dict(xy=m["xy"], sigma=m["sigma"], kept=m["kept"], dropped=m["dropped"], note="") for n, m in res[v].items()}
        return out
    json.dump(fmt(prim, "median of 5 models' two-variant means, frozen rule, >=3 models"), open("experiments/first_kick/marks/bicycle/joints_consensus.json", "w"), indent=1)
    json.dump(fmt(sec, "same rule with joints_v3 as one extra voter (secondary)"), open("experiments/first_kick/marks/bicycle/joints_consensus_secondary.json", "w"), indent=1)

    # joint sets for the fair comparison: per view, the intersection of everything compared
    common = {}
    for v in VIEWS:
        s = set(v3[v]) & set(prim[v]) & set(sec[v])
        for m in MODELS:
            s &= set(mp[m][v])
        common[v] = s
    model_sets = {m: {v: {n: dict(xy=to_frame(v, d["xy"]), sigma=0) for n, d in mp[m][v].items()} for v in VIEWS} for m in MODELS}
    sets = {"v3": v3, "primary": prim, "secondary": sec, **model_sets}

    camjson = json.load(open("experiments/first_kick/results/bicycle/cameras_v3.json"))
    all_cams = cams_from({k: v for k, v in camjson.items() if not k.startswith("_")})
    cams = {v: all_cams[v] for v in VIEWS}
    alts = alternative_cameras()
    lowalt = json.load(open("experiments/first_kick/results/bicycle/low_ptz.json"))["contact_alternatives"]
    alts["low"] = list(cams_from({k: dict(v, size=(1920, 1080)) for k, v in lowalt.items()}).values())

    report = {"common_joints": {v: sorted(s) for v, s in common.items()}, "uniform": {}, "native": {}}
    for name, src in sets.items():
        j = make_set(src, common, uniform=True)
        report["uniform"][name] = analyse(j, cams, all_cams, alts, draws)
        print("uniform", name, {k: round(x, 3) for k, x in report["uniform"][name]["lengths"].items()}, round(report["uniform"][name]["loo_median_cm"], 1), flush=True)
    for name in ("v3", "primary", "secondary"):  # native sigmas, same joint set
        j = make_set(sets[name], common, uniform=False)
        report["native"][name] = analyse(j, cams, all_cams, alts, draws)
    # all jointly available joints, primary only (what the consensus offers beyond the common set)
    report["primary_all_joints"] = analyse({v: {n: dict(xy=m["xy"], sigma=m["sigma"]) for n, m in prim[v].items()} for v in VIEWS}, cams, all_cams, alts, draws)

    # ---------------- agreement with v3 (px, signed), shared offsets, validity checks
    diff = {}
    for v in VIEWS:
        diff[v] = {n: [round(prim[v][n]["xy"][0] - v3[v][n]["xy"][0], 1), round(prim[v][n]["xy"][1] - v3[v][n]["xy"][1], 1)]
                   for n in JOINTS if n in prim[v] and n in v3[v]}
    report["primary_minus_v3_px"] = diff
    shared, checks, spread = {}, {}, {}
    for v in VIEWS:
        for n in JOINTS:
            if n not in v3[v]:
                continue
            offs = {m: np.subtract(to_frame(v, mp[m][v][n]["xy"]), v3[v][n]["xy"]) for m in MODELS if n in mp[m][v]}
            if len(offs) < 3:
                continue
            a = np.array(list(offs.values()))
            mean, sd = a.mean(0), np.sqrt((a.var(0, ddof=1)).sum())
            spread.setdefault(n.split("_")[-1] if n.startswith(("kick_", "trail_", "reach_")) else n, []).append(float(np.sqrt(np.mean(np.sum((a - a.mean(0)) ** 2, 1)))))
            if np.linalg.norm(mean) > 2 * sd and np.linalg.norm(mean) > 4:
                shared[f"{v}:{n}"] = dict(mean_offset_px=mean.round(1).tolist(), model_spread_px=round(float(sd), 1), n_models=len(offs))
    report["shared_offsets_vs_v3"] = shared
    for m in MODELS:
        for v in VIEWS:
            rows = {}
            for leg in ("kick", "trail"):
                a = [f"{leg}_{x}" for x in ("hip", "knee", "ank")]
                b = [f"{'trail' if leg == 'kick' else 'kick'}_{x}" for x in ("hip", "knee", "ank")]
                same = sum(np.linalg.norm(np.subtract(to_frame(v, mp[m][v][n]["xy"]), v3[v][n]["xy"])) for n in a if n in mp[m][v] and n in v3[v])
                swap = sum(np.linalg.norm(np.subtract(to_frame(v, mp[m][v][a[i]]["xy"]), v3[v][b[i]]["xy"])) for i in range(3)
                           if a[i] in mp[m][v] and b[i] in v3[v])
                rows[leg] = (round(float(same), 1), round(float(swap), 1))
            far = {n: round(float(np.linalg.norm(np.subtract(to_frame(v, mp[m][v][n]["xy"]), v3[v][n]["xy"]) )), 1) for n in JOINTS
                   if n in mp[m][v] and n in v3[v]}
            checks[f"{m}:{v}"] = dict(leg_sum_px_same_vs_swapped=rows, dist_to_v3_px=far,
                                      dropped_by_rule=[n for n in JOINTS if n in prim[v] and m in prim[v][n]["dropped"]],
                                      not_placed=[n for n in JOINTS if n not in mp[m][v]],
                                      variant_gap_px={n: round(float(np.linalg.norm(np.subtract(d["variants"][0], d["variants"][1])) * CROPS[v][2] / 1000), 1)
                                                      for n, d in mp[m][v].items() if len(d["variants"]) == 2})
    report["checks"] = checks
    report["spread_by_joint_type_px"] = {k: round(float(np.median(x)), 1) for k, x in spread.items()}
    json.dump(report, open("experiments/first_kick/results/bicycle/consensus_comparison.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    json.dump({"joints": {n: {"xyz": [round(a, 4) for a in x]} for n, x in report["native"]["primary"]["points"].items()},
               "note": "primary consensus marks, native sigmas, joints common to all compared sets; plain triangulation, no priors",
               "joints_all": {n: {"xyz": [round(a, 4) for a in x]} for n, x in report["primary_all_joints"]["points"].items()}},
              open("experiments/first_kick/results/bicycle/skeleton_consensus.json", "w"), indent=1)
    draw(mp, prim)
    print("done")


COLOURS = {"argon": (255, 160, 40), "neon": (60, 200, 60), "astra": (60, 60, 255), "sol": (0, 200, 255), "opus": (255, 60, 200)}


def draw(mp, prim, tile=620):
    tiles = []
    for v in VIEWS:
        ox, oy, s = CROPS[v]
        img = cv2.imread(str(ROOT / f"experiments/first_kick/frames/bicycle/{v}.png"))[oy:oy + s, ox:ox + s]
        img = cv2.resize(img, (tile, tile), interpolation=cv2.INTER_LANCZOS4)
        g2t = lambda g: (int(round(g[0] / 1000 * tile)), int(round(g[1] / 1000 * tile)))
        for m in MODELS:
            for n, d in mp[m][v].items():
                cv2.circle(img, g2t(d["xy"]), 4, COLOURS[m], -1, cv2.LINE_AA)
        for n, c in prim[v].items():
            x, y = g2t(to_grid(v, c["xy"]))
            cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
            cv2.putText(img, n.replace("reach_", "r").replace("kick_", "k").replace("trail_", "t"), (x + 5, y - 5), 0, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, v, (6, 20), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    leg = np.zeros((36, tile * 4, 3), np.uint8)
    x = 8
    for m, c in COLOURS.items():
        cv2.circle(leg, (x + 6, 18), 6, c, -1)
        cv2.putText(leg, m, (x + 18, 24), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        x += 110
    cv2.drawMarker(leg, (x + 6, 18), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.putText(leg, "consensus (5 models, frozen rule)", (x + 20, 24), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(ROOT / "experiments/first_kick/results/bicycle/consensus_marks.jpg"), np.vstack([np.hstack(tiles), leg]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
