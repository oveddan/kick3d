"""3D skeleton of the player at the bicycle-kick contact from four views (v2), with and without body priors.

Run:  uv run -q --with matplotlib python experiments/first_kick/skeleton.py [--draws N] [--no-plot]
Reads  experiments/first_kick/results/bicycle/cameras_v2.json, experiments/first_kick/results/bicycle/front_ptz.json (front alternatives), experiments/first_kick/results/bicycle/cameras.json
       (old 3-view setup, for comparison), experiments/first_kick/marks/bicycle/{joints,joints_front_pm1,timing,live,side,goal}.json
Writes experiments/first_kick/results/bicycle/skeleton_v2.json and experiments/first_kick/results/bicycle/skeleton_v2.png   (skeleton.json/png are the old 3-view result)

Result 1: plain weighted triangulation from live, side, goal and front. No body knowledge, so its segment lengths are
          evidence about the reconstruction.
Result 2: robust reprojection fit with soft priors (left/right thighs and shins equal; adult lengths for ~1.78 m).
          Its segment lengths are ASSUMED, not measured, and say nothing about whether the cameras are right.
Knee-bend direction is not constrained: with one visible arm and no toes there is no clean body frame to say which
way is "forward" for a knee, and both knees are far from straight, so hyperextension is not the risk here.

Joint names are body-relative: kick_* is the leg that reaches the ball, trail_* the other, reach_* the arm that
reaches for the ground (the other arm is not visible). Front marks have no hips: they are inside the dark kit.
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pitchcam.camera import Camera, solve_camera, triangulate  # noqa: E402
from pitchcam.marks import snap_line  # noqa: E402
from pitchcam.template import soccer_penalty_area  # noqa: E402

CLIP = "bicycle"
VIEWS = ("live", "side", "goal", "front")
OLD = ("live", "side", "goal")
RNG = np.random.default_rng(1)
SEGMENTS = {
    "kick_thigh": ("kick_hip", "kick_knee"), "kick_shin": ("kick_knee", "kick_ank"),
    "trail_thigh": ("trail_hip", "trail_knee"), "trail_shin": ("trail_knee", "trail_ank"),
    "upper_arm": ("reach_sho", "reach_elb"), "forearm": ("reach_elb", "reach_wri"),
    "hip_width": ("kick_hip", "trail_hip"), "head_to_shoulder": ("head", "reach_sho"),
}
PRIORS = {"kick_thigh": (0.43, 0.03), "trail_thigh": (0.43, 0.03), "kick_shin": (0.42, 0.03), "trail_shin": (0.42, 0.03),
          "upper_arm": (0.30, 0.03), "forearm": (0.26, 0.03), "hip_width": (0.20, 0.04)}
EQUAL = (("kick_thigh", "trail_thigh"), ("kick_shin", "trail_shin"))
EQUAL_SD = 0.015
KNEES = {"kick": ("kick_hip", "kick_knee", "kick_ank"), "trail": ("trail_hip", "trail_knee", "trail_ank")}
TIMING_P = (0.25, 0.5, 0.25)
"""Chance that a view's true contact is one frame early / on time / one frame late."""


def cams_from(d):
    return {k: Camera(v["focal"], np.array(v["rotation"]), np.array(v["position"]), tuple(v.get("size", (1920, 1080))), v["k1"]) for k, v in d.items()}


def knee_angle(p, hip, knee, ank):
    a, b = p[hip] - p[knee], p[ank] - p[knee]
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def angles(p):
    return {k: knee_angle(p, *v) for k, v in KNEES.items() if all(j in p for j in v)}


def lengths(p):
    return {s: float(np.linalg.norm(p[a] - p[b])) for s, (a, b) in SEGMENTS.items() if a in p and b in p}


def cm_per_px(cam, x):
    return float(cam.depth(x[None])[0] / cam.focal * 100)


# ---------------------------------------------------------------- the two fits

def triangulate_all(joints, cams, views, scale=None):
    """Result 1: {joint: point} for every joint seen in >= 2 of `views`; sigmas multiplied by scale[view]."""
    out = {}
    for n in sorted({n for v in views for n in joints.get(v, {})}):
        vs = [v for v in views if n in joints.get(v, {})]
        if len(vs) < 2:
            continue
        px = np.array([joints[v][n]["xy"] for v in vs], float)
        sg = np.array([joints[v][n]["sigma"] * (scale or {}).get(v, 1.0) for v in vs], float)
        out[n] = triangulate([cams[v] for v in vs], px, sg)[0]
    return out


def constrained(joints, cams, views, scale=None, start=None, prior_factor=1.0):
    """Result 2: all joints at once, robust reprojection error plus soft length priors."""
    seen = {n: [v for v in views if n in joints.get(v, {})] for n in {n for v in views for n in joints.get(v, {})}}
    tied = {j for s in PRIORS for j in SEGMENTS[s]}
    names = sorted(n for n, vs in seen.items() if len(vs) >= 2 or (len(vs) == 1 and n in tied))
    start = start or triangulate_all(joints, cams, views, scale)
    x0 = []
    for n in names:
        if n in start:
            x0.append(start[n])
        else:  # one view only: start on its ray at the depth of the joints around it
            v = seen[n][0]
            d = np.median([cams[v].depth(p[None])[0] for p in start.values()])
            ray = cams[v].rays(np.array([joints[v][n]["xy"]], float))[0]
            x0.append(cams[v].position + ray * d / (ray @ cams[v].rotation[2]))
    idx = {n: i for i, n in enumerate(names)}
    obs = [(idx[n], cams[v], np.array(joints[v][n]["xy"], float), joints[v][n]["sigma"] * (scale or {}).get(v, 1.0)) for n in names for v in seen[n]]
    segs = {s: (idx[a], idx[b]) for s, (a, b) in SEGMENTS.items() if a in idx and b in idx}

    def res(x):
        p = x.reshape(-1, 3)
        r = [(c.project(p[i][None])[0] - xy) / sg for i, c, xy, sg in obs]
        L = {s: np.linalg.norm(p[a] - p[b]) for s, (a, b) in segs.items()}
        r.append([(L[s] - m) / (sd * prior_factor) for s, (m, sd) in PRIORS.items() if s in L])
        r.append([(L[a] - L[b]) / (EQUAL_SD * prior_factor) for a, b in EQUAL if a in L and b in L])
        return np.concatenate([np.ravel(v) for v in r])

    n_obs = 2 * len(obs)
    # robust (soft_l1, scale 2 sigma) on reprojection only; the priors stay plain squares
    fit = least_squares(lambda x: (lambda r: np.concatenate([_soft(r[:n_obs]), r[n_obs:]]))(res(x)), np.ravel(x0), x_scale=0.1)
    p = fit.x.reshape(-1, 3)
    return {n: p[i] for n, i in idx.items()}


def _soft(r, f=2.0):
    """Residuals whose squares follow scipy's soft_l1 loss with scale f (so priors can stay quadratic)."""
    z = (r / f) ** 2
    return np.sign(r) * f * np.sqrt(2 * (np.sqrt(1 + z) - 1))


# ---------------------------------------------------------------- checks

def reprojection(joints, cams, pts, views):
    rows = {}
    for v in views:
        for n, m in joints.get(v, {}).items():
            if n in pts:
                e = float(np.linalg.norm(cams[v].project(pts[n][None])[0] - m["xy"]))
                rows.setdefault(v, {})[n] = (e, e / m["sigma"])
    return rows


def sigma_scale(joints, cams, views, rounds=3):
    """Per-view multipliers so that normalised residuals average 1 (counting the 3 lost degrees of freedom per joint)."""
    scale = {v: 1.0 for v in views}
    for _ in range(rounds):
        pts = triangulate_all(joints, cams, views, scale)
        chi, dof = {v: 0.0 for v in views}, {v: 0.0 for v in views}
        for n, x in pts.items():
            vs = [v for v in views if n in joints.get(v, {})]
            for v in vs:
                e = (cams[v].project(x[None])[0] - joints[v][n]["xy"]) / (joints[v][n]["sigma"] * scale[v])
                chi[v] += float(e @ e)
                dof[v] += 2 - 3 / len(vs)
        scale = {v: scale[v] * max(1.0, np.sqrt(chi[v] / dof[v])) if dof[v] > 0 else scale[v] for v in views}
    return scale


def leave_one_view_out(joints, cams, views, fit, scale):
    """Fit without each view, predict that view's marks: px and cm at the joint."""
    out = {}
    for hold in views:
        rest = [v for v in views if v != hold]
        p = fit(joints, cams, rest, scale)
        rows = []
        for n, m in joints[hold].items():
            if n in p:
                e = float(np.linalg.norm(cams[hold].project(p[n][None])[0] - m["xy"]))
                rows.append((n, e, e * cm_per_px(cams[hold], p[n])))
        out[hold] = rows
    return out


def summarise(rows):
    return dict(median_px=round(float(np.median([r[1] for r in rows])), 1), median_cm=round(float(np.median([r[2] for r in rows])), 1),
                max_px=round(float(max(r[1] for r in rows)), 1), joints={n: [round(e, 1), round(c, 1)] for n, e, c in rows}) if rows else {}


def alternative_cameras():
    """Re-solved cameras: each live/side/goal camera with one pitch line dropped, the front from its shot solve with
    one line dropped or with other distortion bounds. Together they stand for camera uncertainty."""
    T = soccer_penalty_area()
    old = cams_from(json.load(open(f"experiments/first_kick/results/{CLIP}/cameras.json")))
    alt = {v: [] for v in VIEWS}
    for v in OLD:
        m = json.load(open(f"experiments/first_kick/marks/{CLIP}/{v}.json"))
        grey = cv2.imread(f"experiments/first_kick/frames/{CLIP}/{v}.png").min(axis=2)
        seen = {n: snap_line(grey, ends, m.get("reach", 8)) for n, ends in m["lines"].items()}
        for drop in seen:
            try:
                alt[v].append(solve_camera({k: p for k, p in seen.items() if k != drop}, T, old[v].size, distortion=True).camera)
            except ValueError:
                pass
    front = json.load(open(f"experiments/first_kick/results/{CLIP}/front_ptz.json"))["contact_alternatives"]
    alt["front"] = list(cams_from({k: dict(v, size=(1920, 1080)) for k, v in front.items()}).values())
    return alt


def shifted_marks(joints, pm1, timing, shift):
    """Marks with the front and side views taken one frame early/late (where marks for that frame exist)."""
    j = {v: {n: dict(m) for n, m in d.items()} for v, d in joints.items()}
    if shift["front"]:
        j["front"] = {n: dict(m) for n, m in pm1[str(2664 + shift["front"])].items()}
    k = shift["side"]
    if k:
        for n in ("ball", "kick_ank"):
            x, y, s = timing["marks"][str(k)][n]
            j["side"][n] = dict(xy=[x, y], sigma=s, source="timing")
    return j


def monte_carlo(joints, cams, views, fit, scale, alts, pm1, timing, draws, what):
    """Knee angles under pixel noise (sigma), camera re-solves and +-1 frame timing on front and side."""
    out = []
    for _ in range(draws):
        cc = dict(cams)
        j = joints
        if "camera" in what:
            for v in views:
                pool = alts.get(v, [])
                if pool and RNG.random() < 0.5:
                    cc[v] = pool[RNG.integers(len(pool))]
        if "timing" in what:
            shift = {v: int(RNG.choice([-1, 0, 1], p=TIMING_P)) for v in ("front", "side")}
            j = shifted_marks(joints, pm1, timing, shift)
            if shift["front"]:
                cc["front"] = cams[f"front_{'m' if shift['front'] < 0 else 'p'}1"]
        if "pixel" in what:
            j = {v: {n: dict(m, xy=list(np.array(m["xy"], float) + RNG.normal(size=2) * m["sigma"] * scale.get(v, 1.0))) for n, m in d.items()} for v, d in j.items()}
        out.append(angles(fit(j, cc, views, scale)))
    return {k: np.array([a[k] for a in out if k in a]) for k in KNEES}


def band(v):
    return dict(p5=round(float(np.percentile(v, 5)), 1), p50=round(float(np.percentile(v, 50)), 1), p95=round(float(np.percentile(v, 95)), 1))


# ---------------------------------------------------------------- main

def main():
    draws = int(sys.argv[sys.argv.index("--draws") + 1]) if "--draws" in sys.argv else 300
    cams = cams_from(json.load(open(f"experiments/first_kick/results/{CLIP}/cameras_v2.json")))
    old_cams = cams_from(json.load(open(f"experiments/first_kick/results/{CLIP}/cameras.json")))
    joints = json.load(open(f"experiments/first_kick/marks/{CLIP}/joints.json"))
    pm1 = json.load(open(f"experiments/first_kick/marks/{CLIP}/joints_front_pm1.json"))
    timing = json.load(open(f"experiments/first_kick/marks/{CLIP}/timing.json"))
    report = {"notes": {"result1": "weighted triangulation, live+side+goal+front, no body priors",
                        "result2": "robust reprojection fit + soft priors; its segment lengths are assumptions, not evidence",
                        "knee_angle": "interior hip-knee-ankle angle, 180 = straight"}}

    scale = sigma_scale(joints, cams, VIEWS)
    old_scale = sigma_scale(joints, old_cams, OLD)
    print("== sigma multipliers so normalised residuals average 1 (never below 1):", {v: round(s, 2) for v, s in scale.items()},
          "| old 3-view:", {v: round(s, 2) for v, s in old_scale.items()})
    report["sigma_scale"] = scale

    r1 = triangulate_all(joints, cams, VIEWS, scale)
    r2 = constrained(joints, cams, VIEWS, scale)
    r0 = triangulate_all(joints, old_cams, OLD, old_scale)
    report["result1"] = {n: x.round(3).tolist() for n, x in r1.items()}
    report["result2"] = {n: x.round(3).tolist() for n, x in r2.items()}
    report["old_3view"] = {n: x.round(3).tolist() for n, x in r0.items()}

    print("\n== reprojection error (px; and in sigmas after scaling)")
    for name, p in (("result 1", r1), ("result 2", r2)):
        rep = reprojection(joints, cams, p, VIEWS)
        print(f"{name}: " + " | ".join(f"{v} rms {np.sqrt(np.mean([e**2 for e, _ in d.values()])):.1f}px" for v, d in rep.items()))
        report[f"reprojection_{name.replace(' ', '')}"] = {v: {n: round(e, 1) for n, (e, _) in d.items()} for v, d in rep.items()}

    print("\n== segment lengths (m): old 3-view | result 1 (4 views, no priors) | result 2 (priors: assumed, not evidence) | prior")
    L0, L1, L2 = lengths(r0), lengths(r1), lengths(r2)
    for s in SEGMENTS:
        pr = PRIORS.get(s)
        print(f"{s:17s} {L0.get(s, np.nan):5.2f} | {L1.get(s, np.nan):5.2f} | {L2.get(s, np.nan):5.2f} | " + (f"{pr[0]:.2f}+-{pr[1]:.2f}" if pr else "-"))
    report["segments"] = {s: dict(old=L0.get(s), result1=L1.get(s), result2=L2.get(s)) for s in SEGMENTS}
    for name, p in (("old", r0), ("result1", r1), ("result2", r2)):
        if "ball" in p and "kick_ank" in p:
            report.setdefault("ball_to_kick_ankle_m", {})[name] = float(np.linalg.norm(p["ball"] - p["kick_ank"]))
    print("ball to kicking ankle (m):", {k: round(v, 2) for k, v in report["ball_to_kick_ankle_m"].items()})

    print("\n== leave one view out: fit without the view, predict its marks (median px / cm; worst px)")
    con = lambda j, c, v, s: constrained(j, c, v, s)
    loo = {"old_3view": leave_one_view_out(joints, old_cams, OLD, triangulate_all, old_scale),
           "result1": leave_one_view_out(joints, cams, VIEWS, triangulate_all, scale),
           "result2": leave_one_view_out(joints, cams, VIEWS, con, scale)}
    # the old setup never fitted front, so its front prediction uses the old front camera
    p_old = triangulate_all(joints, old_cams, OLD, old_scale)
    loo["old_3view"]["front (old camera)"] = [(n, float(np.linalg.norm(old_cams["front"].project(p_old[n][None])[0] - m["xy"])), 0.0) for n, m in joints["front"].items() if n in p_old]
    loo["old_3view"]["front (old camera)"] = [(n, e, e * cm_per_px(old_cams["front"], p_old[n])) for n, e, _ in loo["old_3view"]["front (old camera)"]]
    loo["old_3view"]["front (new camera)"] = [(n, e, e * cm_per_px(cams["front"], p_old[n])) for n, e in
                                              ((n, float(np.linalg.norm(cams["front"].project(p_old[n][None])[0] - m["xy"]))) for n, m in joints["front"].items() if n in p_old)]
    report["leave_one_view_out"] = {k: {v: summarise(rows) for v, rows in d.items()} for k, d in loo.items()}
    for k, d in report["leave_one_view_out"].items():
        print(f"{k:10s} " + " | ".join(f"{v} {s['median_px']}px/{s['median_cm']}cm (max {s['max_px']})" for v, s in d.items() if s))

    print("\n== knee angles (deg, interior, 180 = straight)")
    base = {"old_3view": angles(r0), "result1": angles(r1), "result2": angles(r2)}
    for k, a in base.items():
        print(f"{k:10s} " + ", ".join(f"{n} {v:.0f}" for n, v in a.items()))
    report["knee_deg"] = {k: {n: round(v, 1) for n, v in a.items()} for k, a in base.items()}

    report["knee_deg_without_view"] = {}
    for hold in VIEWS:
        rest = [v for v in VIEWS if v != hold]
        a1, a2 = angles(triangulate_all(joints, cams, rest, scale)), angles(constrained(joints, cams, rest, scale))
        report["knee_deg_without_view"][hold] = dict(result1=a1, result2=a2)
        print(f"without {hold:5s}: result 1 " + ", ".join(f"{k} {v:.0f}" for k, v in a1.items()) + " | result 2 " + ", ".join(f"{k} {v:.0f}" for k, v in a2.items()))
    bias = {}
    for v in VIEWS:
        d = np.array([cams[v].project(r1[n][None])[0] - m["xy"] for n, m in joints[v].items() if n in r1])
        bias[v] = d.mean(0).round(1).tolist()
    report["mean_residual_px_result1"] = bias
    print("mean reprojection residual per view, result 1 (a shared shift means camera or timing, not marking):", bias)

    alts = alternative_cameras()
    print(f"camera alternatives: " + ", ".join(f"{v} {len(a)}" for v, a in alts.items()))
    mc = {}
    for name, fit, n in (("result1", triangulate_all, draws), ("result2", con, max(draws // 2, 50))):
        for what in (("pixel",), ("camera",), ("timing",), ("pixel", "camera", "timing")):
            key = "+".join(what)
            mc[(name, key)] = monte_carlo(joints, cams, VIEWS, fit, scale, alts, pm1, timing, n, what)
            print(f"{name} {key:20s} " + ", ".join(f"{k} 5-95%: {np.percentile(v, 5):.0f}-{np.percentile(v, 95):.0f}" for k, v in mc[(name, key)].items()))
    mc_old = monte_carlo(joints, old_cams, OLD, triangulate_all, old_scale, {v: alts[v] for v in OLD}, pm1, timing, draws, ("pixel", "camera"))
    print("old_3view pixel+camera   " + ", ".join(f"{k} 5-95%: {np.percentile(v, 5):.0f}-{np.percentile(v, 95):.0f}" for k, v in mc_old.items()))
    report["knee_deg_ranges"] = {f"{a}|{b}": {k: band(v) for k, v in d.items()} for (a, b), d in mc.items()}
    report["knee_deg_ranges"]["old_3view|pixel+camera"] = {k: band(v) for k, v in mc_old.items()}

    print("\n== result 2 with priors halved / doubled in strength (sd x2 / x0.5)")
    report["prior_strength"] = {}
    for label, f in (("weaker (sd x2)", 2.0), ("stronger (sd x0.5)", 0.5)):
        p = constrained(joints, cams, VIEWS, scale, prior_factor=f)
        a, L = angles(p), lengths(p)
        report["prior_strength"][label] = dict(knee=a, segments=L)
        print(f"{label:18s} knees " + ", ".join(f"{k} {v:.0f}" for k, v in a.items()) + " | " + ", ".join(f"{s} {v:.2f}" for s, v in L.items() if s in PRIORS))

    print("\n== front taken one frame early / late (2663 / 2665 marks and cameras)")
    report["front_timing"] = {}
    for sh in (-1, 1):
        j = shifted_marks(joints, pm1, timing, {"front": sh, "side": 0})
        cc = dict(cams, front=cams[f"front_{'m' if sh < 0 else 'p'}1"])
        a1, a2 = angles(triangulate_all(j, cc, VIEWS, scale)), angles(constrained(j, cc, VIEWS, scale))
        report["front_timing"][str(sh)] = dict(result1=a1, result2=a2)
        print(f"front {sh:+d}: result 1 " + ", ".join(f"{k} {v:.0f}" for k, v in a1.items()) + " | result 2 " + ", ".join(f"{k} {v:.0f}" for k, v in a2.items()))

    json.dump(report, open(f"experiments/first_kick/results/{CLIP}/skeleton_v2.json", "w"), indent=1, default=float)
    if "--no-plot" not in sys.argv:
        make_plot(r1, r2, base)
    print(f"\nwrote experiments/first_kick/results/{CLIP}/skeleton_v2.json" + ("" if "--no-plot" in sys.argv else f" and experiments/first_kick/results/{CLIP}/skeleton_v2.png"))


BONES = [("head", "reach_sho"), ("reach_sho", "reach_elb"), ("reach_elb", "reach_wri"), ("kick_hip", "trail_hip"),
         ("kick_hip", "kick_knee"), ("kick_knee", "kick_ank"), ("trail_hip", "trail_knee"), ("trail_knee", "trail_ank"),
         ("reach_sho", "kick_hip"), ("reach_sho", "trail_hip")]
SHORT = {"head": "head", "reach_sho": "sho", "reach_elb": "elb", "reach_wri": "wri", "kick_hip": "k.hip", "kick_knee": "k.knee",
         "kick_ank": "k.ank", "trail_hip": "t.hip", "trail_knee": "t.knee", "trail_ank": "t.ank", "ball": "ball"}


def bone_colour(a, b):
    return "tab:red" if a.startswith("kick") and b.startswith("kick") else "tab:blue" if a.startswith("trail") and b.startswith("trail") else "0.2"


def make_plot(r1, r2, knees):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    T = soccer_penalty_area()
    allp = np.array(list(r1.values()) + list(r2.values()))
    centre = (allp.max(0) + allp.min(0)) / 2
    half = (allp.max(0) - allp.min(0)).max() / 2 + 0.15
    fig = plt.figure(figsize=(17, 6.6))
    views = [("oblique", 20, -55), ("along the goal line (from -y)", 0, -90), ("from the pitch (camera 'front' side, +x)", 0, 0)]
    for i, (title, el, az) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d", computed_zorder=False)
        for n, (a, b) in T.lines.items():
            a, b = np.array(a, float), np.array(b, float)
            if n in ("six_front", "six_right"):
                line = a + np.linspace(0, 1, 400)[:, None] * (b - a)
                line = line[np.all(np.abs(line[:, :2] - centre[:2]) <= half, axis=1)]  # 3D axes do not clip
                if len(line):
                    ax.plot(line[:, 0], line[:, 1], line[:, 2], color="tab:green", lw=1)
        for p, style, alpha in ((r1, "-", 1.0), (r2, "--", 0.9)):
            for a, b in BONES:
                if a in p and b in p:
                    ax.plot(*zip(p[a], p[b]), ls=style, color=bone_colour(a, b), lw=2.4 if style == "-" else 1.8, alpha=alpha)
            for n, x in p.items():
                ax.scatter(*x, s=70 if n == "ball" else 14, color="gold" if n == "ball" else "k", edgecolor="k", alpha=alpha, depthshade=False)
        if i == 0:
            for n, x in r1.items():
                ax.text(*(x + [0, 0, 0.05]), SHORT.get(n, n), fontsize=7.5, color="0.15",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
        ax.set_xlim(centre[0] - half, centre[0] + half); ax.set_ylim(centre[1] - half, centre[1] + half)
        ax.set_zlim(max(0, centre[2] - half), max(0, centre[2] - half) + 2 * half)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(el, az); ax.set_title(title, fontsize=10)
        ax.set_xlabel("x (m, into pitch)", fontsize=8); ax.set_ylabel("y (m, along goal line)", fontsize=8); ax.set_zlabel("z (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        if i:  # the axis that points at the viewer only clutters
            edge = ax.yaxis if i == 1 else ax.xaxis
            edge.set_ticklabels([]); edge.label.set_visible(False)
    k1, k2 = knees["result1"], knees["result2"]
    handles = [Line2D([], [], color="k", lw=2.4, label=f"result 1: triangulation, 4 views, no priors (knees kick {k1['kick']:.0f}, trail {k1['trail']:.0f} deg)"),
               Line2D([], [], color="k", lw=1.8, ls="--", label=f"result 2: + soft body-length priors (knees kick {k2['kick']:.0f}, trail {k2['trail']:.0f} deg)"),
               Line2D([], [], color="tab:red", lw=2, label="kicking leg"), Line2D([], [], color="tab:blue", lw=2, label="trailing leg"),
               Line2D([], [], color="0.2", lw=2, label="head / reaching arm / torso"), Line2D([], [], color="tab:green", lw=1, label="six-yard lines")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Bicycle kick at ball contact, 3D from live + side + goal + front (equal axes, metres)", fontsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.12, wspace=0.05)
    fig.savefig(f"experiments/first_kick/results/{CLIP}/skeleton_v2.png", dpi=110)


if __name__ == "__main__":
    main()
