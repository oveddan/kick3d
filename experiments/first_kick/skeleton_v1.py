"""3D skeleton of the player at the bicycle-kick contact, triangulated from the solved cameras.

Run:  uv run -q --with matplotlib python experiments/first_kick/skeleton_v1.py [--no-resolve] [--no-plot]
(The first, 3-view version, kept to reproduce skeleton.json/png. experiments/first_kick/skeleton.py is the current one.)
Reads  experiments/first_kick/results/bicycle/cameras.json, experiments/first_kick/marks/bicycle/joints.json, experiments/first_kick/marks/bicycle/timing.json
Writes experiments/first_kick/results/bicycle/skeleton.json and experiments/first_kick/results/bicycle/skeleton.png

Fit views: live, side, goal.  `front` is only a check (its focal length and depth are poorly determined).
Joint names are body-relative, not left/right: kick_* is the striking leg, trail_* the other leg, reach_* the
arm that reaches for the ground (the other arm is not visible).
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pitchcam.camera import Camera, solve_camera, triangulate  # noqa: E402
from pitchcam.marks import snap_line  # noqa: E402
from pitchcam.template import soccer_penalty_area  # noqa: E402

CLIP = "bicycle"
FIT = ("live", "side", "goal")
CHECK = "front"
RNG = np.random.default_rng(1)
SEGMENTS = {
    "kick_thigh": ("kick_hip", "kick_knee"), "kick_shin": ("kick_knee", "kick_ank"),
    "trail_thigh": ("trail_hip", "trail_knee"), "trail_shin": ("trail_knee", "trail_ank"),
    "upper_arm": ("reach_sho", "reach_elb"), "forearm": ("reach_elb", "reach_wri"),
    "hip_width": ("kick_hip", "trail_hip"), "head_to_shoulder": ("head", "reach_sho"),
}
EXPECT = {"kick_thigh": "0.40-0.46", "kick_shin": "0.40-0.45", "trail_thigh": "0.40-0.46", "trail_shin": "0.40-0.45",
          "upper_arm": "~0.30", "forearm": "~0.25 (to wrist)", "hip_width": "~0.20-0.30 (joint centres)",
          "head_to_shoulder": "~0.25-0.30 (head centre)"}
KNEES = {"kick": ("kick_hip", "kick_knee", "kick_ank"), "trail": ("trail_hip", "trail_knee", "trail_ank")}


def load_cameras():
    d = json.load(open(f"experiments/first_kick/results/{CLIP}/cameras.json"))
    return {k: Camera(v["focal"], np.array(v["rotation"]), np.array(v["position"]), tuple(v["size"]), v["k1"]) for k, v in d.items()}


def solve(joints, cams, views=FIT, perturb=False):
    """{joint: (point, {view: pixel error})} using every joint seen in >= 2 of `views`."""
    out = {}
    names = sorted({n for v in views for n in joints.get(v, {})})
    for n in names:
        vs = [v for v in views if n in joints.get(v, {})]
        if len(vs) < 2:
            continue
        px = np.array([joints[v][n]["xy"] for v in vs], float)
        sg = np.array([joints[v][n]["sigma"] for v in vs], float)
        if perturb:
            px = px + RNG.normal(size=px.shape) * sg[:, None]
        x, e = triangulate([cams[v] for v in vs], px, sg)
        out[n] = (x, dict(zip(vs, e)))
    return out


def knee_angle(p, hip, knee, ank):
    a, b = p[hip] - p[knee], p[ank] - p[knee]
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def angles(points):
    return {k: knee_angle(points, *v) for k, v in KNEES.items() if all(j in points for j in v)}


def ray_angle(cams, joints, n, vs):
    """Smallest angle between two sight lines (so cameras looking at the point from opposite ends count as 0)."""
    r = {v: cams[v].rays(np.array([joints[v][n]["xy"]], float))[0] for v in vs}
    ang = [np.degrees(np.arccos(np.clip(abs(r[a] @ r[b]), -1, 1))) for a, b in combinations(vs, 2)]
    return min(ang, default=0.0), max(ang, default=0.0), {f"{a}-{b}": round(float(x), 0) for (a, b), x in zip(combinations(vs, 2), ang)}


def cm_per_px(cam, x):
    return float(cam.depth(x[None])[0] / cam.focal * 100)


def main():
    resolve, plot = "--no-resolve" not in sys.argv, "--no-plot" not in sys.argv
    cams = load_cameras()
    joints = json.load(open(f"experiments/first_kick/marks/{CLIP}/joints.json"))
    sol = solve(joints, cams)
    pts = {n: x for n, (x, _) in sol.items()}
    report = {"joints": {}, "segments": {}, "checks": {}}

    print("== 1. triangulated joints (x into pitch, y along goal line, z up; metres), fit views live/side/goal")
    for n, (x, err) in sol.items():
        vs = list(err)
        src = "/".join(joints[v][n]["source"][0] for v in vs)
        amin, amax, pairs = ray_angle(cams, joints, n, vs)
        ang = amax
        msg = f"{n:10s} {np.round(x, 2)}  err px " + " ".join(f"{v}:{e:.1f}" for v, e in err.items()) + f"  sight-line angles {pairs}  src {src}"
        fx = None
        if n in joints.get(CHECK, {}):
            q = cams[CHECK].project(x[None])[0]
            fx = float(np.linalg.norm(q - joints[CHECK][n]["xy"]))
            msg += f"  | front check {fx:.1f} px = {fx * cm_per_px(cams[CHECK], x):.0f} cm"
        print(msg)
        report["joints"][n] = dict(xyz=x.round(3).tolist(), views=vs, err_px={v: round(float(e), 2) for v, e in err.items()},
                                   sight_line_angles_deg=pairs, front_check_px=None if fx is None else round(fx, 1))
    skipped = sorted({n for v in joints for n in joints[v]} - set(pts))
    if skipped:
        print("not triangulated (seen in <2 fit views):", skipped)

    print("\n== 2. segment lengths (m)")
    for s, (a, b) in SEGMENTS.items():
        if a in pts and b in pts:
            L = float(np.linalg.norm(pts[a] - pts[b]))
            report["segments"][s] = round(L, 3)
            print(f"{s:17s} {L:.2f}   expected {EXPECT[s]}")
        else:
            print(f"{s:17s} n/a (joint missing)")
    if "ball" in pts and "kick_ank" in pts:
        d = float(np.linalg.norm(pts["ball"] - pts["kick_ank"]))
        report["checks"]["ball_to_kick_ankle_m"] = round(d, 3)
        print(f"ball to kicking ankle {d:.2f} m  (expected ~0.1-0.25)")
    if "reach_wri" in pts:
        report["checks"]["hand_z_m"] = round(float(pts["reach_wri"][2]), 3)
        print(f"reaching wrist height z = {pts['reach_wri'][2]:.2f} m  (hand tip should be ~0)")

    print("\n== 3. cross-validation: triangulate from two fit views, predict the third")
    cv = {}
    for n in sorted({n for v in FIT for n in joints.get(v, {})}):
        vs = [v for v in FIT if n in joints.get(v, {})]
        if len(vs) < 3:
            continue
        for hold in vs:
            rest = [v for v in vs if v != hold]
            x, _ = triangulate([cams[v] for v in rest], np.array([joints[v][n]["xy"] for v in rest], float), np.array([joints[v][n]["sigma"] for v in rest]))
            e = float(np.linalg.norm(cams[hold].project(x[None])[0] - joints[hold][n]["xy"]))
            cv.setdefault(hold, []).append((n, e, e * cm_per_px(cams[hold], x)))
    for hold, rows in cv.items():
        print(f"hold out {hold}: " + ", ".join(f"{n} {e:.0f}px/{c:.0f}cm" for n, e, c in rows)
              + f"   | median {np.median([r[1] for r in rows]):.1f}px / {np.median([r[2] for r in rows]):.0f}cm")
    report["cross_validation"] = {h: [dict(joint=n, px=round(e, 1), cm=round(c, 1)) for n, e, c in rows] for h, rows in cv.items()}
    print("front used as an extra held-out view (triangulate live+side+goal, project into front):")
    fr = []
    for n in joints[CHECK]:
        if n in pts:
            e = float(np.linalg.norm(cams[CHECK].project(pts[n][None])[0] - joints[CHECK][n]["xy"]))
            fr.append((n, e, e * cm_per_px(cams[CHECK], pts[n])))
    print("  " + ", ".join(f"{n} {e:.0f}px/{c:.0f}cm" for n, e, c in fr))

    print("\n== 4. timing: shift the side view by k frames (marks re-made on registered neighbouring frames)")
    timing = json.load(open(f"experiments/first_kick/marks/{CLIP}/timing.json"))["marks"]
    rows = []
    for k, m in sorted(timing.items(), key=lambda t: int(t[0])):
        r = {"k": int(k)}
        side = {"xy": m["ball"][:2], "sigma": m["ball"][2]}
        x, e = triangulate([cams["live"], cams["side"], cams["goal"]],
                           np.array([joints["live"]["ball"]["xy"], side["xy"], joints["goal"]["ball"]["xy"]], float),
                           np.array([joints["live"]["ball"]["sigma"], side["sigma"], joints["goal"]["ball"]["sigma"]], float))
        r["ball_rms_px"] = float(np.sqrt(np.mean(e**2))); r["ball_xyz"] = x.round(2).tolist()
        a = m["kick_ank"]
        x2, e2 = triangulate([cams["live"], cams["side"]], np.array([joints["live"]["kick_ank"]["xy"], a[:2]], float), np.array([joints["live"]["kick_ank"]["sigma"], a[2]]))
        r["ankle_rms_px"] = float(np.sqrt(np.mean(e2**2))); r["ankle_xyz"] = x2.round(2).tolist()
        # ball-ankle distance when the ankle is taken at the same shift
        r["ball_ankle_m"] = float(np.linalg.norm(x - x2))
        rows.append(r)
        print(f"k={k:>2}: ball rms {r['ball_rms_px']:.1f}px at {r['ball_xyz']} | ankle rms {r['ankle_rms_px']:.1f}px at {r['ankle_xyz']} | ball-ankle {r['ball_ankle_m']:.2f} m")
    report["timing"] = rows
    print("ball only, live shifted by kl (rows) and side shifted by ks (columns), goal fixed; rms reprojection px:")
    grid = {}
    lb = json.load(open(f"experiments/first_kick/marks/{CLIP}/timing.json"))["live_ball"]
    for kl in range(-2, 3):
        line = []
        for ks in range(-2, 3):
            L, S = lb[str(kl)], timing[str(ks)]["ball"]
            _, e = triangulate([cams["live"], cams["side"], cams["goal"]], np.array([L[:2], S[:2], joints["goal"]["ball"]["xy"]], float),
                               np.array([L[2], S[2], joints["goal"]["ball"]["sigma"]]))
            grid[f"live{kl}_side{ks}"] = float(np.sqrt(np.mean(e**2))); line.append(f"{grid[f'live{kl}_side{ks}']:5.1f}")
        print(f"  kl={kl:>2}: " + " ".join(line))
    report["timing_ball_grid"] = grid

    print("\n== 5. knee angle (interior, 180 = straight), perturbing pixels by their sigma (300 draws)")
    base = angles(pts)
    draws = [angles({n: x for n, (x, _) in solve(joints, cams, perturb=True).items()}) for _ in range(300)]
    report["knee_deg"] = {}
    for k in base:
        v = np.array([d[k] for d in draws if k in d])
        lo, hi = np.percentile(v, [5, 95])
        report["knee_deg"][k] = dict(value=round(base[k], 1), std=round(float(v.std()), 1), p5=round(float(lo), 1), p95=round(float(hi), 1))
        print(f"{k:5s} knee {base[k]:.0f} deg   pixel-noise std {v.std():.1f}, 5-95% {lo:.0f}-{hi:.0f}")
    if resolve:
        T = soccer_penalty_area()
        alt = {v: [] for v in FIT}
        for v in FIT:
            m = json.load(open(f"experiments/first_kick/marks/{CLIP}/{v}.json"))
            grey = cv2.imread(f"experiments/first_kick/frames/{CLIP}/{v}.png").min(axis=2)
            seen = {n: snap_line(grey, ends, m.get("reach", 8)) for n, ends in m["lines"].items()}
            for drop in seen:
                try:
                    alt[v].append((drop, solve_camera({k: p for k, p in seen.items() if k != drop}, T, cams[v].size, distortion=True).camera))
                except ValueError:
                    pass
        worst = {k: [] for k in base}
        moves = {}
        for v in FIT:
            for drop, c in alt[v]:
                cc = dict(cams); cc[v] = c
                p = {n: x for n, (x, _) in solve(joints, cc).items()}
                for k, a in angles(p).items():
                    worst[k].append(a)
                moves[(v, drop)] = max(np.linalg.norm(p[n] - pts[n]) for n in pts if n in p) * 100
        report["knee_deg_camera_resolve"] = {}
        for k, a in worst.items():
            a = np.array(a)
            report["knee_deg_camera_resolve"][k] = dict(min=round(float(a.min()), 1), max=round(float(a.max()), 1), n=len(a))
            print(f"{k:5s} knee when any one pitch line is dropped and that camera re-solved ({len(a)} solves): {a.min():.0f}-{a.max():.0f} deg")
        w = max(moves, key=moves.get)
        print(f"largest joint movement from dropping one line: {moves[w]:.0f} cm (view {w[0]}, line {w[1]}); median {np.median(list(moves.values())):.0f} cm")
        report["camera_resolve_max_joint_move_cm"] = round(float(max(moves.values())), 1)

    json.dump(report, open(f"experiments/first_kick/results/{CLIP}/skeleton.json", "w"), indent=1)
    if plot:
        make_plot(pts)
    print(f"\nwrote experiments/first_kick/results/{CLIP}/skeleton.json" + (f" and experiments/first_kick/results/{CLIP}/skeleton.png" if plot else ""))


BONES = [("head", "reach_sho"), ("reach_sho", "reach_elb"), ("reach_elb", "reach_wri"), ("kick_hip", "trail_hip"),
         ("kick_hip", "kick_knee"), ("kick_knee", "kick_ank"), ("trail_hip", "trail_knee"), ("trail_knee", "trail_ank"),
         ("reach_sho", "kick_hip"), ("reach_sho", "trail_hip")]


def make_plot(pts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = soccer_penalty_area()
    fig = plt.figure(figsize=(16, 5.5))
    views = [("oblique", 22, -60), ("from the touchline (along y)", 0, -90), ("from above", 90, -90)]
    for i, (title, el, az) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        for n, (a, b) in T.lines.items():
            if n.startswith("touch") or n.startswith("box"):
                continue
            a, b = np.array(a, float), np.array(b, float)
            ax.plot(*zip(a, b), color="0.55" if n != "six_front" else "tab:green", lw=1.5 if n == "six_front" else 1)
        for a, b in BONES:
            if a in pts and b in pts:
                ax.plot(*zip(pts[a], pts[b]), color="tab:blue", lw=2.5)
        for n, x in pts.items():
            if n == "ball":
                ax.scatter(*x, s=90, color="gold", edgecolor="k")
            else:
                ax.scatter(*x, s=18, color="tab:red" if n.startswith("kick") else "tab:blue" if n.startswith("trail") else "k")
        c = np.mean([x for x in pts.values()], 0)
        ax.set_xlim(c[0] - 3, c[0] + 3); ax.set_ylim(c[1] - 3, c[1] + 3); ax.set_zlim(0, 3)
        ax.set_box_aspect((1, 1, 0.5)); ax.view_init(el, az); ax.set_title(title)
        ax.set_xlabel("x (m, into pitch)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z")
    fig.suptitle("red: kicking leg, blue: trailing leg, black: head/arm, gold: ball; green: six-yard line")
    fig.tight_layout()
    fig.savefig(f"experiments/first_kick/results/{CLIP}/skeleton.png", dpi=110)


if __name__ == "__main__":
    main()
