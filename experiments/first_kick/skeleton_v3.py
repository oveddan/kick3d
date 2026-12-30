"""3D skeleton at the bicycle-kick contact (v3): new blind marks, plus the low touchline camera; goal view as a check.

Run:  uv run -q --with matplotlib python experiments/first_kick/skeleton_v3.py [--draws N]
Reads  experiments/first_kick/marks/bicycle/joints_v3.json (frozen blind marks), experiments/first_kick/results/bicycle/cameras_v2.json (live, side, front: unchanged),
       experiments/first_kick/results/bicycle/low_ptz.json (experiments/first_kick/solve_low.py), experiments/first_kick/results/bicycle/goal_lens.json (experiments/first_kick/solve_goal.py),
       experiments/first_kick/results/bicycle/skeleton_v2.json (for comparison), and for the +-1 frame timing test experiments/first_kick/marks/bicycle/{joints,joints_front_pm1,timing}.json
Writes experiments/first_kick/results/bicycle/{cameras_v3.json, skeleton_v3.json, skeleton_v3.png, skeleton_v3_on_frames.jpg}

Views in the fit were chosen from camera tests alone, before any skeleton was drawn:
  live, side, front: as in v2 (cameras_v2.json).
  low: shot solve, 34 line frames; see experiments/first_kick/results/bicycle/low_ptz.json.
  goal: OUT. No richer lens model clearly improved it on pitch markings (experiments/first_kick/solve_goal.py); its marks are only predicted.
Result 1: plain weighted triangulation (skeleton.triangulate_all), no body priors.
Result 2: skeleton.constrained: robust reprojection + soft length priors (lengths are assumptions, not evidence).
Timing (+-1 frame) can only be tested on front and side, where neighbouring-frame marks exist: the shift each joint
makes between frames is taken from those older marks and added to the new marks.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pitchcam.camera import Camera  # noqa: E402
from skeleton import (KNEES, PRIORS, SEGMENTS, TIMING_P, alternative_cameras, angles, band, cams_from, cm_per_px, constrained,
                      lengths, reprojection, sigma_scale, summarise, triangulate_all)

CLIP = "bicycle"
FIT = ("live", "side", "front", "low")
CHECK = ("goal",)
ALL = FIT + CHECK
FRAMES = {"live": 273, "side": 3206, "front": 2664, "low": 3654, "goal": 3912}
RNG = np.random.default_rng(3)
BONES = [("head", "reach_sho"), ("reach_sho", "reach_elb"), ("reach_elb", "reach_wri"), ("kick_hip", "trail_hip"),
         ("kick_hip", "kick_knee"), ("kick_knee", "kick_ank"), ("kick_ank", "kick_toe"), ("trail_hip", "trail_knee"),
         ("trail_knee", "trail_ank"), ("trail_ank", "trail_toe"), ("reach_sho", "kick_hip"), ("reach_sho", "trail_hip")]


def cam_dict(c: Camera, **extra):
    return dict(focal=c.focal, rotation=np.asarray(c.rotation).tolist(), position=np.asarray(c.position).tolist(), size=list(c.size), k1=c.k1, **extra)


def build_cameras():
    v2 = json.load(open(f"experiments/first_kick/results/{CLIP}/cameras_v2.json"))
    low = json.load(open(f"experiments/first_kick/results/{CLIP}/low_ptz.json"))
    out = {k: dict(v) for k, v in v2.items()}
    c = str(FRAMES["low"])
    for name, key in (("low", c), ("low_m1", str(FRAMES["low"] - 1)), ("low_p1", str(FRAMES["low"] + 1))):
        src = low["cameras"].get(key) or low["contact_neighbours"][key]
        out[name] = dict(frame=int(key), focal=src["focal"], rotation=src["rotation"], position=src["position"], size=[1920, 1080], k1=src["k1"],
                         rms=low["solutions"]["0.03"]["rms"], model="ptz shot solve (experiments/first_kick/solve_low.py)")
    out["goal"] = dict(out["goal"], note="unchanged from v2; EXCLUDED from the v3 fit (no lens model clearly better on pitch markings, see goal_lens.json); used only as a check")
    out["_views_in_fit"] = list(FIT)
    return out


def marks_v3():
    j = json.load(open(f"experiments/first_kick/marks/{CLIP}/joints_v3.json"))
    return {v: {n: dict(xy=m["xy"], sigma=m["sigma"]) for n, m in d.items()} for v, d in j.items() if not v.startswith("_")}


def timing_deltas():
    """{view: {shift: {joint: (dx, dy)}}} from the older neighbouring-frame marks."""
    old = json.load(open(f"experiments/first_kick/marks/{CLIP}/joints.json"))
    pm1 = json.load(open(f"experiments/first_kick/marks/{CLIP}/joints_front_pm1.json"))
    tim = json.load(open(f"experiments/first_kick/marks/{CLIP}/timing.json"))
    out = {"front": {}, "side": {}}
    for sh in (-1, 1):
        out["front"][sh] = {n: np.subtract(m["xy"], old["front"][n]["xy"]) for n, m in pm1[str(FRAMES["front"] + sh)].items() if n in old["front"]}
        out["side"][sh] = {n: np.subtract(tim["marks"][str(sh)][n][:2], tim["marks"]["0"][n][:2]) for n in tim["marks"][str(sh)]}
    return out


def perturb(joints, cams, scale, alts, deltas, what, all_cams):
    cc, j = dict(cams), {v: {n: dict(m) for n, m in d.items()} for v, d in joints.items()}
    if "camera" in what:
        for v in FIT:
            pool = alts.get(v, [])
            if pool and RNG.random() < 0.5:
                cc[v] = pool[RNG.integers(len(pool))]
    if "timing" in what:
        for v in ("front", "side"):
            sh = int(RNG.choice([-1, 0, 1], p=TIMING_P))
            if sh:
                for n, d in deltas[v][sh].items():
                    if n in j[v]:
                        j[v][n]["xy"] = list(np.add(j[v][n]["xy"], d))
                if v == "front":
                    cc["front"] = all_cams[f"front_{'m' if sh < 0 else 'p'}1"]
    if "pixel" in what:
        for v, d in j.items():
            for n, m in d.items():
                m["xy"] = list(np.array(m["xy"], float) + RNG.normal(size=2) * m["sigma"] * scale.get(v, 1.0))
    return j, cc


def predict(cams, joints, pts, view):
    rows = []
    for n, m in joints[view].items():
        if n in pts:
            e = cams[view].project(pts[n][None])[0] - m["xy"]
            rows.append((n, float(np.linalg.norm(e)), float(np.linalg.norm(e)) * cm_per_px(cams[view], pts[n]), e))
    return rows


def loo(joints, cams, fit, scale):
    out = {}
    for hold in FIT:
        p = fit(joints, cams, [v for v in FIT if v != hold], scale)
        out[hold] = [(n, e, c) for n, e, c, _ in predict(cams, joints, p, hold)]
    return out


# ---------------------------------------------------------------- drawing

def dashed(img, p, q, colour, th=2, dash=7):
    p, q = np.array(p, float), np.array(q, float)
    n = max(int(np.linalg.norm(q - p) / dash), 1)
    for k in range(0, n, 2):
        a, b = p + (q - p) * k / n, p + (q - p) * min(k + 1, n) / n
        cv2.line(img, tuple(int(v) for v in a.round()), tuple(int(v) for v in b.round()), colour, th, cv2.LINE_AA)


def colour(a, b):
    return (60, 60, 230) if a.startswith("kick") and b.startswith("kick") else (230, 120, 40) if a.startswith("trail") and b.startswith("trail") else (40, 230, 230)


def on_frames(cams, joints, r1, r2, path, tile_h=420):
    cols = []
    for v in ALL:
        img = cv2.imread(f"experiments/first_kick/frames/{CLIP}/{v}.png")
        xy = np.array([m["xy"] for m in joints[v].values()])
        proj = np.array([cams[v].project(p[None])[0] for p in list(r1.values()) + list(r2.values())])
        allp = np.vstack([xy, proj[np.isfinite(proj).all(1)]])
        lo, hi = allp.min(0), allp.max(0)
        pad = 0.25 * (hi - lo).max() + 10
        cx, cy = (lo + hi) / 2
        half = (hi - lo).max() / 2 + pad
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(1920, cx + half)), int(min(1080, cy + half))
        s = tile_h / (y1 - y0)
        raw = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        ann = (raw * 0.75).astype(np.uint8)
        to = lambda p: (np.asarray(p, float) - [x0, y0]) * s
        for pts, style in ((r1, "solid"), (r2, "dash")):
            px = {n: to(cams[v].project(p[None])[0]) for n, p in pts.items()}
            for a, b in BONES:
                if a in px and b in px and np.isfinite([*px[a], *px[b]]).all():
                    if style == "solid":
                        cv2.line(ann, tuple(int(t) for t in px[a].round()), tuple(int(t) for t in px[b].round()), colour(a, b), 2, cv2.LINE_AA)
                    else:
                        dashed(ann, px[a], px[b], colour(a, b), 2)
            if "ball" in px and np.isfinite(px["ball"]).all():
                cv2.circle(ann, tuple(int(t) for t in px["ball"].round()), 6 if style == "solid" else 9, (0, 215, 255), 2 if style == "solid" else 1, cv2.LINE_AA)
        for n, m in joints[v].items():
            q = to(m["xy"])
            cv2.circle(ann, tuple(int(t) for t in q.round()), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(ann, tuple(int(t) for t in q.round()), max(2, int(m["sigma"] * s)), (255, 255, 255), 1, cv2.LINE_AA)
        w = raw.shape[1]
        label = f"{v} {FRAMES[v]}" + (" (check only)" if v in CHECK else "")
        for im in (raw, ann):
            cv2.putText(im, label, (6, 20), 0, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cols.append(np.vstack([raw, ann]))
    legend = np.zeros((40, sum(c.shape[1] for c in cols), 3), np.uint8)
    cv2.putText(legend, "top: raw crops. bottom: result 1 solid (no priors), result 2 dashed (priors); white dots = v3 marks, rings = 1 sigma. "
                "red kick leg, blue trail leg, yellow head/arm/torso, orange ring ball", (8, 26), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, np.vstack([np.hstack(cols), legend]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def plot3d(r1, r2, knees, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from pitchcam.template import soccer_penalty_area

    T = soccer_penalty_area()
    allp = np.array(list(r1.values()) + list(r2.values()))
    centre = (allp.max(0) + allp.min(0)) / 2
    half = (allp.max(0) - allp.min(0)).max() / 2 + 0.15
    fig = plt.figure(figsize=(17, 6.6))
    col = lambda a, b: "tab:red" if a.startswith("kick") and b.startswith("kick") else "tab:blue" if a.startswith("trail") and b.startswith("trail") else "0.2"
    for i, (title, el, az) in enumerate([("oblique", 20, -55), ("along the goal line (from -y)", 0, -90), ("from the pitch (+x)", 0, 0)]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d", computed_zorder=False)
        for n in ("six_front", "six_right"):
            a, b = (np.array(p, float) for p in T.lines[n])
            line = a + np.linspace(0, 1, 400)[:, None] * (b - a)
            line = line[np.all(np.abs(line[:, :2] - centre[:2]) <= half, axis=1)]
            if len(line):
                ax.plot(line[:, 0], line[:, 1], line[:, 2], color="tab:green", lw=1)
        for p, style in ((r1, "-"), (r2, "--")):
            for a, b in BONES:
                if a in p and b in p:
                    ax.plot(*zip(p[a], p[b]), ls=style, color=col(a, b), lw=2.4 if style == "-" else 1.8)
            for n, x in p.items():
                ax.scatter(*x, s=70 if n == "ball" else 14, color="gold" if n == "ball" else "k", edgecolor="k", depthshade=False)
        ax.set_xlim(centre[0] - half, centre[0] + half); ax.set_ylim(centre[1] - half, centre[1] + half)
        ax.set_zlim(max(0, centre[2] - half), max(0, centre[2] - half) + 2 * half)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(el, az); ax.set_title(title, fontsize=10); ax.tick_params(labelsize=7)
    k1, k2 = knees["result1"], knees["result2"]
    fig.legend(handles=[Line2D([], [], color="k", lw=2.4, label=f"result 1: triangulation, no priors (knees kick {k1.get('kick', np.nan):.0f}, trail {k1.get('trail', np.nan):.0f} deg)"),
                        Line2D([], [], color="k", lw=1.8, ls="--", label=f"result 2: + soft length priors (knees kick {k2.get('kick', np.nan):.0f}, trail {k2.get('trail', np.nan):.0f} deg)"),
                        Line2D([], [], color="tab:red", lw=2, label="kicking leg"), Line2D([], [], color="tab:blue", lw=2, label="trailing leg")],
               loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Bicycle kick at contact, v3: live + side + front + low, blind marks (metres, equal axes)", fontsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.12, wspace=0.05)
    fig.savefig(path, dpi=110)


# ---------------------------------------------------------------- main

def main():
    draws = int(sys.argv[sys.argv.index("--draws") + 1]) if "--draws" in sys.argv else 300
    camjson = build_cameras()
    json.dump(camjson, open(f"experiments/first_kick/results/{CLIP}/cameras_v3.json", "w"), indent=1)
    all_cams = cams_from({k: v for k, v in camjson.items() if not k.startswith("_")})
    cams = {v: all_cams[v] for v in ALL}
    joints = marks_v3()
    rep = {"views_in_fit": list(FIT), "check_views": list(CHECK)}

    scale = sigma_scale(joints, cams, FIT)
    print("sigma multipliers:", {v: round(s, 2) for v, s in scale.items()})
    rep["sigma_scale"] = scale
    con = lambda j, c, v, s: constrained(j, c, v, s)
    r1, r2 = triangulate_all(joints, cams, FIT, scale), constrained(joints, cams, FIT, scale)
    rep["result1"] = {n: x.round(3).tolist() for n, x in r1.items()}
    rep["result2"] = {n: x.round(3).tolist() for n, x in r2.items()}

    for name, p in (("result1", r1), ("result2", r2)):
        rp = reprojection(joints, cams, p, FIT)
        rep[f"reprojection_{name}"] = {v: {n: round(e, 1) for n, (e, _) in d.items()} for v, d in rp.items()}
        print(f"{name} reprojection: " + " | ".join(f"{v} rms {np.sqrt(np.mean([e**2 for e, _ in d.values()])):.1f}px" for v, d in rp.items()))

    v2 = json.load(open(f"experiments/first_kick/results/{CLIP}/skeleton_v2.json"))
    L1, L2 = lengths(r1), lengths(r2)
    print("\nsegments (m): v2 result1 | v3 result1 (no priors) | v3 result2 (priors)")
    for s in SEGMENTS:
        print(f"  {s:17s} {v2['segments'][s]['result1'] or np.nan:5.2f} | {L1.get(s, np.nan):5.2f} | {L2.get(s, np.nan):5.2f}")
    rep["segments"] = {s: dict(v2_result1=v2["segments"][s]["result1"], result1=L1.get(s), result2=L2.get(s)) for s in SEGMENTS}
    rep["ball_to_kick_ankle_m"] = {k: float(np.linalg.norm(p["ball"] - p["kick_ank"])) for k, p in (("result1", r1), ("result2", r2)) if "ball" in p and "kick_ank" in p}

    lo = {"result1": loo(joints, cams, triangulate_all, scale), "result2": loo(joints, cams, con, scale)}
    rep["leave_one_view_out"] = {k: {v: summarise(rows) for v, rows in d.items()} for k, d in lo.items()}
    allrows = {k: [r for rows in d.values() for r in rows] for k, d in lo.items()}
    rep["leave_one_view_out_overall_median_cm"] = {k: float(np.median([r[2] for r in rows])) for k, rows in allrows.items()}
    print("\nleave one view out (median px / cm):")
    for k, d in rep["leave_one_view_out"].items():
        print(f"  {k}: " + " | ".join(f"{v} {s['median_px']}px/{s['median_cm']}cm" for v, s in d.items() if s) + f" | all joints median {rep['leave_one_view_out_overall_median_cm'][k]:.1f} cm")
    v2loo = v2["leave_one_view_out"]["result1"]
    print("  v2 result1: " + " | ".join(f"{v} {s['median_px']}px/{s['median_cm']}cm" for v, s in v2loo.items() if s))

    checks = {}
    for v in CHECK:
        for name, p in (("result1", r1), ("result2", r2)):
            rows = predict(cams, joints, p, v)
            checks[f"{v}|{name}"] = dict(summarise([(n, e, c) for n, e, c, _ in rows]), mean_offset_px=np.mean([r[3] for r in rows], axis=0).round(1).tolist())
    rep["check_views"] = checks
    print("\ncheck view (never fitted):", {k: (d["median_px"], d["median_cm"], d["mean_offset_px"]) for k, d in checks.items()})

    knees = {"result1": angles(r1), "result2": angles(r2)}
    rep["knee_deg"] = knees
    print("\nknees:", {k: {n: round(a) for n, a in d.items()} for k, d in knees.items()}, "| v2:", v2["knee_deg"].get("result1"), v2["knee_deg"].get("result2"))
    rep["knee_deg_without_view"] = {h: dict(result1=angles(triangulate_all(joints, cams, [v for v in FIT if v != h], scale)),
                                            result2=angles(constrained(joints, cams, [v for v in FIT if v != h], scale))) for h in FIT}
    for h, d in rep["knee_deg_without_view"].items():
        print(f"  without {h}: r1 {({k: round(a) for k, a in d['result1'].items()})} r2 {({k: round(a) for k, a in d['result2'].items()})}")

    alts = alternative_cameras()
    lowalt = json.load(open(f"experiments/first_kick/results/{CLIP}/low_ptz.json"))["contact_alternatives"]
    alts["low"] = list(cams_from({k: dict(v, size=(1920, 1080)) for k, v in lowalt.items()}).values())
    deltas = timing_deltas()
    mc = {}
    for name, fit, n in (("result1", triangulate_all, draws), ("result2", con, max(draws // 2, 60))):
        for what in (("pixel",), ("camera",), ("timing",), ("pixel", "camera", "timing")):
            out = []
            for _ in range(n):
                j, cc = perturb(joints, cams, scale, alts, deltas, what, all_cams)
                out.append(angles(fit(j, cc, FIT, scale)))
            mc[f"{name}|{'+'.join(what)}"] = {k: band(np.array([a[k] for a in out if k in a])) for k in KNEES}
            print(f"  {name} {'+'.join(what):20s} " + ", ".join(f"{k} {b['p5']:.0f}-{b['p95']:.0f} (median {b['p50']:.0f})" for k, b in mc[f"{name}|{'+'.join(what)}"].items()))
    rep["knee_deg_ranges"] = mc
    rep["notes"] = {"timing": "only front and side get +-1 frame shifts (neighbour-frame marks exist only there); live and low timing untested",
                    "camera": "alternatives: live/side leave-one-line-out re-solves, front shot alternatives, low distortion bounds + leave-one-frame-out + half-shot solves",
                    "knee_angle": "interior hip-knee-ankle, 180 = straight"}
    json.dump(rep, open(f"experiments/first_kick/results/{CLIP}/skeleton_v3.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    plot3d(r1, r2, knees, f"experiments/first_kick/results/{CLIP}/skeleton_v3.png")
    on_frames(cams, joints, r1, r2, f"experiments/first_kick/results/{CLIP}/skeleton_v3_on_frames.jpg")
    print("\nwrote experiments/first_kick/results/bicycle/cameras_v3.json, skeleton_v3.json, skeleton_v3.png, skeleton_v3_on_frames.jpg")


if __name__ == "__main__":
    main()
