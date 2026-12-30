"""Floor test (Pulisic): two hand-marked angles predict the foot point in a third, through the solved cameras only.
Reads the hand marks, cameras and the scorer's picture heights; fits no body. Writes results.json, errors.jpg, worst_case.jpg here.
    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/floor/floor.py"""
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares, minimize, minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/body/baseline/sam3d"))
import common as C  # noqa: E402  the project's own projection and undistortion

LINE = {"ankle": 8.3, "toe": 10.4}  # % of height, 90th percentile, set before the test
JOINTS = ["left_ankle", "right_ankle", "left_toe", "right_toe"]
CONTACT = {"live": 273, "side": 3206, "front": 2664}

views = C.load_views()
pics = json.loads((ROOT / "handmarks/score/predictions.json").read_text())["pictures"]
marks = {p.stem: json.loads(p.read_text()) for p in sorted((ROOT / "handmarks/marks").glob("*.json"))}
assert set(marks) == set(pics) and len(marks) == 36

# --- usable marks: the blind ones, status "placed", exactly as score.py takes them ---
obs, cant = defaultdict(dict), []
assert len({(m["view"], m["offset"]) for m in marks.values()}) == len(marks), "two mark files share a view and offset"
for i, m in marks.items():
    v, o = m["view"], m["offset"]
    entry = views[v][str(o)]
    assert m["video_frame"] == entry["frame"] == CONTACT[v] + o
    for n in JOINTS:
        k = m["blind"]["marks"][n]
        if k["status"] == "placed":
            obs[o, n][v] = dict(id=i, frame=entry["frame"], xy=np.array([k["x"], k["y"]]), cam=entry["camera"], H=pics[i]["H_px"])
        else:
            cant.append([i, n])


def rays(a):
    return np.array(a["cam"]["position"], float), C.unproject_dir(a["cam"], a["xy"])


def ray_stats(a, b):
    """Angle between two viewing rays (degrees) and their closest distance (cm)."""
    (p, d), (q, e) = rays(a), rays(b)
    n = np.cross(d, e)
    return float(np.degrees(np.arccos(np.clip(d @ e, -1, 1)))), float(100 * abs((q - p) @ n) / np.linalg.norm(n))


def triangulate(obs_list):
    """Point nearest to the undistorted rays (linear), then least squares on pixel error. No robust loss, no outlier removal."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for a in obs_list:
        p, d = rays(a)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ p
    X0 = np.linalg.solve(A, b)
    return least_squares(lambda X: np.concatenate([C.project(a["cam"], X) - a["xy"] for a in obs_list]), X0, method="lm", xtol=1e-12, ftol=1e-12).x


def summ(R):
    pct, px = [r["pct"] for r in R], [r["px"] for r in R]
    return dict(n=len(R), pct_median=round(float(np.median(pct)), 2), pct_p90=round(float(np.percentile(pct, 90)), 2), pct_max=round(max(pct), 2),
                px_median=round(float(np.median(px)), 2), px_p90=round(float(np.percentile(px, 90)), 2))


def case(o, n, used, held, V):
    X = triangulate([V[u] for u in used])
    h = V[held]
    q = C.project(h["cam"], X)
    d = q - h["xy"]
    px = float(np.linalg.norm(d))
    r = dict(moment=o, joint=n, kind=n.split("_")[1], used=list(used), held_out=held, held_out_frame=h["frame"], px=px, pct=100 * px / h["H"],
             dx_px=float(d[0]), dy_px=float(d[1]), mark=h["xy"].tolist(), predicted=q.tolist(), point_m=X.tolist())
    if len(used) == 2:
        r["ray_angle_deg"], r["ray_gap_cm"] = ray_stats(V[used[0]], V[used[1]])
    # self-check: a perfect pair must return its own point
    back = triangulate([dict(V[u], xy=C.project(V[u]["cam"], X)) for u in used])
    assert np.linalg.norm(back - X) < 1e-5
    return r


cases, together, two = [], [], []
for (o, n), V in sorted(obs.items()):
    names = [v for v in ("live", "side", "front") if v in V]
    if len(names) >= 3:
        for held in names:
            rest = [v for v in names if v != held]
            cases += [case(o, n, pair, held, V) for pair in combinations(rest, 2)]
            together.append(case(o, n, tuple(rest), held, V))
    elif len(names) == 2:
        ang, gap = ray_stats(V[names[0]], V[names[1]])
        two.append(dict(moment=o, joint=n, pair=names, ray_angle_deg=ang, ray_gap_cm=gap))

primary = {}
for k in LINE:
    R = [r for r in cases if r["kind"] == k]
    s = summ(R)
    primary[k] = dict(s, moments=len({r["moment"] for r in R}), moment_joints=len({(r["moment"], r["joint"]) for r in R}), line_p90_pct=LINE[k],
                      verdict="pass" if np.percentile([r["pct"] for r in R], 90) <= LINE[k] else "fail")


def breakdown(key):
    out = {}
    for k in LINE:
        g = defaultdict(list)
        for r in cases:
            if r["kind"] == k:
                g[str(key(r))].append(r)
        out[k] = {a: dict(summ(R), mean_dx_px=round(float(np.mean([r["dx_px"] for r in R])), 2), mean_dy_px=round(float(np.mean([r["dy_px"] for r in R])), 2)) for a, R in g.items()}
    return out


def gaps(R):
    out = {}
    for p in sorted({"+".join(r["pair"]) for r in R}):
        S = [r for r in R if "+".join(r["pair"]) == p]
        G = [r["ray_gap_cm"] for r in S]
        out[p] = dict(n=len(S), angle_deg=[round(min(r["ray_angle_deg"] for r in S), 1), round(max(r["ray_angle_deg"] for r in S), 1)],
                      gap_cm_median=round(float(np.median(G)), 2), gap_cm_max=round(max(G), 2))
    return out


# context: the older v1 body at the same points, and a check that this file's scoring gives back the pass line on all points
def v1(ids_joints, kind):
    E = []
    for i, n in ids_joints:
        if n.endswith(kind):
            m = marks[i]["blind"]["marks"][n]
            q = pics[i]["methods"]["v1" if kind == "ankle" else "v1_pushed"][n]
            E.append(100 * float(np.hypot(q[0] - m["x"], q[1] - m["y"])) / pics[i]["H_px"])
    return dict(n=len(E), pct_median=round(float(np.median(E)), 2), pct_p90=round(float(np.percentile(E, 90)), 2))


every = [(a["id"], n) for (o, n), V in obs.items() for a in V.values()]
tested = [(a["id"], n) for (o, n), V in obs.items() if len(V) == 3 for a in V.values()]
v1_all = {k: v1(every, k) for k in LINE}
assert {k: round(s["pct_p90"], 1) for k, s in v1_all.items()} == LINE, v1_all

# --- observations only, never fed back into the primary result ---
def moved(a, dx):
    return dict(a, xy=a["xy"] + np.array([dx, 0.0]))


three = {k: V for k, V in sorted(obs.items()) if len(V) == 3}
sens = defaultdict(list)  # how far the prediction moves when one used mark moves 1 px sideways
for r in cases:
    V = three[r["moment"], r["joint"]]
    for u in r["used"]:
        X = triangulate([moved(V[a], 1.0) if a == u else V[a] for a in r["used"]])
        sens[f"{u} mark, predicting {r['held_out']}"].append(float(np.linalg.norm(C.project(V[r["held_out"]]["cam"], X) - r["predicted"])))
P3 = {k: triangulate(list(V.values())) for k, V in three.items()}
speed = {n: {f"{a}..{b}": round(float(np.linalg.norm(P3[b, n] - P3[a, n]) / (b - a) * 100), 1) for a, b in ((-30, -26), (-26, -20)) if (a, n) in P3 and (b, n) in P3} for n in JOINTS}
foot = {}  # ankle-to-toe distance of each side when the point is built from each pair, cm
for o in (-30, -26, -20):
    for s_ in ("left", "right"):
        if (o, f"{s_}_toe") in three:
            foot[f"{o} {s_}"] = {"+".join(q): round(100 * float(np.linalg.norm(np.subtract(*[triangulate([three[o, f"{s_}_{j}"][v] for v in q]) for j in ("toe", "ankle")]))), 1) for q in combinations(CONTACT, 2)}
swap = {}
for t in two:  # would exchanging left and right in one of the two pictures close the gap?
    n = t["joint"]
    m = ("right" if n[0] == "l" else "left") + n[n.index("_"):]
    a, b = t["pair"]
    if b in obs.get((t["moment"], m), {}):
        swap[f"{t['moment']:+d} {a} {n} with {b} {m}"] = [round(t["ray_gap_cm"], 1), round(ray_stats(obs[t["moment"], n][a], obs[t["moment"], m][b])[1], 1)]
observations = dict(
    sideways_sign={v: dict(n=len(D), positive=sum(d > 0 for d in D)) for v in CONTACT for D in [[r["dx_px"] for r in cases if r["held_out"] == v]]},
    px_moved_per_1px_sideways={k: round(float(np.median(v)), 2) for k, v in sens.items()},
    foot_speed_cm_per_frame=speed, foot_length_cm_by_pair=foot, two_angle_gap_cm_as_named_then_exchanged=swap)

# --- secondary: one number per foot point, and the verdict with each foot point left out in turn ---
points = defaultdict(list)
for r in cases:
    points[r["moment"], r["joint"]].append(r["pct"])
per_point = [dict(moment=o, joint=n, kind=n.split("_")[1], n=len(E), pct_largest=round(max(E), 2), pct_median=round(float(np.median(E)), 2)) for (o, n), E in sorted(points.items())]
secondary = dict(per_point=per_point, over_points={}, leave_one_point_out={})
for k in LINE:
    P = [q for q in per_point if q["kind"] == k]
    secondary["over_points"][k] = dict(points=len(P), **{f"of_{a}": dict(median=round(float(np.median([q[a] for q in P])), 2), p90=round(float(np.percentile([q[a] for q in P], 90)), 2)) for a in ("pct_largest", "pct_median")})
    L = [(q["moment"], q["joint"], float(np.percentile([r["pct"] for r in cases if r["kind"] == k and (r["moment"], r["joint"]) != (q["moment"], q["joint"])], 90))) for q in P]
    secondary["leave_one_point_out"][k] = dict(line_p90_pct=LINE[k], p90_min=round(min(x[2] for x in L), 2), p90_max=round(max(x[2] for x in L), 2),
                                             verdict_flips=[f"{o} {n}" for o, n, v in L if (v <= LINE[k]) != (primary[k]["verdict"] == "pass")],
                                             without={f"{o} {n}": round(v, 2) for o, n, v in L})
matched = []  # same foot, same moment, both ankle and toe tested
for o, n in sorted(points):
    a = n.replace("_toe", "_ankle")
    if n.endswith("_toe") and (o, a) in points:
        matched.append(dict(moment=o, foot=n.split("_")[0], toe_over_ankle=round(float(np.median(points[o, n]) / np.median(points[o, a])), 2)))
ratios = [m["toe_over_ankle"] for m in matched]
secondary["toe_over_ankle_matched"] = dict(feet=matched, n=len(matched), median=round(float(np.median(ratios)), 2), min=min(ratios), max=max(ratios), toe_larger=sum(x > 1 for x in ratios))

# --- exploratory, fitted to the same cases, never fed back: one constant picture shift on all of one angle's marks ---
def shifted_errors(view, d, kinds):
    """Held-out error of every case of these kinds, re-triangulated with `d` px added to every mark of `view`, used or held out."""
    out = []
    for (o, n), V in three.items():
        k = n.split("_")[1]
        if k not in kinds:
            continue
        W = {v: (dict(a, xy=a["xy"] + d) if v == view else a) for v, a in V.items()}
        for held in W:
            X = triangulate([W[v] for v in W if v != held])
            px = float(np.linalg.norm(C.project(W[held]["cam"], X) - W[held]["xy"]))
            out.append((k, px, 100 * px / W[held]["H"]))
    return out


def sse(view, d, kinds):
    return sum(px ** 2 for _, px, _ in shifted_errors(view, d, kinds))


def described(view, d, kinds):
    E = shifted_errors(view, d, tuple(LINE))
    out = dict(sum_sq_px=round(sum(px ** 2 for k, px, _ in E if k in kinds), 1), rms_px=round(float(np.sqrt(np.mean([px ** 2 for k, px, _ in E if k in kinds]))), 2))
    for k in LINE:
        S = [p for j, _, p in E if j == k]
        out[k] = dict(pct_median=round(float(np.median(S)), 2), pct_p90=round(float(np.percentile(S, 90)), 2))
    return out


FITS = {"all": tuple(LINE), "ankle_only": ("ankle",), "toe_only": ("toe",)}
shift = dict(note="Exploratory description fitted to the same cases it is scored on. Not a correction; the primary result is unchanged. "
                  "Shift = pixels added to the marks of one angle. ankle/toe medians and 90th percentiles are shown for every fit, whichever cases it was fitted to.",
             unshifted={f: described("live", np.zeros(2), k) for f, k in FITS.items()}, x_only={}, x_and_y={})
for view in CONTACT:
    shift["x_only"][view], shift["x_and_y"][view] = {}, {}
    for f, kinds in FITS.items():
        fx = lambda x: sse(view, np.array([x, 0.0]), kinds)  # noqa: E731
        o1 = minimize_scalar(fx, bounds=(-40, 40), method="bounded", options=dict(xatol=1e-4))
        assert o1.success and abs(o1.x) < 39 and o1.fun <= min(fx(x) for x in range(-40, 41, 5)) + 1e-6
        shift["x_only"][view][f] = dict(dx_px=round(float(o1.x), 2), **described(view, np.array([o1.x, 0.0]), kinds))
        o2 = min((minimize(lambda d: sse(view, d, kinds), x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=2000,
                  initial_simplex=np.array(x0) + [[0, 0], [3, 0], [0, 3]])) for x0 in ([0.0, 0.0], [o1.x, 0.0])), key=lambda r: r.fun)
        assert o2.success and o2.fun <= o1.fun + 1e-3
        shift["x_and_y"][view][f] = dict(dx_px=round(float(o2.x[0]), 2), dy_px=round(float(o2.x[1]), 2), **described(view, o2.x, kinds))

# --- what the two-ray gap can see: ray angle to the plane of the three cameras, and gap change per 1 px of one mark ---
def signed_gap_cm(a, b):
    (p, d), (q, e) = rays(a), rays(b)
    n = np.cross(d, e)
    return float(100 * (q - p) @ n / np.linalg.norm(n))


elev = defaultdict(list)
for V in three.values():
    A, B, Cc = (np.array(V[v]["cam"]["position"], float) for v in CONTACT)
    nrm = np.cross(B - A, Cc - A)
    nrm /= np.linalg.norm(nrm)
    for v in CONTACT:
        elev[v].append(float(np.degrees(np.arcsin(abs(rays(V[v])[1] @ nrm)))))
ray_plane = dict(angle_to_camera_plane_deg={v: dict(min=round(min(e), 1), median=round(float(np.median(e)), 1), max=round(max(e), 1)) for v, e in elev.items()},
                 gap_change_cm_per_1px={})
for a, b in combinations(CONTACT, 2):
    out, pooled = {}, defaultdict(list)
    for moved_view in (a, b):
        for axis, d in (("x", np.array([1.0, 0.0])), ("y", np.array([0.0, 1.0]))):
            G = [abs(signed_gap_cm(*[dict(V[v], xy=V[v]["xy"] + d) if v == moved_view else V[v] for v in (a, b)]) - signed_gap_cm(V[a], V[b])) for V in three.values()]
            out.setdefault(f"moving_{moved_view}", {})[axis] = round(float(np.median(G)), 3)
            pooled[axis] += G
    ray_plane["gap_change_cm_per_1px"][f"{a}+{b}"] = dict(x=round(float(np.median(pooled["x"])), 3), y=round(float(np.median(pooled["y"])), 3), **out)

primary_pairs = [dict(pair=r["used"], **{k: r[k] for k in ("ray_angle_deg", "ray_gap_cm")}) for r in cases]
worst = sorted(cases, key=lambda r: -r["pct"])
count = lambda c: sum(len(V) == c for V in obs.values())  # noqa: E731
res = dict(
    clip="Pulisic bicycle kick", note=__doc__, primary=primary, moments_tested=sorted({r["moment"] for r in cases}),
    real_offset={v: {str(o): views[v][str(o)]["real_offset"] for o in sorted({r["moment"] for r in cases})} for v in CONTACT},
    coverage=dict(three_angles=count(3), two_angles=count(2), one_angle=count(1), two_angle_moments=sorted({t["moment"] for t in two}), cant_tell=cant),
    all_other_angles={k: summ([r for r in together if r["kind"] == k]) for k in LINE},
    by_held_out=breakdown(lambda r: r["held_out"]), by_pair=breakdown(lambda r: "+".join(r["used"])), by_moment=breakdown(lambda r: r["moment"]), by_joint=breakdown(lambda r: r["joint"]),
    pair_rays=gaps(primary_pairs), two_angle_rays=gaps(two),
    two_angle_gap_cm={k: dict(n=len(G), median=round(float(np.median(G)), 2), p90=round(float(np.percentile(G, 90)), 2), max=round(max(G), 2)) for k in LINE for G in [[t["ray_gap_cm"] for t in two if t["joint"].endswith(k)]]},
    v1_same_points={k: v1(tested, k) for k in LINE}, v1_all_points=v1_all,
    worst_ten=[{k: r[k] for k in ("held_out", "held_out_frame", "moment", "joint", "used", "px", "pct")} for r in worst[:10]],
    observations=observations, secondary_per_point=secondary, exploratory_single_angle_shift=shift, ray_camera_plane=ray_plane,
    two_angle_cases=two, cases=cases)
(HERE / "results.json").write_text(json.dumps(res, indent=1))

# --- chart ---
COL = {"live": "#2b7bba", "side": "#d95f02", "front": "#3a9d5d"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, k in zip(axes, LINE):
    R = sorted((r for r in cases if r["kind"] == k), key=lambda r: r["pct"])
    for v, c in COL.items():
        ax.plot([x + 1 for x, r in enumerate(R) if r["held_out"] == v], [r["pct"] for r in R if r["held_out"] == v], "o", ms=8, color=c, label=f"{v} held out")
    ax.axhline(LINE[k], color="#333", ls="--", lw=1.2)
    ax.text(.6, LINE[k] + .15, f"pass line for the 90th percentile: {LINE[k]}%", fontsize=9, va="bottom")
    p90 = primary[k]["pct_p90"]
    ax.axhline(p90, color="#999", lw=1)
    ax.text(.6, p90 + .15, f"90th percentile here: {p90:.1f}%", fontsize=9, va="bottom", color="#666")
    ax.set_title(f"{k}s, {len(R)} cases", loc="left", fontsize=11)
    ax.set_xlabel("cases, smallest to largest error")
    ax.set_xticks(range(3, len(R) + 1, 3))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("error in the held-out angle, % of height")
axes[0].set_ylim(0, max(max(LINE.values()), worst[0]["pct"]) * 1.12)
axes[1].legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle("Pulisic: two hand-marked angles predict the third (frames -30, -26, -20 from contact only)", fontsize=12)
fig.tight_layout()
fig.savefig(HERE / "errors.jpg", dpi=130)

# --- worst case picture ---
w = worst[0]
cap = cv2.VideoCapture(str(ROOT / "video/pulisic-bicycle-kick.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, w["held_out_frame"])
ok, im = cap.read()
assert ok and im.shape[:2] == (1080, 1920)
frames = json.loads((ROOT / "handmarks/frames.json").read_text())["frames"]
x0, y0, x1, y1 = next(f["crop"] for f in frames if f["frame"] == w["held_out_frame"])
s = 1000 / (x1 - x0)
im = cv2.resize(im[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
at = lambda p: tuple(int(round((p[a] + .5 - (x0, y0)[a]) * s)) for a in (0, 1))  # noqa: E731  marks are pixel centres
for p, c, t, up in ((w["mark"], (80, 220, 80), "human mark", w["dy_px"] > 0), (w["predicted"], (60, 60, 255), "predicted", w["dy_px"] <= 0)):
    a = at(p)
    b = (a[0] + 120, a[1] + (-70 if up else 80))
    for col, th in (((0, 0, 0), 5), (c, 2)):
        cv2.line(im, a, b, col, th, cv2.LINE_AA)
        cv2.drawMarker(im, a, col, cv2.MARKER_CROSS, 26, th, cv2.LINE_AA)
        cv2.putText(im, t, (b[0] + 6, b[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, .8, col, th, cv2.LINE_AA)
bar = np.full((50, im.shape[1], 3), 24, np.uint8)
cv2.putText(bar, f"Pulisic, {w['held_out']} frame {w['held_out_frame']} ({w['moment']:+d}), {w['joint'].replace('_', ' ')} from {' + '.join(w['used'])}: {w['px']:.1f} px, {w['pct']:.1f}% of height", (12, 33), cv2.FONT_HERSHEY_SIMPLEX, .68, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(str(HERE / "worst_case.jpg"), np.vstack([bar, im]), [cv2.IMWRITE_JPEG_QUALITY, 90])

print(json.dumps({k: v for k, v in res.items() if k in ("primary", "coverage", "v1_same_points")}, indent=None))
print(json.dumps(observations, indent=1))
print(json.dumps(dict(secondary=secondary, shift=shift, ray_plane=ray_plane)))
for r in cases:
    print(r["moment"], r["joint"], "+".join(r["used"]), "->", r["held_out"], f"{r['px']:.2f}px {r['pct']:.2f}% d=({r['dx_px']:.1f},{r['dy_px']:.1f}) angle {r['ray_angle_deg']:.1f} gap {r['ray_gap_cm']:.2f}cm")
for t in two:
    print("two", t["moment"], t["joint"], t["pair"], round(t["ray_angle_deg"], 1), round(t["ray_gap_cm"], 2))
