"""Timing test (Pulisic): does shifting one angle in time make SAM 3D Body's 2D joints agree better across the three angles?
And do those automatic joints show the floor test's sideways disagreement? Reads only; writes results.json and sweep.jpg here.
    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/timing/timing.py

Convention: shift s = the angle's joints are read at its own time (offset + s). Joints exist every 2 frames; values between are linear.
Camera at a fractional frame: the point is projected with both neighbouring frames' cameras and the two pixels blended.
Triangulation is floor.py's (linear rays, then least squares on pixels); copied, because importing floor.py would rewrite its outputs."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/body/baseline/sam3d"))
import common as C  # noqa: E402
import compare as K  # noqa: E402
import triangulate_n as T  # noqa: E402

VIEWS = ["live", "side", "front"]
OUT = ROOT / "experiments/body/baseline/sam3d/out_kick"
SHIFTS = np.arange(-12, 13) / 4.0
RAW_SHIFTS = [-4, -2, 0, 2, 4]  # whole sample steps: no interpolation, so no noise averaging
PHASES = {"all": lambda o: True, "run-up (<-16)": lambda o: o < -16, "contact (-16..+8)": lambda o: -16 <= o <= 8, "after (>+8)": lambda o: o > 8}
GROUPS = {g: T.GROUPS[g] for g in ("ankles", "knees", "hips", "shoulders", "elbows", "wrists", "toes")}
GROUPS = dict(GROUPS, head=["head"], neck=["neck"], **{"all joints": C.OURS})
GI = {g: [C.IDX[n] for n in N] for g, N in GROUPS.items()}
BOOT, SEED = 4000, 20261222
TEST_DRAWS = 1000  # bootstrap draws for the common-shift test
FITS = {"three_point": [1, 2, 3], "five_point": [0, 1, 2, 3, 4]}  # rows of RAW_SHIFTS

views = C.load_views()
index = json.loads((OUT / "index.json").read_text())
tri = json.loads((ROOT / "experiments/body/baseline/sam3d/tri_kick/body.json").read_text())["moments"]


# ---------------------------------------------------------------- automatic joints
def load_joints():
    """named: left/right as the project's three-view pipeline decided (tri_kick); raw: as the model labelled them."""
    raw, named = ({v: {} for v in VIEWS} for _ in range(2))
    flips = {v: {"legs": [], "arms": []} for v in VIEWS}
    for e in index["entries"]:
        v, o = e["view"], e["offset"]
        m, why = K.read_person(json.loads((OUT / "raw" / f"{e['id']}.json").read_text()), np.array(e["sent"], float) / 2, o)
        assert m, why
        (k2,), used = C.map_model(m["names"], [m["kp2"]])
        assert len(used) >= 4
        a = K.to_frame(k2, e)
        assert np.isfinite(a).all()
        raw[v][o] = a
        for chain, names in T.CHAINS.items():
            if v in tri[str(o)]["lr_flipped_views"][chain]:
                a = T.swap_chain(a, names)
                flips[v][chain].append(o)
        named[v][o] = a
    return raw, named, flips, used


# ---------------------------------------------------------------- geometry
def cam_at(v, t):
    f = int(np.floor(t))
    return views[v][str(f)]["camera"], views[v][str(f + 1)]["camera"] if t != f else None, t - f


def project(cb, X):
    a, b, w = cb
    p = C.project(a, X)
    return p if b is None else (1 - w) * p + w * C.project(b, X)


def sample(table, v, t):
    """(16,2) pixels and camera of angle v at time t, from a table {even offset: (16,2)}."""
    lo = 2 * int(np.floor(t / 2))
    w = (t - lo) / 2
    a = table[v][lo] if w == 0 else (1 - w) * table[v][lo] + w * table[v][lo + 2]
    return a, cam_at(v, t)


def triangulate(obs):
    """obs: list of (xy, blended camera)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for xy, cb in obs:
        cam = cb[1] if cb[1] is not None and cb[2] > 0.5 else cb[0]
        p, d = np.array(cam["position"], float), C.unproject_dir(cam, xy)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ p
    X0 = np.linalg.solve(A, b)
    return least_squares(lambda X: np.concatenate([project(cb, X) - xy for xy, cb in obs]), X0, method="lm", xtol=1e-10, ftol=1e-10).x


def errors(table, offsets, view=None, s=0.0, joints=range(16)):
    """-> (offsets, 16, 3 held-out views, 2) prediction minus joint, px, with `view` read at offset+s."""
    E = np.full((len(offsets), 16, 3, 2), np.nan)
    for i, o in enumerate(offsets):
        S = [sample(table, v, o + (s if v == view else 0)) for v in VIEWS]
        for j in joints:
            for h in range(3):
                X = triangulate([(S[k][0][j], S[k][1]) for k in range(3) if k != h])
                E[i, j, h] = project(S[h][1], X) - S[h][0][j]
    return E


def sweep(table, offsets, view, shifts, joints=range(16)):
    """squared error, (shifts, offsets, 16, 3)."""
    return np.array([(errors(table, offsets, view, float(s), joints) ** 2).sum(-1) for s in shifts])


# ---------------------------------------------------------------- summaries of a sweep
def boot_idx(n, block=3):
    """Moving-block bootstrap over offsets (neighbouring moments are not independent)."""
    rng = np.random.default_rng(SEED)
    block = min(block, n)
    starts = rng.integers(0, n - block + 1, size=(BOOT, int(np.ceil(n / block))))
    return (starts[:, :, None] + np.arange(block)).reshape(BOOT, -1)[:, :n]


def best_of(Q, offsets, keep, joints):
    sel = [i for i, o in enumerate(offsets) if keep(o)]
    A = Q[:, sel][:, :, joints]
    per = np.nansum(A, axis=(2, 3))  # shifts x offsets
    mse = per.mean(1) / (len(joints) * 3)
    med = np.median(A.reshape(len(Q), -1), axis=1)
    z = int(np.where(SHIFTS == 0)[0][0])
    k = int(np.argmin(mse))
    B = SHIFTS[np.argmin(per[:, boot_idx(len(sel))].sum(2), axis=0)]
    return dict(offsets=len(sel), best_shift=float(SHIFTS[k]), ci90=[float(np.percentile(B, 5)), float(np.percentile(B, 95))], at_edge=bool(k in (0, len(SHIFTS) - 1)),
                mse_zero=float(mse[z]), mse_best=float(mse[k]), mse_drop_pct=float(100 * (1 - mse[k] / mse[z])),
                best_shift_by_median=float(SHIFTS[int(np.argmin(med))]), median_px_zero=float(np.sqrt(med[z])), median_px_best=float(np.sqrt(med.min())),
                mse=mse.tolist(), median_px=np.sqrt(med).tolist())


def vertex(x, y):
    a, b, _ = np.polyfit(x, y.reshape(len(x), -1), 2)
    return np.where(a > 0, -b / (2 * np.where(a > 0, a, 1)), np.nan)


def raw_fit(Q, offsets, keep, joints):
    """Parabola through whole-sample shifts only (-2, 0, +2; also -4..+4). None where the curve does not open upward."""
    sel = [i for i, o in enumerate(offsets) if keep(o)]
    per = np.nansum(Q[:, sel][:, :, joints], axis=(2, 3))  # raw shifts x offsets
    out = dict(mse={str(s): float(per[n].mean() / (len(joints) * 3)) for n, s in enumerate(RAW_SHIFTS)})
    for name, rows in (("three_point", [1, 2, 3]), ("five_point", [0, 1, 2, 3, 4])):
        x = np.array(RAW_SHIFTS)[rows]
        v = float(vertex(x, per[rows].sum(1))[0])
        B = vertex(x, per[rows][:, boot_idx(len(sel))].sum(2))
        ok = np.isfinite(B)
        out[name] = dict(best_shift=None if np.isnan(v) else v, ci90=[float(np.percentile(B[ok], 5)), float(np.percentile(B[ok], 95))] if ok.any() else None,
                         no_minimum_share=float(1 - ok.mean()))
    return out


def common_shift_test(R, offsets, joints):
    """Do the phases prefer different shifts? No-interpolation vertex per phase, offsets resampled inside each phase in blocks of 3
    neighbours (1000 draws), and the difference between phases. Intervals are conditional on the draw(s) having a minimum."""
    phases = [p for p in PHASES if p != "all"]
    run_up, contact, after = phases
    out = {}
    for name, rows in FITS.items():
        x = np.array(RAW_SHIFTS)[rows]
        limit = float(x.max())
        draws, fit = {}, dict(sampled_range=[-limit, limit], phases={}, differences={})

        def interval(B):
            if not len(B):
                return dict(ci90=None, ci90_extrapolated=None)
            ci = [float(np.percentile(B, 5)), float(np.percentile(B, 95))]
            return dict(ci90=ci, ci90_extrapolated=[bool(abs(c) > limit) for c in ci])

        for n, p in enumerate(phases):
            sel = [i for i, o in enumerate(offsets) if PHASES[p](o)]
            per = np.nansum(R[:, sel][:, :, joints], axis=(2, 3))[rows]
            rng = np.random.default_rng([SEED, n])
            block = min(3, len(sel))
            starts = rng.integers(0, len(sel) - block + 1, size=(TEST_DRAWS, int(np.ceil(len(sel) / block))))
            idx = (starts[:, :, None] + np.arange(block)).reshape(TEST_DRAWS, -1)[:, :len(sel)]
            B = draws[p] = vertex(x, per[:, idx].sum(2))
            ok = np.isfinite(B)
            v = float(vertex(x, per.sum(1))[0])
            fit["phases"][p] = dict(offsets=len(sel), best_shift=None if np.isnan(v) else v, extrapolated=bool(abs(v) > limit), no_minimum_share=float(1 - ok.mean()),
                                    extrapolated_share=float((ok & (np.abs(np.nan_to_num(B)) > limit)).mean()), **interval(B[ok]))
        for p in (run_up, after):
            D = draws[p] - draws[contact]
            ok = np.isfinite(D)
            d = interval(D[ok])
            a, b = fit["phases"][p]["best_shift"], fit["phases"][contact]["best_shift"]
            fit["differences"][f"{p} minus {contact}"] = dict(estimate=None if a is None or b is None else a - b, ci90=d["ci90"], no_minimum_share=float(1 - ok.mean()),
                                                              excludes_zero=bool(d["ci90"] and (d["ci90"][0] > 0 or d["ci90"][1] < 0)))
        fit["common_shift_rejected"] = any(d["excludes_zero"] for d in fit["differences"].values())
        out[name] = fit
    return out


def same_estimator(r):
    """A shift and its error drop from one estimator: (a) the no-interpolation vertex with the drop at the nearest whole-sample
    shift, (b) separately, the fractional (interpolated) sweep optimum with its own drop."""
    w = r["whole_samples"]
    out = {}
    for name in FITS:
        v = w[name]["best_shift"]
        if v is None:
            out[f"no_interpolation_{name}"] = dict(vertex=None, nearest_whole_shift=None, drop_pct_at_nearest_whole_shift=None)
            continue
        near = min((x for x in RAW_SHIFTS if name == "five_point" or abs(x) <= 2), key=lambda x: abs(x - v))
        out[f"no_interpolation_{name}"] = dict(vertex=v, nearest_whole_shift=near, drop_pct_at_nearest_whole_shift=float(100 * (1 - w["mse"][str(near)] / w["mse"]["0"])))
    out["fractional_sweep"] = dict(best_shift=r["best_shift"], drop_pct=r["mse_drop_pct"])
    return out


def signed(E, offsets, keep, joints):
    """Mean signed held-out error per angle, prediction minus observation."""
    sel = [i for i, o in enumerate(offsets) if keep(o)]
    out = {}
    for h, v in enumerate(VIEWS):
        D = E[sel][:, joints, h].reshape(-1, 2)
        out[v] = dict(n=len(D), mean_dx=round(float(D[:, 0].mean()), 2), sd_dx=round(float(D[:, 0].std(ddof=1)), 2), mean_dy=round(float(D[:, 1].mean()), 2),
                      sd_dy=round(float(D[:, 1].std(ddof=1)), 2), dx_positive=int((D[:, 0] > 0).sum()), median_px=round(float(np.median(np.linalg.norm(D, axis=1))), 2))
    return out


def stat(D):
    D = np.array(D)
    sd = D.std(0, ddof=1) if len(D) > 1 else np.zeros(2)
    return dict(n=len(D), mean_dx=round(float(D[:, 0].mean()), 2), sd_dx=round(float(sd[0]), 2), mean_dy=round(float(D[:, 1].mean()), 2), sd_dy=round(float(sd[1]), 2),
                median_dx=round(float(np.median(D[:, 0])), 2))


raw, named, flips, used_names = load_joints()
ALL = sorted(named["live"])
assert all(sorted(named[v]) == ALL for v in VIEWS) and ALL == list(range(-30, 31, 2))
for v in VIEWS:
    for t in range(-30, 31):
        assert str(t) in views[v]

# ---------------------------------------------------------------- question 1
COMMON = [o for o in ALL if -26 <= o <= 26]  # every shift up to +-4 stays inside the joints
q1 = dict(offsets=COMMON, shifts=SHIFTS.tolist(), sweeps={})
whole_mse, shift_test, paired_estimates = {}, {}, {}
for label, table in (("pipeline_left_right", named), ("model_left_right", raw)):
    out = q1["sweeps"][label] = {}
    for v in VIEWS:
        J = range(16) if table is named else GI["ankles"] + GI["knees"]
        Q = sweep(table, COMMON, v, SHIFTS, J)
        R = sweep(table, COMMON, v, RAW_SHIFTS, J)
        groups = list(GI) if table is named else ["ankles", "knees"]
        out[v] = {g: {p: dict(best_of(Q, COMMON, f, GI[g]), whole_samples=raw_fit(R, COMMON, f, GI[g])) for p, f in PHASES.items()} for g in groups}
        if table is named:
            whole_mse[v] = {g: {p: out[v][g][p]["whole_samples"]["mse"] for p in PHASES} for g in ("all joints", "ankles")}
            shift_test[v] = {g: common_shift_test(R, COMMON, GI[g]) for g in ("all joints", "ankles")}
            paired_estimates[v] = {g: {p: same_estimator(out[v][g][p]) for p in PHASES} for g in ("all joints", "ankles")}
        print("swept", label, v, flush=True)

# ---------------------------------------------------------------- question 2
E0 = errors(named, ALL)
THREE = (-30, -26, -20)
ankle = GI["ankles"]
q2 = dict(auto_offsets_30_26_20=signed(E0, ALL, lambda o: o in THREE, ankle), auto_run_up=signed(E0, ALL, lambda o: o < -16, ankle), auto_all_offsets=signed(E0, ALL, lambda o: True, ankle))
q2["auto_toes_30_26_20"] = signed(E0, ALL, lambda o: o in THREE, GI["toes"])

marks = [json.loads(p.read_text()) for p in sorted((ROOT / "handmarks/marks").glob("*.json"))]
assert len(marks) == 36
hand = {}
for m in marks:
    for n, k in m["blind"]["marks"].items():
        if k["status"] == "placed" and n.split("_")[1] in ("ankle", "toe"):
            hand[m["view"], m["offset"], n] = np.array([k["x"], k["y"]])

# the floor test's own points (all three angles marked), by hand and by the model
pts = sorted({(o, n) for (_, o, n) in hand if o in THREE and all((v, o, n) in hand for v in VIEWS)})
for part in ("ankle", "toe"):
    H, A = ([[] for _ in VIEWS] for _ in range(2))
    for o, n in pts:
        if not n.endswith(part):
            continue
        cams = [cam_at(v, o) for v in VIEWS]
        for h in range(3):
            X = triangulate([(hand[VIEWS[k], o, n], cams[k]) for k in range(3) if k != h])
            H[h].append(project(cams[h], X) - hand[VIEWS[h], o, n])
            A[h].append(E0[ALL.index(o), C.IDX[n], h])
    # same foot points for all three rows: hand miss, automatic miss, and hand minus automatic position in the same picture
    same = q2.setdefault("identical_points", dict(points=[], note="dx in px. Intervals are paired t, treating points as independent (they are not quite). "
                                                 "The three angles' held-out misses are geometrically coupled, so three matching signs are not three independent confirmations."))
    used = [(o, n) for o, n in pts if n.endswith(part)]
    same["points"] += [f"{o} {n}" for o, n in used]

    def paired(d):
        d = np.asarray(d, float)
        half = float(student_t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        return dict(n=len(d), mean=round(float(d.mean()), 2), sd=round(float(d.std(ddof=1)), 2), ci90=[round(float(d.mean()) - half, 2), round(float(d.mean()) + half, 2)])

    def plain(d):
        d = np.asarray(d, float)
        return dict(n=len(d), mean=round(float(d.mean()), 2), sd=round(float(d.std(ddof=1)), 2))

    same[f"{part}s"] = {v: dict(hand_miss_dx=plain([e[0] for e in H[h]]), automatic_miss_dx=plain([e[0] for e in A[h]]),
                                hand_minus_automatic_position_dx=paired([hand[v, o, n][0] - named[v][o][C.IDX[n]][0] for o, n in used]),
                                hand_minus_automatic_miss_dx=paired([a[0] - b[0] for a, b in zip(H[h], A[h])])) for h, v in enumerate(VIEWS)}
    q2[f"matched_{part}s_hand"] = {v: stat(H[h]) for h, v in enumerate(VIEWS)}
    q2[f"matched_{part}s_auto"] = {v: stat(A[h]) for h, v in enumerate(VIEWS)}
assert [round(q2["matched_ankles_hand"][v]["mean_dx"], 1) for v in VIEWS] == [2.4, -2.9, -8.3], "does not reproduce the floor test"

# hand minus automatic, same picture
for label, table in (("hand_minus_auto", named), ("hand_minus_auto_model_left_right", raw)):
    q2[label] = {}
    for part in ("ankle", "toe"):
        for name, keep in (("30_26_20", lambda o: o in THREE), ("all_pictures", lambda o: True)):
            q2[label][f"{part}s_{name}"] = {v: stat([p - table[v][o][C.IDX[n]] for (w, o, n), p in hand.items() if w == v and n.endswith(part) and keep(o)]) for v in VIEWS}
q2["marked_pictures_renamed_legs"] = sorted(f"{m['view']} {m['offset']}" for m in marks if m["offset"] in flips[m["view"]]["legs"])


# ---------------------------------------------------------------- sanity tests
def inject(table, view, k):
    """Table in which `view` is labelled k frames early: entry o holds what was seen at o+k (pixels only, linear between samples)."""
    return {v: ({o: sample(table, v, o + k)[0] for o in ALL if -30 <= o + k <= 30} if v == view else table[v]) for v in VIEWS}


def whole_sweep(table, view, offsets, joints, k):
    """Squared error at the whole-sample shifts for a table in which `view` was labelled k frames early (camera: the frame the pixels came from)."""
    out = []
    for sh in RAW_SHIFTS:
        E = np.full((len(offsets), 16, 3), np.nan)
        for i, o in enumerate(offsets):
            S = [sample(table, v, o + sh) if v == view else sample(table, v, o) for v in VIEWS]
            a = VIEWS.index(view)
            S[a] = (S[a][0], cam_at(view, o + sh + k))
            for j in joints:
                for h in range(3):
                    X = triangulate([(S[x][0][j], S[x][1]) for x in range(3) if x != h])
                    E[i, j, h] = ((project(S[h][1], X) - S[h][0][j]) ** 2).sum()
        out.append(E)
    return np.array(out)


INJ = [o for o in COMMON if o <= 24]
INJECTED = 2  # one sample step, so neither the injection nor the sweep interpolates
sanity = dict(offsets=INJ, injected_frames_real_joints=INJECTED, injected_frames_exact=1, real_joints={},
              real_joints_note="A whole-sample injection only relabels the error curve, so this checks bookkeeping and whether a fixed-window parabola follows; it does not test noise tolerance.")
for v in VIEWS:
    moved = inject(named, v, INJECTED)
    assert all(np.array_equal(moved[v][o], named[v][o + INJECTED]) for o in moved[v])
    out = sanity["real_joints"][v] = {}
    for g in ("all joints", "ankles"):
        a, b = (raw_fit(whole_sweep(t, v, INJ, GI[g], k), INJ, PHASES["all"], GI[g]) for t, k in ((named, 0), (moved, INJECTED)))
        r = out[g] = dict(mse_before=a["mse"], mse_after=b["mse"], best_whole_before=int(min(a["mse"], key=a["mse"].get)), best_whole_after=int(min(b["mse"], key=b["mse"].get)))
        for name in FITS:
            x, y = a[name]["best_shift"], b[name]["best_shift"]
            r[name] = dict(before=x, after=y, change=None if x is None or y is None else y - x, after_extrapolated=None if y is None else bool(abs(y) > (2 if name == "three_point" else 4)))
    print("sanity", v, json.dumps(out), flush=True)

# noise-free check of the geometry and the sweep: joints are exact projections of the project's fitted body
fit = {int(o): np.array([m["joints"][n] for n in C.OURS]) for o, m in json.loads((ROOT / "experiments/body/baseline/sam3d/fit_kick/body.json").read_text())["moments"].items()}


def body_at(t):
    lo = 2 * int(np.floor(t / 2))
    w = (t - lo) / 2
    return fit[lo] if w == 0 else (1 - w) * fit[lo] + w * fit[lo + 2]


synth = {v: {o: np.array([C.project(views[v][str(o)]["camera"], x) for x in fit[o]]) for o in ALL} for v in VIEWS}
sanity["exact_projections"] = {}
for v in VIEWS:
    late = dict(synth, **{v: {o: np.array([C.project(views[v][str(o + 1)]["camera"], x) for x in body_at(o + 1)]) for o in ALL if o < 30}})
    mse = []
    for s in SHIFTS:
        e = []
        for o in INJ:
            S = [sample(late, w, o + s) if w == v else sample(late, w, o) for w in VIEWS]
            a = VIEWS.index(v)
            S[a] = (S[a][0], cam_at(v, o + s + 1))
            for j in range(16):
                for h in range(3):
                    X = triangulate([(S[x][0][j], S[x][1]) for x in range(3) if x != h])
                    e.append(((project(S[h][1], X) - S[h][0][j]) ** 2).sum())
        mse.append(float(np.mean(e)))
    sanity["exact_projections"][v] = dict(best=float(SHIFTS[int(np.argmin(mse))]), mse_at_best=min(mse), mse_at_zero=mse[12])
    print("exact", v, sanity["exact_projections"][v], flush=True)

# ---------------------------------------------------------------- controls
# a separate smoothing benchmark, not matched to the interpolation: weights .25/.5/.25 over samples -2, 0, +2 frames,
# whereas a one-frame shift weights two samples .5/.5
control = {}
base = errors(named, COMMON)
for v in VIEWS:
    sm = dict(named, **{v: {o: 0.5 * named[v][o] + 0.25 * (named[v][o - 2] + named[v][o + 2]) for o in COMMON}})
    E = errors({w: ({**named[w], **sm[w]} if w == v else named[w]) for w in VIEWS}, COMMON)
    control[v] = {g: {p: float(100 * (1 - (E[[f(o) for o in COMMON]][:, GI[g]] ** 2).sum(-1).mean() / (base[[f(o) for o in COMMON]][:, GI[g]] ** 2).sum(-1).mean())) for p, f in PHASES.items()} for g in ("all joints", "ankles")}
# what a shift does to the signed ankle miss in the run-up (offsets -28..-18)
RU = [o for o in ALL if -28 <= o <= -18]
shifted_ankles = {}
for v in VIEWS:
    R = q1["sweeps"]["pipeline_left_right"][v]
    for name, sh in (("zero", 0.0), ("best_all_joints_all", R["all joints"]["all"]["best_shift"]), ("best_ankles_run_up", R["ankles"]["run-up (<-16)"]["best_shift"])):
        E = errors(named, RU, v, sh, GI["ankles"])
        shifted_ankles[f"{v} {name}"] = dict(shift=sh, mean_dx={w: round(float(E[:, GI["ankles"], h, 0].mean()), 2) for h, w in enumerate(VIEWS)},
                                             rms_px=round(float(np.sqrt((E[:, GI["ankles"]] ** 2).sum(-1).mean())), 2))
print("separate smoothing benchmark, not matched to the interpolation, % drop", json.dumps(control))
print("shifted ankles", json.dumps(shifted_ankles))

res = dict(clip="Pulisic bicycle kick", note=__doc__,
           files=dict(joints="experiments/body/baseline/sam3d/out_kick/index.json + raw/*.json", left_right="experiments/body/baseline/sam3d/tri_kick/body.json", cameras="experiments/ball/ball_track/cameras.json", marks="handmarks/marks/*.json (read only)"),
           model_names_used=used_names, coverage={v: ALL for v in VIEWS}, left_right_renamed=flips,
           real_offset_minus_offset={v: round(float(np.median([views[v][str(o)]["real_offset"] - o for o in ALL])), 3) for v in VIEWS},
           question1=q1, question2=q2, sanity=sanity, smoothing_benchmark_pct_drop=dict(label="a separate smoothing benchmark, not matched to the interpolation", pct_drop=control),
           whole_sample_mse=whole_mse, common_shift_test=shift_test, shift_and_drop_same_estimator=paired_estimates, run_up_ankles_under_shift=shifted_ankles)
(HERE / "results.json").write_text(json.dumps(res, indent=1))

# ---------------------------------------------------------------- chart
COL = {"live": "#2b7bba", "side": "#d95f02", "front": "#3a9d5d"}
S = q1["sweeps"]["pipeline_left_right"]
fig, ax = plt.subplots(figsize=(8.5, 5))
for v, c in COL.items():
    r = S[v]["all joints"]["all"]
    ax.plot(SHIFTS, r["mse"], color=c, lw=2, label=f"{v} shifted")
    ax.plot(r["best_shift"], r["mse_best"], "o", color=c, ms=9)
    w = r["whole_samples"]["mse"]
    ax.plot([-2, 0, 2], [w["-2"], w["0"], w["2"]], "s", mfc="none", color=c, ms=8)
ax.axvline(0, color="#333", ls="--", lw=1)
ax.set_xlabel("time shift of one angle, frames (60 fps)")
ax.set_ylabel("mean squared held-out error, px²")
ax.set_title("Pulisic, all joints: held-out error against time shift", loc="left", fontsize=12)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.text(0.01, 0.015, "dot: lowest point. squares: no interpolation.\nInterpolation averages noise, which alone lowers the curve near odd shifts.", fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(HERE / "sweep.jpg", dpi=140)

for v in VIEWS:
    for g in ("all joints", "ankles", "knees", "hips", "shoulders", "elbows", "wrists", "head", "toes"):
        for p in PHASES:
            if g not in ("all joints", "ankles") and p != "all":
                continue
            r = S[v][g][p]
            w = r["whole_samples"]
            print(f"{v:5} {g:10} {p:18} best {r['best_shift']:+.2f} {r['ci90']} mse {r['mse_zero']:.1f}->{r['mse_best']:.1f} ({r['mse_drop_pct']:.1f}%) med-best {r['best_shift_by_median']:+.2f} {r['median_px_zero']:.2f}px | 3pt {w['three_point']['best_shift']} {w['three_point']['ci90']} 5pt {w['five_point']['best_shift']}")
for v in VIEWS:
    for g in ("ankles", "knees"):
        r = q1["sweeps"]["model_left_right"][v][g]["all"]
        print("model LR", v, g, r["best_shift"], r["ci90"], r["mse_zero"], r["mse_best"], r["mse_drop_pct"])
print(json.dumps(q2, indent=None))
print(json.dumps(sanity))
print("WHOLE", json.dumps(whole_mse))
print("TEST", json.dumps(shift_test))
print("PAIRED", json.dumps(paired_estimates))
print("SAME", json.dumps(q2["identical_points"]))
print(flips)
print(res["real_offset_minus_offset"], used_names)
