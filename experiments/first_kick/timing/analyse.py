"""Timing vs camera: analysis of the neighbour-frame marks, FIXED BEFORE ANY REAL MARK EXISTS (see experiments/first_kick/timing/README.md).

  uv run -q python experiments/first_kick/timing/analyse.py real [--raw experiments/first_kick/timing/raw] [--out experiments/first_kick/timing/results.json]
  uv run -q python experiments/first_kick/timing/analyse.py synthetic [--draws 60] [--noise-from-data] [--out experiments/first_kick/timing/synthetic.json]
  uv run -q python experiments/first_kick/timing/analyse.py selftest        # the pipeline on a small synthetic data set; no files needed

Data: for each view (live, side, front, low), frame offset k = -2..+2 from that view's contact frame and joint j: the consensus mark of the four
models (experiments/first_kick/consensus/combine.py consensus_point, the same frozen rule, 3 of 4 voters needed). Contact-frame marks (k = 0) come from experiments/first_kick/consensus/raw
for the same four models. Every mark is taken to its view's CONTACT camera by the camera registration of experiments/first_kick/timing/cameras.json (pixel -> ray of the
frame's camera -> pixel of the contact camera), so the pan and zoom are gone and four fixed cameras remain.

Models. View v shows at its frame k the pose of time t = k + tau_v (side is the reference: tau_side = 0, shift_side = 0).
  null   no parameters
  time   tau_v for live, front, low in [-2, 2] frames
  shift  one constant 2D shift s_v (px, bounded +-50) of every mark of live, front, low; no time offset
  both   tau and s together
The 2D track of each joint in each view is interpolated linearly between its marked frames (np.interp; end values are held beyond +-2).
At the times t in (-1, 0, 1) every joint is triangulated from the views that have it (>= 3 views needed, so there is redundancy) and the residual
of every mark (reprojection error / sigma of the mark) is passed through a soft-L1 loss (scale 3 sigma). Bone lengths are never used.
Held-out error: leave a joint out of the PARAMETER fit (13 folds on real data, 4 in the synthetic test), then predict each of its marks in each view
from the other views (>= 2) with the fitted params; report rms px. Preference rule (fixed): X is preferred over Y when X's held-out rms <= 0.8 * Y's
and X beats Y in >= 95% of 2000 paired bootstrap resamples of the joints; otherwise "no preference".
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "experiments/first_kick/consensus"))
sys.path.insert(0, str(HERE))
import combine  # noqa: E402  (frozen consensus rule)
from common import CONTACT, CROPS, OFFSETS, VIEWS  # noqa: E402

from pitchcam.camera import Camera  # noqa: E402
from pitchcam.ptz import transfer  # noqa: E402

MODELS = ["argon", "astra", "sol", "opus"]
JOINTS = combine.JOINTS
V, J = len(VIEWS), len(JOINTS)
KS = (-2, -1, 0, 1, 2)
SIDE = VIEWS.index("side")
FREE = [i for i in range(V) if i != SIDE]
TGRID = np.array([-1.0, 0.0, 1.0])
TAU_MAX, SHIFT_MAX, F_SCALE, MIN_VIEWS = 2.0, 50.0, 3.0, 3
RATIO, P_BETTER = 0.8, 0.95  # preference rule; chosen on synthetic data only (it keeps false 'timing' or 'shift' at 3-6% when nothing is there)
SHIFT_PRIOR = 15.0  # px. A weak pull of every shift to zero: a constant shift of all marks is confounded with moving the whole skeleton along the
# reference (side) sight line, so without it the shifts are not unique; with it the smallest shift that explains the data is returned.
SLOW = ["head", "reach_sho", "reach_elb", "kick_hip", "trail_hip"]
FAST = ["reach_wri", "kick_ank", "kick_toe", "trail_ank", "trail_toe", "ball"]
SIGMA_FLOOR_PX = {v: combine.SIGMA_FLOOR * CROPS[v][2] / 1000 for v in VIEWS}


# ---------------------------------------------------------------------------------------------------------------- data
def load_cameras(path=HERE / "cameras.json"):
    d = json.load(open(path))["views"]
    mk = lambda c: Camera(c["focal"], np.array(c["rotation"]), np.array(c["position"]), tuple(c["size"]), c["k1"])
    return {v: {k: mk(d[v][str(CONTACT[v] + k)]["camera"]) for k in KS} for v in VIEWS}


def load_votes(raw_dir, contact_raw=None):
    """{view: {k: {joint: {model: grid xy}}}} and origins {view: {k: (x, y, side)}}. A model's point = mean of its available variants."""
    contact_raw = Path(contact_raw) if contact_raw else ROOT / "experiments/first_kick/consensus/raw"
    votes = {v: {k: {j: {} for j in JOINTS} for k in KS} for v in VIEWS}
    origins = {v: {} for v in VIEWS}
    for v in VIEWS:
        for k in KS:
            origins[v][k] = CROPS[v]
            for m in MODELS:
                pts = []
                for rot in (0, 90):
                    f = contact_raw / f"{m}__{v}__{rot}.json" if k == 0 else Path(raw_dir) / f"{m}__{v}__f{CONTACT[v] + k}__{rot}.json"
                    if f.exists():
                        d = json.load(open(f))
                        if k:
                            origins[v][k] = tuple(d["origin"])
                        pts.append(d["points"])
                for j in JOINTS:
                    xy = [p[j]["xy_grid"] for p in pts if j in p and p[j].get("xy_grid") is not None]
                    if xy:
                        votes[v][k][j][m] = np.mean(xy, axis=0).tolist()
    return votes, origins


def build_data(raw_dir, cams, contact_raw=None):
    votes, origins = load_votes(raw_dir, contact_raw)
    X = np.full((V, 5, J, 2), np.nan)
    S = np.full((V, 5, J), np.nan)
    M = np.zeros((V, 5, J), bool)
    cons = {}
    for vi, v in enumerate(VIEWS):
        for ki, k in enumerate(KS):
            x0, y0, s = origins[v][k]
            for ji, j in enumerate(JOINTS):
                c = combine.consensus_point(votes[v][k][j])
                if c is None:
                    continue
                px = np.array([[x0 + c["xy"][0] / 1000 * s, y0 + c["xy"][1] / 1000 * s]])
                X[vi, ki, ji] = transfer(cams[v][k], cams[v][0], px)[0] if k else px[0]  # to the contact camera
                S[vi, ki, ji] = combine.sigma_px(v, c["rms"])
                M[vi, ki, ji] = True
                cons[f"{v}|{k}|{j}"] = dict(frame_px=px[0].round(2).tolist(), stabilised_px=X[vi, ki, ji].round(2).tolist(), sigma=round(float(S[vi, ki, ji]), 2),
                                           kept=c["kept"], dropped=c["dropped"])
    return Data(X, S, M, [cams[v][0] for v in VIEWS]), cons


class Data:
    def __init__(self, X, S, M, cams):
        self.X, self.S, self.M, self.cams = X, S, M, cams
        self.pos = np.array([c.position for c in cams])
        self.focal = np.array([c.focal for c in cams])


# ---------------------------------------------------------------------------------------------------------------- geometry
def cells(D, tau, shift):
    """Interpolated marks at the evaluation times: obs (V, T, J, 2), sigma (V, T, J), valid (V, T, J)."""
    T = len(TGRID)
    obs = np.full((V, T, J, 2), np.nan)
    sig = np.full((V, T, J), np.nan)
    ok = np.zeros((V, T, J), bool)
    for v in range(V):
        u = np.clip(TGRID - tau[v], -2, 2)
        i0 = np.minimum(np.floor(u + 1e-12).astype(int), 1)
        w = (u - i0)[:, None]
        a, b = D.X[v, i0 + 2], D.X[v, i0 + 3]
        ma, mb = D.M[v, i0 + 2], D.M[v, i0 + 3]
        wv = w[:, 0]
        ok[v] = (ma | (wv > 1 - 1e-9)[:, None]) & (mb | (wv < 1e-9)[:, None])
        obs[v] = (np.nan_to_num(a) * (1 - w[:, :, None]) + np.nan_to_num(b) * w[:, :, None]) - shift[v]
        sig[v] = np.where(ok[v], np.nan_to_num(D.S[v, i0 + 2]) * (1 - w) + np.nan_to_num(D.S[v, i0 + 3]) * w, np.nan)
    return obs.reshape(V, T * J, 2), sig.reshape(V, T * J), ok.reshape(V, T * J)


def triangulate(D, obs, sig, ok, passes=3):
    """Weighted, Huber-reweighted least-squares point for each cell from its valid views. Returns points (N, 3), residuals (V, N, 2) in sigma units."""
    N = obs.shape[1]
    rays = np.zeros((V, N, 3))
    for v in range(V):
        rays[v] = D.cams[v].rays(np.where(ok[v][:, None], obs[v], 0.0))
    w = ok.astype(float)
    eye = np.eye(3)
    X = np.zeros((N, 3))
    r = np.zeros((V, N, 2))
    for it in range(passes):
        A = np.zeros((N, 3, 3))
        b = np.zeros((N, 3))
        for v in range(V):
            m = eye - rays[v][:, :, None] * rays[v][:, None, :]
            wt = w[v] * (D.focal[v] / np.where(ok[v], sig[v], 1.0)) ** 2 / np.maximum(depth(D, v, X, rays[v], it), 1.0) ** 2
            A += wt[:, None, None] * m
            b += wt[:, None] * (m @ D.pos[v][:, None])[:, :, 0]
        X = np.linalg.solve(A + 1e-9 * eye, b[:, :, None])[:, :, 0]
        for v in range(V):
            p = D.cams[v].project(X)
            r[v] = np.where(ok[v][:, None], (p - obs[v]) / np.where(ok[v], sig[v], 1.0)[:, None], 0.0)
        rn = np.linalg.norm(r, axis=2)
        w = ok / np.sqrt(1 + (rn / F_SCALE) ** 2)
    return X, r


def depth(D, v, X, ray, it):
    if it == 0:
        return np.full(len(ray), 30.0)
    return np.maximum(((X - D.pos[v]) * ray).sum(1), 1.0)


def usable(ok, jmask):
    """Cells with >= MIN_VIEWS valid views, joints in jmask only. Returns the per-view validity to use."""
    jm = np.tile(jmask, len(TGRID))
    keep = ok & jm[None, :]
    good = keep.sum(0) >= MIN_VIEWS
    return keep & good[None, :]


def residual_vector(D, tau, shift, jmask):
    obs, sig, ok = cells(D, tau, shift)
    ok = usable(ok, jmask)
    _, r = triangulate(D, obs, sig, ok)
    return r.ravel(), int(ok.sum())


# ---------------------------------------------------------------------------------------------------------------- fitting
class Model:
    def __init__(self, name, tau, shift):
        self.name, self.tau, self.shift = name, tau, shift


MODELS_ALL = {"null": Model("null", False, False), "time": Model("time", True, False), "shift": Model("shift", False, True), "both": Model("both", True, True)}


def unpack(model, x):
    tau, shift = np.zeros(V), np.zeros((V, 2))
    n = len(FREE) if model.tau else 0
    if n:
        tau[FREE] = x[:n]
    if model.shift:
        shift[FREE] = np.asarray(x[n:]).reshape(-1, 2)
    return tau, shift


def fit(D, model, jmask, starts=None):
    """Returns dict(tau, shift, cost, rms_sigma). Several starts; the lowest cost wins."""
    if not (model.tau or model.shift):
        r, n = residual_vector(D, np.zeros(V), np.zeros((V, 2)), jmask)
        return dict(tau=np.zeros(V), shift=np.zeros((V, 2)), cost=float(np.sum(r**2)), rms_sigma=float(np.sqrt(np.mean(r[r != 0] ** 2))) if n else np.nan)
    nt, ns = (len(FREE) if model.tau else 0), (2 * len(FREE) if model.shift else 0)
    lo = np.concatenate([np.full(nt, -TAU_MAX), np.full(ns, -SHIFT_MAX)])
    hi = -lo
    scale = np.concatenate([np.ones(nt), np.full(ns, 5.0)])
    if starts is None:
        starts = [np.zeros(nt + ns)]
        if nt:
            starts += [np.concatenate([np.full(nt, a), np.zeros(ns)]) for a in (0.8, -0.8)]
    best = None
    for x0 in starts:
        fun = lambda x: np.concatenate([residual_vector(D, *unpack(model, x), jmask)[0], x[nt:] / SHIFT_PRIOR * F_SCALE])
        f = least_squares(fun, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), loss="soft_l1", f_scale=F_SCALE, x_scale=scale, diff_step=0.02, max_nfev=60)
        if best is None or f.cost < best[0].cost:
            best = (f, x0)
    f = best[0]
    tau, shift = unpack(model, f.x)
    r = f.fun[: len(f.fun) - ns]
    return dict(tau=tau, shift=shift, cost=float(f.cost), rms_sigma=float(np.sqrt(np.mean(r[r != 0] ** 2))))


def predict_heldout(D, tau, shift, joint_idx):
    """For the given joints: leave each VIEW out in turn and predict that view's marks from the others at the same times.
    Returns list of (joint, view, error px)."""
    obs, sig, ok0 = cells(D, tau, shift)
    jm = np.zeros(J, bool)
    jm[joint_idx] = True
    ok0 = ok0 & np.tile(jm, len(TGRID))[None, :]
    out = []
    for v in range(V):
        ok = ok0.copy()
        ok[v] = False
        ok &= (ok.sum(0) >= MIN_VIEWS - 1)[None, :]
        X, _ = triangulate(D, obs, sig, ok)
        pred = D.cams[v].project(X)
        use = ok0[v] & (ok.sum(0) >= MIN_VIEWS - 1)
        for n in np.flatnonzero(use):
            out.append((n % J, v, float(np.linalg.norm(pred[n] - obs[v][n]))))
    return out


def heldout(D, folds, models=("null", "time", "shift", "both")):
    """{model: {joint index: [(view, err px), ...]}} with parameters fitted without the fold's joints."""
    res = {m: {} for m in models}
    for fold in folds:
        jmask = np.ones(J, bool)
        jmask[fold] = False
        fits = {}
        for m in models:
            fits[m] = fit_with_starts(D, m, jmask, fits)
            for j, v, e in predict_heldout(D, fits[m]["tau"], fits[m]["shift"], fold):
                res[m].setdefault(j, []).append((v, e))
    return res


def fit_with_starts(D, name, jmask, fits=None):
    """`both` starts from the time-only and shift-only solutions (fits: already computed fits for the same jmask) and from zero."""
    model = MODELS_ALL[name]
    if name == "both":
        fits = fits or {}
        a = fits.get("time") or fit(D, MODELS_ALL["time"], jmask)
        b = fits.get("shift") or fit(D, MODELS_ALL["shift"], jmask)
        nt, ns = len(FREE), 2 * len(FREE)
        s = [np.concatenate([a["tau"][FREE], np.zeros(ns)]), np.concatenate([np.zeros(nt), b["shift"][FREE].ravel()]), np.zeros(nt + ns)]
        return fit(D, model, jmask, starts=s)
    return fit(D, model, jmask)


def rms_of(per_joint, joints=None):
    e = [x for j, lst in per_joint.items() if joints is None or j in joints for _, x in lst]
    return float(np.sqrt(np.mean(np.square(e)))) if e else float("nan")


def joint_rms(per_joint):
    return {j: float(np.sqrt(np.mean([x**2 for _, x in lst]))) for j, lst in per_joint.items()}


def prefer(a, b, rng, B=2000):
    """Is model a preferred over model b? a, b: {joint: rms}. Returns (preferred, ratio, p_better)."""
    js = sorted(set(a) & set(b))
    ea, eb = np.array([a[j] for j in js]) ** 2, np.array([b[j] for j in js]) ** 2
    ratio = float(np.sqrt(ea.mean() / eb.mean()))
    idx = rng.integers(0, len(js), (B, len(js)))
    p = float(np.mean(ea[idx].mean(1) < eb[idx].mean(1)))
    return bool(ratio <= RATIO and p >= P_BETTER), ratio, p


def verdict(ho, rng):
    """The fixed decision table from the held-out errors."""
    jr = {m: joint_rms(ho[m]) for m in ho}
    pref = {f"{a}>{b}": prefer(jr[a], jr[b], rng) for a in jr for b in jr if a != b}
    P = lambda a, b: pref[f"{a}>{b}"][0]
    if P("time", "null") and P("time", "shift"):
        v = "timing"
    elif P("shift", "null") and P("shift", "time"):
        v = "camera/mark shift"
    elif P("both", "time") and P("both", "shift") and P("both", "null"):
        v = "both"
    elif P("time", "null") or P("shift", "null") or P("both", "null"):
        v = "something beyond null, cannot tell which"
    else:
        v = "nothing detectable"
    return v, {k: dict(preferred=a, ratio=round(r, 3), p_better=round(p, 3)) for k, (a, r, p) in pref.items()}


def slow_fast(D, rng, B=0):
    """Time-offset fit on slow joints only and on fast joints only (per view). B > 0: bootstrap over joints in each group for a sd."""
    out = {}
    for name, group in (("slow", SLOW), ("fast", FAST)):
        jm = np.zeros(J, bool)
        jm[[JOINTS.index(j) for j in group]] = True
        f = fit(D, MODELS_ALL["time"], jm)
        sd = np.zeros(V)
        if B:
            idx = np.flatnonzero(jm)
            taus = []
            for _ in range(B):
                pick = rng.choice(idx, len(idx))
                w = np.bincount(pick, minlength=J)
                taus.append(fit(DataW(D, w), MODELS_ALL["time"], jm)["tau"])
            sd = np.std(taus, axis=0)
        out[name] = dict(tau=f["tau"][FREE].round(3).tolist(), sd=sd[FREE].round(3).tolist(), joints=group)
    d = np.abs(np.array(out["slow"]["tau"]) - np.array(out["fast"]["tau"]))
    tol = np.maximum(0.3, 2 * np.hypot(out["slow"]["sd"], out["fast"]["sd"])) if B else np.full(len(FREE), 0.3)
    out["views"] = [VIEWS[i] for i in FREE]
    out["agree"] = bool(np.all(d <= tol))
    out["abs_difference"] = d.round(3).tolist()
    return out


class DataW(Data):
    """Bootstrap by joint weights: duplicated joints are expressed by repeating columns' sigma (weight w -> sigma / sqrt(w); 0 -> unused)."""

    def __init__(self, D, w):
        S = D.S / np.sqrt(np.maximum(w, 1e-9))[None, None, :]
        M = D.M & (w > 0)[None, None, :]
        super().__init__(D.X, S, M, D.cams)


def analyse_dataset(D, folds, rng, boot=0, with_slowfast=True):
    allj = np.ones(J, bool)
    fits = {"null": fit(D, MODELS_ALL["null"], allj), "time": fit(D, MODELS_ALL["time"], allj), "shift": fit(D, MODELS_ALL["shift"], allj)}
    fits["both"] = fit_with_starts(D, "both", allj, fits)
    ho = heldout(D, folds)
    v, table = verdict(ho, rng)
    out = dict(
        fits={m: dict(tau=dict(zip(VIEWS, f["tau"].round(3).tolist())), shift_px={VIEWS[i]: f["shift"][i].round(2).tolist() for i in range(V)},
                      cost=round(f["cost"], 2), rms_sigma=round(f["rms_sigma"], 3)) for m, f in fits.items()},
        heldout_rms_px={m: round(rms_of(ho[m]), 3) for m in ho},
        heldout_median_px={m: round(float(np.median([x for lst in ho[m].values() for _, x in lst])), 3) for m in ho},
        heldout_by_view_px={m: {VIEWS[v]: round(float(np.sqrt(np.mean([x**2 for lst in ho[m].values() for vv, x in lst if vv == v] or [np.nan]))), 3) for v in range(V)} for m in ho},
        heldout_by_joint_px={m: {JOINTS[j]: round(e, 2) for j, e in joint_rms(ho[m]).items()} for m in ho},
        preference=table, verdict=v)
    if with_slowfast:
        out["slow_vs_fast_time_offsets"] = slow_fast(D, rng, B=boot)
    if boot:
        taus, shifts = [], []
        for _ in range(boot):
            w = np.bincount(rng.choice(J, J), minlength=J)
            Dw = DataW(D, w)
            taus.append(fit(Dw, MODELS_ALL["time"], allj)["tau"])
            shifts.append(fit(Dw, MODELS_ALL["shift"], allj)["shift"])
        out["bootstrap_over_joints"] = dict(n=boot, tau_sd=dict(zip(VIEWS, np.std(taus, 0).round(3).tolist())),
                                            shift_sd_px={VIEWS[i]: np.std(np.array(shifts)[:, i], 0).round(2).tolist() for i in range(V)})
    return out


# ---------------------------------------------------------------------------------------------------------------- synthetic
SPEED = {"slow": 0.015, "mid": 0.05, "fast": 0.09}  # m per frame, relative to the body
GROUP = {j: ("slow" if j in SLOW else "fast" if j in FAST else "mid") for j in JOINTS}
BODY_SPEED = 0.03


def truth_points():
    d = json.load(open(ROOT / "experiments/first_kick/results/bicycle/skeleton_consensus.json"))["joints_all"]
    return np.array([d[j]["xyz"] for j in JOINTS])


SCENARIOS = {
    "none": dict(tau=[0, 0, 0, 0], shift=[[0, 0]] * 4),
    "time": dict(tau=[0.6, 0, -0.5, 1.0], shift=[[0, 0]] * 4),
    "shift": dict(tau=[0, 0, 0, 0], shift=[[3, -2], [0, 0], [-4, 3], [-20, 6]]),
    "both": dict(tau=[0.3, 0, -0.25, 0.5], shift=[[1.5, -1], [0, 0], [-2, 1.5], [-10, 3]]),
}


def make_synthetic(rng, cams, scen, noise_scale=1.0, noise_px=None, missing=0.04, outliers=0.03):
    """Marks of known truth. noise_px: per-view sd of a mark (default the consensus floor sigma of each view)."""
    P0 = truth_points()
    vel = np.zeros((J, 3))
    body = rng.normal(size=3)
    body *= BODY_SPEED / np.linalg.norm(body)
    for i, j in enumerate(JOINTS):
        u = rng.normal(size=3)
        vel[i] = body + u / np.linalg.norm(u) * SPEED[GROUP[j]] * rng.uniform(0.7, 1.3)
    acc = rng.normal(0, 0.004, (J, 3))
    X = np.full((V, 5, J, 2), np.nan)
    S = np.zeros((V, 5, J))
    M = rng.random((V, 5, J)) > missing
    tau, shift = np.array(scen["tau"], float), np.array(scen["shift"], float)
    sd = np.array([SIGMA_FLOOR_PX[v] for v in VIEWS]) if noise_px is None else np.array(noise_px, float)
    bias = rng.normal(size=(V, J, 2)) * 0.6 * sd[:, None, None] * noise_scale
    for v in range(V):
        for ki, k in enumerate(KS):
            t = k + tau[v]
            P = P0 + vel * t + 0.5 * acc * t**2
            px = cams[v].project(P) + shift[v] + bias[v] + rng.normal(size=(J, 2)) * 0.8 * sd[v] * noise_scale
            bad = rng.random(J) < outliers
            ang = rng.uniform(0, 2 * np.pi, J)
            px[bad] += 6 * sd[v] * np.stack([np.cos(ang), np.sin(ang)], 1)[bad]
            X[v, ki] = px
            S[v, ki] = SIGMA_FLOOR_PX[VIEWS[v]]
    return Data(X, S, M, cams)


def synthetic_draw(args):
    seed, scen_name, noise_scale, noise_px = args
    rng = np.random.default_rng(seed)
    cams = [load_cameras_cached()[v][0] for v in VIEWS]
    D = make_synthetic(rng, cams, SCENARIOS[scen_name], noise_scale, noise_px)
    folds = [np.arange(J)[i::4] for i in range(4)]
    r = analyse_dataset(D, folds, rng, boot=0)
    r["scenario"], r["noise_scale"], r["seed"] = scen_name, noise_scale, seed
    return r


_CAMS = None


def load_cameras_cached():
    global _CAMS
    if _CAMS is None:
        _CAMS = load_cameras()
    return _CAMS


def measure_noise(D):
    """Per-view sd (px) of a mark about a quadratic in k fitted to its own 5-frame track (2 dof of 5), median over joints, both axes pooled."""
    out = []
    for v in range(V):
        res = []
        for j in range(J):
            if D.M[v, :, j].all():
                for a in range(2):
                    y = D.X[v, :, j, a]
                    c = np.polyfit(KS, y, 2)
                    res.append(np.sum((y - np.polyval(c, KS)) ** 2) / 2.0)
        out.append(float(np.sqrt(np.median(res))) if res else float("nan"))
    return out


def summarise_synthetic(rows):
    out = {}
    for scen in sorted({r["scenario"] for r in rows}):
        for ns in sorted({r["noise_scale"] for r in rows}):
            rs = [r for r in rows if r["scenario"] == scen and r["noise_scale"] == ns]
            if not rs:
                continue
            tau = np.array([[r["fits"]["time"]["tau"][v] for v in VIEWS] for r in rs])
            shf = np.array([[r["fits"]["shift"]["shift_px"][v] for v in VIEWS] for r in rs])
            verdicts = [r["verdict"] for r in rs]
            sf = [r["slow_vs_fast_time_offsets"]["agree"] for r in rs]
            truth = SCENARIOS[scen]
            out[f"{scen}@noise x{ns}"] = dict(
                n=len(rs),
                true_tau=truth["tau"], tau_mean=tau.mean(0).round(2).tolist(), tau_sd=tau.std(0).round(2).tolist(),
                true_shift=truth["shift"], shift_mean=shf.mean(0).round(1).tolist(), shift_sd=shf.std(0).round(1).tolist(),
                heldout_rms_px={m: round(float(np.mean([r["heldout_rms_px"][m] for r in rs])), 2) for m in ("null", "time", "shift", "both")},
                verdicts={v: verdicts.count(v) for v in sorted(set(verdicts))},
                slow_fast_agree_fraction=round(float(np.mean(sf)), 2),
                slow_fast_max_abs_tau_difference_median=round(float(np.median([max(r["slow_vs_fast_time_offsets"]["abs_difference"]) for r in rs])), 2),
            )
    return out


def mimicry(rng_seed=0):
    """Noise-free: how well can the WRONG single model absorb the other kind of error? (px rms of the fit, in units of the mark sigma)"""
    cams = [load_cameras_cached()[v][0] for v in VIEWS]
    allj = np.ones(J, bool)
    res = {}
    for scen in ("time", "shift"):
        D = make_synthetic(np.random.default_rng(rng_seed), cams, SCENARIOS[scen], noise_scale=0.0, missing=0.0, outliers=0.0)
        res[scen] = {m: round(fit(D, MODELS_ALL[m], allj)["rms_sigma"], 3) for m in ("null", "time", "shift", "both")}
    return res


# ---------------------------------------------------------------------------------------------------------------- reports
def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def run_real():
    raw = Path(arg("--raw", HERE / "raw"))
    outp = Path(arg("--out", HERE / "results.json"))
    cams = load_cameras()
    D, cons = build_data(raw, cams, arg("--contact-raw"))
    have = D.M.sum(axis=(1, 2))
    print(f"consensus marks per view (of {5 * J}): " + ", ".join(f"{v} {n}" for v, n in zip(VIEWS, have)))
    rng = np.random.default_rng(0)
    folds = [[j] for j in range(J)]
    t0 = time.time()
    res = analyse_dataset(D, folds, rng, boot=60)
    res["noise_measured_px_per_view"] = dict(zip(VIEWS, np.round(measure_noise(D), 2).tolist()))
    res["consensus_marks"] = cons
    outp.write_text(json.dumps(res, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {outp}")
    report(res)


def report(res):
    print("\nfitted parameters (reference: side; tau in frames, shift in px of the contact camera)")
    for m, f in res["fits"].items():
        print(f"  {m:6s} rms {f['rms_sigma']:.2f} sigma  tau {f['tau']}  shift {f['shift_px']}")
    print("\nheld-out rms px (leave joints out of the fit, leave a view out of the prediction):", res["heldout_rms_px"])
    print("  median:", res["heldout_median_px"])
    for m, d in res["heldout_by_view_px"].items():
        print(f"  by view {m:6s} {d}")
    print("\npreference (ratio = rms(a)/rms(b), p = share of bootstrap resamples where a is better):")
    for k, d in res["preference"].items():
        if k.split(">")[0] != "null":
            print(f"  {k:12s} ratio {d['ratio']:.2f} p {d['p_better']:.2f} {'PREFERRED' if d['preferred'] else ''}")
    print("\nVERDICT:", res["verdict"])
    sf = res.get("slow_vs_fast_time_offsets")
    if sf:
        print(f"slow joints tau {sf['slow']['tau']} (sd {sf['slow']['sd']}) vs fast joints tau {sf['fast']['tau']} (sd {sf['fast']['sd']}) for {sf['views']}: agree = {sf['agree']}")
    if "bootstrap_over_joints" in res:
        print("bootstrap over joints:", res["bootstrap_over_joints"])


def run_synthetic():
    draws = int(arg("--draws", 60))
    outp = Path(arg("--out", HERE / "synthetic.json"))
    noise_px = None
    scales = [0.5, 1.0, 2.0]
    if "--noise-from-data" in sys.argv:
        res = json.load(open(HERE / "results.json"))
        noise_px = [res["noise_measured_px_per_view"][v] for v in VIEWS]
        scales = [1.0]
        print("noise per view from the real marks (px):", noise_px)
    jobs = [(1000 * si + 7 * d + int(ns * 10), s, ns, noise_px) for si, s in enumerate(SCENARIOS) for ns in scales for d in range(draws)]
    t0 = time.time()
    with Pool(14) as pool:
        rows = pool.map(synthetic_draw, jobs, chunksize=1)
    summary = summarise_synthetic(rows)
    keep = ("scenario", "noise_scale", "seed", "fits", "heldout_rms_px", "preference", "verdict", "slow_vs_fast_time_offsets")
    (outp.with_name(outp.stem + "_rows.json")).write_text(json.dumps([{k: r[k] for k in keep} for r in rows]))
    summary["_noise_free_fit_rms_in_sigma"] = mimicry()
    outp.write_text(json.dumps(dict(summary=summary, draws=draws, noise_px=noise_px), indent=1))
    print(f"{len(jobs)} draws in {time.time() - t0:.0f}s -> {outp}")
    print(json.dumps(summary, indent=1))


def selftest():
    rng = np.random.default_rng(0)
    cams = [load_cameras_cached()[v][0] for v in VIEWS]
    for name in ("time", "shift"):
        D = make_synthetic(rng, cams, SCENARIOS[name])
        t0 = time.time()
        r = analyse_dataset(D, [np.arange(J)[i::4] for i in range(4)], rng, boot=0)
        print(f"{name}: verdict {r['verdict']}  ({time.time() - t0:.0f}s)")
        report(r)


if __name__ == "__main__":
    {"real": run_real, "synthetic": run_synthetic, "selftest": selftest}[sys.argv[1]]()
