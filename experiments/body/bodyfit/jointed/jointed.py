"""The simple jointed body, a fitter for the hidden-foot harness (Pulisic).

    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/jointed/jointed.py            # checks, harness, results.json, fits.npz
    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/jointed/jointed.py --checks   # the checks only, printed
    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/jointed/pictures.py           # the pictures, from the files above

BODY     A tree from the pelvis (middle of the hips). Pose at one moment = pelvis position + 15 unit bone directions. A joint is its parent plus
         length x direction, so a length cannot change over the clip. One length per bone, left and right the same number, 9 in all, solved in the fit.
TIME     Pelvis position and the (not yet normalised) directions follow a natural cubic spline, by default one knot per sampled moment (33 ms).
         With one knot per moment the spline can pass through anything, so the smoothing comes from the acceleration penalty; 67 ms knots do restrict it.
DATA     The control's: `control._learned` is run on the same shown observations, and its final noise scales, its rejections and its robust error (Cauchy, c = 3)
         are taken over UNCHANGED. So the joint-rejection step is KEPT, as the control decided it; it is not decided again with the jointed body.
SMOOTH   The control's: the same second difference of each joint's position, over the same m/s^2 per joint. No new weight.
TRUNK    The control also softly ties shoulder-to-shoulder and neck-to-hip distances (2 cm). They are not bones of the tree; kept, soft, as in the control.
START    The control's own fit. First only the pelvis path moves, then everything.
A hidden joint has no data term. Everything below was set by reasoning before any harness result."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "experiments/body/bodyfit/harness"), str(ROOT / "experiments/body/bodyfit/control")]
import harness as HN  # noqa: E402  (first: it fixes the arithmetic threads)
import control as CT  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

C, F = CT.C, CT.F
I = C.IDX

# ---------------------------------------------------------------- the hand-set table: soft limits (no penalty inside the range)
LIMITS = {   # name: (lowest, highest) degrees                 reason
    "knee_fold": (30, None),       # calf meets thigh: a knee does not fold tighter than about 30 degrees
    "knee_straight": (0, None),    # a knee does not bend backwards: bend measured about the hip line, never below 0 (0 = straight)
    "elbow_fold": (30, None),      # forearm meets upper arm at about 30 degrees; "past straight" cannot be told from joint positions at an elbow
    "ankle": (60, 160),            # shin to foot: 60 = foot pulled hard up, 160 = foot pointed
}
SIG_LIMIT = 5.0                    # degrees outside that cost as much as one noise step: limits differ between people by about this
GROUND = {"toe": 0.0, "ankle": 0.03}   # m: a toe is at or above the ground, an ankle joint sits at least 3 cm above it
SIG_GROUND = 0.02                  # m below that cost one noise step: about the camera and ground-plane error
KNOT = 1                           # sampled moments per knot: 1 = 33 ms, 2 = 67 ms. Not finer than the samples.
SIG_TRUNK = F.TORSO                # m, the control's
SIG_UNIT = 0.1                     # keeps the length of the un-normalised directions near 1 (bookkeeping, no effect on the pose at 33 ms)
CAUCHY = CT.CAUCHY

# ---------------------------------------------------------------- the tree
LEN = ["half_hip", "spine", "head", "shoulder", "upper_arm", "forearm", "thigh", "shank", "foot", "(soft) shoulder_width", "(soft) neck_hip"]
NEXACT = 9
DIRS = [("hip_line", None, None, 0), ("neck", None, "neck", 1), ("head", "neck", "head", 2)]     # name, parent joint (None = pelvis), child, length
for _s in ("left", "right"):
    DIRS += [(f"{_s}_{c}", "neck" if p == "neck" else f"{_s}_{p}", f"{_s}_{c}", k) for p, c, k in
             (("neck", "shoulder", 3), ("shoulder", "elbow", 4), ("elbow", "wrist", 5), ("hip", "knee", 6), ("knee", "ankle", 7), ("ankle", "toe", 8))]
ND = len(DIRS)
NY = 3 + 3 * ND                    # numbers per moment
DL = np.array([d[3] for d in DIRS])
PATH = np.zeros((16, ND))          # joint = pelvis + sum over d of PATH[joint, d] * length[d] * direction[d]
PATH[I["left_hip"], 0], PATH[I["right_hip"], 0] = -1, 1
for _k, (_, _p, _c, _) in enumerate(DIRS[1:], 1):
    PATH[I[_c]] = PATH[I[_p]] if _p else 0
    PATH[I[_c], _k] = 1
TREE_BONES = [("neck", "head"), ("neck", "left_shoulder"), ("neck", "right_shoulder"), ("left_hip", "right_hip")] + \
             [(f"{s}_{a}", f"{s}_{b}") for s in ("left", "right") for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle"), ("ankle", "toe"))]
TRUNK = [("left_shoulder", "right_shoulder", 9), ("neck", "left_hip", 10), ("neck", "right_hip", 10)]


def spline(nt, every):
    knots = np.unique(np.r_[np.arange(0, nt, every), nt - 1])
    return np.eye(nt) if every == 1 else CubicSpline(knots, np.eye(len(knots)), bc_type="natural")(np.arange(nt)), knots


def _angle(a, b):
    """Angle between vectors (n,3), radians, with derivatives."""
    na, nb = np.linalg.norm(a, axis=1, keepdims=True), np.linalg.norm(b, axis=1, keepdims=True)
    u, w = a / na, b / nb
    c = np.clip((u * w).sum(1, keepdims=True), -1, 1)
    s = np.sqrt(np.maximum(1 - c ** 2, 1e-12))
    return np.arccos(c)[:, 0], -(w - c * u) / s / na, -(u - c * w) / s / nb


class Body:
    """x = [knot values (K, NY), lengths (11)]"""

    def __init__(s, fit, every=KNOT):
        s.f, s.nt = fit, fit.nt
        s.S, s.knots = spline(s.nt, every)
        s.K = len(s.knots)
        s.nx = s.K * NY + len(LEN)
        s.Sk = sp.csr_matrix(sp.kron(sp.csr_matrix(s.S), sp.identity(NY)))
        s.data = np.argwhere(fit.on)
        s.acc = sp.csr_matrix(sp.kron(sp.csr_matrix(fit.Ds), sp.identity(48))).multiply(np.tile(1 / np.repeat(fit.sd, 3), len(fit.Ds))[:, None]).tocsr()

    def pose(s, x, jac=False):
        q, L = x[:-len(LEN)].reshape(s.K, NY), x[-len(LEN):]
        y = s.S @ q
        d = y[:, 3:].reshape(s.nt, ND, 3)
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        u = d / n
        X = y[:, None, :3] + np.einsum("jd,d,tdk->tjk", PATH, L[DL], u)
        if not jac:
            return X
        M = np.zeros((s.nt, 16, 3, NY))
        M[:, :, range(3), range(3)] = 1
        P = (np.eye(3) - u[..., :, None] * u[..., None, :]) / n[..., None] * L[DL][None, :, None, None]
        M[:, :, :, 3:] = np.einsum("jd,tdab->tjadb", PATH, P).reshape(s.nt, 16, 3, 3 * ND)
        JL = np.zeros((s.nt, 16, 3, len(LEN)))
        for k in range(ND):
            JL[..., DL[k]] += PATH[None, :, k, None] * u[:, None, k]
        By = sp.bsr_matrix((M.reshape(s.nt, 48, NY), np.arange(s.nt), np.arange(s.nt + 1)), shape=(s.nt * 48, s.nt * NY))
        return X, sp.hstack([By.tocsr() @ s.Sk, sp.csr_matrix(JL.reshape(-1, len(LEN)))]).tocsr()

    def terms(s, x, jac=False):
        """-> {name: residuals}, and the sparse Jacobian of their concatenation"""
        f, nt = s.f, s.nt
        X, JX = s.pose(x, True) if jac else (s.pose(x), None)
        L = x[-len(LEN):]
        out, J = {}, []
        o = np.arange(nt * 48).reshape(nt, 16, 3)

        def put(name, r, cols, vals, extra=None):
            """residual k depends on joint coordinates cols[k] with derivatives vals[k]"""
            out[name] = r
            if jac:
                m = cols.shape[1]
                D = sp.csr_matrix((vals.ravel(), cols.ravel(), np.arange(0, cols.size + 1, m)), shape=(len(r), nt * 48))
                J.append(D @ JX if extra is None else D @ JX + extra)
        # data: the control's Cauchy error written as a 2-vector whose squared length is the Cauchy cost
        uv, Jp = f.proj(X)
        t, v, j = s.data.T
        r = (uv - f.U)[t, v, j] / f.sj[t, v, j][:, None]
        e2 = np.maximum((r ** 2).sum(1), 1e-18)
        rho = CAUCHY ** 2 * np.log1p(e2 / CAUCHY ** 2)
        g = np.sqrt(rho / e2)
        dg = (1 / (1 + e2 / CAUCHY ** 2) - rho / e2) / (e2 * g)          # d g / d r = dg * r
        A = Jp[t, v, j] / f.sj[t, v, j][:, None, None]
        A = g[:, None, None] * A + (dg[:, None] * r)[:, :, None] * np.einsum("na,nab->nb", r, A)[:, None, :]
        put("data", (g[:, None] * r).ravel(), np.repeat(o[t, j], 2, axis=0), A.reshape(-1, 3))
        # smoothness: the control's
        out["smooth"] = s.acc @ X.ravel()
        if jac:
            J.append(s.acc @ JX)
        # trunk ties: the control's
        for a, b, k in TRUNK:
            d = X[:, I[a]] - X[:, I[b]]
            n = np.linalg.norm(d, axis=1)
            u = d / n[:, None] / SIG_TRUNK
            put(f"trunk {a}-{b}", (n - L[k]) / SIG_TRUNK, np.hstack([o[:, I[a]], o[:, I[b]]]), np.hstack([u, -u]),
                sp.csr_matrix((np.full(nt, -1 / SIG_TRUNK), (np.arange(nt), np.full(nt, s.nx - len(LEN) + k))), shape=(nt, s.nx)))
        # limits
        w = np.radians(SIG_LIMIT)
        for side in ("left", "right"):
            for name, (a, m, b) in (("knee_fold", ("hip", "knee", "ankle")), ("elbow_fold", ("shoulder", "elbow", "wrist")), ("ankle", ("knee", "ankle", "toe"))):
                a, m, b = (I[f"{side}_{q}"] for q in (a, m, b))
                th, da, db = _angle(X[:, a] - X[:, m], X[:, b] - X[:, m])
                lo, hi = (None if q is None else np.radians(q) for q in LIMITS[name])
                under = th < lo
                over = np.zeros(nt, bool) if hi is None else th > hi
                e = np.where(under, th - lo, np.where(over, th - (hi or 0), 0)) / w
                k = ((under | over) / w)[:, None]
                put(f"limit {side} {name}", e, np.hstack([o[:, a], o[:, m], o[:, b]]), np.hstack([k * da, -k * (da + db), k * db]))
            # knee bending backwards: bend = angle between thigh and shank directions, signed about the hip line (left hip to right hip)
            hl, hr, hp, kn, an = I["left_hip"], I["right_hip"], I[f"{side}_hip"], I[f"{side}_knee"], I[f"{side}_ankle"]
            un = lambda z: (z / np.linalg.norm(z, axis=1, keepdims=True), np.linalg.norm(z, axis=1))
            (h, nh), (p, np_), (q, nq) = un(X[:, hr] - X[:, hl]), un(X[:, kn] - X[:, hp]), un(X[:, an] - X[:, kn])
            b = np.clip(-(h * np.cross(p, q)).sum(1), -1 + 1e-9, 1 - 1e-9)      # sine of the forward-hinge bend; every knee of the control's fit has it > 0
            bad = b < np.sin(np.radians(LIMITS["knee_straight"][0]))
            k = (bad / np.sqrt(1 - b ** 2) / w)[:, None]
            tang = lambda gr, z, n: (gr - (gr * z).sum(1, keepdims=True) * z) / n[:, None]
            gh, gp, gq = tang(-np.cross(p, q), h, nh), tang(-np.cross(q, h), p, np_), tang(-np.cross(h, p), q, nq)
            put(f"limit {side} knee_straight", np.where(bad, np.arcsin(b), 0) / w, np.hstack([o[:, hr], o[:, hl], o[:, kn], o[:, hp], o[:, an], o[:, kn]]),
                k * np.hstack([gh, -gh, gp, -gp, gq, -gq]))
            for n, z0 in GROUND.items():
                jj = I[f"{side}_{n}"]
                z = X[:, jj, 2] - z0
                put(f"ground {side} {n}", np.minimum(z, 0) / SIG_GROUND, o[:, jj, 2:], ((z < 0) / SIG_GROUND)[:, None])
        # bookkeeping: un-normalised directions stay near length 1
        q = x[:s.K * NY].reshape(s.K, NY)[:, 3:].reshape(-1, 3)
        n = np.linalg.norm(q, axis=1)
        out["unit"] = (n - 1) / SIG_UNIT
        if jac:
            col = (np.arange(s.K)[:, None, None] * NY + 3 + np.arange(3 * ND).reshape(1, ND, 3)).reshape(-1, 3)
            J.append(sp.csr_matrix(((q / n[:, None] / SIG_UNIT).ravel(), col.ravel(), np.arange(0, col.size + 1, 3)), shape=(len(n), s.nx)))
        return (out, sp.vstack(J).tocsr()) if jac else out

    def start(s, X, L):
        """Tree pose nearest the control's fit: its joint directions, its lengths averaged left and right."""
        ln = {(a, b): l for (a, b, _), l in zip(F.BONES, L)}
        g = lambda a, b: ln.get((a, b), ln.get((b, a)))
        two = lambda a, b: (g(f"left_{a}", f"left_{b}") + g(f"right_{a}", f"right_{b}")) / 2
        root = (X[:, I["left_hip"]] + X[:, I["right_hip"]]) / 2
        L0 = np.array([g("left_hip", "right_hip") / 2, np.median(np.linalg.norm(X[:, I["neck"]] - root, axis=1)), g("head", "neck"),
                       (g("neck", "left_shoulder") + g("neck", "right_shoulder")) / 2, two("shoulder", "elbow"), two("elbow", "wrist"), two("hip", "knee"),
                       two("knee", "ankle"), two("ankle", "toe"), g("left_shoulder", "right_shoulder"), (g("neck", "left_hip") + g("neck", "right_hip")) / 2])
        d = [X[:, I["right_hip"]] - X[:, I["left_hip"]]] + [X[:, I[c]] - (X[:, I[p]] if p else root) for _, p, c, _ in DIRS[1:]]
        d = np.stack(d, 1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return np.r_[np.concatenate([root[:, None], d], 1).reshape(s.nt, NY)[s.knots].ravel(), L0]

    def solve(s, x, free=None, nfev=400):
        """scipy's trust-region least squares with the sparse exact Jacobian."""
        free = np.arange(s.nx) if free is None else free

        def full(z):
            y = x.copy()
            y[free] = z
            return y
        fun = lambda z: np.concatenate(list(s.terms(full(z)).values()))
        jac = lambda z: s.terms(full(z), True)[1][:, free]
        r = least_squares(fun, x[free], jac, method="trf", x_scale="jac", tr_solver="lsmr", tr_options=dict(regularize=True, atol=1e-8, btol=1e-8, maxiter=3000),
                          ftol=1e-11, xtol=1e-9, gtol=1e-9, max_nfev=nfev)
        return full(r.x), r


# ---------------------------------------------------------------- the fitter
class _Kept(CT.ScaledFit):
    last = None

    def __init__(s, *a, **k):
        super().__init__(*a, **k)
        _Kept.last = s


def control_state(obs, cams):
    """The control's own fit, plus the Fit object holding its final noise scales and rejections (control.py returns only the pose)."""
    was, CT.ScaledFit = CT.ScaledFit, _Kept
    try:
        X, info = CT._learned(obs, cams, True, CAUCHY)
    finally:
        CT.ScaledFit = was
    return X, info, _Kept.last


def refine(X, fit, every=KNOT):
    b = Body(fit, every)
    x = b.start(X, F.lengths(X))
    root = (np.arange(b.K)[:, None] * NY + np.arange(3)).ravel()
    x, r1 = b.solve(x, root, 20)
    x, r2 = b.solve(x)
    return b, x, r1, r2


def _fit(obs, cams, every):
    X0, info, fit = control_state(obs, cams)
    t0 = time.perf_counter()
    b, x, r1, r2 = refine(X0, fit, every)
    cost = {}
    for n, r in b.terms(x).items():
        k = n.split()[0]
        cost[k] = round(cost.get(k, 0) + float((r ** 2).sum()), 3)
    return b.pose(x), dict(control_rejected=info["rejected"], control_scale_pct=info["scale_pct"], lengths_m={n: round(float(v), 4) for n, v in zip(LEN, x[-len(LEN):])},
                           cost=cost, start_cost=round(2 * float(r1.cost), 2), evaluations=[int(r1.nfev), int(r2.nfev)], stopped=[int(r1.status), int(r2.status)],
                           shown=int(obs["shown"].sum()))


def jointed(obs, cams):
    return _fit(obs, cams, 1)


def jointed_67ms(obs, cams):
    return _fit(obs, cams, 2)


# ---------------------------------------------------------------- made-up body with a fast kick
def swing(clip, tau):
    """(n, 16, 3) at frames tau from contact (may be fractional). Stiff bones, a right-foot kick; every angle stays inside LIMITS and both feet above the ground."""
    body = json.loads((ROOT / "experiments/body/baseline/sam3d/fit_kick/body.json").read_text())["moments"]
    hip = lambda o: (np.array(body[str(o)]["joints"]["left_hip"]) + np.array(body[str(o)]["joints"]["right_hip"])) / 2     # only to stand where the cameras look
    tau = np.asarray(tau, float)
    t = (tau + 30) / 60
    root = np.outer(1 - t, hip(-30)) + np.outer(t, hip(30)) + np.outer(np.sin(np.pi * t), [0, 0, .3])
    root[:, 2] += hip(-30)[2] + .27 - np.outer(1 - t, hip(-30))[:, 2] - np.outer(t, hip(30))[:, 2]             # stays at standing height: this body never falls
    unit = lambda a, s: np.stack([np.sin(a), 0 * a, -np.cos(a)], -1) * s
    step = lambda c, w: 1 / (1 + np.exp(-(tau - c) / w))
    side = np.array([0, 1.0, 0])
    J = {"neck": root + [0, 0, .55]}
    J["head"] = J["neck"] + [0, 0, .14]
    w = 2 * np.pi * 1.5 * t
    kick = np.radians(-35 + 105 * step(-2, 2.0))                                    # thigh, 0 = straight down, + = forward
    bend = np.radians(20 + 80 * step(-13, 2.5) - 80 * step(0, 1.4))                 # knee bend
    for s, g in (("left", 1), ("right", -1)):
        a = w + (0 if g > 0 else np.pi)
        J[f"{s}_shoulder"] = J["neck"] + g * .17 * side
        J[f"{s}_elbow"] = J[f"{s}_shoulder"] + unit(.6 * np.sin(a + np.pi), .28)
        J[f"{s}_wrist"] = J[f"{s}_elbow"] + unit(.6 * np.sin(a + np.pi) + .8, .25)
        J[f"{s}_hip"] = root + g * .075 * side
        th, kn = (.5 * np.sin(a), .5 + .4 * np.cos(a)) if g > 0 else (kick, bend)
        J[f"{s}_knee"] = J[f"{s}_hip"] + unit(th, .41)
        J[f"{s}_ankle"] = J[f"{s}_knee"] + unit(th - kn, .39)
        J[f"{s}_toe"] = J[f"{s}_ankle"] + unit(th - kn + np.radians(60), .19)
    return np.stack([J[n] for n in C.OURS], 1)


def limits_broken(X):
    """Largest amount outside each range, degrees or cm."""
    u = lambda a, b: X[:, I[b]] - X[:, I[a]]
    n = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)
    ang = lambda a, b: np.degrees(np.arccos(np.clip((n(a) * n(b)).sum(1), -1, 1)))
    out = {}
    for s in ("left", "right"):
        k, e, a = (ang(-u(f"{s}_{p}", f"{s}_{q}"), u(f"{s}_{q}", f"{s}_{r}")) for p, q, r in (("hip", "knee", "ankle"), ("shoulder", "elbow", "wrist"), ("knee", "ankle", "toe")))
        back = -np.degrees(np.arcsin(-(n(u("left_hip", "right_hip")) * np.cross(n(u(f"{s}_hip", f"{s}_knee")), n(u(f"{s}_knee", f"{s}_ankle")))).sum(1)))
        for name, v in ((f"{s} knee fold deg", 30 - k), (f"{s} knee backwards deg", back), (f"{s} elbow fold deg", 30 - e), (f"{s} ankle deg", np.maximum(60 - a, a - 160)),
                        (f"{s} toe below ground cm", -100 * X[:, I[f"{s}_toe"], 2]), (f"{s} ankle below 3 cm, cm", 3 - 100 * X[:, I[f"{s}_ankle"], 2])):
            out[name] = round(max(0.0, float(v.max())), 2)
    return out


def bone_lengths(X):
    return np.stack([np.linalg.norm(X[:, I[a]] - X[:, I[b]], axis=1) for a, b in TREE_BONES], 1)


FITTERS = {"current": CT.current, "control": CT.control, "jointed": jointed, "jointed_67ms": jointed_67ms}
MADE_UP_SEEDS = 5


def _made_up(job):
    name, seed, hide, clip, xy = job
    h = np.zeros((len(xy), 3), bool)
    h[hide] = True
    X, info = FITTERS[name](HN.observations(dict(clip, xy=xy), h), clip["cams"])
    return X, info


def made_up(clip, pool):
    offs = clip["offsets"].astype(float)
    true = swing(clip, offs)
    fine = np.arange(-30, 30.001, .05)
    Xf = swing(clip, fine)
    inst = lambda j: np.linalg.norm(np.gradient(Xf[:, j], fine / F.FPS, axis=0), axis=1)
    ank, toe = I["right_ankle"], I["right_toe"]
    pk = float(fine[inst(toe).argmax()])
    a = int(np.clip(np.round((pk - offs[0]) / 2 - 1.5), 1, 26))
    win = np.arange(a, a + 4)                                           # 4 sampled moments = 8 frames
    xy0 = HN.project_all(clip["cams"], true)
    assert np.isfinite(xy0).all()
    jobs, key = [], []
    for seed in range(MADE_UP_SEEDS):
        xy = xy0 + np.random.default_rng(HN.SEED + 100 + seed).normal(0, 2.0, xy0.shape)
        for hidden in (False, True):
            for m in FITTERS:
                jobs.append((m, seed, win if hidden else [], clip, xy))
                key.append((hidden, m))
    R = pool.map(_made_up, jobs, chunksize=1)
    peak = lambda X, j: float(F.speed(X, j).max())
    mean = lambda q: round(float(np.mean(q)), 2)
    span = lambda q: [round(float(np.min(q)), 2), round(float(np.max(q)), 2)]
    out = dict(noise_px=2.0, seeds=MADE_UP_SEEDS, limits_broken_by_the_true_path=limits_broken(true), hidden_offsets=[int(offs[k]) for k in win],
               true_peak_m_s={n: dict(instantaneous=round(float(inst(j).max()), 2), at_offset=round(float(fine[inst(j).argmax()]), 1), between_samples_33ms=round(peak(true, j), 2)) for n, j in (("ankle", ank), ("toe", toe))},
               note="speeds: distance between neighbouring sampled moments over 33 ms, the same for the truth and for every fitter; mean over seeds, [lowest, highest]")
    tl = bone_lengths(true)[0]
    for hidden in (False, True):
        d = out["feet hidden 8 frames around the peak" if hidden else "everything shown"] = {}
        for m in FITTERS:
            Q = [r for r, k in zip(R, key) if k == (hidden, m)]
            e = np.array([np.linalg.norm(X - true, axis=-1) * 100 for X, _ in Q])
            L = np.array([np.median(bone_lengths(X), 0) for X, _ in Q])
            d[m] = dict(all_joints_median_cm=mean([np.median(x) for x in e]), feet_in_window_median_cm=mean([np.median(x[np.ix_(win, HN.FJ)]) for x in e]),
                        kicking_foot_in_window_median_cm=mean([np.median(x[np.ix_(win, [ank, toe])]) for x in e]),
                        largest_bone_length_error_cm=mean([np.abs(x - tl).max() * 100 for x in L]), median_bone_length_error_cm=mean([np.median(np.abs(x - tl)) * 100 for x in L]),
                        peak_ankle_m_s=mean([peak(X, ank) for X, _ in Q]), peak_ankle_range=span([peak(X, ank) for X, _ in Q]),
                        peak_toe_m_s=mean([peak(X, toe) for X, _ in Q]), peak_toe_range=span([peak(X, toe) for X, _ in Q]))
    return out


def checks(clip, pool):
    none = np.zeros((len(clip["offsets"]), 3), bool)
    folds = {f["name"]: f["hide"] for f in HN.make_folds(clip)}
    hide = folds["window 12 frames from -10"]
    bad = dict(clip, xy=clip["xy"].copy())
    for t, v in np.argwhere(hide):
        bad["xy"][t, v, HN.FJ] = 7.0
    # the harness blanks hidden joints to NaN; also put nonsense in the array itself with shown = False
    o1, o2, o3 = HN.observations(clip, hide), HN.observations(bad, hide), HN.observations(clip, hide)
    o3["xy"][~o3["shown"]] = 7.0
    jobs = [(HN.observations(clip, none), clip["cams"]), (o1, clip["cams"]), (o1, clip["cams"]), (o2, clip["cams"]), (o3, clip["cams"]), (HN.observations(clip, folds["angle side"]), clip["cams"])]
    R = [r[0] for r in pool.starmap(jointed, jobs, chunksize=1)]
    R67 = pool.apply(jointed_67ms, jobs[1])[0]
    spread = {n: float(np.ptp(bone_lengths(X), axis=0).max()) for n, X in (("nothing hidden", R[0]), ("window 12 frames from -10", R[1]), ("angle side", R[5]), ("window, 67 ms knots", R67))}
    out = dict(bone_length_change_over_clip_m=spread, two_runs_identical=bool((R[1] == R[2]).all()), nonsense_in_hidden_joints_changes_nothing=bool((R[1] == R[3]).all()),
               nonsense_left_in_the_array_changes_nothing=bool((R[1] == R[4]).all()), limits_broken_real_nothing_hidden=limits_broken(R[0]))
    assert max(spread.values()) < 1e-6 and out["two_runs_identical"] and out["nonsense_in_hidden_joints_changes_nothing"] and out["nonsense_left_in_the_array_changes_nothing"]
    out["made_up_kick"] = made_up(clip, pool)
    return out


# ---------------------------------------------------------------- the comparison, fixed before any result
def p90(rows, truth, kind, key="pct", ph=None):
    return float(np.percentile([r[key] for r in rows if r["hidden"] and r["truth"] == truth and r["kind"] == kind and (ph is None or r["phase"] == ph)], 90))


def gate(rows, ctrl):
    """The rule fixed before any result, with the bars taken from the control's rows (control.bars). Nothing is rounded before it is compared.
    Hand truth means names exchanged for hidden feet, in the contact phase too. Shown medians: hand marks as placed. All hidden cases: both bodies answer every one."""
    HN.require_answers("jointed", rows)
    HN.require_answers("control", ctrl)
    B, out = CT.bars(ctrl), []
    add = lambda what, bar, got: out.append(dict(what=what, bar=bar, jointed=got, passed=bool(got <= bar)))
    for k in ("ankle", "toe"):
        add(f"hidden 90th percentile, hand names exchanged, {k}", B[f"hand exchanged/{k}"]["hidden_p90_at_most"], p90(rows, "hand", k, "pct_exchanged"))
        add(f"hidden 90th percentile, automatic, {k}", B[f"auto/{k}"]["hidden_p90_at_most"], p90(rows, "auto", k))
    for t, n in (("hand", "hand as placed"), ("auto", "auto")):
        for k in ("ankle", "toe"):
            add(f"shown median, {t}, {k}", B[f"{n}/{k}"]["shown_median_at_most"], float(np.median([r["pct"] for r in rows if not r["hidden"] and r["scheme"] != "none" and r["truth"] == t and r["kind"] == k])))
    for t, key, n in (("hand", "pct_exchanged", "hand exchanged"), ("auto", "pct", "auto")):
        for k in ("ankle", "toe"):
            add(f"contact phase hidden 90th percentile, {t}{' names exchanged' if t == 'hand' else ''}, {k}", B[f"{n}/{k}"]["contact_hidden_p90_at_most"], p90(rows, t, k, key, "contact"))
    return out


def main():
    import multiprocessing as mp
    t0 = time.perf_counter()
    clip = HN.load_clip()
    with mp.get_context("spawn").Pool(12) as pool:
        chk = checks(clip, pool)
    print(json.dumps(chk, indent=1), flush=True)
    if "--checks" in sys.argv:
        return
    R = HN.run({"jointed": jointed, "jointed_67ms": jointed_67ms}, clip)
    # the control and the current fitter are not run again: their stored poses are scored again and must give their stored tables
    Z, old = np.load(ROOT / "experiments/body/bodyfit/control/fits.npz"), json.loads((ROOT / "experiments/body/bodyfit/control/results.json").read_text())
    assert [str(n) for n in Z["folds"]] == [f["name"] for f in R["folds"]]
    rows = {m: [r for f, X in zip(R["folds"], Z[f"X_{m}"].astype(float)) for r in HN.score(clip, f, X)] for m in ("no_body", "current", "control")}
    rows.update(R["rows"])
    S = {m: HN.summarise(r) for m, r in rows.items()}
    common = HN.summarise_common({m: rows[m] for m in ("no_body", "current", "control", "jointed", "jointed_67ms")})
    same = max(abs(S[m][k][w][q] - old["summary"][m][k][w][q]) for m in ("no_body", "current", "control") for k in S[m] for w in ("hidden", "shown") for q in ("median_pct", "p90_pct"))
    assert same <= 1e-4, same          # the stored poses are 32-bit
    start = [a["control_rejected"] == b["rejected"] and a["control_scale_pct"] == b["scale_pct"] for a, b in zip(R["info"]["jointed"], old["fit_info"]["control"])]
    allr = {m: R["X"][m] for m in ("jointed", "jointed_67ms")}
    spread = max(float(np.ptp(bone_lengths(X), axis=0).max()) for q in allr.values() for X in q)
    assert spread < 1e-6
    ph = {m: {f"{t}/{k}": {p: p90(rows[m], t.split()[0], k, key, p) for p in HN.PHASES} for t, key in (("hand", "pct"), ("hand exchanged", "pct_exchanged"), ("auto", "pct")) for k in ("ankle", "toe")} for m in rows}
    G = gate(rows["jointed"], rows["control"])
    ratios = {f"{m} / control": {f"{t}/{k}{'' if key == 'pct' else ', names exchanged'}": CT.ratio(rows, m, "control", t, k, key) for t, key in (("hand", "pct_exchanged"), ("hand", "pct"), ("auto", "pct")) for k in ("ankle", "toe")}
              for m in ("jointed", "jointed_67ms")}
    params = dict(limits_deg=LIMITS, limit_step_deg=SIG_LIMIT, ground_m=GROUND, ground_step_m=SIG_GROUND, knot_moments=KNOT, trunk_step_m=SIG_TRUNK, unit_step=SIG_UNIT, cauchy=CAUCHY,
                  acceleration_m_s2=F.SIG_ACC, changed_after_seeing_harness_numbers=False)
    res = dict(clip="Pulisic", unit="percent of his height in the picture", kept=all(g["passed"] for g in G), gate=G, sensitivity_67ms_gate=gate(rows["jointed_67ms"], rows["control"]), parameters=params, checks=chk,
               stored_control_and_current_rescored_largest_difference=round(float(same), 4), control_start_matches_stored_control_in_folds=[int(sum(start)), len(start)],
               largest_bone_length_change_any_fold_m=spread, p90_by_phase=ph, ratio_hidden_p90=ratios, summary=S, headline_same_cases=common, pooled_means=HN.POOLED, ratio_note="exploratory (moments resampled singly; windows overlap)", fit_info=R["info"],
               hand_cases={m: [{k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if k not in ("truth", "phase", "kind")} for r in R["rows"][m] if r["truth"] == "hand" and (r["hidden"] or r["scheme"] == "none")] for m in allr},
               runtime=dict(whole_run_seconds=round(time.perf_counter() - t0), seconds_per_fit_including_the_control={m: dict(median=round(float(np.median(s)), 1), max=round(max(s), 1)) for m, s in R["seconds"].items()}))
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(HERE / "fits.npz", offsets=clip["offsets"], joints=np.array(C.OURS), folds=Z["folds"], hide=Z["hide"], **{f"X_{m}": x for m, x in allr.items()})
    print(json.dumps({k: res[k] for k in ("kept", "gate", "sensitivity_67ms_gate", "stored_control_and_current_rescored_largest_difference", "control_start_matches_stored_control_in_folds", "p90_by_phase", "ratio_hidden_p90", "runtime")}, indent=1))
    HN.print_common(common)


if __name__ == "__main__":
    main()
