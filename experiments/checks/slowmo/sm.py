"""Shared: pipeline/ronaldo/auto/tri_fit.py's body fit with a freer clock per shot. Nothing under pipeline/ronaldo/ is changed or written.

    real time of a picture = dt + (1 + a) * t0 + b * t0^2,   t0 = (frame - contact) * assumed rate / 25
dt = time zero (s), a = relative error of the assumed speed, b = ramp (1/s): the speed at t0 is assumed rate * (1 + a + 2 b t0). Any subset can be freed per shot.
"""
import os, sys, json, pickle
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_k, "1")
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT / "pipeline/ronaldo/auto"))
import tri_fit as TF  # noqa: E402
SHOTS = TF.FIVE; SLOW = ("side_slow", "pitch_level"); REAL = ("live", "high_wide", "behind"); THIRD = 1 / 3
C0 = json.loads((ROOT / "pipeline/ronaldo/auto/speed.json").read_text())["adopted"]["contact_frame"]
EYE = {"live": 431, "high_wide": 1176, "behind": 1458, "side_slow": 2704, "pitch_level": 3160}
RANGE = 0.80


class SFit(TF.Fit):
    """free: {shot: 'd' | 'ds' | 'dsr' ...} (d time zero, s speed, r ramp)"""
    def __init__(s, P, use, free=None, smooth=1.0, sig=TF.SIG_FRAC, dsd=.06, rmin=.08, rmax=1.2, rng=RANGE):
        super().__init__(P, use, free=False, smooth=smooth, sig=sig)
        K = TF.KNOT; lo, hi = -rng, rng; s.g = np.arange(lo, hi + 1e-9, K); s.kn = np.r_[[lo - K * i for i in (3, 2, 1)], s.g, [hi + K * i for i in (1, 2, 3)]]; s.nk = len(s.kn) - 4; s.n = s.nk * 48
        s.Bg = s.basis(s.g); s.BBg = np.einsum("gk,gl->gkl", s.Bg, s.Bg).reshape(len(s.g), -1); s.D2 = s.basis(s.g, 2); A = np.zeros((s.nk, 16, 3, s.nk, 16, 3)); Q = s.D2.T @ s.D2 * s.sw
        for j in range(16):
            for k in range(3): A[:, j, k, :, j, k] = Q / s.sa[j] ** 2
        s.As = A.reshape(s.n, s.n); s.free_ = free or {}; s.cols = [(TF.SHOTS.index(v), "dsr".index(c)) for v, q in s.free_.items() for c in q if TF.SHOTS.index(v) in s.shots]
        s.dsd = dsd; s.th = np.zeros((TF.NS, 3)); s.phi = np.stack([np.ones_like(s.t0), s.t0, s.t0 ** 2], 1); s.r0 = {i: np.nan for i in range(TF.NS)}; s.N = s.n + TF.NB; s.active = []; s.psd = np.array([dsd, 3.0, 3.0])
        s.lim = np.array([.3, 4., 4.])

    def time(s, th=None): th = s.th if th is None else th; return s.t0 + (s.phi * th[s.S]).sum(1)

    def choose_lr(s, W):
        uv, _ = s.cam.proj(np.einsum("pk,kja->pja", s.basis(s.time()), W)); ch0 = 0
        for c, ch in enumerate(TF.CH):
            a, b = ((np.minimum(np.linalg.norm(uv[:, ch] - q[:, ch], axis=-1) / s.H[:, None], .3) * TF.inside(q[:, ch])).sum(1) for q in (s.K0, s.K0[:, TF.MIR])); new = (b < a).astype(int); ch0 += (new != s.flip[:, c]).sum(); s.flip[:, c] = new
        s.relabel(); return ch0

    def vel(s, W, t): V = np.einsum("pk,kja->pja", s.basis(t, 1), W); V[(t < s.g[0]) | (t > s.g[-1])] = 0; return V

    def system(s, W, Ln, th, c, jac=True):
        """The parent's equations at the current picture times, plus one column per freed clock number."""
        t0, N, S = s.t0, s.N, s.S; s.t0 = s.time(th); s.N = s.n + TF.NB
        try: out = super().system(W, Ln, np.zeros(TF.NS), c, jac)
        finally: tt, s.t0, s.N = s.t0, t0, N
        pr = sum((th[v, k] / s.psd[k]) ** 2 for v, k in s.active)
        if not jac: return out + pr
        cost, A, G, r, J, w, B = out; cost += pr; n0 = s.n + TF.NB; m = len(s.active)
        if m:
            JV = np.einsum("pjab,pjb->pja", J, s.vel(W, tt)); Wt = w / s.sig[:, None] ** 2; A2 = np.zeros((n0 + m,) * 2); A2[:n0, :n0] = A; G = np.r_[G, np.zeros(m)]; D = []
            for n, (v, k) in enumerate(s.active): D.append(JV * (s.phi[:, k] * (S == v))[:, None, None])
            for n, (v, k) in enumerate(s.active):
                i = n0 + n; z = np.einsum("pk,pj,pjab,pja->kjb", B, Wt, J, D[n]).ravel(); A2[:s.n, i] = z; A2[i, :s.n] = z; G[i] = (Wt[..., None] * D[n] * r).sum() + th[v, k] / s.psd[k] ** 2
                for l in range(m): A2[i, n0 + l] = (Wt[..., None] * D[n] * D[l]).sum() + (l == n) / s.psd[k] ** 2
            A = A2
        return cost, A, G, r, J, w, B

    def solve(s, W, Ln, c, it=40):
        lam = 1e-4; cost, A, G, *_ = s.system(W, Ln, s.th, c); n0 = s.n + TF.NB
        for _ in range(it):
            step = -cho_solve(cho_factor(A + lam * np.diag(np.diag(A)), check_finite=False), G, check_finite=False); Wn = W + step[:s.n].reshape(W.shape); L2 = Ln + step[s.n:n0]; tn = s.th.copy()
            for n, (v, k) in enumerate(s.active): tn[v, k] = np.clip(tn[v, k] + np.clip(step[n0 + n], -.15 * s.lim[k], .15 * s.lim[k]), -s.lim[k] if k != 1 else -.8, s.lim[k])
            cn = s.system(Wn, L2, tn, c, jac=False)
            if cn < cost:
                done = cost - cn < 1e-5 * cost and abs(step).max() < 1e-3; W, Ln, s.th = Wn, L2, tn; lam = max(lam / 5, 1e-9); cost, A, G, *_ = s.system(W, Ln, s.th, c)
                if done: break
            else:
                lam *= 8
                if lam > 1e6: break
        return W, Ln, cost

    def innovations(s, W, Ln, c=3.0):
        _, A, _, r, J, w, B = s.system(W, Ln, s.th, c); Pc = np.linalg.inv(A); s.Pc = Pc; Q = Pc[:s.n, :s.n].reshape(s.nk, 16, 3, s.nk, 16, 3); Z = np.zeros(s.on.shape); n0 = s.n + TF.NB
        JV = np.einsum("pjab,pjb->pja", J, s.vel(W, s.time()))

        def dist(p, js):
            k = np.nonzero(B[p])[0]; b = B[p, k]; m = len(js); H = np.zeros((2 * m, 2 * m)); C6 = np.einsum("k,kialjb,l->iajb", b, Q[np.ix_(k, js, range(3), k, js, range(3))], b)
            for x in range(m):
                for y in range(m): H[2 * x:2 * x + 2, 2 * y:2 * y + 2] = J[p, js[x]] @ C6[x, :, y, :] @ J[p, js[y]].T
            cl = [(n0 + n, JV[p, js].ravel() * s.phi[p, kk]) for n, (v, kk) in enumerate(s.active) if v == s.S[p]]
            for i, q in cl:
                g = np.einsum("xab,xb->xa", J[p, js], np.einsum("k,kja->ja", b, Pc[:s.n, i].reshape(s.nk, 16, 3)[k][:, js])).ravel(); H += np.outer(g, q) + np.outer(q, g)
                for i2, q2 in cl: H += Pc[i, i2] * np.outer(q, q2)
            wt = np.repeat(w[p, js], 2) / s.sig[p] ** 2; Mi = np.linalg.inv(np.eye(2 * m) - H * wt); rl = Mi @ r[p, js].ravel(); S = s.sig[p] ** 2 * np.eye(2 * m) + Mi @ H
            return float(np.sqrt(max(0, rl @ np.linalg.solve(S, rl)) / m))
        for p in range(len(Z)):
            for j in range(16): Z[p, j] = dist(p, [j])
        Zp = Z.copy()
        for p in range(len(Z)):
            for q in TF.PAIRS:
                q = list(q)
                if min(Z[p, q]) > 2.5: Zp[p, q] = np.maximum(Z[p, q], dist(p, q))
        return Zp

    def run(s, at, Xa, rounds=14, near=None):
        """near: the end state of another fit with the same pictures and spline range; the coarse-to-fine passes are then skipped."""
        g = s.g; Xi = np.array([[np.interp(g, at, Xa[:, j, k]) for k in range(3)] for j in range(16)]).transpose(2, 0, 1)
        W = np.linalg.lstsq(np.vstack([s.Bg, 0.02 * TF.KNOT ** 2 * s.D2]), np.vstack([Xi.reshape(len(g), -1), np.zeros((len(g), 48))]), rcond=None)[0].reshape(s.nk, 16, 3)
        Ln = np.array([np.median(np.linalg.norm(Xa[:, a] - Xa[:, b], axis=1)) for a, b in zip(TF.BA, TF.BB)]); s.active = []
        if near is None: s.choose_lr(W)
        else: W, Ln, s.flip, s.th = (near[k].copy() for k in ("W", "Ln", "flip", "th")); s.relabel(); s.on = near["on"] & s.ok
        for c in TF.ANNEAL if near is None else (): W, Ln, cost = s.solve(W, Ln, c, 15); s.choose_lr(W)
        s.active = s.cols
        if s.active and near is None:                   # the clocks get the coarse-to-fine passes too, so that a wrong start has a chance
            for c in TF.ANNEAL: W, Ln, cost = s.solve(W, Ln, c, 25); s.choose_lr(W)
        for rnd in range(rounds):
            W, Ln, cost = s.solve(W, Ln, 3.0, 25); ch = s.choose_lr(W); Z = s.innovations(W, Ln); on = np.where(s.on, Z <= TF.REJECT, Z <= TF.READMIT)
            if rnd > 6: on &= s.on
            if ((on & s.ok) == s.on).all() and not ch: break
            s.on = on & s.ok
        W, Ln, cost = s.solve(W, Ln, 3.0, 25); s.innovations(W, Ln); s.W, s.Ln, s.cost = W, Ln, cost; s.rounds = rnd + 1
        # one number that can be compared between runs: every joint inside the picture counted, none rejected (the Cauchy loss still tames bad ones)
        sv = s.on.copy(), s.th.copy(); s.on = s.ok.copy(); Wa, La, s.cost_all = s.solve(W, Ln, 3.0, 40); s.th_all = s.th.copy(); s.on, s.th = sv
        return s

    def sd_clock(s): m = len(s.active); n0 = s.n + TF.NB; return {(TF.SHOTS[v], "dsr"[k]): float(np.sqrt(s.Pc[n0 + n, n0 + n])) for n, (v, k) in enumerate(s.active)}


def corr(F):
    """Correlation between time zero and speed of each slow shot (they trade off)."""
    n0 = F.n + TF.NB; ix = {q: n0 + n for n, q in enumerate(F.active)}; out = {}
    for v in SLOW:
        i = TF.SHOTS.index(v)
        if (i, 0) in ix and (i, 1) in ix: a, b = ix[i, 0], ix[i, 1]; out[v] = float(F.Pc[a, b] / np.sqrt(F.Pc[a, a] * F.Pc[b, b]))
    return out


def times(P, rate=None, c0=None, shift=None):
    """Picture times for assumed rates, contact frames and deliberate contact-frame errors (pictures)."""
    rate, c0, shift = rate or {}, c0 or C0, shift or {}; out = []
    for p in P:
        v = TF.SHOTS[p["s"]]; out.append(dict(p, t=(p["e"]["frame"] - c0[v] - shift.get(v, 0)) * rate.get(v, TF.RATE[v]) / 25))
    return out


def com_acc(F, t0, t1, wts=None):
    """Constant vertical acceleration of the centre of mass between two real times."""
    t = np.arange(t0, t1 + 1e-9, .005); return float(2 * np.polyfit(t, TF.com(F.at(t))[:, 2], 2)[0])


def fit(name, use=SHOTS, rate=None, c0=None, shift=None, free=None, maxoff=None, keep=None, drop=None, smooth=1.0, sig=TF.SIG_FRAC, warp=None, dlim=.3, rng=None, dt0=0., jitter=None, near=None):
    """-> plain dict of results. maxoff: slow pictures further than this many pictures from contact are left out. drop: (k, i, n): leave out block i of n of each shot in k (of the pictures left by `keep`).
    Other starting points: dt0 (s) for the freed time zeros, jitter (seed, metres) added to the starting body, near (file of a finished fit) to start from its end."""
    TF.configure("v2", SHOTS, "fit"); P, _ = TF.load(); rate = {v: r for v, r in (rate or {}).items()}; P = times(P, rate, c0, shift); u = []
    if warp: P = [dict(p, t=p['t'] + warp.get(TF.SHOTS[p['s']], 0) * p['t'] ** 2) for p in P]      # a speed ramp put in on purpose
    for i, p in enumerate(P):
        v = TF.SHOTS[p["s"]]; o = p["e"]["frame"] - C0[v]
        if not p["usable"] or v not in use or (maxoff and v in SLOW and abs(o) > maxoff): continue
        if drop and v in drop[0]:
            fr = sorted(q["e"]["frame"] for q in P if q["s"] == p["s"] and q["usable"] and (not keep or v not in keep or keep[v][0] <= q["e"]["frame"] - C0[v] <= keep[v][1]))
            if p["e"]["frame"] not in fr: continue
            k = fr.index(p["e"]["frame"]) * drop[2] // len(fr)
            if k == drop[1]: continue
        if keep and v in keep and not (keep[v][0] <= o <= keep[v][1]): continue
        u.append(i)
    if rng is None: rng = min(RANGE, max(.5, np.ceil((37 * max([THIRD, *(rate.get(v, 0) for v in SLOW)]) / 25 + (.06 if not shift else .10)) / TF.KNOT) * TF.KNOT))      # long enough for every picture, no longer
    F = SFit(P, u, free=free, smooth=smooth, sig=sig, rng=rng); F.lim[0] = dlim
    for i, k in F.cols: F.th[i, 0] = dt0 if k == 0 else F.th[i, 0]
    at, Xa = TF.start(P, u)
    if jitter: n = np.random.default_rng(jitter[0]).normal(0, jitter[1], (11, 16, 3)); Xa = Xa + np.array([[np.interp(at, np.linspace(-.5, .5, 11), n[:, j, k]) for k in range(3)] for j in range(16)]).transpose(2, 0, 1)
    if near:
        near = pickle.loads(Path(near).read_bytes()); near = dict(near["state"], th=near["state"]["th"].copy())
        for i in range(TF.NS): near["th"][i, [k for k in range(3) if (i, k) not in F.cols]] = 0
    F.run(at, Xa, near=near); sd = F.sd_clock(); r = {}
    for v in use:
        i = TF.SHOTS.index(v); r0 = rate.get(v, TF.RATE[v]); r[v] = dict(rate0=r0, rate=r0 * (1 + F.th[i, 1]), rate_sd=r0 * sd.get((v, "s"), 0), dt_ms=F.th[i, 0] * 1e3, dt_sd_ms=1e3 * sd.get((v, "d"), 0), ramp=F.th[i, 2], ramp_sd=sd.get((v, "r"), 0), rate_all=r0 * (1 + F.th_all[i, 1]), dt_all_ms=F.th_all[i, 0] * 1e3, n=int((F.S == i).sum()))
    tm = F.time(); t = np.arange(tm.min(), tm.max(), .005); X = F.at(t); up = X[..., 2].min(1) > .25; i0 = int(np.argmin(abs(t))); a = b = i0
    while a > 0 and up[a - 1]: a -= 1
    while b < len(t) - 1 and up[b + 1]: b += 1
    e = np.linalg.norm(F.cam.proj(F.at(tm))[0] - F.U, axis=-1) / F.H[:, None]; e[~F.ok] = np.nan
    res = dict(name=name, cost=F.cost, cost_all=F.cost_all, rejected=float(1 - F.on.sum() / F.ok.sum()), rounds=F.rounds, shots=r, air=[float(t[a]), float(t[b])], g=-com_acc(F, t[a], t[b]) if b - a > 20 else None, median_err={v: float(np.nanmedian(e[F.S == TF.SHOTS.index(v)])) for v in use},
               com=[t[::2].tolist(), TF.com(X)[::2, 2].tolist()], low=X[::2, :, 2].min(1).tolist(), X=F.at(np.arange(-.5, .5001, .005)), corr=corr(F), state=dict(W=F.W, Ln=F.Ln, flip=F.flip, on=F.on, th=F.th))
    return res


def call(a): return fit(a[0], **a[1])
