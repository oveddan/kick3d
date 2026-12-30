"""One body over the whole kick, fitted to all of SAM 3D Body's 2D joints at once (31 moments x 3 cameras x 16 joints). No hand marks.

  uv run -q --with matplotlib --with scipy python experiments/body/baseline/sam3d/fit_kick.py

Reads out_kick/{index.json,raw,crops}, tri_kick/body.json (starting point, left/right decisions), experiments/ball/ball_track/cameras.json. Writes only fit_kick/. No network.
scene/kick.json (our reference) and experiments/first_kick/marks/ are read ONLY in evaluate(), after the fit has been frozen (fit() takes no reference argument).

Unknowns: 16 joints x 31 moments (metres) + one length per bone. Minimised:
  data     Cauchy(reprojection error / sigma_v), sigma_v = SIG_FRAC of his pixel height in that view; projection = common.project (k1/k2 included)
  bones    (|a-b| - L) / SIG_BONE, L shared by all moments and itself unknown; left/right L tied with SIG_SYM. L has no outside prior.
  smooth   second difference / dt^2 = acceleration, over SIG_ACC[joint] m/s^2 (same for both legs: the fit is not told which foot kicks)
Outliers: the Cauchy scale is annealed from wide to narrow, then every observation is tested against the solution WITHOUT it (leave-one-out innovation,
closed form from the normal matrix, in units of its own predicted sd). ankle+toe (and elbow+wrist) of one limb in one view are also tested together,
because the model misplaces them together. Failing observations are removed, and may come back if they agree again; repeat until nothing changes."""
from __future__ import annotations
import itertools, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C, compare as K, triangulate_n as T  # noqa: E402

DEST = HERE / "fit_kick"
VIEWS = T.VIEWS
I = C.IDX
FPS, STEP = 60.0, 2
DT = STEP / FPS
SIG_FRAC = 0.03          # 2D noise per axis as a fraction of his pixel height (about 3 px live/side, 5 px front)
C_ANNEAL = (30, 15, 8, 5, 3)   # Cauchy scale in sigmas, wide to narrow
REJECT, READMIT = 4.0, 3.5     # leave-one-out distance (sd, 2 dof per joint)
SIG_ACC = {"head": 50, "neck": 50, "shoulder": 50, "hip": 50, "elbow": 100, "knee": 100, "wrist": 200, "ankle": 200, "toe": 250}   # m/s^2
LIMB, TORSO = 0.005, 0.02      # m: a limb bone is rigid; "bones" across the trunk join points that really move a little against each other
SIG_SYM = 0.01                 # m, left minus right length
BONES = [(a, b, LIMB) for k in ("upper_arm", "forearm", "thigh", "shank", "foot") for a, b in C.BONES[k]] + \
        [("head", "neck", TORSO), ("neck", "left_shoulder", TORSO), ("neck", "right_shoulder", TORSO), ("neck", "left_hip", TORSO), ("neck", "right_hip", TORSO),
         ("left_shoulder", "right_shoulder", TORSO), ("left_hip", "right_hip", TORSO)]
SYM = [(i, i + 1) for i in range(0, 10, 2)] + [(11, 12), (13, 14)]
PAIRS = [(I[f"{s}_{a}"], I[f"{s}_{b}"]) for s in ("left", "right") for a, b in (("ankle", "toe"), ("elbow", "wrist"))]
FOOT = [I["right_ankle"], I["right_toe"]]
GAP = (-6, -4, -2)


def acc_sigma():
    return np.array([SIG_ACC[n.split("_")[-1]] for n in C.OURS], float)


def load():
    """Observations only; nothing here touches the reference body."""
    tri = json.loads((HERE / "tri_kick/body.json").read_text())["moments"]
    offs = sorted(int(o) for o in tri)
    X = np.array([[tri[str(o)]["joints"][n] for n in C.OURS] for o in offs], float)
    views = C.load_views(); ents = {(e["view"], e["offset"]): e for e in json.loads((HERE / "out_kick/index.json").read_text())["entries"]}
    tall = float(np.median([K.height_of(X[i]) for i, o in enumerate(offs) if o <= -20]))
    U = np.full((len(offs), 3, 16, 2), np.nan); H = np.zeros((len(offs), 3)); cams = {}
    for i, o in enumerate(offs):
        for v, vn in enumerate(VIEWS):
            e = ents[vn, o]; raw = json.loads((HERE / "out_kick/raw" / f"{e['id']}.json").read_text())
            m, why = K.read_person(raw, np.array(e["sent"], float) / 2, o)
            assert m is not None and m["n_people"] == 1, (vn, o, why)      # exactly one person per answer: no choice to make
            (k2,), _ = C.map_model(m["names"], [m["kp2"]]); k2 = K.to_frame(k2, e)
            for cn, ch in T.CHAINS.items():
                if vn in tri[str(o)]["lr_flipped_views"][cn]:
                    k2 = T.swap_chain(k2, ch)
            U[i, v] = k2; cams[i, v] = views[vn][str(o)]["camera"]
            H[i, v] = cams[i, v]["focal"] * tall / C.cam_z(cams[i, v], C.hip_mid(dict(zip(C.OURS, X[i]))))
    clean = np.array([[n not in tri[str(o)]["dropped_view"] and max((tri[str(o)]["resid_px"][n][vn] or 0) / H[i, v] for v, vn in enumerate(VIEWS)) < .06
                       for n in C.OURS] for i, o in enumerate(offs)])
    return dict(offs=offs, X0=X, U=U, H=H, cams=cams, clean=clean, ents=ents, tri=tri)


class Fit:
    def __init__(s, D, smooth=1.0, use=None, order=2, sig_frac=SIG_FRAC):
        s.D = D; s.nt = len(D["offs"]); s.n = s.nt * 48; s.nb = len(BONES); s.N = s.n + s.nb
        s.R = np.array([[D["cams"][i, v]["rotation"] for v in range(3)] for i in range(s.nt)]); s.P = np.array([[D["cams"][i, v]["position"] for v in range(3)] for i in range(s.nt)])
        g = lambda k: np.array([[D["cams"][i, v].get(k, 0) for v in range(3)] for i in range(s.nt)], float)
        s.f, s.k1, s.k2 = g("focal"), g("k1"), g("k2")
        s.sig = D["H"] * sig_frac                                   # (nt,3) px
        s.on = np.isfinite(D["U"]).all(-1) if use is None else use.copy()   # (nt,3,16)
        s.U = np.nan_to_num(D["U"])
        # smoothness is linear: constant block. coef over dt^order, sd in m/s^order
        co = np.array([1., -2, 1]) if order == 2 else np.array([-1., 3, -3, 1]); sd = acc_sigma() * smooth * (1 if order == 2 else 15.0)   # jerk sd = acceleration sd x 15 rad/s
        rows = np.zeros(((s.nt - order), s.nt))
        for i in range(s.nt - order): rows[i, i:i + order + 1] = co / DT ** order
        s.Ds = rows; s.sd = sd; Q = rows.T @ rows
        A = np.zeros((s.n, s.n)); ix = np.arange(s.nt) * 48
        for j in range(16):
            for k in range(3): a = ix + 3 * j + k; A[np.ix_(a, a)] += Q / sd[j] ** 2
        s.As = A

    def proj(s, X):
        """-> uv (nt,3,16,2), J (nt,3,16,2,3)"""
        c = np.einsum("tvab,tvjb->tvja", s.R, X[:, None] - s.P[:, :, None]); z = c[..., 2]; q = c[..., :2] / z[..., None]; r2 = (q ** 2).sum(-1)
        k1, k2, f = s.k1[..., None], s.k2[..., None], s.f[..., None]; g = 1 + k1 * r2 + k2 * r2 ** 2; dg = 2 * (k1 + 2 * k2 * r2)
        uv = f[..., None] * q * g[..., None] + np.array([960., 540.])
        dq = f[..., None, None] * (g[..., None, None] * np.eye(2) + dg[..., None, None] * q[..., :, None] * q[..., None, :])
        dc = np.zeros(q.shape + (3,)); dc[..., 0, 0] = dc[..., 1, 1] = 1 / z; dc[..., :, 2] = -q / z[..., None]
        return uv, np.einsum("tvjab,tvjbc,tvcd->tvjad", dq, dc, s.R)

    def system(s, X, L, c, jac=True):
        uv, J = s.proj(X); r = uv - s.U; e2 = (r ** 2).sum(-1) / s.sig[..., None] ** 2
        cost = float((c ** 2 * np.log1p(e2 / c ** 2) * s.on).sum()); w = s.on / (1 + e2 / c ** 2)
        a = np.array([I[b[0]] for b in BONES]); b = np.array([I[b[1]] for b in BONES]); sb = np.array([q[2] for q in BONES])
        d = X[:, a] - X[:, b]; ln = np.linalg.norm(d, axis=-1); rb = ln - L; cost += float((rb ** 2 / sb ** 2).sum())
        acc = np.einsum("it,tjk->ijk", s.Ds, X); cost += float((acc ** 2 / s.sd[:, None] ** 2).sum())
        cost += sum((L[p] - L[q]) ** 2 for p, q in SYM) / SIG_SYM ** 2
        if not jac: return cost
        A = np.zeros((s.N, s.N)); A[:s.n, :s.n] = s.As; G = np.zeros(s.N); G[:s.n] = s.As @ X.ravel()
        W = w / s.sig[..., None] ** 2
        blk = np.einsum("tvj,tvjab,tvjac->tjbc", W, J, J); gr = np.einsum("tvj,tvjab,tvja->tjb", W, J, r)
        G[:s.n] += gr.ravel()
        o = np.arange(s.n).reshape(s.nt, 16, 3)
        for t in range(s.nt):
            for j in range(16): A[np.ix_(o[t, j], o[t, j])] += blk[t, j]
            for m in range(s.nb):
                u = d[t, m] / ln[t, m]; ii = np.r_[o[t, a[m]], o[t, b[m]], s.n + m]; g = np.r_[u, -u, -1.0]
                A[np.ix_(ii, ii)] += np.outer(g, g) / sb[m] ** 2; G[ii] += g * rb[t, m] / sb[m] ** 2
        for p, q in SYM:
            ii = [s.n + p, s.n + q]; A[np.ix_(ii, ii)] += np.array([[1, -1], [-1, 1]]) / SIG_SYM ** 2; G[ii] += np.array([1, -1]) * (L[p] - L[q]) / SIG_SYM ** 2
        return cost, A, G, r, J, w

    def solve(s, X, L, c, it=60):
        lam = 1e-4; cost, A, G, *_ = s.system(X, L, c)
        for _ in range(it):
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A)), G); Xn = X + step[:s.n].reshape(X.shape); Ln = L + step[s.n:]
            cn = s.system(Xn, Ln, c, jac=False)
            if cn < cost:
                done = cost - cn < 1e-6 * cost and abs(step).max() < 1e-4
                X, L = Xn, Ln; lam = max(lam / 5, 1e-9); cost, A, G, *_ = s.system(X, L, c)
                if done: break
            else:
                lam *= 8
                if lam > 1e6: break
        return X, L, cost

    def innovations(s, X, L, c):
        """Leave-one-out distance of every observation (sd), alone and with its limb partner. (nt,3,16)"""
        _, A, _, r, J, w = s.system(X, L, c); P = np.linalg.inv(A); s.Pcov = P; Z = np.zeros(s.on.shape); o = np.arange(s.n).reshape(s.nt, 16, 3)

        def dist(t, v, js):
            Jm = np.zeros((2 * len(js), 3 * len(js)))
            for k, j in enumerate(js): Jm[2 * k:2 * k + 2, 3 * k:3 * k + 3] = J[t, v, j]
            ii = o[t, js].ravel(); Hm = Jm @ P[np.ix_(ii, ii)] @ Jm.T; wt = np.repeat(w[t, v, js], 2) / s.sig[t, v] ** 2
            M = np.linalg.inv(np.eye(len(wt)) - Hm * wt); rl = M @ r[t, v, js].ravel(); S = s.sig[t, v] ** 2 * np.eye(len(wt)) + M @ Hm
            return float(np.sqrt(max(0, rl @ np.linalg.solve(S, rl)) / len(js)))
        for t in range(s.nt):
            for v in range(3):
                for j in range(16): Z[t, v, j] = dist(t, v, [j])
        Zp = Z.copy()
        for t in range(s.nt):
            for v in range(3):
                for p in PAIRS:
                    # the pair is judged as one only if neither half is clearly fine on its own
                    if min(Z[t, v, list(p)]) > 2.5: Zp[t, v, list(p)] = np.maximum(Z[t, v, list(p)], dist(t, v, list(p)))
        return Zp


def lengths(X):
    return np.array([np.median(np.linalg.norm(X[:, I[a]] - X[:, I[b]], axis=1)) for a, b, _ in BONES])


def bridged(D):
    """Second starting point: joints the triangulation itself was unsure of replaced by interpolation between its sure moments."""
    X = D["X0"].copy(); t = np.arange(len(X))
    for j in range(16):
        ok = D["clean"][:, j]
        for k in range(3): X[:, j, k] = np.interp(t, t[ok], X[ok, j, k])
    return X


def fit(D, smooth=1.0, use=None, order=2, sig_frac=SIG_FRAC, starts=None, verbose=False):
    base = Fit(D, smooth, use, order, sig_frac); allowed = base.on.copy(); best = None; info = {}
    for name, X in (starts or {"tri": D["X0"], "bridged": bridged(D)}).items():
        s = base; s.on = allowed.copy(); L = lengths(X)
        for c in C_ANNEAL: X, L, cost = s.solve(X, L, c)
        info[name] = cost
        if best is None or cost < best[2]: best = (X, L, cost, name)
    X, L, _, name = best; seen = set()
    for rnd in range(25):
        Z = s.innovations(X, L, 3.0); on = allowed & np.where(s.on, Z <= REJECT, Z <= READMIT)
        if rnd > 12: on &= s.on          # stop oscillation: later rounds only remove
        if (on == s.on).all(): break
        s.on = on; X, L, cost = s.solve(X, L, 3.0)
    s.innovations(X, L, 3.0)
    if verbose: print(f"start costs {({k: round(v, 1) for k, v in info.items()})}, picked {name}; {rnd} rejection rounds; kept {s.on.sum()} of {allowed.sum()}")
    return dict(X=X, L=L, on=s.on.copy(), Z=Z, P=s.Pcov, fit=s, cost=cost if rnd else best[2], starts=info, allowed=allowed)


def speed(X, j):
    return np.linalg.norm(np.diff(X[:, j], axis=0), axis=1) / DT


def gap_test(D, base, smooth, order=2, width=3):
    """Hide BOTH the ankle and toe (all views) for `width` neighbouring moments where the data are good, refit, compare with the full fit there."""
    out = []
    for side in ("left", "right"):
        js = [I[f"{side}_ankle"], I[f"{side}_toe"]]
        for t0 in range(1, len(D["offs"]) - width):
            win = list(range(t0, t0 + width))
            if not (base["on"][np.ix_(win, range(3), js)].sum(1) >= 2).all(): continue
            use = base["on"].copy(); use[np.ix_(win, range(3), js)] = False
            s = Fit(D, smooth, use, order); X, L, _ = s.solve(base["X"].copy(), base["L"].copy(), 3.0, it=25)
            uv, _ = s.proj(X)
            for t in win:
                for j in js:
                    px = [np.linalg.norm(uv[t, v, j] - D["U"][t, v, j]) / D["H"][t, v] for v in range(3) if base["on"][t, v, j]]
                    out.append((side, D["offs"][t], j, np.linalg.norm(X[t, j] - base["X"][t, j]) * 100, np.mean(px) * 100, max(speed(base["X"], j)[max(t - 1, 0):t + 1])))
    return out


# ================================================================================================ evaluation (reference and marks allowed from here on)
def med(v): v = np.asarray(v, float); return f"{np.median(v):.1f} ({np.percentile(v, 90):.1f})"


def main():
    DEST.mkdir(exist_ok=True); D = load(); offs = D["offs"]; oi = {o: i for i, o in enumerate(offs)}; g = [oi[o] for o in GAP]
    F = fit(D, verbose=True); X = F["X"]
    var = {"smooth x1/3 (stiffer)": fit(D, 1 / 3), "smooth x3 (looser)": fit(D, 3.0), "jerk instead of acceleration": fit(D, order=3),
           "2D noise 2 %": fit(D, sig_frac=.02), "2D noise 4 %": fit(D, sig_frac=.04)}
    for v in range(3):
        u = np.isfinite(D["U"]).all(-1); u[:, v] = False; var[f"without {VIEWS[v]}"] = fit(D, use=u)
    u = np.isfinite(D["U"]).all(-1); u[np.ix_(g, range(3), FOOT)] = False; nofoot = fit(D, use=u); var["no foot 2D at all at -6..-2"] = nofoot
    rng = np.random.default_rng(0); multi = []
    for k in range(8):
        Xs = D["X0"].copy(); Xs[np.ix_(range(oi[-10], oi[4] + 1), FOOT)] += rng.normal(0, .3, (8, 2, 3)); multi.append(fit(D, starts={"r": Xs}))
    gaps = {k: gap_test(D, F, s, o) for k, s, o in (("x1/3", 1 / 3, 2), ("x1", 1., 2), ("x3", 3., 2), ("jerk x1", 1., 3))}
    chol = np.linalg.cholesky(F["P"]); draws = (chol @ rng.normal(size=(len(chol), 400)))[:X.size].T.reshape(400, *X.shape) + X
    evaluate(D, F, var, nofoot, multi, gaps, draws)


VERDICT = """## Verdict (written after looking at sheet.jpg; describes the run of 2026-12-21)

- Bones and the 23-32 m/s artefacts are fixed. The boot at -6 is fixed, on data (side + front agree; live rejected).
- The boot at -4 and -2 is still WRONG. In the front picture the blurred boot is plainly visible and the fit is not on it. At -4 one view (side) is kept, so depth comes from the prior. At -2 live and front agree with each other on a wrong place, and the rule rejected the side ankle, which by the marks was the right one (3 px).
- So the peak speed (ankle 13.7, toe 15.4 at -2..0) is not a measurement: its interval starts at the wrong -2 position. The formal sd in section 3 does not cover this.
- The jerk prior lands closer to ours and to the marks at -6..-2, but was not adopted: the hidden-foot test, which uses no reference, does not favour it, and choosing it for its score here would be tuning on the answer.
"""


def evaluate(D, F, var, nofoot, multi, gaps, draws):
    offs = D["offs"]; oi = {o: i for i, o in enumerate(offs)}; g = [oi[o] for o in GAP]; X, Xt = F["X"], D["X0"]
    ref = C.load_reference(); Xo = np.array([[ref[o][n] for n in C.OURS] for o in offs]); ph = [C.phase(ref[o]) for o in offs]
    s = F["fit"]; uvf, _ = s.proj(X); res = np.linalg.norm(uvf - D["U"], axis=-1); bodies = {"tri": Xt, "fit": X, "ours": Xo}
    ra, rt = FOOT; mids = np.array(offs[:-1]) + 1; near = abs(mids) <= 6; R = {}
    M = ["# One body fitted to all of the model's 2D joints (fit_kick)", "",
         "'ours' = scene/kick.json, fitted to by-eye marks; it is NOT ground truth. Neither it nor any mark is used in the fit; both are read only afterwards. "
         "(Upstream, the picture crops sent to the model were cut around our body, so the chain as a whole is not fully independent of it.) Cells: median (p90).", ""]
    M += [VERDICT, "## 1. Bone lengths", "", "Spread over the 31 moments (sd, % of the length); constancy after the fit is imposed, not discovered. Lengths themselves have no outside prior.", "",
          "| bone | tri sd | fit sd | ours sd | tri mean cm | fit mean cm | ours mean cm |", "|---|---|---|---|---|---|---|"]
    bs = {k: T.bone_stats(list(v)) for k, v in bodies.items()}
    for b in bs["fit"]: M.append(f"| {b} | " + " | ".join(f"{bs[k][b]['rel_pct']:.1f}%" for k in bodies) + " | " + " | ".join(f"{bs[k][b]['mean_cm']:.1f}" for k in bodies) + " |")
    M += ["", "Fitted shared lengths, cm: " + ", ".join(f"{a}-{b} {l * 100:.1f}" for (a, b, _), l in zip(BONES, F["L"])), ""]
    dt_, df = (np.linalg.norm(q - Xo, axis=-1) * 100 for q in (Xt, X)); gs = T.group_sets()
    M += ["## 2. Distance to ours, cm", "", "| group | tri | fit |", "|---|---|---|"]
    for n, js in list(gs.items()) + [("all 16 joints", C.OURS)]:
        ii = [I[j] for j in js]; M.append(f"| {n} | {med(dt_[:, ii])} | {med(df[:, ii])} |")
    for p in ("upright", "airborne_inverted", "ground"):
        ii = [i for i, q in enumerate(ph) if q == p]; M.append(f"| all joints, {p} | {med(dt_[ii])} | {med(df[ii])} |")
    M += ["", "Kicking foot, each moment (cm from ours): ", "", "| offset | ankle tri | ankle fit | toe tri | toe fit | knee tri | knee fit |", "|---|---|---|---|---|---|---|"]
    for o in range(-10, 12, 2): i = oi[o]; M.append(f"| {o:+d} | " + " | ".join(f"{q[i, j]:.0f}" for j in (ra, rt, I['right_knee']) for q in (dt_, df)) + " |")
    # speed
    sp = {k: {j: speed(v, j) for j in FOOT} for k, v in bodies.items()}
    pk = lambda Y, j: (speed(Y, j)[near].max(), mids[near][speed(Y, j)[near].argmax()])
    M += ["", "## 3. Kicking foot speed, m/s", "", "| interval | " + " | ".join(f"{n} {k}" for n in ("ankle", "toe") for k in bodies) + " | fit sd ankle / toe |", "|---|" + "---|" * 7]
    dsp = {j: np.linalg.norm(np.diff(draws[:, :, j], axis=1), axis=-1) / DT for j in FOOT}
    for q, m in enumerate(mids):
        if -12 < m < 10: M.append(f"| {m - 1:+d}..{m + 1:+d} | " + " | ".join(f"{sp[k][j][q]:.1f}" for j in FOOT for k in bodies) + f" | {dsp[ra][:, q].std():.1f} / {dsp[rt][:, q].std():.1f} |")
    M += ["", "Peak within 6 frames of contact:", "", "| body | ankle | toe |", "|---|---|---|"]
    for k, v in bodies.items(): M.append(f"| {k} | " + " | ".join("%.1f @ %+d" % pk(v, j) for j in FOOT) + " |")
    for j, n in zip(FOOT, ("ankle", "toe")): q = np.percentile(dsp[j][:, near].max(1), [5, 50, 95]); M.append(f"\n{n}: peak over posterior draws 5/50/95 %: {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f} (this assumes the kept 2D is right)")
    sd = np.sqrt(np.diag(F["P"])[:X.size]).reshape(X.shape); sdn = np.sqrt(np.diag(nofoot["P"])[:X.size]).reshape(X.shape); nm = {ra: "ankle", rt: "toe"}
    M += ["", "### Is the foot at -6..-2 data or prior?", "", "'without' = same fit with every foot observation at -6, -4, -2 deleted: only the other moments, the knee, the bone lengths and smoothness place it.", "",
          "| joint, offset | kept views | error of each view's 2D from the fit, px (loo sd) | sd of fit cm | sd without cm | fit moved from 'without' cm | 'without' to ours cm | fit to ours cm |", "|---|---|---|---|---|---|---|---|"]
    for j in FOOT:
        for i in [oi[o] for o in range(-8, 4, 2)]:
            wo = offs[i] in GAP; M.append(f"| {nm[j]} {offs[i]:+d} | {'+'.join(v for q, v in enumerate(VIEWS) if F['on'][i, q, j]) or 'none'} | " + ", ".join(f"{v} {res[i, q, j]:.0f} ({F['Z'][i, q, j]:.1f}){'' if F['on'][i, q, j] else ' REJECTED'}" for q, v in enumerate(VIEWS)) +
                f" | {np.linalg.norm(sd[i, j]) * 100:.1f} | " + (f"{np.linalg.norm(sdn[i, j]) * 100:.1f} | {np.linalg.norm(X[i, j] - nofoot['X'][i, j]) * 100:.0f} | {np.linalg.norm(Xo[i, j] - nofoot['X'][i, j]) * 100:.0f}" if wo else "- | - | -") + f" | {df[i, j]:.0f} |")
    # marks
    marks = json.loads((C.ROOT / "experiments/first_kick/marks/bicycle/foot_dense.json").read_text())["marks"]; mk = []; JM = {"kick_knee": "right_knee", "kick_ank": "right_ankle", "kick_toe": "right_toe"}
    for m in marks:
        if m["view"] in VIEWS and m["offset"] in oi:
            i, v, j = oi[m["offset"]], VIEWS.index(m["view"]), I[JM[m["joint"]]]; u = np.array(m["xy"]); p = lambda Y: float(np.linalg.norm(C.project(D["cams"][i, v], Y[i, j]) - u))
            mk.append(dict(offset=m["offset"], view=m["view"], joint=JM[m["joint"]], model2d=float(np.linalg.norm(D["U"][i, v, j] - u)), tri=p(Xt), fit=p(X), without=p(nofoot["X"]), ours=p(Xo), kept=bool(F["on"][i, v, j]), H=D["H"][i, v]))
    ks = ("model2d", "tri", "fit", "without", "ours")
    M += ["", "## 4. Against the by-eye boot marks (foot_dense.json), px", "", "Placed by eye by an AI agent; blurred boots have 1 sd of 3-9 px. ours was FITTED to these marks, so its column is not independent. 'without' as in section 3. Median / max.", "",
          "| marks | n | " + " | ".join(ks) + " |", "|---|---|" + "---|" * 5]
    rows = [("ankle+toe -6..-2", lambda m: m["joint"] != "right_knee" and m["offset"] in GAP)] + [(f"ankle+toe {o:+d}", lambda m, o=o: m["joint"] != "right_knee" and m["offset"] == o) for o in GAP] + \
           [(f"ankle+toe -6..-2 {v}", lambda m, v=v: m["joint"] != "right_knee" and m["offset"] in GAP and m["view"] == v) for v in VIEWS] + \
           [("ankle+toe, other marked moments", lambda m: m["joint"] != "right_knee" and m["offset"] not in GAP), ("knee, all", lambda m: m["joint"] == "right_knee")]
    for n, f in rows:
        q = [m for m in mk if f(m)]
        if q: M.append(f"| {n} | {len(q)} | " + " | ".join(f"{np.median([m[k] for m in q]):.0f} / {max(m[k] for m in q):.0f}" for k in ks) + " |")
    M += ["", "| offset | view | joint | " + " | ".join(ks) + " | model 2D kept? |", "|---|---|---|" + "---|" * 6]
    for m in sorted(mk, key=lambda m: (m["offset"], m["view"], m["joint"])):
        if m["offset"] in GAP and m["joint"] != "right_knee": M.append(f"| {m['offset']:+d} | {m['view']} | {m['joint']} | " + " | ".join(f"{m[k]:.0f}" for k in ks) + f" | {'yes' if m['kept'] else 'rejected'} |")
    hz = {k: (v[:, I["left_hip"], 2] + v[:, I["right_hip"], 2]) / 2 for k, v in bodies.items()}
    M += ["", "## 5. Hip height", "", "Max, m: " + ", ".join(f"{k} {v.max():.2f} @ {offs[v.argmax()]:+d}" for k, v in hz.items()) + f". fit minus ours: median {np.median(hz['fit'] - hz['ours']) * 100:+.0f} cm, worst {np.abs(hz['fit'] - hz['ours']).max() * 100:.0f} cm.", "",
          "| offset | " + " | ".join(f"{o:+d}" for o in offs[::2]) + " |", "|---|" + "---|" * len(offs[::2])]
    for k, v in hz.items(): M.append(f"| {k} | " + " | ".join(f"{q:.2f}" for q in v[::2]) + " |")
    M += [f"\nLowest joint in the fit: {X[..., 2].min() * 100:.0f} cm (no ground constraint used); ours {Xo[..., 2].min() * 100:.0f} cm.", ""]
    on = F["on"]; rej = [(offs[t], VIEWS[v], C.OURS[j], res[t, v, j], F["Z"][t, v, j]) for t, v, j in np.argwhere(~on)]
    kr = (res / s.sig[..., None])[on] / np.sqrt(2)
    M += ["## 6. Rejected observations", "", f"{len(rej)} of {on.size} ({len(rej) / on.size:.1%}); per view: " + ", ".join(f"{v} {(~on[:, q]).sum()}" for q, v in enumerate(VIEWS)) + f". Kept residuals: per-axis rms {np.sqrt((kr ** 2).mean()):.2f} of the assumed sd.", ""]
    for j in C.OURS:
        q = [r for r in rej if r[2] == j]
        if q: M.append(f"- {j}: " + ", ".join(f"{o:+d} {v} ({p:.0f} px, {z:.1f} sd)" for o, v, _, p, z in q))
    M += ["", "## 7. Sensitivity", "", "Smoothness: allowed acceleration (1 sd) is 200 m/s^2 for ankles, 250 toes, 100 knees/elbows, 50 trunk. A boot at 14 m/s on a 0.9 m arc needs 14^2/0.9 = 218 m/s^2 just to turn, and 0 to 14 m/s in 8 frames another 105, so a real kick costs about 1 sd. x3 looser = 600, x1/3 = 67.", "",
          "| fit | peak ankle | peak toe | median dist to ours, all cm | ankle+toe -6..-2 to ours cm | marks -6..-2 px | foot at -6..-2 moved from main fit cm | rejected |", "|---|---|---|---|---|---|---|---|"]
    def row(n, Q):
        Y = Q["X"]; mm = [np.linalg.norm(C.project(D["cams"][oi[m["offset"]], VIEWS.index(m["view"])], Y[oi[m["offset"]], I[m["joint"]]]) - np.array(next(k["xy"] for k in marks if k["view"] == m["view"] and k["offset"] == m["offset"] and JM[k["joint"]] == m["joint"]))) for m in mk if m["offset"] in GAP and m["joint"] != "right_knee"]
        d = np.linalg.norm(Y - Xo, axis=-1) * 100
        M.append(f"| {n} | " + " | ".join("%.1f @ %+d" % pk(Y, j) for j in FOOT) + f" | {np.median(d):.1f} | {np.median(d[np.ix_(g, FOOT)]):.0f} | {np.median(mm):.0f} / {max(mm):.0f} | {np.linalg.norm(Y - X, axis=-1)[np.ix_(g, FOOT)].mean() * 100:.0f} | {(Q['allowed'] & ~Q['on']).sum()} |")
    row("**main**", F)
    for n, Q in var.items(): row(n, Q)
    for k, Q in enumerate(multi): row(f"foot start scrambled by 30 cm, #{k + 1}", Q)
    M += ["", f"Main fit from the two starting points, robust cost before rejection: {F['starts']}.", "", "Hidden-foot test (uses no reference): ankle and toe of one leg hidden in all views for 3 neighbouring moments where the 2D is good, then predicted. Error = distance to the full fit, cm; and to the hidden 2D, % of his height.", "",
          "| smoothness | n | all, cm | where the joint moves > 6 m/s, cm | hidden 2D, % height |", "|---|---|---|---|---|"]
    for k, q in gaps.items(): fast = [r[3] for r in q if r[5] > 6]; M.append(f"| {k} | {len(q)} | {med([r[3] for r in q])} | {med(fast) if fast else '-'} (n={len(fast)}) | {med([r[4] for r in q])} |")
    (DEST / "summary.md").write_text("\n".join(M) + "\n")
    B = {str(o): {"views": VIEWS, "phase": ph[i], "joints": {n: [round(float(x), 4) for x in X[i, j]] for j, n in enumerate(C.OURS)},
                  "resid_px": {n: {v: round(float(res[i, q, j]), 2) for q, v in enumerate(VIEWS)} for j, n in enumerate(C.OURS)}, "n_views": {n: int(on[i, :, j].sum()) for j, n in enumerate(C.OURS)},
                  "dropped_view": {n: [v for q, v in enumerate(VIEWS) if not on[i, q, j]] for j, n in enumerate(C.OURS) if not on[i, :, j].all()}, "lr_flipped_views": D["tri"][str(o)]["lr_flipped_views"],
                  "sd_cm": {n: round(float(np.linalg.norm(sd[i, j]) * 100), 1) for j, n in enumerate(C.OURS)}} for i, o in enumerate(offs)}
    (DEST / "body.json").write_text(json.dumps({"units": "metres, world axes of scene/kick.json", "bone_lengths_m": {f"{a}-{b}": round(float(l), 4) for (a, b, _), l in zip(BONES, F["L"])}, "moments": B}, indent=1))
    figures(D, F, bodies, hz, sp, mids, dsp, res)
    print("\n".join(M))


def figures(D, F, bodies, hz, sp, mids, dsp, res):
    import cv2, matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    offs = D["offs"]; oi = {o: i for i, o in enumerate(offs)}; Tn = 512; rows = []; pick = [-12, -6, -4, -2, 0, 4, 12, 24]
    for a in range(0, 8, 2):
        tiles = []
        for o in pick[a:a + 2]:
            i = oi[o]
            for v, vn in enumerate(VIEWS):
                e = D["ents"][vn, o]; t = cv2.resize(cv2.imread(str(HERE / "out_kick/crops" / f"{e['id']}.jpg")), (Tn, Tn), interpolation=cv2.INTER_CUBIC); org = np.array(e["crop"][:2]); sc = Tn / (e["crop"][2] - e["crop"][0])
                px = lambda p: tuple(int(round(q)) for q in (np.asarray(p) - org) * sc)
                for Y, col in ((bodies["ours"], (74, 208, 47)), (bodies["fit"], (245, 109, 43))):
                    pts = [px(C.project(D["cams"][i, v], q)) for q in Y[i]]
                    for p, q in C.SKEL: cv2.line(t, pts[I[p]], pts[I[q]], col, 2, cv2.LINE_AA)
                    for q in pts: cv2.circle(t, q, 3, col, -1, cv2.LINE_AA)
                for j in range(16):
                    p = px(D["U"][i, v, j]); cv2.circle(t, p, 4, (40, 40, 230), 1, cv2.LINE_AA)
                    if not F["on"][i, v, j]: cv2.drawMarker(t, p, (0, 220, 255), cv2.MARKER_TILTED_CROSS, 13, 2, cv2.LINE_AA)
                cv2.putText(t, f"{vn} {o:+d}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA); tiles.append(t)
        rows.append(np.hstack(tiles))
    S = np.vstack(rows); cv2.putText(S, "green = ours, blue = fitted automatic body, red rings = model 2D, yellow cross = rejected", (8, S.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(DEST / "sheet.jpg"), S, [cv2.IMWRITE_JPEG_QUALITY, 88])
    col = {"tri": "#b0b0b0", "fit": "#2b6df5", "ours": "#2fa04a"}; lab = {"tri": "before (triangulated)", "fit": "fitted", "ours": "ours (hand-marked)"}
    fig, ax = plt.subplots(3, 2, figsize=(15, 14))
    for a, j, n in ((ax[0, 0], FOOT[0], "right ankle"), (ax[0, 1], FOOT[1], "right toe")):
        lo, hi = np.percentile(dsp[j], [5, 95], axis=0); a.fill_between(mids, lo, hi, color=col["fit"], alpha=.15, lw=0); a.axvspan(-7, -1, color="#f0c040", alpha=.15, lw=0)
        for k in bodies: a.plot(mids, sp[k][j], color=col[k], lw=2, label=lab[k])
        a.set_title(f"{n} speed (m/s); yellow = blurred moments, band = fit's own 5-95 %"); a.set_ylabel("m/s"); a.legend(fontsize=9)
    for a, bn in ((ax[1, 0], [("right_knee", "right_ankle", "right shank"), ("right_elbow", "right_wrist", "right forearm")]), (ax[1, 1], [("right_ankle", "right_toe", "right foot"), ("left_knee", "left_ankle", "left shank")])):
        for (p, q, n), ls in zip(bn, ("-", "--")):
            for k in ("tri", "fit"): a.plot(offs, np.linalg.norm(bodies[k][:, I[p]] - bodies[k][:, I[q]], axis=1) * 100, ls, color=col[k], lw=1.8, label=f"{n}, {lab[k]}")
        a.set_title("bone length (cm)"); a.set_ylabel("cm"); a.legend(fontsize=8); a.set_ylim(0)
    for k in bodies: ax[2, 0].plot(offs, hz[k], color=col[k], lw=2, label=lab[k])
    ax[2, 0].set_title("hip midpoint height (m)"); ax[2, 0].set_ylabel("m"); ax[2, 0].legend(fontsize=9)
    for k in ("tri", "fit"): ax[2, 1].plot(offs, np.linalg.norm(bodies[k][:, FOOT] - bodies["ours"][:, FOOT], axis=-1).mean(1) * 100, color=col[k], lw=2, label=lab[k])
    ax[2, 1].set_title("right ankle + toe: distance to ours (cm)"); ax[2, 1].set_ylabel("cm"); ax[2, 1].legend(fontsize=9)
    for a in ax.ravel(): a.axvline(0, color="k", lw=.5, alpha=.4); a.grid(alpha=.25); a.set_xlabel("frames from ball contact (60 fps)")
    fig.tight_layout(); fig.canvas.draw(); im = np.asarray(fig.canvas.buffer_rgba())[..., :3][..., ::-1]; cv2.imwrite(str(DEST / "curves.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90]); plt.close(fig)


if __name__ == "__main__":
    main()
