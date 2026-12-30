"""One body over continuous real time, fitted to SAM 3D Body's 2D joints in several shots, each picture at its own instant and through its own camera.

    U="uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python pipeline/ronaldo/auto/tri_fit.py"
    $U --cams stored --dest fit_stored_cams      # ../cameras.json
    $U --shots six   --dest fit_six              # plus the tight shot (tight/, see tight.py)
    $U                                           # default: ../cam2/cameras_v2.json, five shots -> fit/ and viewer/; run it last, its summary quotes the other two

Reads index.json, raw/, crops/ (tight shot: tight/), speed.json and the camera file. No network. ../marks.json is read only in the evaluation.
Lens offset: the v2 pitch_level camera's lens sits 0.49 m in front of the axis it turns about, so its position differs from picture to picture. The camera
file already holds each picture's own lens position, and every projection here uses the position of its own picture; check_offset() confirms the two agree.

Unknowns: 16 joint paths, each a cubic B-spline in real time with a knot every 20 ms, plus one length per bone. The shots are never matched frame to frame.
  data    Cauchy(reprojection error / sigma); sigma = SIG_FRAC of his pixel height, x2 for a 'weak' camera, dropped for 'fail'; the 1/3-speed replays show
          three pictures where the others show one, so theirs is x sqrt(3): every shot weighs the same per second
  bones   (|a-b| - L) / sd at every knot, L shared over time and unknown, left and right tied to 1 cm
  smooth  acceleration of each joint / the sd used for Pulisic (experiments/body/baseline/sam3d/fit_kick.py)
Outliers as in fit_kick.py: anneal, then leave-one-out innovation test, repeated. Left/right: per picture and per chain (legs, arms), by agreement between shots.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_k, "2")
import argparse, itertools, json, multiprocessing, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); import lib as L  # noqa: E402
sys.path.insert(0, str(HERE.parents[2] / "experiments/body/baseline/sam3d")); import common as C, compare as K, triangulate_n as T, fit_kick as FK  # noqa: E402,E401

FIVE = ["live", "high_wide", "behind", "side_slow", "pitch_level"]; CAMFILES = {"v2": L.ROOT / "ronaldo/cam2/cameras_v2.json", "stored": L.ROOT / "ronaldo/cameras.json"}
DEST = HERE / "fit"; SHOTS = FIVE; I = C.IDX; NS = len(SHOTS); CAMS = "v2"; L.CAMS = CAMFILES[CAMS]
RATE = {"live": 1., "high_wide": 1., "behind": 1., "side_slow": 1 / 3, "pitch_level": 1 / 3, "tight": 1.}
KNOT = 0.02; TALL = 1.87                       # his published height, used only to turn pixels into '% of his height'
SIG_FRAC = 0.03; ANNEAL = (30, 15, 8, 5, 3); REJECT, READMIT = 4.0, 3.5
BONES = FK.BONES; SYM = FK.SYM; PAIRS = FK.PAIRS; NB = len(BONES)
BA = np.array([I[b[0]] for b in BONES]); BB = np.array([I[b[1]] for b in BONES]); SB = np.array([b[2] for b in BONES])
CH = [np.array([I[n] for n in T.CHAINS[c]]) for c in ("legs", "arms")]
MIR = np.array([I[T.mirror(n)] for n in C.OURS])
GROUPS = {"head+neck": ["head", "neck"], "shoulders": ["left_shoulder", "right_shoulder"], "elbows+wrists": ["left_elbow", "right_elbow", "left_wrist", "right_wrist"],
          "hips": ["left_hip", "right_hip"], "knees": ["left_knee", "right_knee"], "left ankle+toe": ["left_ankle", "left_toe"], "right ankle+toe": ["right_ankle", "right_toe"]}


SKEL = [b for b in C.SKEL if b not in (("neck", "left_hip"), ("neck", "right_hip"))] + [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip")]   # drawing only


def configure(cams="v2", shots=FIVE, dest="fit"):
    """Which camera file and which shots. Before load(); also called in every worker process."""
    global SHOTS, NS, CAMS, DEST
    CAMS, SHOTS, NS, DEST = cams, list(shots), len(shots), HERE / dest; L.CAMS, L.SHOTS = CAMFILES[cams], SHOTS


def root(shot): return HERE / "tight" if shot == "tight" else HERE


# ------------------------------------------------------------------------------------------------ input
def check_offset():
    """Largest distance (m) between a picture's stored lens position and pivot + offset * viewing direction, for shots with a lens offset."""
    out = {}
    for s in SHOTS:
        v = L.load(L.CAMS)["views"][s]; m = v.get("model") or {}
        if m.get("lens_offset_m"): out[s] = (m["lens_offset_m"], max(float(np.linalg.norm(np.array(m["pivot"]) + m["lens_offset_m"] * np.array(e["camera"]["rotation"])[2] - e["camera"]["position"])) for e in v["frames"].values() if e["camera"]))
    return out


def load():
    cams = L.cameras(); P = []; notes = {"asked": 0, "missing": [], "unreadable": [], "answered": 0, "bad": [], "people>1": [], "far": []}
    ents = [e for e in L.load(HERE / "index.json")["entries"] if e["shot"] in SHOTS] + (L.load(HERE / "tight/index.json")["entries"] if "tight" in SHOTS else [])
    for e in ents:
        f = root(e["shot"]) / "raw" / f"{e['id']}.json"; notes["asked"] += 1; e = dict(e, verdict=cams[e["shot"]][e["frame"]]["verdict"])      # index.json holds the stored cameras' verdict
        if not f.exists(): notes["missing"].append(e["id"]); continue
        try: raw = json.loads(f.read_text())
        except ValueError: notes["unreadable"].append(e["id"]); continue
        notes["answered"] += 1
        m, why = K.read_person(raw, K.to_sent(np.array(e["mask_centroid"]), e), 0) if raw.get("ok") else (None, "failed call")
        if m is None: notes["bad"].append((e["id"], why)); continue
        if m["n_people"] > 1: notes["people>1"].append(e["id"])
        (k2,), _ = C.map_model(m["names"], [m["kp2"]]); k2 = K.to_frame(k2, e); cam = cams[e["shot"]][e["frame"]]["camera"]
        H = cam["focal"] * TALL / C.cam_z(cam, np.array([11.3, -2.2, 1.0]))
        gap = np.linalg.norm(k2[[I[n] for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]].mean(0) - e["mask_centroid"]) / H
        if gap > .35: notes["far"].append((e["id"], round(gap, 2)))
        P.append(dict(e=e, s=SHOTS.index(e["shot"]), t=e["t"], cam=cam, K=k2, H=H, verdict=e["verdict"], usable=e["verdict"] != "fail"))
    if notes["missing"] or notes["unreadable"]: print("WARNING: answers missing", notes["missing"], "unreadable", notes["unreadable"])
    return P, notes


def inside(U):
    """Joints the model puts outside the picture were not seen by anybody; they are not observations."""
    return ((U >= 0) & (U <= [L.W, L.H])).all(-1)


class Cams:
    def __init__(s, P):
        s.R = np.array([p["cam"]["rotation"] for p in P]); s.c = np.array([p["cam"]["position"] for p in P]); s.f = np.array([p["cam"]["focal"] for p in P]); s.k1 = np.array([p["cam"].get("k1", 0) for p in P])

    def proj(s, X):                             # X (P,16,3) -> uv (P,16,2), J (P,16,2,3)
        c = np.einsum("pab,pjb->pja", s.R, X - s.c[:, None]); z = c[..., 2]; q = c[..., :2] / z[..., None]; r2 = (q ** 2).sum(-1); k = s.k1[:, None]; f = s.f[:, None]
        g = 1 + k * r2; uv = f[..., None] * q * g[..., None] + [960., 540.]
        dq = f[..., None, None] * (g[..., None, None] * np.eye(2) + (2 * k)[..., None, None] * q[..., :, None] * q[..., None, :])
        dc = np.zeros(q.shape + (3,)); dc[..., 0, 0] = dc[..., 1, 1] = 1 / z; dc[..., :, 2] = -q / z[..., None]
        return uv, np.einsum("pjab,pjbc,pcd->pjad", dq, dc, s.R)


def tri_lin(ps, uv):
    """Rays -> least-squares points. ps: pictures, uv (n,16,2) -> (16,3)"""
    A = np.zeros((16, 3, 3)); b = np.zeros((16, 3))
    for p, u in zip(ps, uv):
        c = np.array(p["cam"]["position"])
        for j in range(16):
            d = C.unproject_dir(p["cam"], u[j]); M = np.eye(3) - np.outer(d, d); A[j] += M; b[j] += M @ c
    return np.linalg.solve(A, b[..., None])[..., 0]


def start(P, use):
    """Rough body at anchors every 20 ms from the nearest picture of each shot (<= 22 ms away, whole body in the picture), and left/right by agreement."""
    ts = np.arange(-0.48, 0.481, KNOT); anc = []
    for t in ts:
        ps = []
        for s in range(NS):
            c = [i for i in use if P[i]["s"] == s and abs(P[i]["t"] - t) <= .022 and inside(P[i]["K"]).all()]
            if c: ps.append(min(c, key=lambda i: (abs(P[i]["t"] - t), i)))
        if len(ps) < 2: continue
        q = [P[i] for i in ps]; Kp = np.array([p["K"] for p in q]); cm = Cams(q); H = np.array([p["H"] for p in q]); X = np.zeros((16, 3)); fl = np.zeros((len(ps), 2), int); base = tri_lin(q, Kp); X[:2] = base[:2]
        for c, ch in enumerate(CH):
            best = None
            for f in itertools.product((0, 1), repeat=len(ps) - 1):
                f = (0,) + f; U = Kp.copy()
                for v, x in enumerate(f):
                    if x: U[v, ch] = Kp[v, MIR[ch]]
                Y = tri_lin(q, U); uv, _ = cm.proj(np.repeat(Y[None], len(q), 0)); e = np.linalg.norm(uv - U, axis=-1)[:, ch] / H[:, None]; cost = np.minimum(e, .25).sum() + .02 * min(sum(f), len(f) - sum(f))
                if best is None or cost < best[0]: best = (cost, f, Y)
            X[ch] = best[2][ch]; fl[:, c] = best[1]
        anc.append((t, ps, fl, X))
    for c, ch in enumerate(CH):               # which way round the whole consensus is named: fewest changed labels, and continuous in time (Viterbi)
        n = len(anc); un = np.array([[a[2][:, c].sum(), len(a[1]) - a[2][:, c].sum()] for a in anc], float); D = un.copy(); back = np.zeros((n, 2), int)
        Xs = [[a[3][ch], a[3][MIR[ch]]] for a in anc]
        for i in range(1, n):
            for b in (0, 1):
                q = [D[i - 1, a] + np.minimum(np.linalg.norm(Xs[i][b] - Xs[i - 1][a], axis=1), 1).mean() / .1 for a in (0, 1)]; back[i, b] = int(np.argmin(q)); D[i, b] += min(q)
        b = int(np.argmin(D[-1]))
        for i in range(n - 1, -1, -1):
            if b: anc[i][3][ch] = anc[i][3][MIR[ch]]; anc[i][2][:, c] ^= 1
            b = back[i, b]
    at = np.array([a[0] for a in anc]); Xa = np.array([a[3] for a in anc])
    med = np.array([np.median(Xa[max(0, i - 2):i + 3], axis=0) for i in range(len(Xa))])
    bad = np.linalg.norm(Xa - med, axis=-1) > .35; Xa = np.where(bad[..., None], med, Xa)
    return at, Xa


# ------------------------------------------------------------------------------------------------ the fit
class Fit:
    def __init__(s, P, use, free=False, smooth=1.0, sig=SIG_FRAC, bound=1.0, prior=1.0):
        s.P = [P[i] for i in use]; s.use = np.array(use); s.cam = Cams(s.P); s.K0 = np.array([p["K"] for p in s.P]); s.S = np.array([p["s"] for p in s.P]); s.t0 = np.array([p["t"] for p in s.P])
        H = np.array([p["H"] for p in s.P]); s.H = H; s.sig = sig * H * np.array([(2 if p["verdict"] == "weak" else 1) * np.sqrt(1 / RATE[SHOTS[p["s"]]]) for p in s.P])
        lo, hi = -0.50, 0.50; s.g = np.arange(lo, hi + 1e-9, KNOT); s.kn = np.r_[[lo - KNOT * i for i in (3, 2, 1)], s.g, [hi + KNOT * i for i in (1, 2, 3)]]; s.nk = len(s.kn) - 4
        s.n = s.nk * 48; s.free = free; s.shots = sorted(set(s.S)); s.fs = [v for v in s.shots if (SHOTS[v] != "live" if free is True else SHOTS[v] in free)] if free else []
        s.N = s.n + NB + len(s.fs); s.dt = np.zeros(NS); s.bound = np.array([bound * RATE[q] / 25 for q in SHOTS]) if np.isscalar(bound) else np.array(bound); s.prior = prior
        s.flip = np.zeros((len(use), 2), int); s.on = np.ones((len(use), 16), bool); s.relabel(); s.on = s.ok.copy()
        s.Bg = s.basis(s.g); s.BBg = np.einsum("gk,gl->gkl", s.Bg, s.Bg).reshape(len(s.g), -1); D2 = s.basis(s.g, 2); s.D2 = D2; s.sa = FK.acc_sigma() * smooth; s.sw = KNOT / FK.DT
        A = np.zeros((s.nk, 16, 3, s.nk, 16, 3)); Q = D2.T @ D2 * s.sw
        for j in range(16):
            for k in range(3): A[:, j, k, :, j, k] = Q / s.sa[j] ** 2
        s.As = A.reshape(s.n, s.n)

    def basis(s, t, d=0):
        t = np.clip(np.asarray(t, float), s.g[0], s.g[-1] - 1e-9); B = BSpline.design_matrix(t, s.kn, 3).toarray()
        if d == 0: return B
        return np.array([BSpline(s.kn, np.eye(s.nk)[k], 3).derivative(d)(t) for k in range(s.nk)]).T

    def relabel(s): 
        U = s.K0.copy()
        for c, ch in enumerate(CH):
            m = s.flip[:, c] == 1; U[np.ix_(m, ch)] = s.K0[np.ix_(m, MIR[ch])]
        s.U = U; s.ok = inside(U); s.on = s.on & s.ok

    def choose_lr(s, W):
        """Label every picture's legs and arms the way that agrees better with the body as it stands."""
        uv, _ = s.cam.proj(np.einsum("pk,kja->pja", s.basis(s.t0 + s.dt[s.S]), W)); ch0 = 0
        for c, ch in enumerate(CH):
            a, b = ((np.minimum(np.linalg.norm(uv[:, ch] - q[:, ch], axis=-1) / s.H[:, None], .3) * inside(q[:, ch])).sum(1) for q in (s.K0, s.K0[:, MIR])); new = (b < a).astype(int); ch0 += (new != s.flip[:, c]).sum(); s.flip[:, c] = new
        s.relabel(); return ch0

    def system(s, W, Ln, dt, c, jac=True):
        t = s.t0 + dt[s.S]; B = s.basis(t); X = np.einsum("pk,kja->pja", B, W); uv, J = s.cam.proj(X); r = uv - s.U; e2 = (r ** 2).sum(-1) / s.sig[:, None] ** 2
        cost = float((c ** 2 * np.log1p(e2 / c ** 2) * s.on).sum()); w = s.on / (1 + e2 / c ** 2)
        Xg = np.einsum("gk,kja->gja", s.Bg, W); d = Xg[:, BA] - Xg[:, BB]; ln = np.linalg.norm(d, axis=-1); rb = ln - Ln; cost += float((rb ** 2 / SB ** 2).sum()) * s.sw
        acc = np.einsum("gk,kja->gja", s.D2, W); cost += float((acc ** 2 / s.sa[:, None] ** 2).sum()) * s.sw + sum((Ln[p] - Ln[q]) ** 2 for p, q in SYM) / FK.SIG_SYM ** 2
        psd = s.bound * s.prior; cost += sum((dt[v] / psd[v]) ** 2 for v in s.fs)
        if not jac: return cost
        A = np.zeros((s.N, s.N)); G = np.zeros(s.N); M = s.As.copy().reshape(s.nk, 16, 3, s.nk, 16, 3); G[:s.n] = s.As @ W.ravel(); nk = s.nk
        Wt = w / s.sig[:, None] ** 2; blk = np.einsum("pj,pjab,pjac->jpbc", Wt, J, J); gr = np.einsum("pj,pjab,pja->pjb", Wt, J, r); G[:s.n] += np.einsum("pk,pja->kja", B, gr).ravel()
        BBp = np.einsum("pk,pl->pkl", B, B).reshape(len(B), -1)
        for j in range(16): M[:, j, :, :, j, :] += (BBp.T @ blk[j].reshape(len(B), 9)).reshape(nk, nk, 3, 3).transpose(0, 2, 1, 3)
        u = d / ln[..., None]; Gb = np.zeros((nk, 16, 3))
        for m in range(NB):
            q = (s.BBg.T @ np.einsum("ga,gb->gab", u[:, m], u[:, m]).reshape(len(u), 9)).reshape(nk, nk, 3, 3).transpose(0, 2, 1, 3) * s.sw / SB[m] ** 2; a, b = BA[m], BB[m]
            M[:, a, :, :, a, :] += q; M[:, b, :, :, b, :] += q; M[:, a, :, :, b, :] -= q; M[:, b, :, :, a, :] -= q
            h = s.Bg.T @ (u[:, m] * rb[:, m:m + 1]) * s.sw / SB[m] ** 2; Gb[:, a] += h; Gb[:, b] -= h
            z = np.zeros((nk, 16, 3)); h = s.Bg.T @ u[:, m] * s.sw / SB[m] ** 2; z[:, a] -= h; z[:, b] += h; i = s.n + m; A[:s.n, i] += z.ravel(); A[i, :s.n] += z.ravel(); A[i, i] += len(u) * s.sw / SB[m] ** 2; G[i] -= rb[:, m].sum() * s.sw / SB[m] ** 2
        A[:s.n, :s.n] = M.reshape(s.n, s.n); G[:s.n] += Gb.ravel()
        for p, q in SYM:
            ii = [s.n + p, s.n + q]; A[np.ix_(ii, ii)] += np.array([[1, -1], [-1, 1]]) / FK.SIG_SYM ** 2; G[ii] += np.array([1, -1]) * (Ln[p] - Ln[q]) / FK.SIG_SYM ** 2
        if s.fs:
            JV = s.clock_jac(W, dt, J)
            for n, v in enumerate(s.fs):
                i = s.n + NB + n; m = s.S == v; z = np.einsum("pk,pj,pjab,pja->kjb", B[m], Wt[m], J[m], JV[m]).ravel(); A[:s.n, i] += z; A[i, :s.n] += z
                A[i, i] += (Wt[m][..., None] * JV[m] ** 2).sum() + 1 / psd[v] ** 2; G[i] += (Wt[m][..., None] * JV[m] * r[m]).sum() + dt[v] / psd[v] ** 2
        return cost, A, G, r, J, w, B

    def clock_jac(s, W, dt, J):
        """d(pixel) / d(clock of its shot). Zero where basis() clips the time: there the body does not move with the clock."""
        t = s.t0 + dt[s.S]; V = np.einsum("pk,kja->pja", s.basis(t, 1), W); V[(t < s.g[0]) | (t > s.g[-1])] = 0; return np.einsum("pjab,pjb->pja", J, V)

    def solve(s, W, Ln, c, it=40):
        lam = 1e-4; cost, A, G, *_ = s.system(W, Ln, s.dt, c)
        for _ in range(it):
            step = -cho_solve(cho_factor(A + lam * np.diag(np.diag(A)), check_finite=False), G, check_finite=False); Wn = W + step[:s.n].reshape(W.shape); L2 = Ln + step[s.n:s.n + NB]; dn = s.dt.copy()
            for n, v in enumerate(s.fs): dn[v] = np.clip(dn[v] + step[s.n + NB + n], -s.bound[v], s.bound[v])
            cn = s.system(Wn, L2, dn, c, jac=False)
            if cn < cost:
                done = cost - cn < 1e-5 * cost and abs(step).max() < 1e-3; W, Ln, s.dt = Wn, L2, dn; lam = max(lam / 5, 1e-9); cost, A, G, *_ = s.system(W, Ln, s.dt, c)
                if done: break
            else:
                lam *= 8
                if lam > 1e6: break
        return W, Ln, cost

    def innovations(s, W, Ln, c=3.0):
        _, A, _, r, J, w, B = s.system(W, Ln, s.dt, c); Pc = np.linalg.inv(A); s.Pc = Pc; Q = Pc[:s.n, :s.n].reshape(s.nk, 16, 3, s.nk, 16, 3); Z = np.zeros(s.on.shape); Zp = None
        JV = s.clock_jac(W, s.dt, J) if s.fs else None; col = {v: s.n + NB + n for n, v in enumerate(s.fs)}      # a freed clock is an unknown too: its variance and its covariance with the body belong in the prediction

        def dist(p, js):
            k = np.nonzero(B[p])[0]; b = B[p, k]; m = len(js); H = np.zeros((2 * m, 2 * m)); C6 = np.einsum("k,kialjb,l->iajb", b, Q[np.ix_(k, js, range(3), k, js, range(3))], b)
            for x in range(m):
                for y in range(m): H[2 * x:2 * x + 2, 2 * y:2 * y + 2] = J[p, js[x]] @ C6[x, :, y, :] @ J[p, js[y]].T
            if s.S[p] in col:
                i = col[s.S[p]]; jv = JV[p, js]; g = np.einsum("xab,xb->xa", J[p, js], np.einsum("k,kja->ja", b, Pc[:s.n, i].reshape(s.nk, 16, 3)[k][:, js])).ravel(); q = jv.ravel(); H += np.outer(g, q) + np.outer(q, g) + Pc[i, i] * np.outer(q, q)
            wt = np.repeat(w[p, js], 2) / s.sig[p] ** 2; Mi = np.linalg.inv(np.eye(2 * m) - H * wt); rl = Mi @ r[p, js].ravel(); S = s.sig[p] ** 2 * np.eye(2 * m) + Mi @ H
            return float(np.sqrt(max(0, rl @ np.linalg.solve(S, rl)) / m))
        for p in range(len(Z)):
            for j in range(16): Z[p, j] = dist(p, [j])
        Zp = Z.copy()
        for p in range(len(Z)):
            for q in PAIRS:
                q = list(q)
                if min(Z[p, q]) > 2.5: Zp[p, q] = np.maximum(Z[p, q], dist(p, q))
        return Zp

    def run(s, at, Xa, rounds=14, verbose=""):
        g = s.g; Xi = np.array([[np.interp(g, at, Xa[:, j, k]) for k in range(3)] for j in range(16)]).transpose(2, 0, 1)
        W = np.linalg.lstsq(np.vstack([s.Bg, 0.02 * KNOT ** 2 * s.D2]), np.vstack([Xi.reshape(len(g), -1), np.zeros((len(g), 48))]), rcond=None)[0].reshape(s.nk, 16, 3)
        Ln = np.array([np.median(np.linalg.norm(Xa[:, a] - Xa[:, b], axis=1)) for a, b in zip(BA, BB)]); s.choose_lr(W); fs, s.fs = s.fs, []
        N0 = s.N; s.N = s.n + NB
        for c in ANNEAL:
            W, Ln, cost = s.solve(W, Ln, c, 15); s.choose_lr(W)
        s.fs, s.N = fs, N0
        for rnd in range(rounds):
            W, Ln, cost = s.solve(W, Ln, 3.0, 25); ch = s.choose_lr(W); Z = s.innovations(W, Ln); on = np.where(s.on, Z <= REJECT, Z <= READMIT)
            if rnd > 6: on &= s.on
            if ((on & s.ok) == s.on).all() and not ch: break
            s.on = on & s.ok
        W, Ln, cost = s.solve(W, Ln, 3.0, 25); s.Z = s.innovations(W, Ln); s.W, s.Ln, s.cost = W, Ln, cost
        if verbose: print(f"{verbose}: {len(s.P)} pictures, kept {s.on.sum() / s.ok.sum():.1%}, cost {cost:.0f}, {rnd + 1} rounds, dt ms {np.round(s.dt * 1000, 1)}", flush=True)
        return s

    def at(s, t, d=0): return np.einsum("pk,kja->pja", s.basis(np.atleast_1d(t), d), s.W)

    def sd(s, t):
        B = s.basis(np.atleast_1d(t)); out = np.zeros((len(B), 16)); Q = s.Pc[:s.n, :s.n].reshape(s.nk, 16, 3, s.nk, 16, 3)
        for j in range(16): out[:, j] = np.sqrt(np.einsum("pk,kala,pl->p", B, Q[:, j, :, :, j, :], B))
        return out


def errors(F, P, idx, shift=0.0, fixed=False):
    """Reprojection error of body F in pictures idx. fixed=True: left and right exactly as the model named them, decided before F is looked at.
    fixed=False: whichever way round fits F better, per picture and chain (optimistic for a picture F never saw). -> err/H (n,16), residual vectors/H, uv; nan where the joint is outside the picture"""
    q = [P[i] for i in idx]; cm = Cams(q); H = np.array([p["H"] for p in q]); uv, _ = cm.proj(F.at(np.array([p["t"] for p in q]) + shift)); U = np.array([p["K"] for p in q]); K0 = U.copy()
    for ch in CH:
        if fixed: break
        a, b = ((np.minimum(np.linalg.norm(uv[:, ch] - z[:, ch], axis=-1) / H[:, None], .3) * inside(z[:, ch])).sum(1) for z in (K0, K0[:, MIR])); m = b < a; U[np.ix_(m, ch)] = K0[np.ix_(m, MIR[ch])]
    r = (uv - U) / H[:, None, None]; r[~inside(U)] = np.nan; return np.linalg.norm(r, axis=-1), r, uv


# ------------------------------------------------------------------------------------------------ evaluation
SEG = {"head": .081, "trunk": .497, "upper_arm": .028, "forearm": .022, "thigh": .100, "shank": .0465, "foot": .0145}      # Winter's body-mass fractions
RA, RT, LA, LT = (I[n] for n in ("right_ankle", "right_toe", "left_ankle", "left_toe"))


def com(X):
    mid = lambda a, b: (X[:, I[a]] + X[:, I[b]]) / 2                                            # noqa: E731
    c = SEG["head"] * X[:, I["head"]] + SEG["trunk"] * (mid("left_shoulder", "right_shoulder") + mid("left_hip", "right_hip")) / 2
    for s in ("left", "right"):
        for n, a, b in (("upper_arm", "shoulder", "elbow"), ("forearm", "elbow", "wrist"), ("thigh", "hip", "knee"), ("shank", "knee", "ankle"), ("foot", "ankle", "toe")): c = c + SEG[n] * mid(f"{s}_{a}", f"{s}_{b}")
    return c


def free_fall(F):
    """In the air his centre of mass must fall at 9.81 m/s2; the fit is not told. -> (t0, t1, acceleration)"""
    t = np.arange(-.46, .461, .005); X = F.at(t); up = X[..., 2].min(1) > .25; i0 = int(np.argmin(abs(t)))
    if not up[i0]: return None
    a = b = i0
    while a > 0 and up[a - 1]: a -= 1
    while b < len(t) - 1 and up[b + 1]: b += 1
    if b - a < 20: return None
    return float(t[a]), float(t[b]), float(2 * np.polyfit(t[a:b + 1], com(X[a:b + 1])[:, 2], 2)[0])


def held_out(F, P, idx):
    """Shot not used in F, left/right fixed beforehand: error as it is, with the best single clock shift, and after taking off the median picture shift. best_*: left/right chosen after seeing the answer."""
    e, r, _ = errors(F, P, idx, fixed=True); eb = errors(F, P, idx)[0]; score = lambda q: float(np.nanmean(np.minimum(q, .3)))                # noqa: E731
    sh = np.arange(-60, 61, 4) / 1000; sc = [score(errors(F, P, idx, d, True)[0]) for d in sh]; b = float(sh[int(np.argmin(sc))]); et = errors(F, P, idx, b, True)[0]
    m = np.nanmedian(r, axis=(0, 1)); ec = np.linalg.norm(r - m, axis=-1); nr = [abs(P[i]["t"]) <= .1 for i in idx]
    return dict(e=e, eb=eb, median=float(np.nanmedian(e)), p90=float(np.nanpercentile(e, 90)), best_median=float(np.nanmedian(eb)), mean=score(e), shift_ms=b * 1000, t_median=float(np.nanmedian(et)), t_mean=score(et), const=(m * 100).round(1).tolist(), c_median=float(np.nanmedian(ec)), c_mean=score(ec),
                near=float(np.nanmedian(e[nr])) if any(nr) else None)


def mp(e): e = np.asarray(e); e = e[np.isfinite(e)]; return f"{np.median(e) * 100:.1f} ({np.percentile(e, 90) * 100:.1f})" if e.size else "-"


def job(a):
    """One fit in a worker process. leave: shot not used; early: (shot, seconds) = its times made wrong on purpose."""
    name, conf, leave, early, kw = a; configure(*conf); P, _ = load()
    if early: P = [dict(p, t=p["t"] - early[1]) if p["s"] == early[0] else p for p in P]
    u = [i for i, p in enumerate(P) if p["usable"] and p["s"] != leave]; G = Fit(P, u, **kw).run(*start(P, u), verbose=name); G.As = None; return G


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--cams", choices=list(CAMFILES), default="v2"); a.add_argument("--shots", choices=["five", "six"], default="five"); a.add_argument("--dest", default="fit"); a.add_argument("--jobs", type=int, default=7)
    a = a.parse_args(argv); conf = (a.cams, FIVE + ["tight"] if a.shots == "six" else FIVE, a.dest); configure(*conf); DEST.mkdir(exist_ok=True); P, notes = load(); use = [i for i, p in enumerate(P) if p["usable"]]; present = sorted({P[i]["s"] for i in use})
    print("cameras", a.cams, "| lens offset (m), worst mismatch (m):", check_offset() or "none")
    wide = [.06] * NS; J = {"main (clocks fixed)": (None, None, {}), "clocks free, +-1 frame": (None, None, dict(free=True)), "clocks free, +-60 ms": (None, None, dict(free=True, bound=wide)),
         "smooth x1/3 (stiffer)": (None, None, dict(smooth=1 / 3)), "smooth x3 (looser)": (None, None, dict(smooth=3)), "2D noise 5 %": (None, None, dict(sig=.05))}
    if "tight" in SHOTS: J["tight clock alone free, +-2 frames"] = (None, None, dict(free=("tight",), bound=[.08] * NS))
    vn = list(J)[1:]; early = {v: .02 if RATE[SHOTS[v]] == 1 else .0133 for v in present if SHOTS[v] != "live"}       # can the free clocks find a known error?
    for v, d in early.items(): J["early", v] = (None, (v, d), dict(free=True, bound=wide))
    for v in present: J["without", v] = (v, None, {}); J["without, free", v] = (v, None, dict(free=True))
    with multiprocessing.get_context("spawn").Pool(a.jobs) as pool: G = dict(zip(J, pool.map(job, [(str(k), conf, *q) for k, q in J.items()], chunksize=1)))
    F = G["main (clocks fixed)"]; V = {k: G[k] for k in vn}; CK = {v: (d, G["early", v].dt[v]) for v, d in early.items()}; LO, LF = {}, {}
    for v in present:
        h = [i for i in use if P[i]["s"] == v]; LF[v] = G["without", v]; LO[v] = held_out(LF[v], P, h); LO[v]["others_free"] = float(np.nanmedian(errors(G["without, free", v], P, h, fixed=True)[0]))
    N = numbers(P, notes, F, V, LO, LF); (DEST / "numbers.json").write_text(json.dumps(N, indent=1)); body_json(P, F, N); report(P, notes, use, F, V, LO, LF, CK, N); figures(P, F, LO, LF)
    if a.dest == "fit": viewer_data(P, F, LO, V)


def ball_gap(G):
    """Metres from the ball's centre at contact to the line right ankle - right toe."""
    b = np.array(json.loads((HERE / "speed.json").read_text())["adopted"]["point"]); Y = G.at(0.)[0]; d = Y[RT] - Y[RA]; return float(np.linalg.norm(b - Y[RA] - np.clip((b - Y[RA]) @ d / (d @ d), 0, 1) * d))


def eye_marks(P, F):
    mk = L.load(L.ROOT / "ronaldo/marks.json"); out = []
    for s, n in enumerate(SHOTS):
        q = next((p for p in P if n in mk and p["s"] == s and p["e"]["frame"] == mk[n]["frame"]), None)
        if q is None: continue
        u = Cams([q]).proj(F.at(q["t"]))[0][0]; out.append((n, q, {k: float(np.linalg.norm(v - mk[n][k])) for k, v in {"head": u[0], "hip": u[[8, 9]].mean(0), "kick_ankle": u[RA], "other_ankle": u[LA]}.items()}))
    return out


def numbers(P, notes, F, V, LO, LF):
    """What the summaries compare between runs."""
    pc = lambda x: round(float(x) * 100, 2); e = own(F); t = np.arange(-.43, -.3299, .02); w = np.arange(.33, .4001, .01); feet = [I[j] for j in ("left_ankle", "right_ankle", "left_toe", "right_toe")]   # noqa: E731
    q2 = lambda z: [pc(np.nanmedian(z)), pc(np.nanpercentile(z, 90))]                          # noqa: E731
    return dict(cameras=CAMS, shots=SHOTS, asked=notes["asked"], answered=notes["answered"], used=len(F.P), used_per_shot={SHOTS[s]: int((F.S == s).sum()) for s in LO},
        in_fit={SHOTS[s]: q2(e[F.S == s]) for s in LO}, rejected={SHOTS[s]: [int((F.ok & ~F.on)[F.S == s].sum()), int(F.ok[F.S == s].sum())] for s in LO},
        left_out={SHOTS[s]: dict(fixed=q2(q["e"]), best_of_both=q2(q["eb"]), feet_fixed=q2(q["e"][:, feet]), feet_best=q2(q["eb"][:, feet]), near_contact=None if q["near"] is None else pc(q["near"]), shift_ms=q["shift_ms"], picture_shift_pct=q["const"], others_free=pc(q["others_free"]), n=len(q["e"])) for s, q in LO.items()},
        clocks_ms={k: {SHOTS[i]: round(float(d) * 1000, 1) for i, d in enumerate(G.dt)} for k, G in V.items() if "clock" in k}, free_fall={"adopted": free_fall(F), **{k: free_fall(G) for k, G in V.items()}},
        ball_to_boot_cm=pc(ball_gap(F)), ball_to_boot_without_cm={SHOTS[s]: pc(ball_gap(G)) for s, G in LF.items()}, standing_toe_cm=pc(F.at(t)[:, RT, 2].mean()), standing_ankle_cm=pc(F.at(t)[:, RA, 2].mean()),
        wrist_height_cm_330_400ms={k: pc(F.at(w)[:, I[f"{k}_wrist"], 2].mean()) for k in ("left", "right")}, marks_median_pct=pc(np.median([v / q["H"] for _, q, d in eye_marks(P, F) for v in d.values()])))


VERDICT = """## Verdict (written after looking at sheet.jpg, 2026-12-21; printed only while this run's key numbers stay the same)

- It is clearly an overhead kick: left leg up first, then the scissor, right boot at the ball, back to the ground on the LEFT hand, with the right hand following about 0.1 s later. The skeleton lies on him in most tiles of the sheet.
- Trunk, head and hips are the solid part. The legs are weaker: knees, ankles and toes carry most of the large errors when a shot is left out. With left and right fixed beforehand, high wide's ankles and toes miss by 20 % of his height (typical), because the model often swaps his legs there; choosing the better way round afterwards hides that.
- Live after contact and behind before contact often have the wrong leg pose (he is hidden by a defender, or seen end-on and blurred). Those joints were rejected; the slow side view, with nothing rejected, holds the legs there. The body therefore leans heavily on one shot.
- The re-marked pitch level cameras halve that shot's left-out error, use 12 more of its pictures and remove its constant offset. The camera was the main cause of the misfit, not the clock.
- Timing: freed clocks move by less than 3 ms for high wide, behind and side slow, and by 5.6 ms for pitch level, although the same test recovers a deliberate error. So wrong timing is not what limits those four. Live is the reference clock and is not tested.
- Still wrong: the standing toe floats at about 9 cm, and the ball's centre is only 6 cm from the ankle-toe line at contact, closer than a boot allows (about 11-18 cm)."""
VERDICT_FOR = {"used": 209, "left out live": 4.11, "left out high_wide": 3.42, "left out behind": 3.86, "left out side_slow": 2.28, "left out pitch_level": 2.73, "ball": 6.05, "toe": 8.88, "clock high_wide": 1.8, "clock behind": -2.4, "clock side_slow": 0.6, "clock pitch_level": 5.6}


def verdict(N):
    """The words were written by hand about one run; they are printed only if that run's key numbers come out again."""
    if N["cameras"] != "v2" or N["shots"] != FIVE: return [f"Variant run: cameras '{N['cameras']}', {len(N['shots'])} shots. The verdict and the comparison are in ../fit/summary.md."]
    now = key_numbers(N); off = [k for k in set(now) | set(VERDICT_FOR) if abs(now.get(k, 1e9) - VERDICT_FOR.get(k, -1e9)) > .15]
    return VERDICT.split("\n") if not off else ["## Verdict", "", f"Withheld: the hand-written verdict described another run ({', '.join(sorted(off))} changed). Look at sheet.jpg and rewrite it."]


def key_numbers(N): return {"used": N["used"], **{f"left out {s}": q["fixed"][0] for s, q in N["left_out"].items()}, "ball": N["ball_to_boot_cm"], "toe": N["standing_toe_cm"], **{f"clock {s}": v for s, v in N["clocks_ms"]["clocks free, +-60 ms"].items() if s != "live"}}


def report(P, notes, use, F, V, LO, LF, CK, N):
    S = F.S; tp = F.t0; H = F.H; r = F.cam.proj(F.at(tp))[0] - F.U; r[~F.ok] = np.nan; res = np.linalg.norm(r, axis=-1); r = r / H[:, None, None]; e = own(F); bad = F.ok & ~F.on; ns = {5: "five", 6: "six"}[NS]
    tg = np.arange(-.46, .461, .005); X = F.at(tg); hip = X[:, [8, 9], 2].mean(1); vs = np.linalg.norm(F.at(tg, 1), axis=-1); sd = F.sd(tg)
    M = ["# Ronaldo's overhead kick: one body fitted to SAM 3D Body in " + ns + " shots", "", "Automatic chain. No joint was marked by hand for the fit, but one point per shot was placed by eye: his hip, which tells the tracker which player he is. No hand-made reference body exists, so everything here is self-consistency, "
         "physics, and 20 by-eye marks at contact. '%' = per cent of his standing height in that picture (1.87 m). Cells: median (p90). Written by tri_fit.py.", "", *verdict(N), "",
         f"Cameras: `{L.CAMS.relative_to(L.ROOT)}`" + "".join(f"; {s} has a lens offset of {o:.2f} m (applied picture by picture, agrees with its pivot to {d * 1000:.1f} mm)" for s, (o, d) in check_offset().items()) + ".", "",
         f"Pictures used in the fit: **{len(F.P)}** of {notes['answered']} answered (the others have a camera rated 'fail').", "",
         f"Answers read: {notes['answered']}; missing: {len(notes['missing'])}; unreadable: {len(notes['unreadable'])}; unusable answers: {len(notes['bad'])}; more than one person: {len(notes['people>1'])}; torso further than 35 % of his height from the outline: {len(notes['far'])}.", "",
         "## 1. Pictures and errors in the fit", "", "| shot | pictures answered | used (camera not 'fail') | of which weak | error of ALL joints, % | same, px | constant shift left (right, down) % | joints rejected | pictures with legs / arms relabelled |", "|---|---|---|---|---|---|---|---|---|"]
    for s in range(NS):
        m = S == s; n = sum(p["s"] == s for p in P)
        if m.any(): M.append(f"| {SHOTS[s]} | {n} | {m.sum()} | {sum(F.P[i]['verdict'] == 'weak' for i in np.nonzero(m)[0])} | {mp(e[m])} | {np.nanmedian(res[m]):.1f} ({np.nanpercentile(res[m], 90):.1f}) | {np.nanmedian(r[m], axis=(0, 1))[0] * 100:+.1f}, {np.nanmedian(r[m], axis=(0, 1))[1] * 100:+.1f} | {bad[m].sum()} of {F.ok[m].sum()} ({bad[m].sum() / F.ok[m].sum():.0%}) | {F.flip[m, 0].sum()} / {F.flip[m, 1].sum()} |")
    M += ["", "By joint group, % of height, rejected ones included:", "", "| shot | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for s in range(NS):
        if (S == s).any(): M.append(f"| {SHOTS[s]} | " + " | ".join(mp(e[S == s][:, [I[j] for j in g]]) for g in GROUPS.values()) + " |")
    M += ["", "## 2. Leave one shot out", "", "The body is fitted to the other shots, then compared with the model's 2D joints in the shot it never saw. Left and right are FIXED beforehand: exactly as the model named them. 'Best of both' takes, per picture, whichever way round fits better after seeing the answer; it is what earlier versions reported, and it is optimistic, most of all for the feet. "
          "The camera of the unseen shot is part of the error. 'Clock' = the best single time shift for that shot; 'median picture shift' = the error left after taking off the median offset in the picture (what a slightly wrong camera would look like). Mean = errors capped at 30 %.", "",
          "| shot left out | error, left/right fixed, % | optimistic: best of both, % | within 0.1 s of contact | mean, as is | mean, best clock shift | that shift, ms | mean, median picture shift taken off | that shift (right, down) % | median if the other clocks are freed |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s, q in LO.items(): M.append(f"| {SHOTS[s]} | {mp(q['e'])} | {mp(q['eb'])} | {q['near'] * 100 if q['near'] is not None else float('nan'):.1f} | {q['mean'] * 100:.1f} | {q['t_mean'] * 100:.1f} | {q['shift_ms']:+.0f} | {q['c_mean'] * 100:.1f} | {q['const'][0]:+.1f}, {q['const'][1]:+.1f} | {q['others_free'] * 100:.1f} |")
    M += ["", "By joint group, left/right fixed:", "", "| shot left out | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for s, q in LO.items(): M.append(f"| {SHOTS[s]} | " + " | ".join(mp(q["e"][:, [I[j] for j in g]]) for g in GROUPS.values()) + " |")
    M += ["", "The same, optimistic (best of both):", "", "| shot left out | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for s, q in LO.items(): M.append(f"| {SHOTS[s]} | " + " | ".join(mp(q["eb"][:, [I[j] for j in g]]) for g in GROUPS.values()) + " |")
    M += ["", "## 3. Freeing the clocks", "", "Shift added to each shot's real time (live is the reference and stays at 0).", "", "| fit | " + " | ".join(SHOTS) + " | error all joints, % | mean capped, % | rejected |", "|---|" + "---|" * (NS + 3)]
    row = lambda n, G: (lambda q: M.append(f"| {n} | " + " | ".join(f"{d * 1000:+.1f}" + ("*" if G.fs and abs(d) >= G.bound[i] * .999 else "") for i, d in enumerate(G.dt)) + f" | {mp(q)} | {np.nanmean(np.minimum(q, .3)) * 100:.2f} | {(G.ok & ~G.on).sum() / G.ok.sum():.1%} |"))(own(G))   # noqa: E731
    row("clocks fixed (this fit)", F)
    for n in V:
        if "clock" in n: row(n, V[n])
    M += ["", "Milliseconds; * = stopped by its limit (one frame = 40 ms real time for the shots at normal speed, 13.3 ms for the two slow replays)."]
    W6 = V["clocks free, +-60 ms"]; M += ["", "Formal sd of the free shifts, ms: " + ", ".join(f"{SHOTS[v]} {np.sqrt(W6.Pc[W6.n + NB + n, W6.n + NB + n]) * 1000:.1f}" for n, v in enumerate(W6.fs)) + ". Can this test see a clock error at all? live is the reference, so this section says nothing about live's own clock. One shot's times were made wrong on purpose and all clocks freed (limit 60 ms): " + "; ".join(f"{SHOTS[v]} put {d * 1000:.0f} ms early, correction found {g * 1000:+.1f} (without the sabotage {W6.dt[v] * 1000:+.1f})" for v, (d, g) in CK.items()) + "."]
    L_ = {f"{a}-{b}": l for (a, b, _), l in zip(BONES, F.Ln)}
    M += ["", "## 4. Bones, hips, flight", "", "Fitted lengths, cm (left / right are tied to about 1 cm, so their agreement is imposed; the lengths themselves have no outside prior):", "", "| bone | left | right | expected for 1.87 m |", "|---|---|---|---|"]
    for n, a, b, x in (("upper arm", "shoulder", "elbow", "28-33"), ("forearm", "elbow", "wrist", "25-29"), ("thigh", "hip", "knee", "42-47"), ("shank", "knee", "ankle", "42-47"), ("ankle to toe", "ankle", "toe", "18-22")): M.append(f"| {n} | {L_[f'left_{a}-left_{b}'] * 100:.1f} | {L_[f'right_{a}-right_{b}'] * 100:.1f} | {x} |")
    M += [f"| shoulder width / hip width | {L_['left_shoulder-right_shoulder'] * 100:.1f} | {L_['left_hip-right_hip'] * 100:.1f} | 33-40 / 15-20 |", "", "Expected ranges: joint-centre lengths from Drillis-Contini style proportions, widened; from memory, a sanity check only.", ""]
    Xk = F.at(F.g); ln = np.linalg.norm(Xk[:, BA] - Xk[:, BB], axis=-1); M.append(f"Largest departure of any limb bone from its shared length at any knot: {abs(ln - F.Ln)[:, SB < .01].max() * 100:.1f} cm.")
    i0 = int(np.argmin(abs(tg))); M += ["", f"Hip midpoint height: start {hip[0]:.2f} m, contact {hip[i0]:.2f} m, **max {hip.max():.2f} m at {tg[hip.argmax()] * 1000:+.0f} ms**, end {hip[-1]:.2f} m. Lowest joint anywhere: {X[..., 2].min() * 100:.0f} cm at {tg[X[..., 2].min(1).argmin()] * 1000:+.0f} ms (no ground constraint).", "",
          "| time, ms | " + " | ".join(f"{t:+d}" for t in range(-440, 461, 100)) + " |", "|---|" + "---|" * 10]
    ti = [int(np.argmin(abs(tg - t / 1000))) for t in range(-440, 461, 100)]
    for n, v in (("hip", hip), ("head", X[:, 0, 2]), ("right ankle", X[:, RA, 2]), ("left ankle", X[:, LA, 2])): M.append(f"| {n} height, m | " + " | ".join(f"{v[i]:.2f}" for i in ti) + " |")
    ff = {"adopted": free_fall(F), **{n: free_fall(G) for n, G in V.items()}}
    lw, rw = (F.at(np.arange(.30, .4601, .04))[:, I[f"{k}_wrist"], 2] * 100 for k in ("left", "right")); M += ["", "Standing toe (right, -430..-330 ms, should be about 2-4 cm up): " + f"**{N['standing_toe_cm']:.1f} cm**, its ankle {N['standing_ankle_cm']:.1f} cm.", "",
          f"Landing hand: mean wrist height over +330..+400 ms is **left {N['wrist_height_cm_330_400ms']['left']:.0f} cm, right {N['wrist_height_cm_330_400ms']['right']:.0f} cm**. Wrists at +300, +340, +380, +420, +460 ms: left {', '.join(f'{v:.0f}' for v in lw)}; right {', '.join(f'{v:.0f}' for v in rw)} cm."]
    M += ["", "Free fall, a check the fit is not told about: while every joint, hands included, is more than 25 cm up, the centre of mass should accelerate at -9.8 m/s2. " + "; ".join(f"{n}: {q[2]:.1f} over {q[0] * 1000:+.0f}..{q[1] * 1000:+.0f} ms" if q else f"{n}: no such window" for n, q in ff.items()) + "."]
    sp = json.loads((HERE / "speed.json").read_text())["adopted"]; b = np.array(sp["point"])
    M += ["", f"Ball at contact, from the ball's own flight (never used in the body fit): {np.round(b, 2).tolist()}. Distance from the ball's centre to the line right ankle - right toe at t = 0: **{ball_gap(F) * 100:.0f} cm** (about 11-18 cm if the boot touches the ball). Fits without one shot: " + ", ".join(f"{SHOTS[s]} {ball_gap(G) * 100:.0f}" for s, G in LF.items()) + " cm.",
          "", "## 5. Kicking foot", "", "| fit | peak ankle speed within 0.1 s of contact, m/s | peak toe speed | ankle at contact | toe at contact |", "|---|---|---|---|---|"]
    near = abs(tg) <= .1
    for n, G in [("adopted", F), *V.items(), *((f"without {SHOTS[s]}", G) for s, G in LF.items())]:
        v = np.linalg.norm(G.at(tg, 1), axis=-1); M.append(f"| {n} | {v[near, RA].max():.1f} @ {tg[near][v[near, RA].argmax()] * 1000:+.0f} ms | {v[near, RT].max():.1f} @ {tg[near][v[near, RT].argmax()] * 1000:+.0f} ms | {v[i0, RA]:.1f} | {v[i0, RT]:.1f} |")
    M += ["", "Which pictures near contact really hold the right foot (error of the model's 2D from the fit, %; R = rejected, so the picture does not place the foot):", "", "| picture | t, ms | camera | right knee | right ankle | right toe |", "|---|---|---|---|---|---|"]
    for i in sorted(np.nonzero(abs(tp) <= .085)[0], key=lambda i: (S[i], tp[i])):
        M.append(f"| {F.P[i]['e']['id']} | {tp[i] * 1000:+.0f} | {F.P[i]['verdict']} | " + " | ".join(f"{e[i, j] * 100:.1f}{'' if F.on[i, j] else ' R'}" for j in (I["right_knee"], RA, RT)) + " |")
    M += ["", "Shots with a kept right-foot observation (ankle / toe) in each 20 ms slot around contact, and the fit's own formal sd (too small: it does not know about camera errors):", "", "| slot centre, ms | ankle | toe | sd ankle, cm | sd toe, cm |", "|---|---|---|---|---|"]
    for c in np.arange(-.1, .101, .02):
        m = abs(tp - c) <= .0101; g = lambda j: ", ".join(SHOTS[s] for s in sorted(set(S[m & F.on[:, j]]))) or "none"; k = int(np.argmin(abs(tg - c))); M.append(f"| {c * 1000:+.0f} | {g(RA)} | {g(RT)} | {sd[k, RA] * 100:.1f} | {sd[k, RT] * 100:.1f} |")   # noqa: E731
    M += ["", "## 6. Against the by-eye marks at contact", "", "Not used in the fit, except that the hip mark seeded phase A's tracking (it chose the person, not the pose). Marks are good to 3-6 px (8 in side_slow). Pixels, and % of his height. The marked frames are up to 26 ms apart in real time.", "",
          "| shot, frame | t, ms | head | hip | kicking ankle | other ankle |", "|---|---|---|---|---|---|"]
    allm = []
    for n, q, d in eye_marks(P, F): allm += [v / q["H"] for v in d.values()]; M.append(f"| {n} {q['e']['frame']} | {q['t'] * 1000:+.0f} | " + " | ".join(f"{v:.0f} px, {v / q['H'] * 100:.1f} %" for v in d.values()) + " |")
    M += ["", f"All marks: median {np.median(allm) * 100:.1f} %, worst {max(allm) * 100:.1f} %.", "", "## 7. Rejected joints", ""]
    for s in range(NS):
        m = S == s
        if m.any(): M.append(f"- {SHOTS[s]}: " + (", ".join(f"{j} {bad[m, I[j]].sum()}" for j in C.OURS if bad[m, I[j]].any()) or "none"))
    if DEST.name == "fit": M += compared(N)
    (DEST / "summary.md").write_text("\n".join(M) + "\n"); print("wrote", DEST / "summary.md")


def compared(N):
    """The variants' numbers.json next to this run's."""
    rd = lambda d, f="numbers.json": json.loads((HERE / d / f).read_text()) if (HERE / d / f).exists() else None   # noqa: E731
    A, B, M = rd("fit_stored_cams"), rd("fit_six"), []; c = lambda q: f"{q[0]:.1f} ({q[1]:.1f})"                    # noqa: E731

    def table_(runs):
        ks = [n for n, _ in runs]; out = ["| | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]; line = lambda n, f: out.append(f"| {n} | " + " | ".join(f(q) for _, q in runs) + " |")   # noqa: E731
        line("pictures used / answered", lambda q: f"{q['used']} / {q['answered']}")
        for s in runs[-1][1]["shots"]:
            for t, k in (("", "fixed"), (", best of both (optimistic)", "best_of_both"), (", ankles and toes, left/right fixed", "feet_fixed")): line(f"{s} left out{t}, %", lambda q: c(q["left_out"][s][k]) if s in q["left_out"] else "-")
            line(f"{s} left out, within 0.1 s of contact, %", lambda q: f"{q['left_out'][s]['near_contact']:.1f}" if s in q["left_out"] else "-"); line(f"{s} joints rejected", lambda q: "{} of {}".format(*q["rejected"][s]) if s in q["rejected"] else "-")
        for s in runs[-1][1]["shots"][1:]: line(f"{s} free clock (+-60 ms), ms", lambda q: f"{q['clocks_ms']['clocks free, +-60 ms'][s]:+.1f}" if s in q["left_out"] else "-")
        line("ball centre to ankle-toe line at contact, cm", lambda q: f"{q['ball_to_boot_cm']:.1f}"); line("standing toe height, cm", lambda q: f"{q['standing_toe_cm']:.1f}"); line("free fall, m/s2", lambda q: f"{q['free_fall']['adopted'][2]:.1f}" if q["free_fall"]["adopted"] else "-"); line("by-eye marks at contact, median %", lambda q: f"{q['marks_median_pct']:.1f}")
        line("wrists +330..+400 ms, left / right, cm", lambda q: "{left:.0f} / {right:.0f}".format(**q["wrist_height_cm_330_400ms"])); return out
    if A: M += ["", "## 8. Stored cameras against the new ones", "", "Same code, same five shots; only pitch_level's cameras differ.", "", *table_([("stored (`fit_stored_cams/`)", A), ("**v2, lens offset (this fit)**", N)])]
    if B:
        x, y = (np.array(rd(d, "body.json")["xyz"]) for d in ("fit", "fit_six")); t = np.array(rd("fit", "body.json")["t"]); d = np.linalg.norm(x - y, axis=-1) * 100
        M += ["", "## 9. Adding the tight shot (variant)", "", *table_([("**five shots (this fit)**", N), ("six shots (`fit_six/`)", B)]), "", "How far the sixth shot moves the body, cm, median (largest):", "", "| time | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
        for n, m in (("before contact, -460..-120 ms", t < -.11), ("contact, -100..+100 ms", abs(t) <= .101), ("after, +120..+460 ms", t > .11)): M.append(f"| {n} | " + " | ".join(f"{np.median(q):.1f} ({q.max():.1f})" for g in GROUPS.values() for q in [d[m][:, [I[j] for j in g]]]) + " |")
        z = B["clocks_ms"].get("tight clock alone free, +-2 frames", {}).get("tight"); M += ["", f"Tight shot's own clock freed alone (+-2 frames = 80 ms): {z:+.1f} ms, that is contact at frame {1736 - z / 40:.2f}.", "", *DECISION.split("\n")]
    return M + ["", "## 10. Not yet redone", "", "`experiments/checks/accuracy/summary.md` still says that its own refit differs from the saved `body.json` by up to 0.6 cm. That was the body saved before the camera file was last rebuilt; `experiments/checks/accuracy/reproduce.py` and `report.py` need a re-run to say so. `v2/ronaldo.json` is a copy of `body.json`: run `python3 v2/import_ronaldo.py` after every change of this fit."]


DECISION = """**Chosen: five shots. The six-shot fit is kept as a variant.** The tight shot gives no clear gain:

- It looks at him from 1.6 degrees away from live, so it adds almost no new depth. Live's own left-out error improves a little (4.1 to 3.9 %), as expected from a near copy of its view; the others stay within 0.2 point, and behind's worst feet get worse (90th percentile 36 to 47 %).
- It does not help the kicking foot at contact: the foot is above the picture, or the model puts it on the wrong leg. From contact to +80 ms not one right ankle or toe from this shot is kept.
- The legs near contact move by 0.4 cm (right foot) and 1.7 cm (left foot) at the median. The two outside checks do not improve: standing toe 8.9 to 9.9 cm, ball to boot line 6.0 to 6.3 cm.
- Its own left-out error is the worst of the six (5.5 %, best clock shift +16 ms). Its cameras are all 'weak', and its contact frame was itself found by laying the earlier five-shot body on it, so this error is not fully independent."""


def own(G):
    """Errors of a fit in its own pictures, with its own clocks and left/right labels; nan for joints outside the picture."""
    uv, _ = G.cam.proj(G.at(G.t0 + G.dt[G.S])); e = np.linalg.norm(uv - G.U, axis=-1) / G.H[:, None]; e[~G.ok] = np.nan; return e


def table(P, F, t):
    """Body, formal sd, number of shots and median error at times t; count and error both from the joints the fit kept, with the fit's own labels."""
    e = own(F); X = F.at(t); n = np.zeros((len(t), 16), int); q = np.full((len(t), 16), np.nan)
    for i, c in enumerate(t):
        m = abs(F.t0 - c) <= .0201
        for j in range(16):
            k = m & F.on[:, j]; n[i, j] = len(set(F.S[k])); q[i, j] = np.median(e[k, j]) if k.any() else np.nan
    return X, F.sd(t), n, q


def body_json(P, F, N):
    t = np.round(np.arange(-.46, .461, KNOT), 3); X, sd, n, q = table(P, F, t)
    (DEST / "body.json").write_text(json.dumps({"units": "metres, frame of ronaldo/pitch.json and cameras.json (origin mid goal line, x into the pitch, y along the goal line, z up)", "time": "real seconds from ball contact", "joints": C.OURS, "cameras": str(L.CAMS.relative_to(L.ROOT)), "shots": SHOTS, "pictures": {"answered": N["answered"], "used": N["used"]},
        "note": "median_error_pct_height: kept joints only, within 20 ms; null = none kept. sd_m is the fit's own formal sd and leaves out camera and clock errors. n_shots = shots with a kept observation within 20 ms; below 2 the depth comes from neighbouring moments and bone lengths. side_slow has no pictures after +0.314 s.",
        "bone_lengths_m": {f"{a}-{b}": round(float(l), 4) for (a, b, _), l in zip(BONES, F.Ln)}, "t": t.tolist(), "xyz": X.round(4).tolist(), "sd_m": sd.round(4).tolist(), "n_shots": n.tolist(), "median_error_pct_height": [[None if np.isnan(v) else round(v * 100, 1) for v in r] for r in q]}))


def viewer_data(P, F, LO, V):
    import speed as SP
    t = np.round(np.arange(-.46, .4601, .01), 3); X, sd, n, q = table(P, F, t); v = np.linalg.norm(F.at(t, 1), axis=-1); a = json.loads((HERE / "speed.json").read_text())["adopted"]; p = np.array(a["point"])
    ball = [SP.fly(p, np.array(a["v_in"] if x < 0 else a["v_out"]), float(x), swerve=np.array(a["swerve_in"] if x < 0 else a["swerve_out"])).round(3).tolist() for x in t]
    lo = [float(np.nanmedian(z["e"])) * 100 for z in LO.values()]; pk = [np.linalg.norm(G.at(t[abs(t) <= .1], 1)[:, RA], axis=1).max() for G in (F, *V.values())]
    notes = [f"No shot confirms him closely: leave one shot out and the body misses it by {min(lo):.0f}-{max(lo):.0f} % of his height (typical joint; 1 % is about 2 cm). Camera errors and the model’s own mistakes both feed into that.",
             f"Kicking foot near contact: blurred, and in some pictures the model puts it in the wrong place. Peak ankle speed ranges over {min(pk):.0f}-{max(pk):.0f} m/s depending on the settings, so do not read it as a measurement.",
             "After +0.31 s the best shot (side slow motion) has ended: the landing rests on the smaller pictures.", "Pale joints: fewer than two shots saw them at that moment, so they are filled in from the moments around.", "Feet and hands are not tied to the ground or the ball. Pitch length (105 m) is assumed, not measured."]
    (HERE / "viewer").mkdir(exist_ok=True); d = {"t": t.tolist(), "joints": C.OURS, "xyz": X.round(4).tolist(), "n": n.tolist(), "ankle_speed": v[:, RA].round(2).tolist(), "toe_speed": v[:, RT].round(2).tolist(), "hip": X[:, [8, 9], 2].mean(1).round(3).tolist(), "ball": ball, "notes": notes,
         "cams": {s: L.load(L.CAMS)["views"][s]["model"]["position"] for s in SHOTS}}
    (HERE / "viewer/data.js").write_text("// written by ronaldo/auto/tri_fit.py\nwindow.SEQ = " + json.dumps(d, separators=(",", ":")) + ";\n")
    import runpy; runpy.run_path(str(HERE / "viewer/build.py"))


def figures(P, F, LO, LF):
    import cv2, matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    N = 300; rows = []
    for t in (-.40, -.24, -.12, -.04, 0., .06, .16, .30):
        tiles = []
        for s in range(NS):
            c = [i for i in range(len(F.P)) if F.S[i] == s]; tile = np.zeros((N, N, 3), np.uint8)
            if c:
                i = min(c, key=lambda i: abs(F.t0[i] - t)); p = F.P[i]; e = p["e"]
                if abs(p["t"] - t) < .045:
                    tile = cv2.resize(cv2.imread(str(root(e["shot"]) / "crops" / f"{e['id']}.jpg")), (N, N), interpolation=cv2.INTER_CUBIC); sc = N / (e["crop"][2] - e["crop"][0]); px = lambda q: tuple(int(round(z)) for z in (np.asarray(q) - e["crop"][:2]) * sc)   # noqa: E731
                    u = F.cam.proj(F.at(F.t0))[0][i]
                    for a, b in SKEL: cv2.line(tile, px(u[I[a]]), px(u[I[b]]), (60, 60, 255) if a in ("right_hip", "right_knee", "right_ankle") and b.startswith("right") else (245, 140, 43), 2, cv2.LINE_AA)
                    for j in range(16):
                        if not F.ok[i, j]: continue
                        cv2.circle(tile, px(F.U[i, j]), 3, (60, 230, 60), 1, cv2.LINE_AA)
                        if not F.on[i, j]: cv2.drawMarker(tile, px(F.U[i, j]), (0, 220, 255), cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
                    L.label(tile, f"{SHOTS[s]} {p['t'] * 1000:+.0f} ms {'' if p['verdict'] == 'good' else p['verdict']}")
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    im = np.vstack(rows + [np.zeros((26, N * NS, 3), np.uint8)]); L.label(im, "lines = fitted body (red = right, kicking leg), green rings = the model's 2D joints, yellow cross = rejected", im.shape[0] - 8); cv2.imwrite(str(DEST / "sheet.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    t = np.arange(-.46, .461, .005); X = F.at(t); v = np.linalg.norm(F.at(t, 1), axis=-1); col = ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#e34948", "#7a5c2e"]; e = own(F); fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    a = ax[0, 0]
    for s, G in LF.items(): a.plot(t, G.at(t)[:, [8, 9], 2].mean(1), color="#b9b9b4", lw=1, label="fits without one shot" if s == min(LF) else None)
    a.plot(t, X[:, [8, 9], 2].mean(1), color="#2a78d6", lw=2.2, label="hip midpoint"); a.set_title("Hip height, m"); a.set_ylim(0); a.legend(frameon=False)
    a = ax[0, 1]
    for s, G in LF.items(): a.plot(t, np.linalg.norm(G.at(t, 1)[:, RA], axis=-1), color="#b9b9b4", lw=1, label="ankle, fits without one shot" if s == min(LF) else None)
    a.plot(t, v[:, RA], color="#2a78d6", lw=2.2, label="right ankle"); a.plot(t, v[:, RT], color="#eb6834", lw=2.2, label="right toe"); a.set_title("Kicking foot speed, m/s (not a measurement near contact)"); a.set_ylim(0); a.legend(frameon=False)
    for a, src, ttl in ((ax[1, 0], None, "Error in the fit, % of his height (median joint per picture)"), (ax[1, 1], LO, "Error in a shot the fit never saw (left/right fixed), % of his height")):
        for s in sorted(set(F.S)): q = e[F.S == s] if src is None else src[s]["e"]; a.plot(F.t0[F.S == s], np.nanmedian(q, axis=1) * 100, "-o", ms=3, lw=1.4, color=col[s], label=SHOTS[s])
        a.set_title(ttl); a.set_ylim(0, 25); a.legend(frameon=False, ncol=3)
    for a in ax.ravel(): a.axvline(0, color="k", lw=.6, alpha=.5); a.grid(alpha=.2); a.set_xlabel("real seconds from ball contact"); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(DEST / "curves.jpg", dpi=90); plt.close(fig)


if __name__ == "__main__":
    main()
