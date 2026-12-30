"""pipeline/ronaldo/auto/tri_fit.py with switches for the feet; tri_fit.py itself is not changed. Shared by fit_feet.py and experiments.py. No network. Marks are read only in vs_marks()."""
import hashlib, inspect, json, os, pickle, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_k, "2")
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "ronaldo/auto")); import tri_fit as TF  # noqa: E402
TF.configure("v2", TF.FIVE, "fit")
I, SHOTS = TF.I, TF.FIVE
FOOT = [I[n] for n in ("left_ankle", "right_ankle", "left_toe", "right_toe")]; REST = [j for j in range(16) if j not in FOOT]
LOWER = [i for i, b in enumerate(TF.BONES) if b[1].endswith(("ankle", "toe"))]                  # shank and foot bones
SB0 = TF.SB.copy(); R0, A0 = TF.REJECT, TF.READMIT
GRP = {g: [I[n] for n in v] for g, v in TF.GROUPS.items()}
JN = ("right_toe", "right_ankle", "left_toe", "left_ankle")


def _patched(name, subs):
    """A method of TF.Fit with one noise size per picture AND joint (s.sj) instead of one per picture. Stops if tri_fit.py no longer has the lines."""
    src = inspect.getsource(getattr(TF.Fit, name)); src = "\n".join(q[4:] for q in src.split("\n"))
    for a, b in subs: assert a in src, (name, a); src = src.replace(a, b)
    ns = {}; exec(src, TF.__dict__, ns); return ns[name]


class Fit(TF.Fit):
    """opt: smooth {joint: factor on the acceleration sd}; bone: sd (m) of shank and foot bones; drop: shots whose feet are ignored; cfeet: factor on the robust scale of the feet;
    reject: rejection threshold of the feet; mult: {shot: (16,) factor on the 2D noise}; legs: body whose left/right decides the legs of every picture before the fit."""
    system = _patched("system", [("s.sig[:, None]", "s.sj")])
    innovations_ = _patched("innovations", [("np.repeat(w[p, js], 2) / s.sig[p] ** 2", "np.repeat(w[p, js] / s.sj[p, js] ** 2, 2)"), ("s.sig[p] ** 2 * np.eye(2 * m)", "np.diag(np.repeat(s.sj[p, js] ** 2, 2))")])

    def __init__(s, P, use, opt=None, **kw):
        s.opt = o = opt or {}; s.legs = None; TF.SB = SB0.copy(); TF.REJECT, TF.READMIT = R0, A0
        if "bone" in o: TF.SB[LOWER] = o["bone"]
        if "reject" in o: TF.REJECT = np.full(16, R0); TF.REJECT[FOOT] = o["reject"]; TF.READMIT = TF.REJECT - .5
        super().__init__(P, use, **kw); s.sj = np.repeat(s.sig[:, None], 16, 1); s.cs = np.ones(16); s.cs[FOOT] = o.get("cfeet", 1.)
        for v, m in (o.get("mult") or {}).items(): s.sj[s.S == SHOTS.index(v)] *= np.asarray(m)
        if "smooth" in o:
            for j, f in o["smooth"].items(): s.sa[int(j)] *= f
            A = np.zeros((s.nk, 16, 3, s.nk, 16, 3)); Q = s.D2.T @ s.D2 * s.sw
            for j in range(16):
                for k in range(3): A[:, j, k, :, j, k] = Q / s.sa[j] ** 2
            s.As = A.reshape(s.n, s.n)
        if o.get("legs") is not None:
            X = np.einsum("pk,kja->pja", s.basis(s.t0), o["legs"]); uv, _ = s.cam.proj(X); ch = TF.CH[0]
            a, b = ((np.minimum(np.linalg.norm(uv[:, ch] - q[:, ch], axis=-1) / s.H[:, None], .3) * TF.inside(q[:, ch])).sum(1) for q in (s.K0, s.K0[:, TF.MIR])); s.legs = (b < a).astype(int)

    def relabel(s):
        super().relabel()
        for v in s.opt.get("drop", ()): s.ok[np.ix_(s.S == SHOTS.index(v), FOOT)] = False
        s.on = s.on & s.ok

    def choose_lr(s, W):
        old = s.flip[:, 0].copy(); ch = super().choose_lr(W)
        if s.legs is None: return ch
        ch -= (s.flip[:, 0] != old).sum(); ch += (s.legs != old).sum(); s.flip[:, 0] = s.legs; s.relabel(); return ch

    def solve(s, W, Ln, c, it=40): return super().solve(W, Ln, c * s.cs, it)
    def innovations(s, W, Ln, c=3.0): return s.innovations_(W, Ln, c * s.cs)


def stamp(*more):
    """Fingerprint of everything a stored result depends on: the fit's code, the cameras, the model's answers, the marks and this folder's own code."""
    A, S3 = ROOT / "ronaldo/auto", ROOT.parent / "experiments/body/baseline/sam3d"; h = hashlib.sha1()
    fs = [A / "tri_fit.py", A / "lib.py", A / "index.json", TF.L.CAMS, *(S3 / f"{n}.py" for n in ("common", "compare", "triangulate_n", "fit_kick")), HERE / "marks_side.json", *(HERE / f"{n}.py" for n in ("feetlib", "fit_feet", "experiments")), *sorted((A / "raw").glob("*.json")), *more]
    for f in fs: h.update(Path(f).name.encode()); h.update(Path(f).read_bytes())
    return h.hexdigest()[:16]


def save(f, x, *more): Path(f).write_bytes(pickle.dumps(dict(stamp=stamp(*more), data=x)))


def stored(f, *more):
    """A stored result, or a stop if anything it was made from has changed since."""
    z = pickle.loads(Path(f).read_bytes())
    if not isinstance(z, dict) or z.get("stamp") != stamp(*more): raise RuntimeError(f"{Path(f).name} was made from other inputs or code; run its script again")
    return z["data"]


_L = []
def loaded():
    if not _L: _L.append(TF.load()[0])
    return _L[0]


def fit(opt=None, without=(), only=None, name=""):
    P = loaded(); ss = [s for s in range(5) if SHOTS[s] not in without and (only is None or SHOTS[s] in only)]; u = [i for i, p in enumerate(P) if p["usable"] and p["s"] in ss]
    F = Fit(P, u, opt).run(*TF.start(P, u), verbose=name); F.As = None; F.Bones_sd = TF.SB.copy(); return F


# ------------------------------------------------------------------------------------------------ measures
def marks(): return json.loads((HERE / "marks_side.json").read_text())


def vs_marks(F, shot="side_slow", raw=False):
    """-> list of dict frame, t, half, joint, err px, H, soft; for toes also err_ext (toe pushed out by 15 % of the foot: the mark is the tip of the boot, the joint is the big toe inside it) and short (how far the point lies short of the mark along the foot, in foot lengths). raw: the model's own 2D (left/right as it named them) instead of the body F."""
    P = loaded(); mk = marks()[shot]; out = []
    for p in P:
        if SHOTS[p["s"]] != shot or str(p["e"]["frame"]) not in mk: continue
        m = mk[str(p["e"]["frame"])]; uv = p["K"] if raw else TF.Cams([p]).proj(F.at(p["t"]))[0][0]
        for n, u in m["marks"].items():
            d = uv[I[n]] - u; a = uv[I[n]] - uv[I[n.replace("toe", "ankle")]]; q = dict(err_ext=float(np.hypot(*(d + .15 * a))), short=float(-(d @ a) / (a @ a))) if "toe" in n else {}
            out.append(dict(frame=p["e"]["frame"], t=p["t"], half=m["half"], joint=n, err=float(np.hypot(*d)), d=d.tolist(), H=p["H"], soft=n in m["soft"], **q))
    return out


def score(F, raw=False):
    """Median (p90) px and median % of height against the marks: toe / ankle, per half; the second view in pitch_level."""
    r = {}
    for shot, halves in (("side_slow", ("tuning", "held_out")), ("pitch_level", ("second_view",))):
        E = vs_marks(F, shot, raw)
        for h in halves:
            for part in ("toe", "ankle", "right_toe", "left_toe", "right_ankle", "left_ankle"):
                e = [(q["err"], q["err"] / q["H"] * 100) for q in E if q["half"] == h and part in q["joint"]]; a = np.array(e); r[f"{h} {part}"] = [round(float(np.median(a[:, 0])), 1), round(float(np.percentile(a[:, 0], 90)), 1), round(float(np.median(a[:, 1])), 1), round(float(np.mean(a[:, 0])), 1), len(a)]
            a = [q["err"] for q in E if q["half"] == h and 2692 <= q["frame"] <= 2697 and "toe" in q["joint"]]
            if a: r[f"{h} toe 2692-2697"] = round(float(np.mean(a)), 1)
    return r


def loso(F, v):
    """F was fitted without shot v: error there, left/right as the model named them, % of height. -> (n,16)"""
    P = loaded(); return TF.errors(F, P, [i for i, p in enumerate(P) if p["usable"] and p["s"] == SHOTS.index(v)], fixed=True)[0] * 100


def physics(F):
    t = np.arange(-.43, -.3299, .02); tg = np.arange(-.1, .101, .005); v = np.linalg.norm(F.at(tg, 1), axis=-1); b = {f"{a}-{c}": round(float(l) * 100, 1) for (a, c, _), l in zip(TF.BONES, F.Ln) if c.endswith(("ankle", "toe"))}
    ts = np.arange(-.44, .3, .02); X = F.at(ts); L_ = {f"{a}-{c}": np.linalg.norm(X[:, I[a]] - X[:, I[c]], axis=1) * 100 for a, c, _ in TF.BONES if c.endswith(("ankle", "toe"))}; sd = F.sd(ts) * 100
    return dict(standing_toe_cm=round(float(F.at(t)[:, TF.RT, 2].mean()) * 100, 1), ball_boot_cm=round(TF.ball_gap(F) * 100, 1), peak_ankle=round(float(v[:, TF.RA].max()), 1), peak_toe=round(float(v[:, TF.RT].max()), 1), bones_cm=b,
                bone_range_cm={k: [round(float(q.min()), 1), round(float(q.max()), 1)] for k, q in L_.items()}, sd_toe_cm=round(float(np.median(sd[:, [TF.RT, TF.LT]])), 1), sd_ankle_cm=round(float(np.median(sd[:, [TF.RA, TF.LA]])), 1),
                kept_feet={SHOTS[s]: [int(F.on[F.S == s][:, FOOT].sum()), int((F.S == s).sum() * 4)] for s in sorted(set(F.S))})
