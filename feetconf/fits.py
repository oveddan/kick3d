"""The two multi-view fits with one noise size per foot observation, and their comparison. fits.py -> cache/fits.pkl (all bodies and measures). tri_fit.py, fit_kick.py and feetlib.py are used unchanged; the lines that
assume one noise per picture are replaced in memory (and the run stops if those lines have changed)."""
import inspect, itertools, json, multiprocessing as mp, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from study import table, marked, extend, cols, Sigma, SETS, CA, EXT
from features import Q, C, FK, ROOT, stamp
TF, I = Q.TF, Q.I; SHOTS = Q.SHOTS; FT = [I["left_ankle"], I["left_toe"], I["right_ankle"], I["right_toe"]]; SJ = [("left", "ankle"), ("left", "toe"), ("right", "ankle"), ("right", "toe")]
MIRF = [2, 3, 0, 1]; FLOOR, CEIL = .01, .4; OTHER = {"ronaldo": "pulisic", "pulisic": "ronaldo"}; REST = Q.REST; RA, RT, LA, LT = TF.RA, TF.RT, TF.LA, TF.LT
CONF = {"c: jerk": "jerk", "c: jerk+outside_own": "jerk+outside_own", "c: jerk+shank_foreshort": "jerk+shank_foreshort", "c: speed": "speed", "c: limb_odd": "limb_odd", "c: constant": "constant", "c: jerk_step": "jerk_step"}
TOE_EXT = {"c: jerk, toe marks taken as big toe": 0., "c: jerk, toe extended 30 %": .3}; PICK = "c: picked on training clip"       # does the 15 % matter? does choosing the features without the test clip matter?
MORE = ["flat 1", "flat 1.5", "flat 2", "c: jerk, one per shot", PICK, *TOE_EXT]


def saved():
    """fits.pkl, or a stop if its inputs or code have changed since."""
    z = pickle.loads((CA / "fits.pkl").read_bytes()); assert z.get("stamp") == stamp("errors", "study", "fits"), "fits.py must be run again"; return z


def study():
    z = json.loads((CA / "study.json").read_text()); assert z["stamp"] == stamp("errors", "study"), "study.py must be run again"; return z


# ------------------------------------------------------------------------------------------------ sigma per foot observation, fraction of his height, by picture id
def sigmas(R, name):
    """{clip: {id: (4,) left ankle, left toe, right ankle, right toe AS NAMED BY THE FIT'S INPUT}}. Ronaldo: names of the model; Pulisic: names after the stored left/right decision."""
    M = marked(R); out = {}
    for c in OTHER:
        rows = [r for r in R if r["clip"] == c]; nm = "side" if c == "ronaldo" else "fed"
        if name in CONF: s = Sigma(cols(CONF[name])).fit([r for r in M if r["clip"] == OTHER[c]])(rows)
        elif name == PICK: s = Sigma(["is_toe", *study()["picked_on_one_clip"][OTHER[c]]["picked"]]).fit([r for r in M if r["clip"] == OTHER[c]])(rows)
        elif name in TOE_EXT: tr = [r for r in M if r["clip"] == OTHER[c]]; s = Sigma(["is_toe", "jerk"]).fit([dict(r, e=z / r["H"]) for r, z in zip(tr, extend(tr, TOE_EXT[name]))])(rows)
        elif name == "c: jerk, one per shot":                                                # does the picture-to-picture part matter, or only the shot's level?
            s = Sigma(["is_toe", "jerk"]).fit([r for r in M if r["clip"] == OTHER[c]])(rows); g = np.array([r["shot"] + r["joint"] for r in rows]); s = np.array([np.median(s[g == q]) for q in g])
        elif name.startswith("flat"): s = np.full(len(rows), float(name.split()[1]) / 100)
        elif name == "oracle":
            s = np.empty(len(rows))
            for k, r in enumerate(rows):
                if "e" in r: s[k] = r["e"] / 2 ** .5; continue
                q = sorted((abs(z["t"] - r["t"]), z["e"]) for z in M if z["clip"] == c == "ronaldo" and z["shot"] == r["shot"] and z["fed"] == r["fed"] and z["joint"] == r["joint"] and abs(z["t"] - r["t"]) < .06)[:2]
                s[k] = np.mean([z[1] for z in q]) / 2 ** .5 if q else TF.SIG_FRAC * (3 ** .5 if r["shot"] in ("side_slow", "pitch_level") else 1)
        d = out[c] = {}
        for r, z in zip(rows, s): d.setdefault(r["id"], np.empty(4))[SJ.index((r[nm], r["joint"]))] = np.clip(z, FLOOR, CEIL)
    return out


# ------------------------------------------------------------------------------------------------ Ronaldo
class RFit(Q.Fit):
    def __init__(s, P, use, opt=None, **kw):
        o = dict(opt or {}); sg = o.pop("sigma", None); s.fsig = None; super().__init__(P, use, o, **kw)
        if sg is not None: s.fsig = np.array([sg[p["e"]["id"]] * p["H"] * (2 if p["verdict"] == "weak" else 1) for p in s.P]); s.put()

    def put(s): s.sj[:, FT] = np.where(s.flip[:, :1] == 1, s.fsig[:, MIRF], s.fsig)            # the noise travels with the observation when the fit renames the legs

    def relabel(s):
        super().relabel()
        if s.fsig is not None: s.put()


def rfit(opt=None, without=(), only=None):
    P = Q.loaded(); ss = [s for s in range(5) if SHOTS[s] not in without and (only is None or SHOTS[s] in only)]; u = [i for i, p in enumerate(P) if p["usable"] and p["s"] in ss]; F = RFit(P, u, opt).run(*TF.start(P, u)); F.As = None; return F


# ------------------------------------------------------------------------------------------------ Pulisic
def _p(name, subs):
    src = inspect.getsource(getattr(FK.Fit, name)); src = "\n".join(q[4:] for q in src.split("\n"))
    for a, b in subs: assert a in src, (name, a); src = src.replace(a, b)
    ns = {}; exec(src, FK.__dict__, ns); return ns[name]


class PFit(FK.Fit):
    system = _p("system", [("s.sig[..., None]", "s.sj")]); innovations = _p("innovations", [("np.repeat(w[t, v, js], 2) / s.sig[t, v] ** 2", "np.repeat(w[t, v, js] / s.sj[t, v, js] ** 2, 2)"), ("s.sig[t, v] ** 2 * np.eye(len(wt))", "np.diag(np.repeat(s.sj[t, v, js] ** 2, 2))")])
    def __init__(s, D, *a, **k):
        super().__init__(D, *a, **k); s.sj = np.repeat(s.sig[..., None], 16, 2)
        if D.get("fsig") is not None: s.sj[:, :, FT] = D["fsig"] * D["H"][..., None]


def _pf():
    src = inspect.getsource(FK.fit); a = "Z <= REJECT, Z <= READMIT)"; assert a in src; src = src.replace(a, a + ' | D.get("protect", False)'); a = "if rnd > 12: on &= s.on"; assert a in src
    ns = dict(FK.__dict__, Fit=PFit); exec(src, ns); return ns["fit"]


pfit_ = _pf(); _D = []


def pfit(sg=None, protect=False, drop=None):
    if not _D: _D.append(FK.load())
    D = dict(_D[0]); use = None
    if sg is not None: D["fsig"] = np.array([[sg[D["ents"][v, o]["id"]] for v in FK.VIEWS] for o in D["offs"]])
    if protect: m = np.zeros((len(D["offs"]), 3, 16), bool); m[:, :, FT] = D["fsig"] <= D["fsig"].min(1, keepdims=True) + 1e-9; D["protect"] = m           # the most confident view of a foot is never voted out
    if drop: use = np.isfinite(D["U"]).all(-1); use[np.ix_(range(len(use)), [FK.VIEWS.index(drop)], FT)] = False
    return D, pfit_(D, use=use)


# ------------------------------------------------------------------------------------------------ jobs
TG = np.arange(-.44, .3001, .02)


def job(a):
    clip, name, kind, arg, sg = a; r = {}
    if clip == "ronaldo":
        import fit_feet
        o = fit_feet.options() if name == "recipe #32" else {} if sg is None else dict(sigma=sg)
        if kind == "drop": o = dict(o, drop=[arg])
        F = rfit(o, without=[arg] if kind == "without" else (), only=arg if kind == "pair" else None); r = dict(X=F.at(TG), sd=F.sd(TG), lo=max(F.t0[F.S == s].min() for s in set(F.S)), hi=min(F.t0[F.S == s].max() for s in set(F.S)))
        if kind == "full":
            r.update(score=Q.score(F), physics=Q.physics(F), marks={s: Q.vs_marks(F, s) for s in ("side_slow", "pitch_level")}, flips=F.flip[:, 0].tolist()); f = [p["e"]["id"] for p in F.P]; r["on"] = {i: F.on[k][FT].tolist() for k, i in enumerate(f)}
            r["proj"] = {p["e"]["id"]: TF.Cams([p]).proj(F.at(p["t"]))[0][0] for p in F.P if p["e"]["shot"] == "side_slow"}
        if kind == "without": r["loso"] = Q.loso(F, arg); r["marks"] = Q.vs_marks(F, arg) if arg in ("side_slow", "pitch_level") else None
    else:
        D, F = pfit(sg, protect=kind == "protect", drop=arg if kind == "drop" else None); s = F["fit"]; Pc = F["P"]; n = len(D["offs"]); o = np.arange(n * 48).reshape(n, 16, 3); uv, _ = s.proj(F["X"])
        r = dict(X=F["X"], on=F["on"], Z=F["Z"], uv=uv, U=D["U"], H=D["H"], offs=D["offs"], sj=s.sj, cov=np.array([[Pc[np.ix_(o[t, j], o[t, j])] for j in range(16)] for t in range(n)]), cams=D["cams"], L=F["L"])
    return (clip, name, kind, arg), r


def main():
    R = table(); marked(R); names = sys.argv[1:] or [*CONF, *MORE, "oracle"]; S = {n: sigmas(R, n) for n in names}; pairs = list(itertools.combinations(SHOTS, 2)); J = []
    for n in ([] if sys.argv[1:] else ["default", "recipe #32"]) + names:
        sg = S[n]["ronaldo"] if n in S else None; J += [("ronaldo", n, "full", None, sg), ("ronaldo", n, "drop", "side_slow", sg)]
        if n in ("default", "recipe #32", "flat 1.5", "c: jerk", "c: jerk+outside_own", "oracle", "flat 1", PICK): J += [("ronaldo", n, "pair", p, sg) for p in pairs] + [("ronaldo", n, "without", s, sg) for s in SHOTS]
        if n != "recipe #32": sg = S[n]["pulisic"] if n in S else None; J += [("pulisic", n, "full", None, sg), ("pulisic", n, "drop", "side", sg)] + ([("pulisic", n, "protect", None, sg)] if sg is not None else [])
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex: out = dict(ex.map(job, J))
    if sys.argv[1:]: z = saved(); out = {**z["R"], **out}; S = {**z["S"], **S}      # named variants are added to the earlier run
    (CA / "fits.pkl").write_bytes(pickle.dumps(dict(stamp=stamp("errors", "study", "fits"), R=out, S=S))); print(len(out), "fits")


if __name__ == "__main__": main()
