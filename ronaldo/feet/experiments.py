"""One change at a time (and combinations given by name), each with its five leave-one-shot-out fits. experiments.py [name ...] ; results in cache/<name>.json. Marks are only used to score.

Leave-one-shot-out weights and the 'slow shots only' body used by a variant are rebuilt without the left-out shot, so the test shot never helps to choose its own treatment.
Without side_slow or without pitch_level only one slow shot is left, which is not enough for a body: the 'legs from the slow-shot body' variants have no such folds.
Everything stored carries a fingerprint of its inputs (feetlib.stamp)."""
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import feetlib as Q
C = Q.HERE / "cache"; C.mkdir(exist_ok=True); FAR = ["live", "high_wide", "behind"]; SLOW = ["side_slow", "pitch_level"]
sm = lambda js, k: {j: 1 / k for j in js}                                                      # noqa: E731  prior sd divided by k = 'loosened x k'
V = {"baseline": {}, "a: smoothness x0.3, feet": dict(smooth=sm(Q.FOOT, .3)), "a: smoothness x0.1, feet": dict(smooth=sm(Q.FOOT, .1)), "a: smoothness x0.3, all": dict(smooth=sm(range(16), .3)), "a: smoothness x0.1, all": dict(smooth=sm(range(16), .1)),
     "b: shank+foot bones soft (2 cm)": dict(bone=.02), "b: shank+foot bones free": dict(bone=1.), "c: feet from slow shots only": dict(drop=FAR), "d: no feet from live": dict(drop=["live"]), "d: no feet from high_wide": dict(drop=["high_wide"]), "d: no feet from behind": dict(drop=["behind"]),
     "e: robust scale of feet x0.5": dict(cfeet=.5), "e: robust scale x0.33, reject at 2.5": dict(cfeet=.33, reject=2.5), "f: legs' left/right from slow-shot body": dict(legs="slow"), "g: foot weights from left-out errors": dict(mult="feet"), "g: all weights from left-out errors": dict(mult="all"),
     "h: slow shots' feet at full weight (no sqrt3)": dict(slow=1 / 3 ** .5), "h: slow shots' feet, 2D noise 1.5 %": dict(slow=1 / 2 / 3 ** .5), "h: slow shots' feet, 2D noise 1 %": dict(slow=1 / 3 / 3 ** .5),
     "h: 2D noise 1.5 %, feet in all shots": dict(allfeet=1 / 2 / 3 ** .5)}
V.update({"g+h: left-out weights, slow feet no sqrt3": dict(mult="feet", slow=1 / 3 ** .5), "g+h: left-out weights, slow feet 1.5 %": dict(mult="feet", slow=1 / 2 / 3 ** .5), "g+h: left-out weights, slow feet 1 %": dict(mult="feet", slow=1 / 3 / 3 ** .5),
          "c+h: slow shots only, 1.5 %": dict(drop=FAR, slow=1 / 2 / 3 ** .5), "a+h: smoothness x0.3 feet, slow feet 1.5 %": dict(smooth=sm(Q.FOOT, .3), slow=1 / 2 / 3 ** .5), "a+g+h: smoothness x0.3 feet, left-out weights, slow feet 1.5 %": dict(smooth=sm(Q.FOOT, .3), mult="feet", slow=1 / 2 / 3 ** .5),
          "b+h: soft bones, slow feet 1.5 %": dict(bone=.02, slow=1 / 2 / 3 ** .5)})
V.update({"e+h: robust x0.33, reject 2.5, slow feet 1.5 %": dict(cfeet=.33, reject=2.5, slow=1 / 2 / 3 ** .5), "f+h: legs' left/right from slow-shot body, slow feet 1 %": dict(legs="slow", slow=1 / 3 / 3 ** .5),
          "c+h: slow shots only, 1 %": dict(drop=FAR, slow=1 / 3 / 3 ** .5), "d+h: no feet from live, slow feet 1 %": dict(drop=["live"], slow=1 / 3 / 3 ** .5)})
NOISE = 1.1774 * Q.TF.SIG_FRAC * 100                                                          # median length of a 2D error with the assumed 3 % per axis


def group_err(j):
    """Median error (% of height) per joint group of shot v against the default body fitted without v (and without the shots in `without`), best of both left/right as in the fit."""
    v, without = j; F = Q.fit(without=[v, *without]); P = Q.loaded(); idx = [i for i, p in enumerate(P) if p["usable"] and p["s"] == Q.SHOTS.index(v)]; e = Q.TF.errors(F, P, idx)[0] * 100
    return j, {g: float(np.nanmedian(e[:, ii])) for g, ii in Q.GRP.items()}


def tables(ex):
    """Weights and slow-shot bodies for the full set and for every left-out shot; no marks involved."""
    f = C / "tables.pkl"
    try: return Q.stored(f)
    except (FileNotFoundError, RuntimeError): pass
    jobs = [(v, w) for v in Q.SHOTS for w in [()] + [(u,) for u in Q.SHOTS if u != v]]; E = dict(ex.map(group_err, jobs)); T = {"err": E, "legs": {}}
    T["legs"][()] = ex.submit(body, dict(only=SLOW)).result(); T["legs"].update({(v,): T["legs"][()] for v in FAR})      # leaving out a real-time shot leaves the slow-shot body as it is
    Q.save(f, T); return T


def body(kw): return Q.fit(**kw).W


def resolve(o, T, without=()):
    """Turn a variant's description into options for feetlib.Fit when the shots `without` are not used."""
    o = dict(o); m = {v: np.ones(16) for v in Q.SHOTS}; ft = np.isin(np.arange(16), Q.FOOT)
    if "mult" in o:
        for v in Q.SHOTS:
            if v in without: continue
            for g, ii in Q.GRP.items():
                if o["mult"] == "all" or "ankle" in g: m[v][ii] = max(1., T["err"][v, tuple(without)][g] / NOISE)
    if "slow" in o:
        for v in SLOW: m[v] = np.where(ft, m[v] * o["slow"], m[v])
    if "allfeet" in o:
        for v in Q.SHOTS: m[v] = np.where(ft, m[v] * (o["allfeet"] if v in SLOW else o["allfeet"] * 3 ** .5), m[v])
    if o.get("legs") == "slow": o["legs"] = T["legs"][tuple(without)]
    for k in ("slow", "allfeet"): o.pop(k, None)
    o["mult"] = m; return o


def one(a):
    name, o, T, v = a
    if v in SLOW and o.get("legs") == "slow": return name, v, None
    F = Q.fit(resolve(o, T, (v,) if v else ()), without=[v] if v else [])
    if v: return name, v, Q.loso(F, v)
    P = Q.loaded(); t = np.arange(-.44, .3, .02); return name, None, dict(score=Q.score(F), physics=Q.physics(F), xyz=F.at(t), sd=F.sd(t), marks={s: Q.vs_marks(F, s) for s in SLOW}, W=F.W, pull=pull(F))


def pull(F):
    """Fitted feet against the model's own feet in side_slow, median % of height, all 62 pictures."""
    e = Q.TF.own(F)[F.S == Q.SHOTS.index("side_slow")] * 100 if "side_slow" in Q.SHOTS else None; return dict(toe=round(float(np.nanmedian(e[:, [Q.TF.RT, Q.TF.LT]])), 2), ankle=round(float(np.nanmedian(e[:, [Q.TF.RA, Q.TF.LA]])), 2))


def collect(name, main, lo):
    q = lambda e: [round(float(np.nanmedian(e)), 2), round(float(np.nanpercentile(e, 90)), 2)]                                           # noqa: E731
    lo = {v: e for v, e in lo.items() if e is not None}; al = np.concatenate(list(lo.values())); fr = np.concatenate([lo[v] for v in FAR]); r = dict(name=name, score=main["score"], physics=main["physics"], pull=main["pull"], loso=dict(all=q(al), rest=q(al[:, Q.REST]), feet=q(al[:, Q.FOOT]), mean_capped_all=round(float(np.nanmean(np.minimum(al, 30))), 2), mean_capped_feet=round(float(np.nanmean(np.minimum(al[:, Q.FOOT], 30))), 2),
        folds=len(lo), real_time_folds=dict(all=q(fr), rest=q(fr[:, Q.REST]), feet=q(fr[:, Q.FOOT])), per_shot={v: dict(all=q(e), feet=q(e[:, Q.FOOT])) for v, e in lo.items()}))
    return r


def file(n): return C / (n.replace("/", "_").replace(" ", "_") + ".pkl")


def main(names):
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex:
        T = tables(ex); jobs = [(n, V[n], T, v) for n in names for v in (None, *Q.SHOTS)]; R = {}
        for n, v, r in ex.map(one, jobs): R[n, v] = r
    for n in names:
        r = collect(n, R[n, None], {v: R[n, v] for v in Q.SHOTS}); Q.save(file(n), (r, R[n, None])); show(r)


def show(r):
    s, p, l = r["score"], r["physics"], r["loso"]
    print(f"{r['name'][:58]:58s} toe {s['tuning toe'][0]:5.1f} {s['held_out toe'][0]:5.1f} (mean {s['tuning toe'][3]:4.1f} {s['held_out toe'][3]:4.1f}) 92-97 {s['tuning toe 2692-2697']:4.1f} {s['held_out toe 2692-2697']:4.1f} ank {s['tuning ankle'][0]:4.1f} {s['held_out ankle'][0]:4.1f} | PL toe {s['second_view toe'][0]:4.1f}/{s['second_view toe'][3]:4.1f} ank {s['second_view ankle'][0]:4.1f}/{s['second_view ankle'][3]:4.1f} | loso all {l['all']} mean {l['mean_capped_all']} rest {l['rest']} feet {l['feet']} {l['mean_capped_feet']} | stand {p['standing_toe_cm']} ball {p['ball_boot_cm']} v {p['peak_ankle']}/{p['peak_toe']} sd {p['sd_toe_cm']} bones {list(p['bones_cm'].values())}", flush=True)


if __name__ == "__main__": main(sys.argv[1:] or list(V))
