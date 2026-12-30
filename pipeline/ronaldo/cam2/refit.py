"""What the new cameras do to the five-shot body fit. Calls pipeline/ronaldo/auto/tri_fit.py through its own command line (--cams stored|v2, --dest); nothing in pipeline/ronaldo/auto is written.
    refit.py full       the whole evaluation twice, with ../cameras.json and with cameras_v2.json  -> fit_stored/, fit/ (summary.md, numbers.json, body.json)
    refit.py compare    pitch level only: each camera model judged by a body that never saw that shot, then used in the full fit and compared in 3D  -> fit/compare.json
    refit.py table      the table of summary.md section 3, from the files above"""
import json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "ronaldo/auto"))
import tri_fit as TF  # noqa: E402
L = TF.L; RUNS = {"stored": HERE / "fit_stored", "v2": HERE / "fit"}; SHOT = "pitch_level"


def cams_from(p): return {s: {int(e["frame"]): e for e in L.load(p)["views"][s]["frames"].values()} for s in TF.FIVE}


def cameras(name):
    """stored, v2 (as written by build.py), or v2 with pitch_level fitted without / with the lens offset, every picture then rated as in v2."""
    if name in TF.CAMFILES: return cams_from(TF.CAMFILES[name])
    new = cams_from(TF.CAMFILES["v2"]); r = next(r for r in L.load(HERE / "work/pitch_final.json")["runs"] if r["model"] == name and r["left_out"] is None)
    return dict(new, pitch_level={int(k): dict(frame=int(k), camera=c, verdict=new[SHOT][int(k)]["verdict"]) for k, c in r["cams"].items()})


def pictures(name): TF.configure("v2", TF.FIVE, "fit"); c = cameras(name); L.cameras = lambda: c; return TF.load()[0]


def one(a):
    what, name = a; P = pictures(name); s = TF.SHOTS.index(SHOT)
    if what == "body": u = [i for i, p in enumerate(P) if p["usable"]]; F = TF.Fit(P, u).run(*TF.start(P, u)); t = np.arange(-.46, .4601, .02); return what, name, dict(xyz=F.at(t).tolist(), speed=np.linalg.norm(F.at(np.arange(-.1, .101, .005), 1)[:, [TF.RA, TF.RT]], axis=-1).max(0).tolist())
    u = [i for i, p in enumerate(P) if p["usable"] and p["s"] != s]; F = TF.Fit(P, u).run(*TF.start(P, u)); out = {}
    for v in ("stored", "v2", "fixed", "lever"):
        Q = pictures(v); S0 = cameras("stored")[SHOT]
        for tag, h in (("pictures v2 allows", [i for i, p in enumerate(Q) if p["s"] == s and (p["usable"] or v == "stored")]), ("pictures the stored verdicts allow", [i for i, p in enumerate(Q) if p["s"] == s and S0[p["e"]["frame"]]["verdict"] != "fail"])):
            q = TF.held_out(F, Q, h); out.setdefault(v, {})[tag] = dict(n=len(h), median=q["median"] * 100, p90=q["p90"] * 100, shift=q["const"], best_clock_ms=q["shift_ms"])
    return what, name, out


def table():
    N = {k: json.loads((d / "numbers.json").read_text()) for k, d in RUNS.items()}; c = lambda q: f"{q[0]:.1f} ({q[1]:.1f})"                      # noqa: E731
    print("| shot | left out, before | after | best of both, before | after | rejected before | after |\n|---|---|---|---|---|---|---|")
    for s in TF.FIVE: a, b = (N[k]["left_out"][s] for k in RUNS); r = [N[k]["rejected"][s] for k in RUNS]; print(f"| {s} | {c(a['fixed'])} | {c(b['fixed'])} | {c(a['best_of_both'])} | {c(b['best_of_both'])} | {r[0][0]} of {r[0][1]} | {r[1][0]} of {r[1][1]} |")
    for k, n in N.items(): print(k, "used", n["used"], "clocks", n["clocks_ms"]["clocks free, +-60 ms"], "pitch shift", n["left_out"][SHOT]["picture_shift_pct"], "ball", n["ball_to_boot_cm"], "marks", n["marks_median_pct"], "toe", n["standing_toe_cm"])
    R = json.loads((HERE / "fit/compare.json").read_text())
    for v, q in R["judged"].items(): print(v, q)
    print(R["body"])


if __name__ == "__main__":
    if sys.argv[1] == "full":
        for k, d in RUNS.items(): TF.main(["--cams", k, "--dest", str(d)])
    elif sys.argv[1] == "compare":
        with get_context("spawn").Pool(5) as p: R = p.map(one, [("judge", "v2"), *(("body", v) for v in ("stored", "v2", "fixed", "lever"))], chunksize=1)
        X = {n: np.array(q["xyz"]) for w, n, q in R if w == "body"}; V = {n: q["speed"] for w, n, q in R if w == "body"}; body = {"peak ankle, toe speed m/s": {k: np.round(v, 2).tolist() for k, v in V.items()}}
        for a, b in (("fixed", "lever"), ("stored", "v2")): d = np.linalg.norm(X[a] - X[b], axis=-1) * 100; f = d[:, [TF.RA, TF.RT]]; body[f"{a} against {b}, cm"] = {"all joints": [round(float(np.median(d)), 2), round(float(np.percentile(d, 90)), 2), round(float(d.max()), 2)], "kicking ankle and toe": [round(float(np.median(f)), 2), round(float(np.percentile(f, 90)), 2), round(float(f.max()), 2)]}
        RUNS["v2"].mkdir(exist_ok=True); (HERE / "fit/compare.json").write_text(json.dumps(dict(judged=next(q for w, _, q in R if w == "judge"), body=body, columns="median, 90th percentile, largest"), indent=1)); print(body)
    else: table()
