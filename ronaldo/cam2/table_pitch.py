"""Print the pitch-level comparison from work/pitch_final.json."""
import json
from solve2 import *  # noqa: F401,F403
from flow2 import ROOT
D = json.loads((HERE / "work/pitch_final.json").read_text()); F = {int(k): v for k, v in D["features"].items()}
old = {e["frame"]: UJ(e["camera"]) for e in json.loads((ROOT / "ronaldo/cameras.json").read_text())["views"]["pitch_level"]["frames"].values() if e["camera"]}
fl = lambda v: f"{np.median(v):.2f}/{np.percentile(v, 90):.2f}" if len(v) else "-"   # noqa: E731
BODY = [k for k in range(3123, 3196)]


def smooth(C):
    ks = [k for k in BODY if k in C and k - 1 in C and k + 1 in C]; f = lambda c: np.array([np.degrees(np.arctan2(c.rotation[2, 1], c.rotation[2, 0])), np.degrees(np.arcsin(c.rotation[2, 2])), 100 * np.log(c.focal)])   # noqa: E731
    return np.sqrt(np.median([(f(C[k - 1]) - 2 * f(C[k]) + f(C[k + 1])) ** 2 for k in ks], 0)).round(4).tolist()


if __name__ == "__main__":
    for nm, fr in (("body frames 3123-3195", BODY), ("all 3111-3211", range(3111, 3212))):
        print("##", nm); names = sorted({n for f in F.values() for n in f}); E = {n: [rms(old[k], n, np.array(F[k][n])) for k in fr if k in old and n in F[k]] for n in names}
        print("stored cameras on the new paint:", fl(sum(E.values(), [])), {n: fl(v) for n, v in E.items()})
        for m in ("fixed", "lever", "fixed+relief", "lever+relief"):
            a = next(r for r in D["runs"] if r["model"] == m and r["left_out"] is None); u = {n: [a["err"][str(k)][n] for k in fr if str(k) in a["err"] and n in a["err"][str(k)]] for n in names}; h = {r["left_out"]: [r["err"][str(k)][r["left_out"]] for k in fr if str(k) in r["err"] and r["left_out"] in r["err"][str(k)]] for r in D["runs"] if r["model"] == m and r["left_out"]}
            print(f"{m}: pivot {np.round(a['pivot'], 3)} kd {a['kd']:.4f} offset {a['lever']:.3f}\n   used {fl(sum(u.values(), []))}  LEFT OUT {fl(sum(h.values(), []))}  2nd diff pan/tilt deg, focal %: {smooth({int(k): UJ(c) for k, c in a['cams'].items()})}\n   used", {n: fl(v) for n, v in u.items()}, "\n   left out", {n: fl(v) for n, v in h.items()}, "\n   offsets when leaving one out", {r["left_out"]: round(r["lever"], 2) for r in D["runs"] if r["model"] == m})
