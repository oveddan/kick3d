"""AFTER THE FACT, not in frozen.json: the frozen scores again with right and left exchanged in pictures where the person's own neighbouring marks show a
naming slip. The mark files are not changed. Writes posthoc.json.   uv run -q --with numpy python handmarks/score/posthoc.py"""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; HM = HERE.parent; ROOT = HM.parent
P = json.loads((HERE / "predictions.json").read_text())["pictures"]; FEET = ["right_ankle", "right_toe", "left_ankle", "left_toe"]
opp = lambda n: ("left" if n[0] == "r" else "right") + n[n.index("_"):]
def rows(ex, k, j):
    out = []
    for i, p in P.items():
        M = json.loads((HM / "marks" / f"{i}.json").read_text())["blind"]["marks"]
        for n in FEET:
            m = M[opp(n) if i in ex else n]
            if n.endswith(j) and m["status"] == "placed" and n in p["methods"][k]: e = float(np.hypot(m["x"] - p["methods"][k][n][0], m["y"] - p["methods"][k][n][1])); out.append((i, p["view"], n, e, 100 * e / p["H_px"], e * p["cm_per_px"]))
    return out
def boot(R, fn):
    rng = np.random.default_rng(20261222); by = {}
    for r in R: by.setdefault(r[1], {}).setdefault(r[0], []).append(r)
    A = [list(v.values()) for v in by.values()]; return [round(float(x), 1) for x in np.percentile([fn([r for a in A for q in rng.integers(len(a), size=len(a)) for r in a[q]]) for _ in range(4000)], [5, 95])]
def summ(R):
    o = dict(n=len(R))
    for c, u in ((3, "px"), (4, "pct"), (5, "cm")):
        for nm, q in (("median", 50), ("p90", 90)): o[f"{u}_{nm}"] = round(float(np.percentile([r[c] for r in R], q)), 1); o[f"{u}_{nm}_ci"] = boot(R, lambda S: np.percentile([r[c] for r in S], q))
    o["gross"] = sum(r[4] > 10 for r in R); return o
TWO = ("live_-012", "side_-014"); res = dict(note=__doc__, exchanged=TWO, doubtful="side_+026 (legs crossed and blurred)")
for lab, ex in (("two_exchanged", TWO), ("three_exchanged", TWO + ("side_+026",))):
    res[lab] = {}
    for k, j in (("fit", "ankle"), ("v1", "ankle"), ("sam2d", "ankle"), ("rf_best", "ankle"), ("fit", "toe"), ("fit_pushed", "toe"), ("v1", "toe"), ("v1_pushed", "toe"), ("sam2d", "toe"), ("sam2d_pushed", "toe")):
        R = rows(ex, k, j); d = res[lab][f"{k}/{j}"] = {"all": summ(R), **{v: summ([r for r in R if r[1] == v]) for v in ("live", "side", "front")}}; d["gross_list"] = [(r[0], r[2], round(r[4])) for r in R if r[4] > 10]
        a = d["all"]; print(lab, k, j, a, {v: (d[v]["pct_median"], d[v]["pct_p90"], d[v]["gross"]) for v in ("live", "side", "front")}, d["gross_list"] if k[:3] == "fit" else "")
    for a, b, j in (("v1", "fit", "ankle"), ("v1_pushed", "fit_pushed", "toe"), ("sam2d", "fit", "ankle"), ("sam2d_pushed", "fit_pushed", "toe"), ("rf_best", "fit", "ankle"), ("fit_pushed", "fit", "toe")):
        A, B = rows(ex, a, j), rows(ex, b, j); base = {(y[0], y[2]): y[4] for y in B}; D = [(x[0], x[1], x[4] - base[x[0], x[2]]) for x in A if (x[0], x[2]) in base]; res[lab][f"{a} minus {b}/{j}"] = q = dict(median_pct=round(float(np.median([d[2] for d in D])), 2), ci=boot(D, lambda S: np.median([d[2] for d in S])), better=sum(d[2] < 0 for d in D), n=len(D)); print(lab, a, "-", b, j, q)
# older by-eye AI marks against the person, same exchange
KN = {"kick_ank": "right_ankle", "kick_toe": "right_toe", "trail_ank": "left_ankle", "trail_toe": "left_toe"}; AI = {}
for f in ("foot_dense", "trail_dense", "legs_late_dense"):
    for m in json.loads((ROOT / f"marks/bicycle/{f}.json").read_text())["marks"]:
        if m["joint"] in KN: AI.setdefault((m["view"], m["offset"], KN[m["joint"]]), m["xy"])
j3 = json.loads((ROOT / "marks/bicycle/joints_v3.json").read_text())
for v in ("live", "side", "front"):
    for a, n in KN.items():
        if a in j3[v]: AI.setdefault((v, 0, n), j3[v][a]["xy"])
for i, p in P.items(): p["methods"]["ai"] = {n: AI[p["view"], p["offset"], n] for n in FEET if (p["view"], p["offset"], n) in AI}
res["ai_marks_two_exchanged"] = {j: summ(rows(TWO, "ai", j)) for j in ("ankle", "toe")}; print("ai", res["ai_marks_two_exchanged"])
# the same distance between the two bodies in the same pictures: what the model-vs-model test would have said
D = {j: [100 * np.hypot(*np.subtract(p["methods"][k][n], p["methods"][w][n])) / p["H_px"] for p in P.values() for n in FEET if n.endswith(j)] for j, k, w in (("ankle", "fit", "v1"), ("toe", "fit_pushed", "v1_pushed"))}
res["fit_against_v1_pct"] = {j: [round(float(np.percentile(d, q)), 1) for q in (50, 90)] for j, d in D.items()}; print(res["fit_against_v1_pct"])
for i in ("side_-006", "front_-006", "live_+000", "front_+000", "side_-002", "side_+002", "front_+008"): print(i, {k: {r[2]: (round(r[3]), round(r[4]), round(r[5])) for j in ("ankle", "toe") for r in rows(TWO, k, j) if r[0] == i} for k in ("fit_pushed", "v1_pushed", "sam2d_pushed")})
(HERE / "posthoc.json").write_text(json.dumps(res, indent=1))
