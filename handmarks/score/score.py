"""Score the stored methods against the human foot marks, by the rules in frozen.json. Writes results.json, points.csv and figs/.
    uv run -q --with numpy --with matplotlib --with opencv-python-headless python handmarks/score/score.py"""
import csv, hashlib, json, sys
from pathlib import Path
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; HM = HERE.parent; ROOT = HM.parent
Z = json.loads((HERE / "frozen.json").read_text())
for g in ("marks", "methods"):
    for p, h in Z[g].items(): assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h, p + " changed since the freeze"
P = json.loads((HERE / "predictions.json").read_text())["pictures"]; FR = {f["id"]: f for f in json.loads((HM / "frames.json").read_text())["frames"]}
MK = {i: json.loads((HM / "marks" / f"{i}.json").read_text()) for i in P}; FEET = ["right_ankle", "right_toe", "left_ankle", "left_toe"]; VIEWS = ["live", "side", "front"]
METH = ["fit", "fit_pushed", "v1", "v1_pushed", "sam2d", "sam2d_pushed", "rf_best", "rf_upright", "rf_turned"]
def backed(o, side): return (-10 <= o <= 6 if side == "right" else -21 <= o <= -4) or 21 <= o <= 30 or o == 0
rows, cant = [], []
for i, p in P.items():
    for n in FEET:
        m = MK[i]["blind"]["marks"][n]; side, j = n.split("_"); b = dict(id=i, view=p["view"], offset=p["offset"], side=side, joint=j)
        if m["status"] != "placed": cant.append(dict(b, status=m["status"], methods={k: p["methods"][k].get(n) for k in METH})); continue
        xy = np.array([m["x"], m["y"]])
        for k in METH:
            if j == "toe" and k.startswith("rf"): continue
            q = p["methods"][k].get(n)
            e = None if q is None else float(np.linalg.norm(np.array(q) - xy)); rows.append(dict(b, method=k, px=e, pct=e and 100 * e / p["H_px"], cm=e and e * p["cm_per_px"], backed=backed(p["offset"], side)))
def boot(R, fn, seed=20261222, B=4000):
    """90% interval of fn(list of rows): whole pictures resampled inside each angle."""
    rng = np.random.default_rng(seed); by = {}
    for r in R: by.setdefault(r["view"], {}).setdefault(r["id"], []).append(r)
    A = [list(v.values()) for v in by.values()]; out = [fn([r for a in A for k in rng.integers(len(a), size=len(a)) for r in a[k]]) for _ in range(B)]
    return [round(float(x), 2) for x in np.percentile(out, [5, 95])]
def summ(R):
    ok = [r for r in R if r["px"] is not None]; out = dict(n=len(ok), missed=len(R) - len(ok), pictures=len({r["id"] for r in ok}))
    if not ok: return out
    for u in ("px", "pct", "cm"):
        for nm, q in (("median", 50), ("p90", 90)): out[f"{u}_{nm}"] = round(float(np.percentile([r[u] for r in ok], q)), 2); out[f"{u}_{nm}_ci"] = boot(ok, lambda S: np.percentile([r[u] for r in S], q))
    out["gross"] = sum(r["pct"] > 10 for r in ok); out["gross_share"] = round(out["gross"] / len(ok), 3); out["gross_ci"] = boot(ok, lambda S: np.mean([r["pct"] > 10 for r in S])); return out
sel = lambda **k: [r for r in rows if all(r[a] == b for a, b in k.items())]; res = dict(main={}, foot={}, time={}, paired={}, v1_split={}, swaps={}, cant_tell=cant)
for k in METH:
    for j in ("ankle", "toe"):
        if not sel(method=k, joint=j): continue
        res["main"][f"{k}/{j}"] = {"all": summ(sel(method=k, joint=j)), **{v: summ(sel(method=k, joint=j, view=v)) for v in VIEWS}}
        for s in ("right", "left"): res["foot"][f"{k}/{j}/{s}"] = summ(sel(method=k, joint=j, side=s))
        for nm, f in (("near", lambda r: abs(r["offset"]) <= 6), ("rest", lambda r: abs(r["offset"]) > 6)): res["time"][f"{k}/{j}/{nm}"] = summ([r for r in sel(method=k, joint=j) if f(r)])
        if k.startswith("v1"):
            for b in (True, False): res["v1_split"][f"{k}/{j}/{'on by-eye marks' if b else 'other'}"] = summ(sel(method=k, joint=j, backed=b))
key = lambda r: (r["id"], r["side"])
for a, b, j in [("v1", "fit", "ankle"), ("sam2d", "fit", "ankle"), ("rf_best", "fit", "ankle"), ("rf_upright", "fit", "ankle"), ("rf_turned", "rf_upright", "ankle"), ("rf_best", "sam2d", "ankle"), ("v1", "fit", "toe"), ("v1_pushed", "fit_pushed", "toe"), ("sam2d_pushed", "fit_pushed", "toe"), ("fit_pushed", "fit", "toe")]:
    base = {key(r): r for r in sel(method=b, joint=j) if r["px"] is not None}; R = [dict(r, d=r["pct"] - base[key(r)]["pct"]) for r in sel(method=a, joint=j) if r["px"] is not None and key(r) in base]
    res["paired"][f"{a} minus {b}/{j}"] = dict(n=len(R), median_pct=round(float(np.median([r["d"] for r in R])), 2), ci=boot(R, lambda S: np.median([r["d"] for r in S])), a_better=sum(r["d"] < 0 for r in R))
mark = lambda i, n: np.array([MK[i]["blind"]["marks"][n]["x"], MK[i]["blind"]["marks"][n]["y"]]) if MK[i]["blind"]["marks"][n]["status"] == "placed" else None
opp = lambda n: n.replace("right", "LEFT").replace("left", "right").replace("LEFT", "left")
for k in ("fit_pushed", "v1_pushed", "sam2d_pushed", "rf_best"):
    hit = []
    for i, p in P.items():
        M = p["methods"][k]; N = [n for n in FEET if n in M and mark(i, n) is not None]
        if {n[:4] for n in N} != {"righ", "left"}: continue
        if sum(np.linalg.norm(np.array(M[opp(n)]) - mark(i, n)) for n in N) < .7 * sum(np.linalg.norm(np.array(M[n]) - mark(i, n)) for n in N): hit.append(i)
    res["swaps"][k] = hit
res["renamed_by_pipeline"] = [i for i, p in P.items() if p["legs_renamed_by_pipeline"]]
# description only: which push fits, and the signed error along the foot
from_push = {}
for k in ("fit", "v1", "sam2d"):
    D = []
    for i, p in P.items():
        for s in ("right", "left"):
            m = mark(i, f"{s}_toe")
            if m is not None: a, t = (np.array(p["methods"][k][f"{s}_{j}"]) for j in ("ankle", "toe")); D.append((m - a, t - a, p["H_px"]))
    from_push[k] = {f"{q}%": round(float(np.median([100 * np.linalg.norm(m - (1 + q / 100) * f) / h for m, f, h in D])), 2) for q in (0, 5, 10, 15, 20, 30, 40, 50)}
res["toe_push_description"] = from_push
fl = [(np.linalg.norm(mark(i, f"{s}_toe") - mark(i, f"{s}_ankle")) * p["cm_per_px"], np.linalg.norm(np.subtract(p["methods"]["fit"][f"{s}_toe"], p["methods"]["fit"][f"{s}_ankle"])) * p["cm_per_px"]) for i, p in P.items() for s in ("right", "left") if mark(i, f"{s}_toe") is not None and mark(i, f"{s}_ankle") is not None]
res["seen_foot_length_cm"] = dict(n=len(fl), human=round(float(np.median([a for a, _ in fl])), 1), fit=round(float(np.median([b for _, b in fl])), 1))
# mean offset per angle: a steady shift would be a definition or camera difference
res["bias_px"] = {f"{k}/{j}/{v}": [round(float(x), 1) for x in np.mean([np.array(p["methods"][k][f"{s}_{j}"]) - mark(i, f"{s}_{j}") for i, p in P.items() if p["view"] == v for s in ("right", "left") if mark(i, f"{s}_{j}") is not None], 0)] for k, j in (("fit", "ankle"), ("fit_pushed", "toe"), ("sam2d", "ankle"), ("sam2d_pushed", "toe")) for v in VIEWS}
# older by-eye AI marks against the human
KN = {"kick_ank": "right_ankle", "kick_toe": "right_toe", "trail_ank": "left_ankle", "trail_toe": "left_toe"}; AI = {}
for f in ("foot_dense", "trail_dense", "legs_late_dense"):
    for m in json.loads((ROOT / f"marks/bicycle/{f}.json").read_text())["marks"]:
        if m["joint"] in KN: AI.setdefault((m["view"], m["offset"], KN[m["joint"]]), m["xy"])
jv = json.loads((ROOT / "marks/bicycle/joints_v3.json").read_text())
for v in VIEWS:
    for a, n in KN.items():
        if a in jv[v]: AI.setdefault((v, 0, n), jv[v][a]["xy"])
R = []
for i, p in P.items():
    for n in FEET:
        q = AI.get((p["view"], p["offset"], n))
        if q is not None and mark(i, n) is not None: e = float(np.linalg.norm(np.array(q) - mark(i, n))); R.append(dict(id=i, view=p["view"], joint=n, px=e, pct=100 * e / p["H_px"], cm=e * p["cm_per_px"]))
res["ai_marks"] = {j: summ([r for r in R if r["joint"].endswith(j)]) for j in ("ankle", "toe")}; res["ai_marks"]["worst"] = sorted(R, key=lambda r: -r["pct"])[:6]
res["ai_marks"]["fit_on_same_points"] = {j: round(float(np.median([r["pct"] for r in rows if r["method"] == k and r["joint"] == j and (r["id"], f"{r['side']}_{j}") in {(q["id"], q["joint"]) for q in R}])), 2) for j, k in (("ankle", "fit"), ("toe", "fit_pushed"))}
# stage 2, anchored
S = [dict(id=i, view=P[i]["view"], joint=n, status=m["status"], origin=m["origin"], pct=None if m["status"] != "placed" else 100 * float(np.hypot(m["x"] - m["proposal"][0], m["y"] - m["proposal"][1])) / P[i]["H_px"], cm=None if m["status"] != "placed" else float(np.hypot(m["x"] - m["proposal"][0], m["y"] - m["proposal"][1])) * P[i]["cm_per_px"]) for i in P for n, m in MK[i]["marks"].items() if m["stage"] == 2]
pl = [s for s in S if s["status"] == "placed"]; acc = [s for s in pl if s["origin"] == "accepted"]
res["stage2_ANCHORED"] = dict(placed=len(pl), accepted=len(acc), accepted_max_shift_pct=max(s["pct"] for s in acc), moved=[s for s in pl if s["origin"] != "accepted"], cant_tell=[s for s in S if s["status"] != "placed"], pictures=sorted({s["id"] for s in S}))
res["worst"] = {j: [(r["id"], r["side"], round(r["px"], 1), round(r["pct"], 1), round(r["cm"], 1)) for r in sorted(sel(method=k, joint=j), key=lambda r: -r["pct"])[:8]] for j, k in (("ankle", "fit"), ("toe", "fit_pushed"))}
res["rf_found"] = {k: dict(picked=sum(p["rf_score"][k] is not None for p in P.values()), score_ge_05=sum((p["rf_score"][k] or 0) >= .5 for p in P.values())) for k in ("upright", "turned")}
(HERE / "results.json").write_text(json.dumps(res, indent=1))
with open(HERE / "points.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
# ---------------------------------------------------------------- figures
mean = {i: np.mean([r["pct"] for r in rows if r["id"] == i and r["method"] == ("fit" if r["joint"] == "ankle" else "fit_pushed")] or [np.nan]) for i in P}; mean = {i: m for i, m in mean.items() if np.isfinite(m)}
order = sorted(mean, key=lambda i: -mean[i]); worst = order[:4]; med = np.median(list(mean.values())); typ = sorted(sorted(order[4:], key=lambda i: abs(mean[i] - med))[:4], key=lambda i: -mean[i]); tiles = []
W = 620; COL = {"right": (60, 150, 255), "left": (255, 200, 60)}   # BGR: kicking foot orange, other foot blue
for t, i in enumerate(worst + typ):
    f = FR[i]; p = P[i]; im = cv2.imread(str(HM / "crops" / f"{i}.png")); pts = [mark(i, n) for n in FEET if mark(i, n) is not None] + [np.array(p["methods"]["fit_pushed"][n]) for n in FEET]
    lo, hi = np.min(pts, 0), np.max(pts, 0); c = (lo + hi) / 2 - f["crop"][:2]; s = max(max(hi - lo) * 1.35, .55 * p["H_px"]); g = W / s; A = np.array([[g, 0, W / 2 - g * c[0]], [0, g, W / 2 - g * c[1]]]); im = cv2.warpAffine(im, A, (W, W), flags=cv2.INTER_CUBIC)
    at = lambda q: tuple(int(v) for v in np.round((np.array(q) - f["crop"][:2]) * g + A[:, 2]))
    for s_ in ("right", "left"):
        a, b = (at(p["methods"]["fit_pushed"][f"{s_}_{j}"]) for j in ("ankle", "toe")); cv2.line(im, a, b, (0, 0, 0), 5, cv2.LINE_AA); cv2.line(im, a, b, COL[s_], 2, cv2.LINE_AA)
        for q, sq in ((a, 1), (b, 0)): cv2.drawMarker(im, q, (0, 0, 0), cv2.MARKER_TILTED_CROSS, 20, 6, cv2.LINE_AA); cv2.drawMarker(im, q, COL[s_], cv2.MARKER_TILTED_CROSS, 18, 3, cv2.LINE_AA)
        ma, mt = mark(i, f"{s_}_ankle"), mark(i, f"{s_}_toe")
        if ma is not None and mt is not None: cv2.line(im, at(ma), at(mt), (255, 255, 255), 5, cv2.LINE_AA); cv2.line(im, at(ma), at(mt), COL[s_], 2, cv2.LINE_AA)
        for m, rad in ((ma, 10), (mt, 6)):
            if m is not None: cv2.circle(im, at(m), rad + 3, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(im, at(m), rad, COL[s_], -1, cv2.LINE_AA)
    bar = np.full((54, W, 3), 24, np.uint8); cv2.putText(bar, f"{'WORST' if t < 4 else 'typical'}  {i.replace('_', ' ')}   mean {mean[i]:.0f}% of height{'  (sides likely exchanged)' if i in ('live_-012', 'side_-014') else ''}", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 2, cv2.LINE_AA); tiles.append(np.vstack([bar, im]))
grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]); leg = np.full((60, grid.shape[1], 3), 24, np.uint8)
cv2.putText(leg, "Dots, white edge = the person's marks (big ankle, small toe).  Crosses = automatic 3D body (ankle, pushed toe).  Orange = right, kicking foot.  Blue = left foot.  No dot = 'can't tell'.", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(str(HERE / "figs/feet.jpg"), np.vstack([leg, grid]), [cv2.IMWRITE_JPEG_QUALITY, 88])
fig, ax = plt.subplots(3, 2, figsize=(12, 9), sharex=True, sharey=True)
for a, v in enumerate(VIEWS):
    for b, (j, k) in enumerate((("ankle", "fit"), ("toe", "fit_pushed"))):
        x = ax[a, b]; x.axhline(10, color="#999", lw=1, ls="--"); x.axvline(0, color="#ccc", lw=1)
        for s, c, m in (("right", "#d95f02", "o"), ("left", "#2b7bba", "s")):
            q = sorted(sel(method=k, joint=j, view=v, side=s), key=lambda r: r["offset"]); x.plot([r["offset"] for r in q], [r["pct"] for r in q], m + "-", color=c, ms=6, lw=1.2, label=f"{s} foot" + (" (kicking)" if s == "right" else ""))
            u = [c_["offset"] for c_ in cant if c_["view"] == v and c_["joint"] == j and c_["side"] == s]; x.plot(u, [-1.2 if s == "right" else -2.4] * len(u), "x", color=c, ms=7, clip_on=False)
        x.set_title(f"{v}, {j}" + (" (pushed to the boot tip)" if j == "toe" else ""), fontsize=11, loc="left"); x.spines[["top", "right"]].set_visible(False)
        if b == 0: x.set_ylabel("error, % of height")
        if a == 2: x.set_xlabel("video frames from contact (60 a second)")
ax[0, 0].legend(frameon=False, fontsize=9); [ax[a, b].annotate("likely a side slip\nby the marker", (o, y), (o + 4, y - 8), fontsize=8, color="#444") for a, b, o, y in ((0, 0, -12, 53), (0, 1, -12, 63), (1, 0, -14, 46), (1, 1, -14, 51))]; fig.suptitle("Automatic 3D body against the person's blind marks. x below zero = \"can't tell\". Dashed line: gross error, 10%", fontsize=12); fig.subplots_adjust(left=.07, right=.98, top=.91, bottom=.07, hspace=.28, wspace=.06); fig.savefig(HERE / "figs/error_by_time.jpg", dpi=130)
def line(k, m): return f"{k:28s} n{m['n']:3d} miss{m['missed']} px {m['px_median']}{m['px_median_ci']} p90 {m['px_p90']}{m['px_p90_ci']} | % {m['pct_median']}{m['pct_median_ci']} {m['pct_p90']}{m['pct_p90_ci']} | cm {m['cm_median']}{m['cm_median_ci']} {m['cm_p90']}{m['cm_p90_ci']} | gross {m['gross']} {m['gross_share']}{m['gross_ci']}" if m["n"] else f"{k} none"
for k, d in res["main"].items():
    for v, m in d.items(): print(line(f"{k}/{v}", m))
for g in ("foot", "time", "v1_split"):
    print("--", g); [print(line(k, m)) for k, m in res[g].items()]
for k in ("paired", "swaps", "renamed_by_pipeline", "toe_push_description", "seen_foot_length_cm", "bias_px", "ai_marks", "stage2_ANCHORED", "worst", "rf_found"): print("--", k, json.dumps(res[k]))
for c in cant: print(c["id"], c["side"], c["joint"], c["status"], {k: c["methods"][k] and [round(x) for x in c["methods"][k]] for k in ("fit", "fit_pushed", "v1", "sam2d", "rf_best")})
print(sorted(((i, round(m, 1)) for i, m in mean.items()), key=lambda x: -x[1]))
