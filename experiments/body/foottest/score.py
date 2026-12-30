"""Step 4: marks (raw/) against the frozen 3D feet (bodies.json) -> results.json and printed tables. Written before the marks were made; the rules are in frames.json.

    uv run -q --with numpy python -B experiments/body/foottest/score.py"""
import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(HERE)); import grid  # noqa: E402
Z = json.loads((HERE / "frozen.json").read_text())
for d in (Z["inputs_and_code"], *(m["stored"] for m in Z["methods"].values())):
    for f, h in d.items(): assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f"{f} changed after the freeze"
B = json.loads((HERE / "bodies.json").read_text()); FR = json.loads((HERE / "frames.json").read_text())["frames"]; CAM = json.loads((ROOT / "pipeline/ronaldo/cam2/cameras_v2.json").read_text())["views"]
J, METH, SHOTS = B["joints"], list(B["methods"]), ("live", "high_wide", "behind"); FRAC, NB = .05, 10000; PASS = [(m, p) for m in ("argon", "astra") for p in "ab"]
cam = {(s, int(e["frame"])): e["camera"] for s in SHOTS for e in CAM[s]["frames"].values()}


def proj(c, X):
    q = (np.asarray(X) - c["position"]) @ np.array(c["rotation"]).T; u = q[:, :2] / q[:, 2:]; return c["focal"] * u * (1 + c.get("k1", 0) * (u ** 2).sum(1, keepdims=True)) + [960, 540], q[:, 2]


def reference(M, thr):
    """M: {(model, pass): xy or None} -> mean of the largest agreeing set (>= 3 marks, both models, all pairs within thr), or None.
    Tie-break, not in the rules of frames.json: of several agreeing sets of the same size, the tightest (smallest largest pair distance). Four marks always beat three."""
    k = [q for q in M if M[q] is not None]; best = None
    for n in (4, 3):
        for s in itertools.combinations(k, n):
            if len({q[0] for q in s}) < 2: continue
            d = max(np.linalg.norm(np.subtract(M[a], M[b])) for a, b in itertools.combinations(s, 2))
            if d <= thr and (best is None or d < best[0]): best = (d, np.mean([M[q] for q in s], 0))
        if best: return best[1]
    return None


missing = []; rows, noise, count, cmpx = [], {"same model, two passes": [], "argon against astra": []}, {}, {}
for q in FR:
    raw = {}
    for m, p in PASS:                                      # all 120 answers exist; a missing file would count as four absent marks and be listed in answers_missing
        f = HERE / f"raw/{m}__{q['id']}__{p}.json"; A = json.loads(f.read_text()) if f.exists() else None; raw[m, p] = grid.read(A["answer"], A["box"]) if A else dict.fromkeys(J); missing += [] if f.exists() else [f.stem]
    thr = FRAC * q["H_px"]; c = cam[q["shot"], q["frame"]]
    P = {m: proj(c, B["methods"][m]["at_frames"][q["id"]]) for m in METH}; cmpx[q["id"]] = 100 * float(P["default"][1].mean()) / c["focal"]
    for j, n in enumerate(J):
        M = {k: raw[k][n] for k in raw}; seen = sum(v is not None for v in M.values()); r = reference(M, thr); part = n.split("_")[1]
        why = "kept" if r is not None else "not visible to at least 2 of 4" if seen <= 2 else "markers disagree"; C = count.setdefault(q["shot"], {}).setdefault(part, {}); C[why] = C.get(why, 0) + 1
        for m in ("argon", "astra"):
            if M[m, "a"] and M[m, "b"]: noise["same model, two passes"].append((m, part, float(np.linalg.norm(np.subtract(M[m, "a"], M[m, "b"])))))
        a, b = ([M[m, p] for p in "ab" if M[m, p]] for m in ("argon", "astra"))
        if a and b: noise["argon against astra"].append(("both", part, float(np.linalg.norm(np.mean(a, 0) - np.mean(b, 0)))))
        if r is None: continue
        o = J.index({"left": "right", "right": "left"}[n.split("_")[0]] + "_" + part); an = J.index(n.replace("toe", "ankle")); oa = J.index(J[o].replace("toe", "ankle"))
        e = {}
        for m in METH: u = P[m][0]; ext = .15 * (part == "toe"); e[m] = [float(np.linalg.norm(u[j] - r)), float(np.linalg.norm(u[o] - r)), float(np.linalg.norm(u[j] + ext * (u[j] - u[an]) - r)), float(np.linalg.norm(u[j] - r - .5))]
        rows.append(dict(id=q["id"], shot=q["shot"], t=q["t"], joint=n, part=part, ref=np.round(r, 2).tolist(), H=q["H_px"], cm_px=cmpx[q["id"]], err={m: e[m][0] for m in METH}, other={m: e[m][1] for m in METH}, ext={m: e[m][2] for m in METH}, edge={m: e[m][3] for m in METH}))
swap = {i: sum(r["other"][m] - r["err"][m] for r in rows if r["id"] == i for m in METH) < 0 for i in {r["id"] for r in rows}}
for r in rows: r["neutral_legs"] = r["other"] if swap[r["id"]] else r["err"]
rng = np.random.default_rng(0)


def table(R, key="err", group=lambda r: r["id"], unit=1.):
    """Median per method and median paired difference to the default, 90 % intervals from resampling groups."""
    if not R: return None
    g = sorted({group(r) for r in R}, key=str); idx = [np.array([i for i, r in enumerate(R) if group(r) == k]) for k in g]; E = {m: np.array([r[key][m] for r in R]) * unit for m in METH}
    D = [np.concatenate([idx[i] for i in rng.integers(0, len(g), len(g))]) for _ in range(NB if len(R) > 40 else 4000)]; raw = lambda v, f: [float(z) for z in np.percentile([f(v[d]) for d in D], (5, 95))]; ci = lambda v, f, k=1: [round(z, k) for z in raw(v, f)]  # noqa: E731
    o = dict(n_marks=len(R), n_groups=len(g))
    for m in METH:
        o[m] = dict(median=round(float(np.median(E[m])), 1), ci90=ci(E[m], np.median), mean=round(float(E[m].mean()), 1), p90=round(float(np.percentile(E[m], 90)), 1))
        if m != "default": d = E[m] - E["default"]; o[m].update(paired_median=round(float(np.median(d)), 2), paired_median_ci90=ci(d, np.median, 2), paired_median_unrounded=[float(np.median(d)), *raw(d, np.median)], paired_mean=round(float(d.mean()), 2), paired_mean_ci90=ci(d, np.mean), better_marks=f"{int((d < 0).sum())} of {len(d)}")
    return o


moment = lambda r: int(np.floor((r["t"] + .48) / .08))      # noqa: E731  the shots show the same body at the same moments, so moments are the more honest unit
sel = lambda s=None, p=None: [r for r in rows if (s is None or r["shot"] == s) and (p is None or r["part"] == p)]     # noqa: E731
T = {"all": table(rows), "ankle": table(sel(p="ankle")), "toe": table(sel(p="toe")), **{s: table(sel(s)) for s in SHOTS}, **{f"{s} {p}": table(sel(s, p)) for s in SHOTS for p in ("ankle", "toe")}}
S = {"resampling 80 ms moments instead of frames": table(rows, group=moment), "legs named neutrally": table(rows, "neutral_legs"), "legs named neutrally, by moment": table(rows, "neutral_legs", moment), "toe pushed out 15 %": table(rows, "ext"), "toe pushed out 15 %, toes only": table(sel(p="toe"), "ext"), "kick only, -200 to +100 ms": table([r for r in rows if -.2 <= r["t"] <= .1]), "without -200 to +100 ms": table([r for r in rows if not -.2 <= r["t"] <= .1])}
ARM = [r for r in rows if not (r["id"] in ("behind_1451", "behind_1453") and r["joint"].startswith("left"))]; S["POST HOC: without 4 marks that sit on his arm"] = table(ARM); S["POST HOC: the same, by moment"] = table(ARM, group=moment)     # seen in the pictures after scoring
med = lambda v: dict(n=len(v), median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2)) if v else None     # noqa: E731
N = {k: {f"{m} {p}": med([z for a, b, z in v if a == m and b == p]) for m in dict.fromkeys(a for a, _, _ in v) for p in ("ankle", "toe")} for k, v in noise.items()}
S["AS FIRST REPORTED: marks half a pixel off"] = table(rows, "edge")     # the bug, kept for comparison only
need = {}                                                  # rewritten after the first scoring (it used the mean, not the primary median, and no power); affects no error or interval
for g, tab in (("frames", T["all"]), ("moments", S["resampling 80 ms moments instead of frames"])):
    for m in METH[1:]:
        d, lo, hi = tab[m]["paired_median_unrounded"]; w = (hi - lo) / 2; n = tab["n_groups"]
        need[f"{m}, usable {g}"] = dict(now=n, effect_px=round(d, 2), half_width_px=round(w, 2), so_that_the_interval_just_excludes_0=int(np.ceil(n * (w / abs(d)) ** 2)), for_80_percent_power=int(np.ceil(n * (w / abs(d)) ** 2 * ((1.645 + .842) / 1.645) ** 2)))
ci95 = {}                                                  # two methods are compared with the default: 95 % intervals each, i.e. 90 % for both together
gi = [np.array([i for i, r in enumerate(rows) if r["id"] == k]) for k in sorted({r["id"] for r in rows})]
for m in METH[1:]: d = np.array([r["err"][m] - r["err"]["default"] for r in rows]); ci95[m] = [round(float(z), 2) for z in np.percentile([np.median(d[np.concatenate([gi[i] for i in rng.integers(0, len(gi), len(gi))])]) for _ in range(NB)], (2.5, 97.5))]
cost = [json.loads(z) for z in (HERE / "cost.log").read_text().splitlines()]
out = dict(note="Marks are by two vision models, not ground truth. All pixels are index coordinates (a whole number is a pixel centre), as the cameras.", spend_usd=round(sum(c["cost"] for c in cost), 3), answers_missing=missing, marks=count, dropped=dict(asked=len(FR) * 4, kept=len(rows)), marking_noise_px=N, cm_per_px={s: round(float(np.mean([v for k, v in cmpx.items() if k.startswith(s)])), 2) for s in SHOTS}, px=T, all_cm=table([dict(r, cm={m: r["err"][m] * r["cm_px"] for m in METH}) for r in rows], "cm"), secondary=S, frames_whose_legs_the_neutral_rule_renames=sorted(i for i in swap if swap[i]), paired_median_ci95=ci95, frames_needed=need, rows=[{k: v for k, v in r.items()} for r in rows])
(HERE / "results.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "px", "secondary")}, indent=0))
for k, t in {**T, **S}.items():
    if t: print(f"{k:46s} n {t['n_marks']:3d}/{t['n_groups']:2d}", *(f"| {m} {t[m]['median']} {t[m]['ci90']} mean {t[m]['mean']}" + (f" d {t[m]['paired_median']} {t[m]['paired_median_ci90']} dmean {t[m]['paired_mean']} {t[m]['paired_mean_ci90']} {t[m]['better_marks']}" if m != "default" else "") for m in METH))
