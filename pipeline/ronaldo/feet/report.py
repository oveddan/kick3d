"""results.json and the two figures from cache/ (experiments.py, costs.py) and fit/body.json."""
import json
import cv2, matplotlib, numpy as np
import feetlib as Q, fit_feet
from experiments import V, C, NOISE, file
matplotlib.use("Agg"); import matplotlib.pyplot as plt
REC = "h: slow shots' feet, 2D noise 1 %"; R = {}
for n in V: R[n] = Q.stored(file(n))
P = Q.loaded(); B, F = Q.fit(), Q.fit(fit_feet.options()); raw = {s: Q.vs_marks(None, s, True) for s in ("side_slow", "pitch_level")}; E = {n: {s: Q.vs_marks(G, s) for s in raw} for n, G in (("baseline", B), ("recipe", F))}; E["model 2D"] = raw
assert abs(np.mean([q["err"] for q in E["recipe"]["side_slow"]]) - np.mean([q["err"] for q in R[REC][1]["marks"]["side_slow"]])) < .01
rng = np.random.default_rng(0); pair = {}
for s, h in (("side_slow", "tuning"), ("side_slow", "held_out"), ("pitch_level", "second_view")):
    for k in ("toe", "ankle"):
        g = {}
        for a, b in zip(E["baseline"][s], E["recipe"][s]):
            if a["half"] == h and k in a["joint"]: g.setdefault(int(np.floor(a["t"] / .12)), []).append(a["err"] - b["err"])
        v = [np.array(q) for q in g.values()]; bs = [np.concatenate([v[i] for i in rng.integers(0, len(v), len(v))]).mean() for _ in range(4000)]; al = np.concatenate(v); pair[f"{h} {k}"] = dict(mean_gain_px=round(float(al.mean()), 1), ci95_blocks_of_120ms_resampled=np.percentile(bs, [2.5, 97.5]).round(1).tolist(), better=int((al > 0).sum()), n=len(al), pictures=len({a["frame"] for a in E["baseline"][s] if a["half"] == h and k in a["joint"]}), blocks=len(v))
a, b = (json.loads((d / "body.json").read_text()) for d in (Q.ROOT / "ronaldo/auto/fit", Q.HERE / "fit")); t = np.array(a["t"]); m = t < .31; one = {}
for n, q in (("baseline", a), ("recipe", b)): k = np.array(q["n_shots"])[m]; one[n] = {j: [int((k[:, Q.I[j]] == z).sum()) for z in (0, 1)] + [int(m.sum())] for j in Q.JN}
fr = [[q["frame"], q["joint"], q["half"], round(r["err"], 1), round(q["err"], 1), round(w["err"], 1), round(q["err"] / q["H"] * 100, 1), round(w["err"] / w["H"] * 100, 1)] for s in raw for r, q, w in zip(raw[s], E["baseline"][s], E["recipe"][s])]
T = Q.stored(C / "tables.pkl"); side = {}
for n in ("costs", "marks3d"):
    side[n] = json.loads((C / f"{n}.json").read_text()); assert side[n].pop("stamp", None) == Q.stamp(Q.HERE / f"{n}.py"), f"{n}.py must be run again"
toe = {n: {h: dict(raw=round(float(np.mean([q["err"] for q in z])), 1), pushed_out_15pct=round(float(np.mean([q["err_ext"] for q in z])), 1), short_of_mark_median_foot_lengths=round(float(np.median([q["short"] for q in z])), 2), n=len(z)) for s in raw for h in {q["half"] for q in E[n][s]} for z in [[q for q in E[n][s] if q["half"] == h and "toe" in q["joint"]]]} for n in E}; print(json.dumps(toe))
json.dump(dict(recipe=REC, model_2d=Q.score(None, True), variants={n: r for n, (r, _) in R.items()}, paired_gain_recipe_over_baseline=pair, slots_with_0_or_1_kept_shots_of_total=one, left_out_error_ratio_to_assumed_noise={v: {g: round(e / NOISE, 2) for g, e in T["err"][v, ()].items()} for v in Q.SHOTS}, costs=side["costs"], marks_3d=side["marks3d"], toe_mark_convention=toe, inputs_stamp=Q.stamp(),
    per_frame_columns=["frame", "joint", "half", "model 2D px", "baseline px", "recipe px", "baseline % height", "recipe % height"], per_frame=fr), open(Q.HERE / "results.json", "w"), indent=1)
print(json.dumps(pair)); print(one); print([q for q in fr if q[0] == 2693])
for h in ("tuning", "held_out", "second_view"):
    for j in Q.JN: z = [q for q in fr if q[2] == h and q[1] == j]; print(h, j, len(z), "mean px model/base/recipe", np.round(np.mean([q[3:6] for q in z], 0), 1), "median %H base/recipe", np.round(np.median([q[6:] for q in z], 0), 1))
print("side raw by phase"); 
G = {"model 2D": (raw["side_slow"], "#8a8a86", "--"), "baseline": (E["baseline"]["side_slow"], "#eb6834", "-"), "recipe": (E["recipe"]["side_slow"], "#2a78d6", "-")}
fig = plt.figure(figsize=(15, 10.5)); gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
for i, j in enumerate(("right_toe", "left_toe")):
    ax = fig.add_subplot(gs[i, 0])
    for n in V:
        q = [z for z in R[n][1]["marks"]["side_slow"] if z["joint"] == j]; ax.plot([z["t"] * 1000 for z in q], [z["err"] for z in q], color="#c9c9c4", lw=.8, zorder=1, label="all other variants" if n == "baseline" else None)
    for n, (e, c, ls) in G.items(): q = [z for z in e if z["joint"] == j]; ax.plot([z["t"] * 1000 for z in q], [z["err"] for z in q], ls, color=c, lw=2, label={"model 2D": "model's own 2D toe", "baseline": "current fit", "recipe": "recipe"}[n], zorder=3); h = [z for z in q if z["half"] == "held_out"]; ax.plot([z["t"] * 1000 for z in h], [z["err"] for z in h], "o", color=c, ms=5, zorder=4)
    ax.set_title(f"{j.replace('_', ' ').capitalize()} in side_slow: distance to the boot tip marked by eye, px (dots = the half not used by the choice)", fontsize=10, loc="left"); ax.set_ylim(0, 60); ax.set_xlabel("ms from ball contact"); ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.2); ax.spines[["top", "right"]].set_visible(False)
ax = fig.add_subplot(gs[:, 1]); N = list(V); y = -np.arange(len(N)); f = lambda h: [R[n][0]["score"][f"{h} toe"][3] for n in N]                                                     # noqa: E731
for h, c, mk, l in (("tuning", "#1baf7a", "o", "side_slow, tuning"), ("held_out", "#2a78d6", "D", "side_slow, other half"), ("second_view", "#eda100", "s", "pitch_level")): ax.plot(f(h), y, mk, color=c, ms=6, label=l); ax.axvline(Q.score(None, True)[f"{h} toe"][3], color=c, lw=1, ls=":")
ax.set_yticks(y); ax.set_yticklabels([("RECIPE  " if n == REC else "") + n for n in N], fontsize=8.5); ax.set_xlim(0, 26); ax.set_ylim(-len(N) + .5, .5); ax.set_xlabel("mean toe error, px (dotted = the model's own 2D)"); ax.grid(axis="x", alpha=.25); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.spines[["top", "right", "left"]].set_visible(False); ax.set_title("Mean toe error of every variant", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(Q.HERE / "feet_error.jpg", dpi=95)
Vd = Q.TF.L.Video(); mk = Q.marks()["side_slow"]; tl = []; LEG = [(f"{s}_{x}", f"{s}_{z}") for s in ("left", "right") for x, z in (("hip", "knee"), ("knee", "ankle"), ("ankle", "toe"))]
for fn in (2675, 2687, 2693, 2697, 2705, 2714):
    p = next(q for q in P if Q.SHOTS[q["s"]] == "side_slow" and q["e"]["frame"] == fn); im = Vd.get(fn); u = {n: Q.TF.Cams([p]).proj(G.at(p["t"]))[0][0] for n, G in (("baseline", B), ("recipe", F))}; js = [Q.I[f"{s}_{x}"] for s in ("left", "right") for x in ("hip", "knee", "ankle", "toe")]
    al = np.vstack([u["baseline"][js], u["recipe"][js], np.array(list(mk[str(fn)]["marks"].values()))]); c = (al.min(0) + al.max(0)) / 2; h = (al.max(0) - al.min(0)).max() / 2 + 14; x0 = np.maximum(0, (c - h)).astype(int); k = im[x0[1]:x0[1] + int(2 * h), x0[0]:x0[0] + int(2 * h)]; sc = 620 / k.shape[1]; k = cv2.resize(k, (620, int(k.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)[:620]; k = cv2.copyMakeBorder(k, 0, 620 - k.shape[0], 0, 0, cv2.BORDER_CONSTANT); px = lambda q: tuple(int(round(z)) for z in (np.asarray(q) + .5 - x0) * sc)   # noqa: E731
    for n, col in (("baseline", (52, 104, 235)), ("recipe", (255, 200, 60))):
        for a_, b_ in LEG: cv2.line(k, px(u[n][Q.I[a_]]), px(u[n][Q.I[b_]]), col, 2, cv2.LINE_AA)
    for n, q in mk[str(fn)]["marks"].items(): cv2.drawMarker(k, px(q), (255, 255, 255), cv2.MARKER_CROSS if "toe" in n else cv2.MARKER_DIAMOND, 16, 2, cv2.LINE_AA)
    for j in ("left_toe", "right_toe"): cv2.circle(k, px(p["K"][Q.I[j]]), 6, (60, 230, 60), 2, cv2.LINE_AA)
    Q.TF.L.label(k, f"side_slow {fn}, {p['t'] * 1000:+.0f} ms, {mk[str(fn)]['half']}"); tl.append(k)
im = np.vstack([np.hstack(tl[:3]), np.hstack(tl[3:]), np.zeros((26, 1860, 3), np.uint8)]); Q.TF.L.label(im, "orange = current fit, light blue = recipe, white cross / diamond = boot tip / ankle marked by eye, green ring = model's own 2D toe", im.shape[0] - 8); cv2.imwrite(str(Q.HERE / "overlay.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
