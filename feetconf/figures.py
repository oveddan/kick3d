"""features_vs_error.jpg, calibration.jpg, fits_compare.jpg, overlay.jpg from the saved tables and fits."""
import json
import cv2, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from study import table, marked, Sigma, SETS, HERE, CA
from errors import pulisic_marks
from features import Q, C, FK, TF, I
COL = {"side_slow": "#2b6df5", "pitch_level": "#e08a00", "live": "#d23c3c", "side": "#2b6df5", "front": "#2fa04a"}; plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def features(M):
    ks = [("jerk", "jerk (log)"), ("outside_own", "outside own outline, / height"), ("limb_odd", "shank + foot length odd for the shot (log)"), ("seg_conf", "outline's own score (SAM 3)"), ("speed", "foot speed, heights per video frame (log)"), ("streak", "blur streak length, fraction of height")]
    fig, ax = plt.subplots(2, 6, figsize=(24, 8.5), sharey=True); rk = json.loads((CA / "study.json").read_text())["rank"]
    for a, c in zip(ax, ("ronaldo", "pulisic")):
        for b, (k, t) in zip(a, ks):
            for s in dict.fromkeys(r["shot"] for r in M if r["clip"] == c):
                for j, m in (("ankle", "o"), ("toe", "^")):
                    q = [r for r in M if r["clip"] == c and r["shot"] == s and r["joint"] == j and r["f"][k] is not None]; b.scatter([max(r["f"][k], .001) if k in ("jerk", "speed", "limb_odd") else r["f"][k] for r in q], [r["e"] * 100 for r in q], s=22, marker=m, color=COL[s], alpha=.65, lw=0, label=f"{s} {j}")
            b.set_yscale("log"); b.set_ylim(.2, 80); b.set_title(f"{c}: rank corr. ankle {rk[k][c + ' ankle']['rho']:+.2f}, toe {rk[k][c + ' toe']['rho']:+.2f}", fontsize=10); b.set_xlabel(t); b.grid(alpha=.2)
            if k in ("jerk", "speed", "limb_odd"): b.set_xscale("log")
        a[0].set_ylabel("model's 2D error against the mark, % of his height"); a[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(HERE / "features_vs_error.jpg", dpi=80); plt.close(fig)


def calibration(M):
    fig, ax = plt.subplots(2, 3, figsize=(17, 10.5)); cl = {c: [r for r in M if r["clip"] == c] for c in ("ronaldo", "pulisic")}
    for a, (tr, te) in zip(ax, (("ronaldo", "pulisic"), ("pulisic", "ronaldo"))):
        for b, n in zip(a, ("jerk", "jerk+outside_own", "speed")):
            v = cl[te]; s = Sigma(["is_toe"] + SETS[n]).fit(cl[tr])(v); t = np.hypot(s, [r["s_mark"] for r in v]) * 100; e = np.array([r["e"] for r in v]) * 100
            for sh in dict.fromkeys(r["shot"] for r in v): m = np.array([r["shot"] == sh for r in v]); b.scatter(t[m], e[m], s=18, color=COL[sh], alpha=.55, lw=0, label=sh)
            o = np.argsort(t); g = np.array_split(o, 6); b.errorbar([np.median(t[i]) for i in g], [np.median(e[i]) for i in g], yerr=[[np.median(e[i]) - np.percentile(e[i], 25) for i in g], [np.percentile(e[i], 75) - np.median(e[i]) for i in g]], color="k", marker="s", lw=1.2, capsize=3, label="six equal bins: median, quartiles")
            x = np.array([.5, 60]); b.plot(x, 1.29 * x, "k--", lw=1, label="median expected if calibrated"); b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(.5, 45); b.set_ylim(.2, 80); b.grid(alpha=.2)
            b.set_title(f"{n}: trained on {tr}, tested on {te}\nwithin 1 / 2 sigma: {(e < t).mean():.0%} / {(e < 2 * t).mean():.0%} (expected 36 / 75 %), n = {len(e)}"); b.set_xlabel("predicted sigma (with the mark's own), % of height"); b.set_ylabel("actual 2D error, % of height"); b.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / "calibration.jpg", dpi=80); plt.close(fig)


def compare():
    r = json.loads((HERE / "results.json").read_text()); A, B = r["ronaldo_fits"], r["pulisic_fits"]; N = ["default", "recipe #32", "flat 1", "flat 1.5", "c: constant", "c: speed", "c: jerk", "c: jerk, one per shot", "c: picked on training clip", "oracle"]; cc = ["#9a9a9a", "#7a5cc0", "#8a8a20", "#c9c94a", "#b0b0d8", "#e0a0a0", "#2b6df5", "#1a9a9a", "#7fb2ff", "#d2691e", "#2fa04a"]
    P = [("Ronaldo: toe, held-out marks, px", [A[n]["toe held_out"] for n in N]), ("Ronaldo: ankle, held-out marks, px", [A[n]["ankle held_out"] for n in N]), ("Ronaldo: ball centre to boot line, cm", [A[n]["ball_cm"] for n in N]), ("Ronaldo: toes move w/o side_slow feet, cm", [A[n]["reliance: toes move cm without side_slow feet"][0] for n in N])]
    g = lambda k: [B[n][k] if n in B else np.nan for n in N]                                 # noqa: E731
    P += [("Pulisic: kicking toe at -6, -4, -2, px", g("toe -6..-2 px mean")), ("Pulisic: kicking ankle at -6, -4, -2, px", g("ankle -6..-2 px mean")), ("Pulisic: controls -8, 0, +2, toe px", g("toe controls -8,0,+2 px mean")), ("Pulisic: ball centre to boot line, cm", g("ball_cm"))]
    fig, ax = plt.subplots(2, 4, figsize=(22, 9))
    for a, (t, v) in zip(ax.ravel(), P):
        v = np.array(v, float); a.barh(range(len(N)), np.nan_to_num(v), color=cc); a.set_yticks(range(len(N)), [n.replace("c: ", "learned: ").replace("flat 1.5", "1.5 % for every foot").replace("flat 1", "1 % for every foot") for n in N]); a.invert_yaxis(); a.set_title(t, fontsize=11)
        for i, x in enumerate(v): a.text(np.nan_to_num(x), i, f" {x:.1f}" if np.isfinite(x) else " not possible", va="center")
        a.set_xlim(0, np.nanmax(v) * 1.18)
    fig.tight_layout(); fig.savefig(HERE / "fits_compare.jpg", dpi=75); plt.close(fig)


def overlay(best="c: jerk"):
    from fits import saved; Z = saved()["R"]; T = 420; tiles = []; BG = {"default": (60, 60, 235), best: (245, 150, 40)}; LEG = [("knee", "ankle"), ("ankle", "toe")]
    def tile(im, org, H, bodies, model, marks, text, ctr):
        w = .85 * H; sc = T / w; o = ctr - w / 2; M = np.array([[sc, 0, (org[0] - o[0]) * sc], [0, sc, (org[1] - o[1]) * sc]]); t = cv2.warpAffine(im, M, (T, T), flags=cv2.INTER_CUBIC); px = lambda p: tuple(int(round(z)) for z in (np.asarray(p) - o) * sc)   # noqa: E731
        for n, uv in bodies.items():
            for s in ("left", "right"):
                for a, b in LEG: cv2.line(t, px(uv[I[f"{s}_{a}"]]), px(uv[I[f"{s}_{b}"]]), BG[n], 2 if s == "right" else 1, cv2.LINE_AA)
        for s in ("left", "right"):
            for j in ("ankle", "toe"): cv2.circle(t, px(model[I[f"{s}_{j}"]]), 4, (255, 255, 255), 1, cv2.LINE_AA)
        for u in marks: cv2.drawMarker(t, px(u), (60, 240, 60), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        cv2.putText(t, text, (6, 20), 0, .55, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(t, text, (6, 20), 0, .55, (255, 255, 255), 1, cv2.LINE_AA); return t
    mk = Q.marks()["side_slow"]; row = []
    for p in Q.loaded():
        if p["e"]["shot"] == "side_slow" and p["e"]["frame"] in (2689, 2691, 2693, 2695, 2697, 2699):
            i = p["e"]["id"]; m = [np.array(u) for u in mk[str(p["e"]["frame"])]["marks"].values()]; row.append(tile(cv2.imread(str(TF.HERE / "crops" / f"{i}.jpg")), np.array(p["e"]["crop"][:2]), p["H"], {n: Z["ronaldo", n, "full", None]["proj"][i] for n in BG}, p["K"], m, f"Ronaldo side_slow {p['e']['frame']}", np.mean(m, 0)))
    tiles += [np.hstack(row[:3]), np.hstack(row[3:])]; pm = pulisic_marks(); D = FK.load()
    for v, vn in enumerate(FK.VIEWS):
        row = []
        for x in (-6, -4, -2):
            i = D["offs"].index(x); e = D["ents"][vn, x]; m = [z[0] for k, z in pm.items() if k[0] == vn and k[1] == x and k[2] == "right"]; row.append(tile(cv2.imread(str(FK.HERE / "out_kick/crops" / f"{e['id']}.jpg")), np.array(e["crop"][:2]), D["H"][i, v], {n: Z["pulisic", n, "full", None]["uv"][i, v] for n in BG}, D["U"][i, v], m, f"Pulisic {vn} {x:+d}", np.mean(m, 0)))
        tiles.append(np.hstack(row))
    S = np.vstack(tiles); b = np.zeros((34, S.shape[1], 3), np.uint8); cv2.putText(b, f"red = default fit, blue = learned confidence ({best[3:]}), white ring = model's 2D, green cross = mark; thick = right (kicking) leg", (8, 23), 0, .55, (255, 255, 255), 1, cv2.LINE_AA); cv2.imwrite(str(HERE / "overlay.jpg"), np.vstack([b, S]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__": M = marked(table()); features(M); calibration(M); compare(); overlay()
