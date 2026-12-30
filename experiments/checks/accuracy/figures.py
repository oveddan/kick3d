"""disjoint.jpg, sensitivity.jpg, synthetic.jpg from cache/*.json."""
from acc import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BL, OR, GN, GR, YE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85", "#eda100"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titlelocation": "left"})
GN_ = list(GROUPS)


def pair(ax, y, q, col, label=None):
    ax.plot([q[0], q[1]], [y, y], color=col, lw=2, alpha=.45); ax.plot(q[0], y, "o", color=col, ms=8, label=label); ax.plot(q[1], y, "|", color=col, ms=11, mew=2)


def disjoint(d, s):
    f, ax = plt.subplots(1, 3, figsize=(17, 5.4)); a = ax[0]; names = GN_ + ["all"]
    for i, g in enumerate(names): pair(a, i - .15, d["overall"][g], BL, "real clip" if not i else None); pair(a, i + .15, s["synthetic_disjoint"][g], GR, "synthetic copy of it" if not i else None)
    a.set_yticks(range(len(names)), names); a.invert_yaxis(); a.set_xlabel("cm between the two bodies: dot = median, bar = 90th percentile"); a.set_title("Two cameras against the other three, ten splits"); a.legend(frameon=False, loc="lower right"); a.set_xlim(0)
    a = ax[1]; t = d["two_vs_two"]["splits"]
    for has, col, lb in ((True, BL, "slow side shot in one of the pairs"), (False, OR, "slow side shot in neither")):
        q = [r for r in t if ("side_slow" in r["a"] + r["b"]) == has]; a.scatter([min(r["angles"]) for r in q], [r["groups"]["head/shoulders/hips"][0] for r in q], s=55, color=col, label=lb)
    a.set_xlabel("narrower of the two pairs' viewing angles, degrees"); a.set_ylabel("median disagreement, head/shoulders/hips, cm"); a.set_title("Two against two (15 splits): trunk against viewing angle"); a.set_ylim(0); a.set_xlim(0, 90); a.legend(frameon=False, loc="lower left")
    a = ax[2]; r = d["splits"]; r = sorted(r, key=lambda q: q["groups"]["all"][0])
    for i, q in enumerate(r): pair(a, i, q["groups"]["all"], BL)
    a.set_yticks(range(len(r)), ["+".join(q["a"]) + f" ({q['angle_pair']:.0f}°)" for q in r]); a.set_xlabel("cm, all joints: dot = median, bar = 90th percentile"); a.set_title("By split: the pair, its viewing angle"); a.set_xlim(0)
    f.suptitle("Ronaldo: how far apart are two bodies built from different cameras?", x=.01, ha="left", fontsize=13); f.tight_layout(); f.savefig(HERE / "disjoint.jpg", dpi=100); plt.close(f)


def sensitivity(d):
    f, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    for r, c in enumerate(("ronaldo", "pulisic")):
        rows = d[c]["single"]; shots = list(d[c]["radius_px"]); a = ax[r, 0]
        for k, (kind, col) in enumerate((("pan", BL), ("tilt", GN), ("zoom", YE))): a.barh(np.arange(len(shots)) + (k - 1) * .26, [next(q for q in rows if q["shot"] == s and q["kind"] == kind and q["amount"] == 1)["fit"]["all"]["size"][0] for s in shots], .24, color=col, label=kind)
        a.set_yticks(range(len(shots)), shots); a.invert_yaxis(); a.set_xlabel("median shift of the body, cm"); a.set_title(f"{c}: one camera wrong by 1 px"); a.legend(frameon=False); a.set_xlim(0, 1.05)
        a = ax[r, 1]
        for k, (am, col) in enumerate(((.5, BL), (1, OR))):
            for i, s in enumerate(shots): pair(a, i + (k - .5) * .3, next(q for q in rows if q["shot"] == s and q["kind"] == "clock" and q["amount"] == am)["fit"]["toes"]["size"], col, f"{am:g} frame" if not i else None)
        a.set_yticks(range(len(shots)), shots); a.invert_yaxis(); a.set_xlabel("shift of the toes, cm: dot = median, bar = 90th percentile"); a.set_title(f"{c}: one shot's clock wrong"); a.legend(frameon=False); a.set_xlim(0, 12.5)
        a = ax[r, 2]; m = d[c]["monte_carlo"]; keys = ["x", "y", "z"] + [f"along {s}" for s in shots]; lab = ["pitch x", "pitch y", "height z"] + [f"along {s}" for s in shots]
        for k, (p, col) in enumerate(((1, BL), (3, OR))): a.barh(np.arange(len(keys)) + (k - .5) * .36, [m[f"{p}px_shot"]["fit"]["all"][q] for q in keys], .33, color=col, label=f"{p} px rms")
        a.set_yticks(range(len(keys)), lab); a.invert_yaxis(); a.set_xlabel("standard deviation, cm, all joints"); a.set_title(f"{c}: all cameras wrong at once ({d[c]['N']} random draws)"); a.legend(frameon=False); a.set_xlim(0, 4.2)
    f.tight_layout(); f.savefig(HERE / "sensitivity.jpg", dpi=95); plt.close(f)


def synthetic(s):
    f, ax = plt.subplots(1, 3, figsize=(17, 5.4)); a = ax[0]; R = s["ronaldo"]; show = (("everything", BL), ("2D noise only", OR), ("cameras only", GN), ("clocks only", YE))
    for k, (v, col) in enumerate(show):
        for i, g in enumerate(GN_): pair(a, i + (k - 1.5) * .19, R[v]["groups"][g], col, v if not i else None)
    a.set_yticks(range(len(GN_)), GN_); a.invert_yaxis(); a.set_xlabel("error against the body declared true, cm: dot = median, bar = 90th percentile"); a.set_title("What each kind of error costs"); a.legend(frameon=False); a.set_xlim(0)
    a = ax[1]; T_ = s["trials"]; lo = min(T_["peak_ankle"] + T_["fast_toe"] + T_["peak_toe"] + T_["fast_ankle"]); hi = max(T_["fast_toe"] + T_["peak_toe"]); y = 0; yt = []
    for lab, tr, v, col in (("ankle", T_["true"][0], T_["peak_ankle"], BL), ("toe", T_["true"][1], T_["peak_toe"], BL), ("ankle, faster truth", T_["fast_true"][0], T_["fast_ankle"], OR), ("toe, faster truth", T_["fast_true"][1], T_["fast_toe"], OR)):
        a.scatter(v, y + np.random.default_rng(0).uniform(-.18, .18, len(v)), s=14, color=col, alpha=.55); a.plot([tr, tr], [y - .32, y + .32], color="k", lw=2, label="true" if not y else None); yt.append(lab); y += 1
    a.set_yticks(range(4), yt); a.invert_yaxis(); a.set_xlabel("peak speed within 0.1 s of contact, m/s"); a.set_title("Peak foot speed, one dot per trial"); a.legend(frameon=False); a.set_xlim(lo - 1, hi + 1)
    a = ax[2]; k = 0; yt = []
    for m, lb in (("mean", "centre of the streak"), ("random", "anywhere in the streak"), ("late", "always its end")):
        for e, col in ((100, BL), (50, OR)): q = R[f"blur alone 1/{e} ({m})"]["kick_foot_near"]["toe"]; pair(a, k + (.15 if e == 50 else -.15), q, col, f"1/{e} s" if not k else None)
        yt.append(f"2D foot at\n{lb}"); k += 1
    a.set_yticks(range(3), yt); a.invert_yaxis(); a.set_xlabel("toe error within 0.1 s of contact, cm"); a.set_title("Blur alone, nothing else wrong"); a.legend(frameon=False, title="shutter (assumed)"); a.set_xlim(0)
    f.suptitle("Ronaldo, synthetic: the adopted body filmed again with known errors", x=.01, ha="left", fontsize=13); f.tight_layout(); f.savefig(HERE / "synthetic.jpg", dpi=100); plt.close(f)


if __name__ == "__main__": S = read("synthetic"); disjoint(read("disjoint"), S); sensitivity(read("sensitivity")); synthetic(S)
