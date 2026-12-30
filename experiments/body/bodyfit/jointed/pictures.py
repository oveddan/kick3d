"""speed.jpg, front_minus4.jpg and hidden_feet.jpg from results.json and fits.npz; adds the small speed and knee table to results.json (Pulisic).
    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/jointed/pictures.py"""
import json
from pathlib import Path

import jointed as J
import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE, ROOT, I = J.HERE, J.ROOT, J.I
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
COL = {"no_body": "#9a9a94", "current": "#257de0", "control": "#f47230", "jointed": "#00b894", "jointed_67ms": "#6a4ce2"}
LAB = {"no_body": "no body", "current": "current", "control": "control", "jointed": "jointed (33 ms knots)", "jointed_67ms": "jointed (67 ms knots)"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#c2c2c2"})
new, old = np.load(HERE / "fits.npz"), np.load(ROOT / "experiments/body/bodyfit/control/fits.npz")
res = json.loads((HERE / "results.json").read_text())
X = {m: (new if m.startswith("jointed") else old)[f"X_{m}"][0].astype(float) for m in LAB if m != "no_body"}      # fold 0 = nothing hidden
offs = new["offsets"]
mid = (offs[1:] + offs[:-1]) / 2


def clean(a):
    a.spines[["top", "right", "left"]].set_visible(False)
    a.grid(axis="y", color=GRID, lw=.8)
    a.set_axisbelow(True)
    a.tick_params(length=0)


# ---- speed and knee angle
def knee(P):
    a, b = P[:, I["right_hip"]] - P[:, I["right_knee"]], P[:, I["right_ankle"]] - P[:, I["right_knee"]]
    return np.degrees(np.arccos((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)))


tab = {}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for a, n in zip(ax, ("ankle", "toe")):
    for m, P in X.items():
        s = J.F.speed(P, I[f"right_{n}"])
        k = int(s.argmax())
        a.plot(mid, s, color=COL[m], lw=5 if m == "control" else 2, label=LAB[m], solid_joinstyle="round", ls="--" if m == "jointed_67ms" else "-")
        a.plot(mid[k], s[k], "o", ms=13 if m == "control" else 8, color=COL[m], mec="white", mew=1.5)
        tab.setdefault(m, {})[f"peak_{n}_m_s"] = [round(float(s[k]), 1), f"between {offs[k]:+d} and {offs[k + 1]:+d}"]
    a.axvline(0, color=SOFT, lw=1.5, ls=(0, (6, 4)))
    a.text(.6, .3, "ball contact", color=SOFT, fontsize=9)
    a.set_title(f"kicking {n}", loc="left", fontsize=11)
    a.set_xlabel("video frames from ball contact (60 a second)")
    a.set_ylim(0, 17.5)
    clean(a)
for m, P in X.items():
    q = knee(P)
    w = np.where((offs >= -16) & (offs <= 8))[0]
    lo, hi = w[q[w].argmin()], w[q[w].argmax()]
    tab[m]["knee_most_bent_deg"] = [round(float(q[lo])), f"{offs[lo]:+d}"]
    tab[m]["knee_straightest_deg"] = [round(float(q[hi])), f"{offs[hi]:+d}"]
    tab[m]["knee_at_contact_deg"] = round(float(q[list(offs).index(0)]))
ax[0].set_ylabel("speed, m/s")
ax[1].legend(frameon=False, loc="upper right", fontsize=9)
fig.suptitle("Pulisic: speed of the kicking foot, nothing hidden", x=.055, ha="left", fontsize=13)
fig.subplots_adjust(left=.055, right=.985, top=.85, bottom=.12, wspace=.05)
fig.savefig(HERE / "speed.jpg", dpi=140)
res["kicking_leg_nothing_hidden"] = tab
(HERE / "results.json").write_text(json.dumps(res, indent=1))
print(json.dumps(tab, indent=1))

# ---- hidden feet: primary truths only, the same cases for every method, pooled and by scheme
T = res["headline_same_cases"]["table"]
M = ["no_body", "current", "control", "jointed"]
groups = {"pooled": "all tests pooled\n(mostly windows)", "angle": "one angle\nhidden", "window": "all angles,\n4 to 12 frames", "marked": "one marked\nmoment"}
fig, ax = plt.subplots(2, 2, figsize=(12.5, 7.8), sharey=True)
for row, (truth, title, g_) in zip(ax, (("hand exchanged", "hand marks", "hand names exchanged"), ("auto", "automatic joints (self-consistency)", "automatic"))):
    for a, kind in zip(row, ("ankle", "toe")):
        k = f"{truth}/{kind}"
        for g, s in enumerate(groups):
            for i, m in enumerate(M):
                y = T[m][k][s]["p90_pct"]
                a.bar(g * 4.8 + i, y, .9, color=COL[m], label=LAB[m].split(" (")[0] if g == 0 else None)
                a.text(g * 4.8 + i, y + .5, f"{y:.1f}", ha="center", fontsize=8)
        bar = next(q["bar"] for q in res["gate"] if q["what"] == f"hidden 90th percentile, {g_}, {kind}")
        a.plot([-.5, 3.5], [bar, bar], color=INK, lw=1.6, ls="--", label="bar")
        a.text(-.65, bar, f"{bar:.1f}", ha="right", va="center", color=INK, fontsize=9)
        a.set_xticks([g * 4.8 + 1.5 for g in range(4)], [f"{t}\n{T['jointed'][k][s]['n']} cases" for s, t in groups.items()], fontsize=8.5)
        a.set_title(f"{title}, {kind}s", loc="left", fontsize=11)
        a.set_xlim(-2.3, 18.4)
        clean(a)
    row[0].set_ylabel("90th percentile error,\n% of his height")
ax[0, 0].legend(frameon=False, loc="upper right", ncols=5, fontsize=9)
fig.suptitle("Pulisic: hidden feet, 90th percentile error, same cases for every method", x=.055, ha="left", fontsize=13)
fig.text(.055, .012, "Hand marks: left/right names exchanged in live -12 and side -14. The same mark counts once for every test that hides it.", fontsize=8.5, color=SOFT)
fig.subplots_adjust(left=.06, right=.99, top=.9, bottom=.12, wspace=.03, hspace=.42)
fig.savefig(HERE / "hidden_feet.jpg", dpi=140)

# ---- front, 4 frames before contact
clip = J.HN.load_clip()
t, v = list(offs).index(-4), 2
cap = cv2.VideoCapture(str(ROOT / "video/pulisic-bicycle-kick.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 2664 - 4)
ok, im = cap.read()
assert ok and im.shape[:2] == (1080, 1920), im.shape
cam = clip["cams"][t][v]
j = I["right_ankle"]
pt = {"model": clip["xy"][t, v, j], **{m: J.C.project(cam, X[m][t, j]) for m in ("control", "jointed")}}
print({k: q.round(1).tolist() for k, q in pt.items()}, "px apart: model-control %.0f, model-jointed %.0f, control-jointed %.0f" % tuple(np.linalg.norm(pt[a] - pt[b]) for a, b in (("model", "control"), ("model", "jointed"), ("control", "jointed"))))
allp = np.vstack([clip["xy"][t, v], *pt.values()])
c = (allp.min(0) + allp.max(0)) / 2
h = (allp.max(0) - allp.min(0)).max() / 2 + 45
x0, y0 = (np.round(np.clip(c - h, 0, [1920 - 2 * h, 1080 - 2 * h]))).astype(int)
crop = cv2.cvtColor(im[y0:y0 + int(2 * h), x0:x0 + int(2 * h)], cv2.COLOR_BGR2RGB)
fig, ax = plt.subplots(1, 2, figsize=(12, 6.3))
for a in ax:
    a.imshow(crop, extent=(x0, x0 + crop.shape[1], y0 + crop.shape[0], y0), interpolation="lanczos")
    a.axis("off")
ax[0].set_title("the picture", loc="left", fontsize=11)
ax[1].set_title("with the kicking (right) ankle, and each body's right leg", loc="left", fontsize=11)
CC = {"model": "#f2a600", "control": COL["control"], "jointed": COL["jointed"]}
NAME = {"model": "model's 2D joint", "control": "control", "jointed": "jointed body"}
leg = [I[f"right_{n}"] for n in ("hip", "knee", "ankle", "toe")]
for m, q in pt.items():
    L = clip["xy"][t, v, leg] if m == "model" else np.array([J.C.project(cam, X[m][t, k]) for k in leg])
    ax[1].plot(*L.T, color=CC[m], lw=5 if m == "control" else 1.8)
    ax[1].plot(*q, "o", ms=17 if m == "control" else 9, color=CC[m], mec="white", mew=1.5, label=NAME[m])
order = sorted(pt, key=lambda m: pt[m][1])
for k, m in enumerate(order):
    ax[1].annotate(NAME[m], pt[m], xytext=(x0 + crop.shape[1] * .97, y0 + crop.shape[0] * (.08 + .07 * k)), ha="right", va="center", fontsize=10, color=INK,
                   bbox=dict(fc="white", ec="none", alpha=.9, pad=2.5), arrowprops=dict(arrowstyle="-", color="white", lw=1))
fig.suptitle("Pulisic, front angle, 4 frames before contact", x=.02, ha="left", fontsize=13)
fig.subplots_adjust(left=.02, right=.99, top=.88, bottom=.02, wspace=.03)
fig.savefig(HERE / "front_minus4.jpg", dpi=130)
