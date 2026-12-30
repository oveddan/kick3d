"""The three pictures of README.md. Called by analyse.py."""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHOWN = ["live_-026", "live_+000"]          # a sharp run-up picture and the contact picture of the same angle, both hand-marked
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
DOT, MARK, INK, MUTED = "#ff9d2e", "#38e1ff", "#0b0b0b", "#52514e"
GOOD, BAD = "#2a78d6", "#eb6834"


def frame(n):
    cap = cv2.VideoCapture(str(ROOT / "video/pulisic-bicycle-kick.mp4"))
    for _ in range(n + 1):
        cap.grab()
    return cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)


def players(D, clip, rows, ellipses, path):
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.3), dpi=110)
    for ax, i, title in zip(axs, SHOWN, ("Run-up, 26 frames before contact", "At contact")):
        d = json.loads((HERE / "detections.json").read_text())[i]
        t, v = list(clip["offsets"]).index(d["offset"]), ["live", "side", "front"].index(d["view"])
        xy = np.vstack([np.full((5, 2), np.nan), D["xy"][t, v, 2:14]])
        b = d["box"]
        cx, cy, h = (b[0] + b[2]) / 2 + 12, (b[1] + b[3]) / 2, 92
        ax.imshow(frame(d["frame"]), interpolation="bicubic")
        for p, q in EDGES:
            ax.plot(*xy[[p, q]].T, color=DOT, lw=1.6, alpha=.75)
        ax.plot(*xy[5:].T, "o", ms=6, color=DOT, mec="black", mew=.8, label="RF-DETR joint")
        for j, side, up in ((12, "left", -1), (13, "right", 1)):
            p = D["xy"][t, v, j]
            other = D["xy"][t, v, 25 - j]
            up = 1 if (p[1], j) >= (other[1], 25 - j) else -1
            r = next((r for r in rows if r["id"] == i and r["joint"] == f"{side}_ankle"), None)
            text = f"{side} ankle\nconfidence {100 * D['conf'][t, v, j]:.1f}%" + (f"\nreal miss {r['err']:.0f}% of height" if ellipses and r else "")
            ax.annotate(text, p, (cx + (52 if up > 0 else -52), cy + up * 70), color="white", fontsize=12, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", color="white", lw=1), bbox=dict(boxstyle="round", fc="#111111", ec="none", alpha=.85))
            if ellipses:
                w, U = np.linalg.eigh(D["cov"][t, v, j])
                ax.add_patch(Ellipse(p, *(4 * np.sqrt(w[::-1])), angle=np.degrees(np.arctan2(U[1, 1], U[0, 1])), fc=(1, .62, .18, .18), ec=DOT, lw=2.2,
                                     label="2-sigma ellipse" if j == 12 else None))
                m = [m for m in clip["marks"] if m["id"] == i and m["joint"] == f"{side}_ankle"]
                if m:
                    ax.plot(*m[0]["xy"], "X", ms=12, color=MARK, mec="black", mew=1, label="hand mark" if j == 12 else None)
                    ax.annotate(side[0].upper(), m[0]["xy"], (8, 6), textcoords="offset points", color=MARK, fontsize=13, weight="bold")
        ax.set_xlim(cx - h, cx + h)
        ax.set_ylim(cy + h, cy - h)
        ax.set_title(title, fontsize=15, loc="left")
        ax.axis("off")
    axs[0].legend(loc="lower left", fontsize=11, framealpha=.9)
    fig.tight_layout()
    fig.savefig(path, pil_kwargs=dict(quality=90))
    plt.close(fig)


def scatter(rows, path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), dpi=120, sharey=True)
    err = np.array([max(r["err"], .2) for r in rows])
    near = np.array([abs(r["o"]) <= 6 for r in rows])
    x1 = np.array([max(100 * (1 - r["conf"]), .02) for r in rows])
    x2 = np.array([r["spread"] for r in rows])
    for ax, x, name in ((axs[0], x1, "100% minus confidence  (what the API gives today)"), (axs[1], x2, "Spread of the ellipse, % of height  (what the patch adds)")):
        for s, c, mk, lab in ((~near, GOOD, "o", "further than 6 frames from contact"), (near, BAD, "D", "within 6 frames of contact")):
            ax.scatter(x[s], err[s], s=52, c=c, marker=mk, edgecolors="white", linewidths=1, label=lab, zorder=3)
        ax.axhline(10, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(name + "\nless sure to the right", fontsize=11, color=INK)
        ax.grid(True, color="#e6e5e1", lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
        if x is x2:
            ax.set_xticks([2, 5, 10, 20])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.text(ax.get_xlim()[1], 10.7, "bad: over 10%", ha="right", fontsize=10, color=MUTED)
    axs[0].set_ylabel("Real miss of the ankle, % of height", fontsize=11, color=INK)
    axs[0].legend(loc="lower right", fontsize=10, frameon=True)
    fig.suptitle("Upper left is the danger: the model is sure, and wrong (Pulisic, 69 ankles)", fontsize=13, x=.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, pil_kwargs=dict(quality=92))
    plt.close(fig)


def draw(clip, D, rows):
    players(D, clip, rows, False, HERE / "today.jpg")
    players(D, clip, rows, True, HERE / "with_ellipses.jpg")
    scatter(rows, HERE / "calibration.jpg")
