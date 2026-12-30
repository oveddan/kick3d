"""Draws experiments/body/heels/agreement.jpg and experiments/body/heels/sharp_vs_blurred.jpg. Called by measure.py."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import measure as M

INK, SOFT, GRID, BG = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
BLUE, ORANGE = "#257de0", "#f47230"
NAMES = {"ankle": "Ankle\n(yardstick)", "big_toe": "Big toe", "small_toe": "Small toe", "heel": "Heel"}
SAVE = dict(dpi=130, facecolor=BG, pil_kwargs=dict(quality=90))


def agreement(res):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True, facecolor=BG)
    for ax, c in zip(axs, ("Pulisic", "Ronaldo")):
        B = res[c]["B_agreement"]; ax.set_facecolor(BG)
        for y, p in enumerate(M.PTS):
            for g, col, dy in (("sharper", BLUE, -.16), ("blurrier", ORANGE, .16)):
                d = B[f"{g}/both"][p]["pct"]; ax.plot([d["median"], d["p90"]], [y + dy] * 2, color=col, lw=2, zorder=2); ax.plot(d["median"], y + dy, "o", ms=9, color=col, zorder=3); ax.plot(d["p90"], y + dy, "|", ms=11, mew=2, color=col, zorder=3)
                ax.text(d["p90"] + .8, y + dy, f"{d['median']:.1f} / {d['p90']:.0f}", va="center", fontsize=9, color=SOFT)
        ax.axvline(10, color=SOFT, lw=1, ls=(0, (4, 3)), zorder=1); ax.text(10.3, -.56, "10% line", fontsize=8.5, color=SOFT)
        ax.set_yticks(range(4), [NAMES[p] for p in M.PTS], color=INK); ax.set_xlim(0, 52); ax.set_ylim(3.6, -.75); ax.grid(axis="x", color=GRID, lw=.8); ax.tick_params(length=0, labelcolor=SOFT)
        [s.set_visible(False) for s in ax.spines.values()]
        ax.set_title(f"{c}: {B['sharper/both']['cases']} sharper, {B['blurrier/both']['cases']} blurrier cases", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("miss in the angle left out, % of his height in the picture", color=SOFT, fontsize=9.5)
    fig.suptitle("The heel misses about as much as the ankle, and both have many large misses", x=.012, ha="left", fontsize=13, color=INK)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=2, label="sharper half"), Line2D([], [], color=ORANGE, marker="o", lw=2, label="blurrier half")], loc="lower left", bbox_to_anchor=(.005, 0), ncol=2, frameon=False, fontsize=9.5)
    fig.text(.985, .025, "Dot = median, tick = 90th percentile. The clips use different height rulers and numbers of angles.", ha="right", fontsize=8.5, color=SOFT)
    fig.tight_layout(rect=(0, .06, 1, .97)); fig.savefig(M.HERE / "agreement.jpg", **SAVE); plt.close(fig)


def crops(P):
    fig, axs = plt.subplots(1, 2, figsize=(11, 6), facecolor=BG)
    for ax, (view, off, s, what) in zip(axs, (("side", -20, 1, "Sharp"), ("side", -10, 0, "Blurred"))):
        t = P["offs"].index(off); p = P["pics"][t, view]; k = p["k2"][s]; r = .17 * p["H"]; cx, cy = k.mean(0); o = np.array(p["e"]["crop"][:2]); im = cv2.cvtColor(M.crop_of(p["folder"], p["e"]), cv2.COLOR_BGR2RGB)
        ax.imshow(im, extent=(o[0] - .5, o[0] + im.shape[1] - .5, o[1] + im.shape[0] - .5, o[1] - .5), interpolation="bicubic"); ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy + r, cy - r); ax.set_xticks([]); ax.set_yticks([])
        box = dict(boxstyle="round,pad=.2", fc="black", ec="none", alpha=.65); mid = k.mean(0)
        for q, n in zip(k, ("ankle", "big toe", "small toe", "heel")):
            u = np.array([.5, .87]) if n == "small toe" else (q - mid) / np.linalg.norm(q - mid); ax.plot(*q, "o", ms=9, color="#ffffff", mec="black", mew=1.2); ax.annotate(n, q, q + u * r * .3, color="white", fontsize=11, ha="center", va="center", bbox=box, arrowprops=dict(arrowstyle="-", color="white", lw=1))
        for m in P["marks"]:
            if m["t"] == t and m["view"] == view and m["joint"].startswith(M.SIDES[s]): ax.plot(*m["xy"], "x", ms=12, mew=2.6, color="#ffd400")
        ax.set_title(f"{what}: {P['name']}, {view} angle, video frame {p['e']['frame']}, {M.SIDES[s]} foot", loc="left", fontsize=11, color=INK)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", mfc="white", mec="black", ms=9, label="SAM 3D Body's point"), Line2D([], [], ls="", marker="x", color="#c9a400", mew=2.6, ms=11, label="hand mark (ankle, boot tip; there are no heel marks)")], loc="lower left", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .98)); fig.savefig(M.HERE / "sharp_vs_blurred.jpg", **SAVE); plt.close(fig)


def draw(P, R, res):
    agreement(res); crops(P)
