"""figs/ for summary.md, from the stored answers of the second round: A, B and C. No network.   uv run --with matplotlib python figures.py"""
import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import evaluate as E
from shared import DATA, EDGES, HERE, NAMES, load

PAIR, FIGS, WHICH, SHOWN = 2, HERE / "figs", ("a", "b"), ("a", "c", "b")      # the examples keep to A and B
COLOR = {"a": "#2a78d6", "b": "#eb6834", "c": "#1baf7a"}      # blue, orange
INK, SOFT, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SAY = {"a": "A: 128 pictures,\nall heads labelled", "b": "B: 128 pictures,\nhead v=0 in 65", "c": "C: 63 pictures,\nall heads labelled"}
GROUPS = (("ronaldo", "Ronaldo, B's unlabelled half\n(trained on by A and B, not C)"), ("pulisic", "Pulisic\n(never trained on)"))


def rows():
    d = load(DATA / "eval/_annotations.coco.json")
    for im, a in zip(d["images"], d["annotations"]):
        yield im, a, {w: E.read(load(E.answers(PAIR) / w / (im["file_name"] + ".json")), a["bbox"]) for w in SHOWN}


def confidence(R):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor=SURFACE); rng = np.random.default_rng(0)
    for ax, (clip, title) in zip(axes, GROUPS):
        ax.set_facecolor(SURFACE); ax.axhline(E.FOUND, color=SOFT, lw=1, ls=(0, (4, 3))); n = 0
        for x, w in enumerate(SHOWN):
            c = np.array([g[w]["head"][2] for im, a, g in R if im["clip"] == clip and g[w]]); n = max(n, len(c))
            ax.scatter(x + rng.uniform(-.17, .17, n), c, s=34, color=COLOR[w], edgecolor=SURFACE, linewidth=.8, zorder=3)
            ax.plot([x - .27, x + .27], [c.mean()] * 2, color=INK, lw=2, zorder=4); ax.text(x + .3, c.mean(), "%.2f" % c.mean(), va="center", color=INK, fontsize=9)
        ax.set_title("%s, %d pictures" % (title, n), fontsize=10, color=INK, loc="left"); ax.set_xticks(range(3), [SAY[w] for w in SHOWN], color=INK, fontsize=9)
        ax.set_xlim(-.5, 2.7); ax.set_ylim(0, 1.03); ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(length=0, colors=SOFT); [s.set_visible(False) for s in ax.spines.values()]
    axes[0].set_ylabel("confidence of the head joint (bar: mean)", color=SOFT, fontsize=9); axes[0].text(-.47, E.FOUND - .05, "counts as detected from 0.5", fontsize=8, color=SOFT)
    fig.tight_layout(); fig.savefig(FIGS / "head_confidence.jpg", dpi=160, facecolor=SURFACE); plt.close(fig)


def example(im, a, g, out):
    pic = cv2.imread(str(DATA / "eval" / im["file_name"])); s = 560 / pic.shape[0]; pic = cv2.resize(pic, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); tiles = []
    p = lambda q: (int(round(q[0] * s)), int(round(q[1] * s))); label = p(a["keypoints"][:2])
    for w in WHICH:
        t = pic.copy(); bgr = tuple(int(COLOR[w][i:i + 2], 16) for i in (5, 3, 1))
        for u, v in EDGES: cv2.line(t, p(g[w][u]), p(g[w][v]), bgr, 2, cv2.LINE_AA)
        for n in NAMES: cv2.circle(t, p(g[w][n]), 4, bgr, -1, cv2.LINE_AA)
        h = p(g[w]["head"]); cv2.circle(t, h, 10, (255, 255, 255), 3, cv2.LINE_AA); cv2.circle(t, h, 10, bgr, 2, cv2.LINE_AA)
        cv2.drawMarker(t, label, (0, 0, 0), cv2.MARKER_CROSS, 18, 4); cv2.drawMarker(t, label, (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        W = max(t.shape[1], 400); bar = np.full((52, W, 3), 251, np.uint8); t = cv2.copyMakeBorder(t, 0, 0, 0, W - t.shape[1], cv2.BORDER_CONSTANT, value=(251,) * 3)
        e = np.hypot(g[w]["head"][0] - a["keypoints"][0], g[w]["head"][1] - a["keypoints"][1]) / im["player_height_px"] * 100
        cv2.putText(bar, "%s  head conf %.2f, off by %.0f%% height" % (w.upper(), g[w]["head"][2], e), (6, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (11, 11, 11), 1, cv2.LINE_AA)
        cv2.putText(bar, "ring: model head, yellow cross: label", (6, 42), cv2.FONT_HERSHEY_SIMPLEX, .45, (78, 81, 82), 1, cv2.LINE_AA); tiles.append(np.vstack([bar, t]))
    cv2.imwrite(str(FIGS / out), np.hstack([tiles[0], np.full((tiles[0].shape[0], 12, 3), 251, np.uint8), tiles[1]]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    FIGS.mkdir(exist_ok=True); R = list(rows()); confidence(R)
    err = lambda r: np.hypot(r[2]["b"]["head"][0] - r[1]["keypoints"][0], r[2]["b"]["head"][1] - r[1]["keypoints"][1]) / r[0]["player_height_px"]
    for clip, _ in GROUPS:                    # chosen by rule: the picture with B's median head error in each group, and the worst Ronaldo one
        o = sorted((r for r in R if r[0]["clip"] == clip), key=err); example(*o[len(o) // 2], "example_%s_median.jpg" % clip); print(clip, o[len(o) // 2][0]["file_name"])
        if clip == "ronaldo": example(*o[-1], "example_ronaldo_worst.jpg"); print("worst", o[-1][0]["file_name"])


if __name__ == "__main__":
    main()
