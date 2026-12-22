"""Pictures for track_pitch.py: topdown.jpg (drawn, no footage), failures.jpg and identities.jpg (footage, git-ignored)."""
import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import track_pitch as T  # noqa: E402

GREY, MARK = {"teal": "#2a78d6", "other": "#777777", "yellow": "#c79100", "?": "#b9a7c9"}, "#e34948"
SHOTC = {"live": "#2a78d6", "high_wide": "#eb6834", "behind": "#1baf7a", "side_slow": "#4a3aa7", "pitch_level": "#e87ba4"}


def pitch(ax):
    k = dict(color="#c9c9c9", lw=1, zorder=0)
    for x, y in (((0, 0), (-34, 34)), ((16.5, 16.5), (-20.16, 20.16)), ((0, 16.5), (20.16, 20.16)), ((0, 16.5), (-20.16, -20.16)),
                 ((5.5, 5.5), (-9.16, 9.16)), ((0, 5.5), (9.16, 9.16)), ((0, 5.5), (-9.16, -9.16))):
        ax.plot(y, x, **k)
    ax.plot((-3.66, 3.66), (0, 0), color="#555", lw=3, zorder=0); ax.plot(0, 11, ".", color="#c9c9c9")
    ax.set_aspect("equal"); ax.tick_params(labelsize=7); [ax.spines[s].set_visible(False) for s in ("top", "right")]


def topdown(r, ball, best):
    fig, axs = plt.subplots(2, 3, figsize=(17, 11.5))
    for ax, s in zip(axs.flat, T.SHOTS):
        pitch(ax)
        for t in r["tracks"][s]:
            c = MARK if t["id"] == best else GREY[T.kit(t["teal"], t["yellow"])]
            ax.plot(t["xy"][:, 1], t["xy"][:, 0], color=c, lw=3 if t["id"] == best else 1.8); ax.plot(t["xy"][-1, 1], t["xy"][-1, 0], "o", color=c, ms=5)
            ax.annotate(str(t["id"]), (t["xy"][0, 1], t["xy"][0, 0]), fontsize=9, color=c, xytext=(3, 3), textcoords="offset points")
            if t["id"] == best:
                g = np.array([d["ground"] if d["ground"] is not None else [np.nan] * 2 for d in t["dets"]]); ax.plot(g[:, 1], g[:, 0], ":", color=MARK, lw=1)
        ax.plot(ball[1], ball[0], "k+", ms=11, mew=2); ax.set_xlim(-14, 23); ax.set_ylim(27, -2)
        ax.set_title(f"{s}: {len(r['tracks'][s])} tracks", fontsize=11, loc="left")
    ax = axs.flat[5]; pitch(ax)
    for s in T.SHOTS:
        for t in r["tracks"][s]:
            if len({k[0] for k in r["G"][t["id"]]}) < 2: continue
            ax.plot(t["xy"][:, 1], t["xy"][:, 0], color=SHOTC[s], lw=1.6, label=s if t["id"] == best else None)
            p, ok = T.at_times(t, np.array([-0.4, 0.0, 0.4]))
            for q, m in zip(range(3), "so^"):
                if ok[q]: ax.plot(p[q, 1], p[q, 0], m, color=SHOTC[s], ms=6, mec="white", mew=0.7)
            if s == max((k for k in r["G"][t["id"]]), key=lambda k: len(r["tracks"][k[0]][k[1]]["dets"]))[0]:
                ax.annotate(f"{t['id']}{' = kicker' if t['id'] == best else ''}", (t["xy"][-1, 1], t["xy"][-1, 0]), fontsize=10, xytext=(9, 5), textcoords="offset points", weight="bold")
    ax.plot(ball[1], ball[0], "k+", ms=12, mew=2); ax.set_xlim(-9, 8); ax.set_ylim(21, 4); ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title("All shots together, only identities seen in 2+ shots\nsquare, circle, triangle = 0.4 s before, at, 0.4 s after the strike", fontsize=10, loc="left")
    fig.suptitle("Players in pitch metres (across = along the goal line y, down = distance x from the goal line).  Red = chosen kicker; dotted = where he would be if his lowest point\n"
                 "were always on the grass; blue Real, grey Juventus, yellow officials; dot = last frame; + = ball at the strike; numbers = identity across shots", fontsize=11, x=0.02, y=0.99, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(T.HERE / "topdown.jpg", dpi=95); plt.close(fig)


def outline(im, m, col, th=2):
    cv2.drawContours(im, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, col, th)


def text(im, s, y, col=(255, 255, 255)):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1); cv2.rectangle(im, (2, y - h - 4), (10 + w, y + 5), (0, 0, 0), -1)
    cv2.putText(im, s, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def draw(dets, r, res, gt, ball):
    best = res["runs"]["height_aware"]["kicker_identity"]; topdown(r, ball, best)
    cap = cv2.VideoCapture(str(T.ROOT / "video/Nt8198a0acA/source.f616.mp4"))
    def get(f): cap.set(cv2.CAP_PROP_POS_FRAMES, f); return cap.read()[1]  # noqa: E704
    who = {(s, d["frame"], d["k"]): t["id"] for s in T.SHOTS for t in r["tracks"][s] for d in t["dets"]}
    tiles = []
    for s in T.SHOTS:
        sc = res["runs"]["height_aware"]["kicker_across_shots"][s]
        for f in sorted(sc["none"] + sc["other"]):
            img = get(f); raw = img.copy(); ds = [d for d in dets[s] if d["frame"] == f]; g = next(d for d in ds if d["k"] == gt[s, f][0]); note = "nothing chosen"
            for d in ds: outline(img, d["m"], (160, 160, 160), 1)
            outline(img, g["m"], (0, 255, 0))
            for d in ds:
                if who.get((s, f, d["k"])) == best: outline(img, d["m"], (0, 0, 255), 1); note = "chosen: red"
            x, y = (int(np.clip(c - 130, 0, m - 260)) for c, m in zip(g["c"], (T.W, T.H)))
            a, b = (cv2.resize(q[y:y + 260, x:x + 260], (420, 420), interpolation=cv2.INTER_CUBIC) for q in (raw, img))
            text(a, f"{s} {f}  t={g['t']:+.2f}s", 20); text(b, f"seed-based: green  {note}", 20); tiles.append(np.vstack([a, b]))
    if tiles: cv2.imwrite(str(T.HERE / "failures.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    rows = []
    for t0 in (-0.35, 0.0, 0.25):
        row = []
        for s in T.SHOTS:
            f = min({(abs(d["t"] - t0), d["frame"]) for d in dets[s]})[1]; img = get(f); ds = [d for d in dets[s] if d["frame"] == f]
            for d in ds:
                n = who.get((s, f, d["k"])); outline(img, d["m"], (0, 0, 255) if n == best else (0, 255, 255) if n is not None else (160, 160, 160))
                p = (d["box"][0], d["box"][1] - 6)
                for c, w in (((0, 0, 0), 6), ((255, 255, 255), 2)): cv2.putText(img, "-" if n is None else str(n), p, cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, w, cv2.LINE_AA)
            reg = T.load(T.AUTO / "seg" / f"{s}_{f}.json")["region"]
            c = cv2.resize(img[reg[1]:reg[3], reg[0]:reg[2]], (520, 520), interpolation=cv2.INTER_AREA); text(c, f"{s} {f} t={ds[0]['t']:+.2f}", 20, (0, 255, 255)); row.append(c)
        rows.append(np.hstack(row))
    cv2.imwrite(str(T.HERE / "identities.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
