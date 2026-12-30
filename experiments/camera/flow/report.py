"""Merge the test outputs into results.json and draw drift.jpg and overlay.jpg.
    uv run -q --with matplotlib python experiments/camera/flow/report.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from test_pitch_level import *  # noqa: F401,F403
from common import T, sample_feature  # noqa: E402

BLUE, ORANGE, GREY = "#2a6fdb", "#d9641e", "#888888"


def drift(R):
    names = {"pulisic_live": "Pulisic live\n(60 fps, 1° pan, no zoom)", "ronaldo_live": "Ronaldo live\n(25 fps, 2.2° pan, 1.3x zoom)", "ronaldo_high_wide": "Ronaldo high wide\n(25 fps, 2.3° pan, 1.35x zoom)"}
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
    for a, (s, t) in zip(ax, names.items()):
        r = R[s]["grass"]; g = [x for x in GAPS_ if str(x) in r]
        for m, c, lab in (("long_forward", ORANGE, "one direction"), ("long_blend", BLUE, "both ends, blended")):
            y = [r[str(x)][m]["px_1m"] for x in g]
            a.plot(g, [v["median"] for v in y], "-o", color=c, lw=2, label=lab + ", median"); a.plot(g, [v["p90"] for v in y], "--", color=c, lw=1.2, label=lab + ", 90th percentile")
        a.set_title(t, fontsize=11); a.set_ylim(0, 5); a.set_xlabel("gap without lines (frames)"); a.set_xticks(g)
        a.axhline(3, color=GREY, lw=.8, ls=":")
    ax[0].set_ylabel("distance from the line-solved camera (px)\nground points by the player, 1 m up"); ax[0].legend(fontsize=8, frameon=False)
    a = ax[3]
    for s, c, lab in (("pulisic_live", GREY, "Pulisic live"), ("ronaldo_live", ORANGE, "Ronaldo live"), ("ronaldo_high_wide", BLUE, "Ronaldo high wide")):
        for m, ls in (("chain_forward", "-"), ("long_forward", ":")):
            d = R[s]["grass"]["80"][m]["by_distance"]; a.plot([int(k) for k in d], list(d.values()), ls, color=c, lw=1.8, label=lab + (", 1-frame steps" if ls == "-" else ", with 5- and 25-frame steps"))
    a.set_title("One direction, 80-frame gap", fontsize=11); a.set_xlabel("frames since the anchor"); a.set_ylim(0, 5); a.legend(fontsize=7.5, frameon=False)
    for a in ax: a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e5e5e5", lw=.6); a.set_axisbelow(True)
    fig.suptitle("Drift of a camera carried by flow from points on the grass (none picked on painted lines); distance to another solve, not to the truth", fontsize=13); fig.tight_layout(); fig.savefig(HERE / "drift.jpg", dpi=110)


def draw(im, cam, col, names, th=2):
    for n in names:
        q, ok = sample_feature(cam, n, 600)
        for p0, p1, a, b in zip(q[:-1], q[1:], ok[:-1], ok[1:]):
            if a and b: cv2.line(im, tuple(int(x) for x in p0), tuple(int(x) for x in p1), col, th, cv2.LINE_AA)


def overlay():
    names = [n for n in T.lines if not n.startswith("far_")] + ["arc"]; tiles = []
    SOL, CAR = (40, 40, 255), (255, 200, 0)
    for shot, box in (("pulisic_live", (0, 200, 1920, 1080)), ("ronaldo_live", (0, 200, 1920, 1080)), ("ronaldo_high_wide", (0, 200, 1920, 1080))):
        s = SHOTS[shot]; cams, _ = solved(shot); fr = sorted(cams); a, b = fr[2], fr[2] + 81
        L = Links(shot, s["video"], "grass", float(np.median([kd_of(c) for c in cams.values()])), s["graphics"]); d = carry_gap(L, cams[a], a, cams[b], b, skips=(1, 5, 25))[2]; k = (a + b) // 2
        im = L.v.get(k).copy(); nm = [n for n in names if not (shot == "pulisic_live" and n.startswith("touch"))]
        draw(im, cams[k], SOL, nm); draw(im, d[k], CAR, nm, 1); tiles.append((im[box[1]:box[3], box[0]:box[2]], f"{shot} frame {k}: 80-frame gap, {k - a} frames from each anchor. red = solved, cyan = carried. {px_err(d[k], cams[k], points(s['player']))[1]:.1f} px apart"))
    J = json.loads((CACHE / "lever_cameras.json").read_text())["carried"]; cams, _ = solved("ronaldo_pitch_level"); v = Video(ROOT / "video/Nt8198a0acA/source.f616.mp4")
    for k in (3150, 3180):
        im = v.get(k).copy(); F = feats("pitch_level")[k]; draw(im, cams[k], SOL, names)
        if str(k) in J: c = J[str(k)]; draw(im, Camera(c["focal"], np.array(c["rotation"]), np.array(c["position"]), SIZE, c["k1"]), CAR, names, 1)
        for n in ("halfway", "touch_left", "arc", "box_front"):
            for p in F.get(n, [])[::3]: cv2.circle(im, tuple(int(x) for x in p), 4, (0, 255, 255), -1)
        tiles.append((cv2.resize(im[580:830, 960:1920], (1920, 500)), f"ronaldo_pitch_level frame {k} ({'weak' if k == 3150 else 'called good'}), right half enlarged: yellow = stored line points, partly on board lettering and legs"))
    out = []
    for im, t in tiles:
        im = im.copy(); cv2.rectangle(im, (0, 0), (1920, 40), (0, 0, 0), -1); cv2.putText(im, t, (10, 29), 0, .8, (255, 255, 255), 2, cv2.LINE_AA); out.append(im)
    cv2.imwrite(str(HERE / "overlay.jpg"), cv2.resize(np.vstack(out), None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA), [1, 88])


if __name__ == "__main__":
    from test_gaps import GAPS as GAPS_
    R = {n: json.loads((CACHE / f"{n}.json").read_text()) for n in ("gaps", "pitch_level", "translation", "lever", "clean", "tight")}
    (HERE / "results.json").write_text(json.dumps(R, indent=1)); drift(R["gaps"]); overlay()
