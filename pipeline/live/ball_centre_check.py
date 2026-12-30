#!/usr/bin/env python3
"""Does a circle on the mask's edge find the ball's centre better than the middle of the mask? The numbers of ball_centre.md. No calls: SAM 3's answers are those
ball_finder_check.py kept (try 1), and centroid and circle are worked out from the same masks.

    pipeline/workflow/.venv/bin/python -B pipeline/live/ball_centre_check.py synthetic      clean open balls with a part covered up: how far each centre lands from the true one
    ... control        on open balls the two should agree
    ... clips          all seven clips, centroid beside circle
    ... blurred        whole balls smeared along a line: does the circle slip to one end?
    ... truth          Pulisic with hand-checked cameras, against the colour track
    ... sheet          the positions where they differ most, drawn; pipeline/live/out/ball-centre/"""
import json
import os
import sys
from pathlib import Path

os.environ.pop("KICK3D_KEYHELPER", None)        # so that nothing can be asked
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ball  # noqa: E402
import ball_centre as bc  # noqa: E402
from ball_finder_check import RUNS  # noqa: E402

OUT, NAMES = HERE / "out" / "ball-centre", dict(yamal="Lamine Yamal", pulisic="Pulisic", ronaldo="Ronaldo", seriea="Serie A", bellingham="Bellingham", vinicius="Vinícius", debruyne="De Bruyne")


def run(clip, centre):
    """-> (the event, everything solve was given and chose)"""
    kept, solve, report = {}, ball.solve, ball.report

    def spy_solve(todo, *a):
        kept["todo"] = todo
        return solve(todo, *a)

    def spy_report(todo, views, name, foot, X, used, contact, X0, v, chosen, *a):
        kept.update(X=X, used=used, X0=X0, v=v, chosen=chosen)
        return report(todo, views, name, foot, X, used, contact, X0, v, chosen, *a)
    ball.solve, ball.report = spy_solve, spy_report
    given = ball.stored(HERE / "out" / RUNS[clip])
    r = ball.place(**given, cache=HERE / "out" / "ball-finder" / ("%s_sam3_1" % clip), centre=centre)
    ball.solve, ball.report = solve, report
    if r["calls"]:
        raise SystemExit("%s: an answer was missing" % clip)
    return r, dict(kept, given=given)


def open_balls(clip):
    """The masks, from contact on, that show a whole round ball: [(outline, expected radius, clip, mask)]"""
    k = run(clip, "circle")[1]
    out = []
    for c in [c for look in k.get("todo", []) for c in look["found"]]:
        if c.get("streak") or c.get("ring") is None or "expected" not in c or c["conf"] < 0.5 or c["expected"] < 5:
            continue
        a, b = sorted(cv2.minAreaRect(c["ring"].astype(np.float32))[1])
        area = cv2.contourArea(c["ring"].astype(np.float32))
        if a >= 0.88 * b and area >= 0.93 * np.pi * a * b / 4 and 0.85 < a / 2 / c["expected"] and b / 2 / c["expected"] < 1.15:
            out.append((c["ring"], c["expected"], clip, c))
    return out


# ---- covering up
Z = 48                          # the made-up pictures: pixels per expected radius


def covered(ring, R, share, angle, kind, rng):
    """The outline of what is left when `share` of the ball is hidden from the side `angle`, and the foot that hides it. kind: straight, boot, leak."""
    s, m = Z / R, bc.even(ring).mean(0)
    size = 6 * Z
    disc = np.zeros((size, size), np.uint8)
    cv2.fillPoly(disc, [np.round((ring - m) * s + size / 2).astype(np.int32)], 1)
    yy, xx = np.mgrid[:size, :size] - size / 2
    u = np.array([np.cos(angle), np.sin(angle)])
    along, across = xx * u[0] + yy * u[1], -xx * u[1] + yy * u[0]
    metre = Z / (ball.BALL / 2)
    tilt = rng.uniform(-0.6, 0.6)               # the boot does not lie square to the way it covers

    def cover(d):
        if kind == "straight":
            return along > d
        x, y = along - d - 0.05 * metre, across
        x, y = x * np.cos(tilt) + y * np.sin(tilt), -x * np.sin(tilt) + y * np.cos(tilt)
        return np.hypot(x, np.maximum(np.abs(y) - 0.09 * metre, 0)) < 0.05 * metre if share < 0.45 else (np.hypot(x, np.maximum(np.abs(y) - 0.09 * metre, 0)) < 0.05 * metre) | (x > 0) & (np.abs(y) < 0.14 * metre)
    lo, hi = -2.0 * Z, 2.0 * Z
    for _ in range(14):
        d = (lo + hi) / 2
        lo, hi = (d, hi) if (disc & cover(d)).sum() > share * disc.sum() else (lo, d)
    left = disc & ~cover(d)
    if kind == "leak":                          # the mask runs on over a piece of the boot
        edge = u * d + np.array([-u[1], u[0]]) * rng.choice([-1, 1]) * 0.6 * Z
        left |= (cover(d) & (np.hypot(xx - edge[0], yy - edge[1]) < 0.55 * Z)).astype(np.uint8)
    left = (cv2.GaussianBlur(left.astype(np.float32), (0, 0), 0.06 * Z) > 0.5).astype(np.uint8)
    rings = cv2.findContours(left, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not rings:
        return None, None
    P = (max(rings, key=cv2.contourArea)[:, 0] - size / 2) / s + m
    n = np.array([-u[1], u[0]])
    foot = [(m + (u * (d + 0.05 * metre) + n * e * 0.10 * metre) / s + rng.normal(0, 0.03, 2) * metre / s) for e in (-1, 1)]       # 3 cm wrong each way
    return P, foot


def synthetic():
    balls = [b for clip in RUNS for b in open_balls(clip)]
    R = np.array([b[1] for b in balls])
    print("%d open balls %s; expected radius %.0f to %.0f px, median %.1f" % (len(balls), {c: sum(b[2] == c for b in balls) for c in RUNS}, R.min(), R.max(), np.median(R)))
    rng, rows = np.random.default_rng(1), []
    for ring, R, clip, _ in balls:
        true, cm = moment(ring), 100 * ball.BALL / 2 / R
        for kind in ("straight", "boot", "leak"):
            for share in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                for angle in rng.uniform(0, 2 * np.pi, 2):
                    P, foot = covered(ring, R, share, angle, kind, rng)
                    for how, size, feet in (("as in the chain", R, [foot]), ("foot not known", R, []), ("size 12% too big", 1.12 * R, [foot]), ("size 12% too small", 0.88 * R, [foot])) if P is not None else ():
                        f = bc.circle(P, size, feet)
                        far = lambda c: float(np.linalg.norm(c - true)) if c is not None else np.nan
                        rows.append((how, kind, share, f["why"], far(moment(P)), far(f["centre"]), cm, clip))
    say = lambda v: "%4.1f (%.1f)" % (np.median(v), np.percentile(v, 90)) if len(v) else "   -"
    print("cm off: median (9 in 10 within). `option`: the circle where it is used, else the centroid")
    for how in ("as in the chain", "foot not known", "size 12% too big", "size 12% too small"):
        for kind in ("straight", "boot", "leak"):
            for share in sorted({x[2] for x in rows}):
                v = [x for x in rows if x[:3] == (how, kind, share)]
                u = [x for x in v if x[3] is None]
                print("%-19s %-8s %2.0f%% | centroid %s = %.1f px | option %s | circle used %3.0f%%: %s = %.1f px, its centroid %s | worse by over 1 cm: %.0f%%" % (how, kind, 100 * share, say([x[4] * x[6] for x in v]), np.median([x[4] for x in v]),
                      say([(x[5] if x[3] is None else x[4]) * x[6] for x in v]), 100 * len(u) / len(v), say([x[5] * x[6] for x in u]), np.median([x[5] for x in u]) if u else np.nan, say([x[4] * x[6] for x in u]), 100 * np.mean([x[3] is None and (x[5] - x[4]) * x[6] > 1 for x in v])))
    print("why not used, and what the circle would have given (as in the chain):")
    for why in sorted({x[3] for x in rows if x[3]}):
        v = [x for x in rows if x[3] == why and x[0] == "as in the chain" and np.isfinite(x[5])]
        print("  %-28s %4d  circle %s  centroid %s" % (why, sum(x[3] == why and x[0] == "as in the chain" for x in rows), say([x[5] * x[6] for x in v]), say([x[4] * x[6] for x in v])))


def blurred():
    """Whole balls smeared along a line, no cover: the true place is the middle of the smear, which the centroid gets right by construction."""
    rng = np.random.default_rng(2)
    balls = [b for clip in RUNS for b in open_balls(clip)]
    for smear in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
        got = []
        for ring, R, _, c in balls:
            for angle in rng.uniform(0, 2 * np.pi, 6):
                u = np.array([np.cos(angle), np.sin(angle)]) * smear * R
                P = cv2.convexHull(np.vstack([ring - u, ring + u]).astype(np.float32))[:, 0]
                f = bc.circle(P, R, [])
                got.append((f["why"], np.linalg.norm(f["centre"] - moment(ring)) * 100 * ball.BALL / 2 / R if f["why"] is None else 0.0))
        u = [x[1] for x in got if x[0] is None]
        print("smeared by %2.0f%% of a ball: circle used %3.0f%%, off by %.1f cm (9 in 10 %.1f)" % (100 * smear, 100 * len(u) / len(got), np.median(u) if u else np.nan, np.percentile(u, 90) if u else np.nan))


def control():
    """Open round balls of the real runs, as they are: circle against centroid."""
    for clip in RUNS:
        v = [b[3] for b in open_balls(clip)]
        d = [(100 * ball.BALL / 2 / c["expected"] * np.linalg.norm(c["circle"]["centre"] - c["centroid"]), np.linalg.norm(c["circle"]["centre"] - c["centroid"])) for c in v if c["centre"] == "circle"]
        size = [np.sqrt(cv2.contourArea(c["ring"].astype(np.float32)) / np.pi) / c["expected"] for c in v]
        print("%-13s %2d open balls, circle used on %2d | apart: median %s, worst %s | radius seen / expected %s" % (NAMES[clip], len(v), len(d), *["%.1f cm (%.1f px)" % f(d) if d else "-" for f in (lambda d: tuple(np.median(d, 0)), max)], np.round(sorted(size), 2)))


def smooth(r, k):
    """How far, in cm, the ball at contact and the points placed one by one in flight lie from the fitted flight (root mean square), and the most."""
    if k.get("v") is None or not r["track"]:
        return None
    P = [np.array(p["position"]) - ball.path(k["X0"], k["v"], p["t"]) for p in r["track"]] + ([k["X"] - k["X0"]] if k["X"] is not None else [])
    d = 100 * np.linalg.norm(P, axis=1)
    return round(float(np.sqrt(np.mean(d ** 2))), 1), round(float(d.max()), 1)


def late(c, X, v):
    """Could a clock error explain this view's miss? -> (milliseconds that bring the ball nearest, cm left then), with the speed just after contact."""
    V = c["look"]["view"]
    o, m = c["xy"] - V.px(X), V.px(X + v / 2000) - V.px(X - v / 2000)          # pixels a millisecond
    t = float(o @ m / max(m @ m, 1e-9))
    return round(t, 1), round(100 * float(np.linalg.norm(o - t * m)) / V.ppm, 1)


def clips():
    OUT.mkdir(parents=True, exist_ok=True)
    keep = {}
    for clip in RUNS:
        print("\n" + NAMES[clip])
        both = {}
        for centre in ball.CENTRES:
            r, k = both[centre] = run(clip, centre)
            c, l = r["contact"] or {}, r["launch"] or {}
            keep["%s %s" % (clip, centre)] = r
            print("  %-8s %s | views %s of %d | miss %s, middle %s cm | ankle to ball %s m | speed %s (give %s) shown %s | path rms, most: %s cm | fails: %s" % (centre, r["verdict"], c.get("n_views"), len(r["views"]), {v["shot"]: v["miss_cm"] for v in r["views"] if v["at_contact"]},
                  c.get("miss_cm"), c.get("from_ankle_m"), l.get("speed_ms"), l.get("give_ms"), l.get("use"), smooth(r, k), [n for n, x in r["checks"].items() if x["ok"] is False] or (r["why"] if r["verdict"] != "good" else "none")))
            if k.get("used") and k["v"] is not None:
                print("           a clock error that would explain the miss, (ms, cm left):", {c["look"]["shot"]: late(c, k["X"], k["v"]) for c in k["used"]})
        for v in both["circle"][0]["views"]:
            print("     shot %d: %s" % (v["shot"], v["centre"]))
        a, b = (both[x][0]["contact"] for x in ball.CENTRES)
        if a and b:
            print("     the ball at contact moves %.1f cm" % (100 * np.linalg.norm(np.subtract(a["position"], b["position"]))))
    (OUT / "clips.json").write_text(json.dumps(keep))


def tile(im, c, R, feet, words, side=300):
    """The mask (yellow), its middle (red cross), the circle and its middle (green), the feet, ankle to toe (blue). 6 balls across. Beside it: the bare picture."""
    grow = side / (12 * R)
    M = np.float32([[grow, 0, side / 2 - grow * c["centroid"][0]], [0, grow, side / 2 - grow * c["centroid"][1]]])
    bare = cv2.warpAffine(im, M, (side, side), flags=cv2.INTER_CUBIC)
    t = bare.copy()
    at = lambda p: tuple(int(round(8 * a)) for a in M @ [p[0], p[1], 1.0])
    cv2.polylines(t, [np.array([at(p) for p in c["ring"]], np.int32)], True, (0, 230, 255), 1, cv2.LINE_AA, 3)
    for a, b in feet:
        cv2.line(t, at(a), at(b), (255, 140, 0), 1, cv2.LINE_AA, 3)
    f = c["circle"]
    if f.get("centre") is not None:
        cv2.circle(t, at(f["centre"]), int(8 * grow * f["r"]), (60, 255, 60), 1, cv2.LINE_AA, 3)
        cv2.drawMarker(t, tuple(a // 8 for a in at(f["centre"])), (60, 255, 60), cv2.MARKER_TILTED_CROSS, 9, 1, cv2.LINE_AA)
    cv2.drawMarker(t, tuple(a // 8 for a in at(c["centroid"])), (60, 60, 255), cv2.MARKER_CROSS, 11, 1, cv2.LINE_AA)
    t = np.hstack([bare, t])
    for n, w in enumerate(words):
        cv2.putText(t, w, (5, 15 + 15 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, w, (5, 15 + 15 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def sheet():
    """most.jpg: the 12 positions used in 3D where circle and centroid differ most. contact.jpg: every mask used at contact, whichever centre it has."""
    OUT.mkdir(parents=True, exist_ok=True)
    most, contact = [], []
    for clip in RUNS:
        r, k = run(clip, "circle")
        for c in k.get("used", []) + [c for c in k.get("chosen", []) if not c.get("streak")]:
            look, R = c["look"], c["expected"]
            cm, full = 100 * ball.BALL / 2 / R * float(np.linalg.norm(c["xy"] - c["centroid"])), cv2.contourArea(c["ring"].astype(np.float32)) / (np.pi * R * R)
            row = (cm, clip, look, c, full, k["given"])
            if any(c is u for u in k["used"]):
                contact.append(row)
                print("%-13s shot %d at contact: mask %.2f of a ball, long side %.2f; %s, moved %.1f cm" % (NAMES[clip], look["shot"], full, c["long"], c["centre"], cm))
            if c["centre"] == "circle":
                most.append(row)
    print("%d positions used got a circle; moved: median %.1f cm, 9 in 10 within %.1f, most %.1f" % (len(most), *np.percentile([x[0] for x in most], [50, 90, 100])))
    for name, rows in (("most", sorted(most, key=lambda x: -x[0])[:12]), ("contact", contact)):
        tiles = []
        for cm, clip, look, c, full, given in rows:
            im = cv2.resize(given["grab"]([look["frame"]])[look["frame"]], (1920, 1080))
            tiles.append(tile(im, c, c["expected"], ball.feet_at(look, given["seq"]), ["%s shot %d, %+d" % (NAMES[clip].replace("í", "i"), look["shot"], look["n"]), "mask %.2f of a ball, %.1f px" % (full, 2 * c["expected"]), "moved %.1f cm: %s" % (cm, c["centre"])]))
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(OUT / (name + ".jpg")), np.vstack([np.hstack(tiles[n:n + 3]) for n in range(0, len(tiles), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def truth():
    """Pulisic with the hand-checked cameras, against the ball's colour track (experiments/ball/ball_track/ball.json): the one place with something other than agreement to compare to."""
    import ball_check
    track = {f["offset"]: np.array(f["xyz"]) for f in json.loads((HERE.parents[1] / "experiments/ball/ball_track" / "ball.json").read_text())["frames"] if f.get("xyz")}
    given = ball_check.pulisic()
    for centre in ball.CENTRES:
        r = ball.place(**given, cache=HERE / "out" / "ball-check" / "cache", centre=centre)
        if r["calls"] or not r["contact"]:
            raise SystemExit("an answer was missing: %s" % r["why"])
        d = [round(100 * float(np.linalg.norm(np.array(p["position"]) - track[p["n"]])), 1) for p in r["track"] if p["n"] in track]
        print("%-8s %s | contact %.1f cm from the track | in flight, cm: %s, middle %.1f | miss %s | speed %s | %s" % (centre, r["verdict"], 100 * np.linalg.norm(np.array(r["contact"]["position"]) - track[0]), d, np.median(d),
              {v["shot"]: v["miss_cm"] for v in r["views"] if v["at_contact"]}, r["launch"] and r["launch"]["speed_ms"], [v["centre"] for v in r["views"]] if centre == "circle" else ""))


def moment(ring):
    m = cv2.moments(np.asarray(ring, np.float32))
    return np.array([m["m10"], m["m01"]]) / m["m00"]


if __name__ == "__main__":
    globals()[sys.argv[1]]()
