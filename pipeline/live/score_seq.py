#!/usr/bin/env python3
"""The 3D sequence of the Pulisic kick against the hand-marked 3D body, the hand-checked cameras and the true time maps. Scoring only.

    pipeline/workflow/.venv/bin/python -B pipeline/live/score_seq.py        needs pipeline/live/vitpose_server.py running; about a minute

Twice: with the true cameras and times (only the joints and the 3D are ours), then with only the contact-frame cameras and contact frames given.
Both start from the chain's own 3D body at contact, not from the hand-marked one. The hand-marked body is itself an estimate, a few cm off.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(HERE / "cam")]
import finish  # noqa: E402
import score3d  # noqa: E402
import sequence  # noqa: E402
import solve  # noqa: E402

VIDEO = ROOT.parent / "video/pulisic-bicycle-kick.mp4"
PITCH = np.array([[.06, -9.1, 0], [.06, 9.1, 0], [5.44, -9.1, 0], [5.44, 9.1, 0], [16.44, -20, 0], [16.44, 20, 0], [11, 0, 0], [0, -3.66, 2.44], [0, 3.66, 2.44], [0, -20, 0], [7.5, -7, 0]], float)


def hand_body():
    d = json.loads((ROOT.parent / "v2/pulisic.json").read_text())
    at = [d["joints"].index(n) for n in sequence.NAMES[5:]]
    X = np.array(d["hand"]["xyz"], float)[:, at]
    return lambda t: np.array([[np.interp(t * 60, d["hand"]["t"], X[:, j, i]) for i in range(3)] for j in range(12)])


def show(r, truth, hand, ours):
    print("  verdict %s, %.2f to %.2f s, views at each instant %d to %d | %s" % (r["verdict"], r["times"][0], r["times"][-1], min(r["n_views"]), max(r["n_views"]), "; ".join(r["why"])[:300]))
    J = np.array([[[np.nan] * 3 if p is None else p for p in P[5:]] for P in r["joints"]], float)
    B = np.array([truth(t) for t in r["times"]])
    e = 100 * np.linalg.norm(J - B, axis=2)
    a = e[:, 11]
    print("  12 joints, cm: median %.1f, 9 in 10 within %.0f, worst %.0f (%s) | missing %.0f%%" % (np.nanmedian(e), np.nanpercentile(e, 90), np.nanmax(e), sequence.NAMES[5 + int(np.nanargmax(np.nanmax(e, 0)))], 100 * np.isnan(e).mean()))
    print("  median joint per instant:", " ".join("%.0f" % x for x in np.nanmedian(e, 1)))
    print("  worst joint per instant: ", " ".join("%.0f" % x for x in np.nanmax(e, 1)))
    print("  kicking ankle: median %.1f, worst %.0f:" % (np.nanmedian(a), np.nanmax(a)), " ".join("%.0f" % x for x in a))
    t = np.array(r["times"])[1:]
    near = (t > -0.10) & (t <= 0.02)
    v = [np.linalg.norm(np.diff(x[:, 11], axis=0), axis=1) * 60 for x in (J, B)]
    print("  fastest kicking ankle near contact, m/s: %.1f (hand-marked body %.1f)" % tuple(np.nanmax(np.where(near, x, np.nan)) for x in v))
    if not ours:
        return
    for row in r["views"]:
        if not row["used"]:
            print("  view %s not used: %s" % (row["shot"], row["why"]))
            continue
        px = []
        for f, c in zip(row["frames"], row["cameras"]):
            e = None if f is None else hand[row["shot"]].get(f - row["contact"])
            if e:
                q = []
                for w in (e[0], dict(position=c[:3], rotation=np.reshape(c[3:12], (3, 3)), focal=c[12], k1=c[13])):
                    q.append(sequence.body3d.View(dict(shot="", people=[], camera=w)).px(np.vstack([PITCH, truth(0)])))
                d = np.linalg.norm(q[0] - q[1], axis=1)
                seen = (np.abs(q[0] - [960, 540]) < [960, 540]).all(1)
                px.append((np.median(d[:11][seen[:11]]) if seen[:11].any() else np.nan, np.median(d[11:])))
        px = np.array(px)
        ks = [f - row["contact"] for f in row["frames"] if f is not None]
        slope = np.polyfit(ks, [hand[row["shot"]][k][1] for k in ks], 1)[0]
        clock = sequence.np.polyfit(ks, [x * 60 for x, f in zip(r["times"], row["frames"]) if f is not None], 1)[0]
        print("  view %-6s camera: pitch points median %.1f px, worst %.1f; at the player %.1f, %.1f | real time per picture %.2f (true %.2f), speed %.2f, contact moved by %.2f pictures | miss %.1f cm" % (
            row["shot"], np.nanmedian(px[:, 0]) if (~np.isnan(px[:, 0])).any() else np.nan, np.nanmax(px[:, 0]) if (~np.isnan(px[:, 0])).any() else np.nan, np.median(px[:, 1]), px[:, 1].max(), clock, slope, row["speed"], row["shift"], row["miss_cm"]))


if __name__ == "__main__":
    data = json.loads((ROOT.parent / "experiments/ball/ball_track/cameras.json").read_text())["views"]
    hand = {v: {int(k): (e["camera"], e["real_offset"]) for k, e in es.items()} for v, es in data.items()}
    body = score3d.hand("vitpose")
    video, truth = finish.stored_video(VIDEO), hand_body()
    views = [dict(shot=v, frame=es["0"]["frame"], range=[es["0"]["frame"] - 120, es["0"]["frame"] + 90], camera=es["0"]["camera"], score=0.7) for v, es in data.items()]
    with ProcessPoolExecutor(4, initializer=solve.warm) as pool:
        for name, true in (("true cameras, true times", hand), ("our cameras, our times", None)):
            r = sequence.build(video, views, body, pool, true=true)
            print("\n== %s (%.0f s)" % (name, r["seconds"]))
            if r["joints"]:
                show(r, truth, hand, true is None)
            else:
                print("  refused:", r["why"])
