#!/usr/bin/env python3
"""Compare the 3D body with the hand-marked one of the Pulisic clip at the contact instant. Scoring only: run.py never reads this truth.

    KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python -B pipeline/live/score3d.py --hand [vitpose]         steps 5 and 6 with hand-solved cameras and known contact frames
    pipeline/workflow/.venv/bin/python -B pipeline/live/score3d.py pipeline/live/out/<name>/events.jsonl                          a finished run on that clip

With --hand the player's box is the hand-marked body projected into each picture: it says who is meant, as the contact step's box does in a run.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))


def truth():
    d = json.loads((ROOT.parent / "v2/pulisic.json").read_text())
    xyz = d["hand"]["xyz"][d["hand"]["t"].index(0)]
    return dict(zip(d["joints"], np.array(xyz, float)))


def hand_views():
    """The five views with their hand-solved cameras, pictures and boxes; no joints yet."""
    import cv2
    import body3d
    cap, body, views = cv2.VideoCapture(str(ROOT.parent / "video/pulisic-bicycle-kick.mp4")), np.array(list(truth().values())), []
    for name, entries in json.loads((ROOT.parent / "experiments/ball/ball_track/cameras.json").read_text())["views"].items():
        cam = entries["0"]["camera"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, entries["0"]["frame"])
        q = body3d.View(dict(shot=name, people=[], camera=cam)).px(body)
        views.append(dict(shot=name, camera=cam, score=0.7, picture=cap.read()[1], box=[*q.min(0), *q.max(0)]))
    return views


def hand(pose):
    from concurrent.futures import ThreadPoolExecutor
    import body3d
    import joints
    views = hand_views()
    with ThreadPoolExecutor(len(views)) as pool:
        for v, r in zip(views, pool.map(lambda v: joints.look_with(pose, v["picture"], v["box"]), views)):
            v["people"] = r["people"]
            print("view %s: joints from %s%s" % (v["shot"], joints.LABEL[r["pose"]], " (%s)" % r["note"] if r["note"] else ""))
    return body3d.solve(views)


def show(r):
    print("verdict:", r["verdict"], "| views used:", [v["shot"] for v in r["views"] if v["used"]], "|", "; ".join(r["why"]))
    for v in r["views"]:
        print("  view %-6s" % v["shot"], {k: v.get(k) for k in ("used", "why", "joints_used", "miss_px", "miss_pct", "turn", "swapped")})
    if not r["joints"]:
        return
    T, J = truth(), {n: np.array(x) for n, x in zip(r["names"], r["joints"]) if x}
    names = [n for n in r["names"][5:] if n in J]
    cm = {n: 100 * float(np.linalg.norm(J[n] - T[n])) for n in names}
    sure = [n for n in names if n not in r["doubtful"]]
    print("  cm from the hand-marked body:", {n: round(x) for n, x in cm.items()})
    print("  all %d: median %.0f, worst %.0f (%s) | ankles: left %s, right %s" % (len(cm), np.median(list(cm.values())), max(cm.values()), max(cm, key=cm.get),
          *("%.0f" % cm[n] if n in cm else "none" for n in ("left_ankle", "right_ankle"))))
    print("  the %d not marked doubtful: median %.0f, worst %.0f | doubtful: %s" % (len(sure), np.median([cm[n] for n in sure]), max(cm[n] for n in sure), r["doubtful"]) if sure else "  all doubtful")
    move = np.mean([J[n] - T[n] for n in names], 0)
    print("  whole body moved by %.0f cm; median without that shift %.0f" % (100 * np.linalg.norm(move), np.median([100 * np.linalg.norm(J[n] - T[n] - move) for n in names])))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--hand"]:
        show(hand(*(sys.argv[2:] or ["rfdetr"])))
    else:
        show(next(e for e in map(json.loads, open(sys.argv[1])) if e["step"] == "body3d"))
