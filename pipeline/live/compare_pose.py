#!/usr/bin/env python3
"""Both pose models, each with the ways to settle left and right, on the two stored kicks. Scoring only.

    KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python -B pipeline/live/compare_pose.py      needs pipeline/live/vitpose_server.py running

The models' answers are kept in pipeline/live/out/pose_answers/, so every row sees the same joints and a second run asks nobody.
Pulisic: hand-solved cameras, against the hand-marked 3D body. Yamal: the stored run, no 3D truth.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2  # noqa: E402
import body3d  # noqa: E402
import joints  # noqa: E402
import score3d  # noqa: E402

RUN = HERE.parents[1] / "app/explorer/runs/20261223-133942-33acf0"
KEPT = HERE / "out" / "pose_answers"


def yamal_views():
    events = [json.loads(x) for x in (RUN / "events.jsonl").read_text().splitlines()]
    cuts, views = [e for e in events if e["step"] == "cuts"][-1], []
    contact = {e["shot"]: e["frame"] for e in events if e["step"] == "contact"}
    for e in events:
        if e["step"] == "camera" and e["accepted"] and e["frame"] == contact[e["shot"]]:
            n, picture = e["shot"], cv2.imread(str(RUN / ("contact_%d.jpg" % e["shot"])))
            box = joints.box_at(json.loads((RUN / ("trace_%d.json" % n)).read_text()), cuts["shots"][n], e["frame"], cuts["fps"], picture.shape[1::-1])
            views.append(dict(shot=n, camera=e["camera"], score=e["score"], picture=picture, box=box))
    return sorted(views, key=lambda v: v["shot"])


def people(clip, v, pose):
    f = KEPT / ("%s_%s_%s.json" % (clip, v["shot"], pose))
    if not f.is_file():
        r = joints.look_with(pose, v["picture"], v["box"])
        if r["pose"] != pose:
            raise SystemExit(r["note"])
        KEPT.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps([dict(p, xy=np.array(p["xy"]).tolist(), conf=np.array(p["conf"]).tolist()) for p in r["people"]]))
    k = np.array([1920 / v["picture"].shape[1], 1080 / v["picture"].shape[0]])
    return [dict(p, xy=np.array(p["xy"]) * k, conf=np.array(p["conf"])) for p in json.loads(f.read_text())]


if __name__ == "__main__":
    for clip, views in (("pulisic", score3d.hand_views()), ("yamal", yamal_views())):
        for pose in ("rfdetr", "vitpose"):
            seen = [dict(v, people=people(clip, v, pose)) for v in views]
            print("\n#### %s, %s: people per view %s" % (clip, joints.LABEL[pose], [len(v["people"]) for v in seen]))
            for naming in ("given", "old", "search"):
                r = body3d.solve(seen, naming)
                print("\n== %s | %s | naming: %s" % (clip, joints.LABEL[pose], naming))
                if clip == "pulisic":
                    score3d.show(r)
                else:
                    print("verdict:", r["verdict"], "| doubtful:", r["doubtful"])
                    for v in r["views"]:
                        print("  view %-3s" % v["shot"], {k: v.get(k) for k in ("used", "why", "joints_used", "miss_px", "miss_pct", "miss_cm", "turn", "naming")})
                for n, c in r["checks"].items():
                    print("  %-4s %s: %s" % ({True: "ok", False: "FAIL", None: "-"}[c["ok"]], n, c["value"]))
                print("  naming:", json.dumps(r.get("naming")))
