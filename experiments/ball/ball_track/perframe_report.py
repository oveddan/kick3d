"""Player check and timing scan for the per-frame cameras.   uv run python experiments/ball/ball_track/perframe_report.py
Writes experiments/ball/ball_track/perframe/player_check.json: by-eye marks vs projected 3D joints (scene/kick.json, not refitted) through the
cameras before (experiments/ball/ball_track/cameras.before-perframe.json) and after (experiments/ball/ball_track/cameras.json), per view: median and worst in px and %
of his height; and, for the slowed replays (goal, low), the median error when real_offset is shifted by -6..+6 frames per
stretch, cameras fixed."""
import json
import numpy as np
import playercheck as plc

ROOT = plc.ROOT
OUT = ROOT / "experiments/ball/ball_track/perframe/player_check.json"
STRETCH = {"goal": [(-125, 100)], "low": [(-125, -60), (-20, 100)]}


def main():
    B = plc.load_body(); marks = plc.load_marks()
    res = {}
    for tag, f in (("before", ROOT / "experiments/ball/ball_track/cameras.before-perframe.json"), ("after", ROOT / "experiments/ball/ball_track/cameras.json")):
        cams, real = plc.cams_from(f)
        res[tag] = plc.summary(plc.errors(cams, marks, real, B))
        if tag == "after":
            scan = {}
            for v, parts in STRETCH.items():
                for a, b in parts:
                    rows = []
                    for dt in np.arange(-6, 6.01, 0.5):
                        r2 = {v: {k: (t + dt if (t is not None and a <= k <= b) else t) for k, t in real[v].items()}}
                        e = plc.errors({v: cams[v]}, [m for m in marks if m[0] == v and a <= m[1] <= b], r2, B).get(v, [])
                        if e:
                            rows.append((float(dt), round(float(np.median([x[2] for x in e])), 2)))
                    if rows:
                        best = min(rows, key=lambda r: r[1]); zero = dict(rows)[0.0]
                        scan[f"{v} {a}..{b}"] = dict(best_shift=best[0], median_px_at_best=best[1], median_px_at_0=zero, curve=rows)
            res["timing_scan"] = scan
    OUT.write_text(json.dumps(res, indent=1))
    for v in res["after"]:
        print(v, "before", res["before"].get(v), "\n     after ", res["after"][v])
    for s, d in res["timing_scan"].items():
        print("timing", s, {k: d[k] for k in ("best_shift", "median_px_at_best", "median_px_at_0")})


if __name__ == "__main__":
    main()
