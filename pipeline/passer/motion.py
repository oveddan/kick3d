"""Levels (a) and (b). The chain's own motion step (pipeline/live/sequence.py, `make`) on another man and another contact: it takes the views, a body to start from,
and, through its `true` argument, cameras and clocks from outside, so nothing in it is changed. That argument was made for scoring; here it carries the
refitted cameras (joint.py) and the clocks of clocks.py. Beside it, a track that uses none of its smoothing: the middle of the hips, met from all views
picture by picture. Shots 8 and 6 stand for 2 and 3: the same recordings, but starting early enough. Writes out/motion.json."""
import itertools
import json
import pickle
import sys
import threading
from concurrent.futures import ProcessPoolExecutor

from shared import OUT, cameras, np, video
import body3d
import ptz_track as track
import sequence
import solve
from cameras import PASS
from clocks import late
from person import BOX, window_cameras
from scipy.optimize import least_squares

SHOTS, BEFORE, AFTER, FPS = (0, 8, 6, 9), 1.5, 0.3, 50.0


def hips(J2, cams, clock, times):
    """No smoothing: at each instant the hips' middle in every view (between two pictures: in proportion) and the point nearest all lines of sight."""
    rows = []
    for t in times:
        lines = {}
        for s in SHOTS:
            at = sorted((clock[s][k], k) for k in J2[s] if k in cams[s])
            c = np.array([a[0] for a in at])
            i = int(np.searchsorted(c, t * FPS - 1e-6))
            if 0 < i < len(at) and c[i] - c[i - 1] <= 3.01:
                w = (t * FPS - c[i - 1]) / (c[i] - c[i - 1])
                q = [J2[s][at[m][1]][0][[11, 12]].mean(0) for m in (i - 1, i)]
                d = [cams[s][at[m][1]].rays(p[None])[0] for m, p in zip((i - 1, i), q)]
                d = d[0] * (1 - w) + d[1] * w
                lines[s] = cams[s][at[i][1]].position, d / np.linalg.norm(d)
        if len(lines) < 2:
            rows.append(None)
            continue

        def meet(use):
            A = sum(np.eye(3) - np.outer(d, d) for _, d in use)
            return np.linalg.solve(A, sum((np.eye(3) - np.outer(d, d)) @ p for p, d in use))
        X = meet(lines.values())
        off = {s: float(np.linalg.norm(np.cross(X - p, d))) for s, (p, d) in lines.items()}
        moved = [float(np.linalg.norm(meet([x for z, x in lines.items() if z != s])[:2] - X[:2])) for s in lines] if len(lines) > 2 else []
        rows.append(dict(t=round(float(t), 4), xyz=np.round(X, 3).tolist(), views=list(lines), miss_cm={s: round(100 * e, 1) for s, e in off.items()}, without_one_view_cm=round(100 * max(moved), 1) if moved else None))
    return rows


if __name__ == "__main__":
    v, stored = video(), cameras()
    fitted = pickle.load(open(OUT / "joint.pkl", "rb"))
    body = json.loads((OUT / "body.json").read_text())["bodies"]["the repeats instead"]
    ranges = {0: [0, 535], 8: [3274, 4037], 6: [2521, 3030], 9: [4038, 4423]}
    cams = {s: {k - PASS[s]: c for k, c in window_cameras(v, fitted, s, PASS[s], 82, 22).items()} for s in SHOTS}
    given = [dict(shot=s, frame=PASS[s], range=ranges[s], camera=track.to_json(cams[s][0]), score=stored[s]["score"]) for s in SHOTS]
    start = dict(joints=[None if p[0] != p[0] else p for p in body["joints"]], views=[dict(shot=s) for s in SHOTS])
    out, kept = {}, {}

    class Shot(sequence.Shot):          # as it is; only remembered, to read its joints afterwards
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            kept[self.shot] = self
    sequence.Shot = Shot
    with ProcessPoolExecutor(4, initializer=solve.warm) as pool:
        for label, shift in (("ball clocks", {s: late(s) for s in SHOTS}), ("no shifts", {s: 0.0 for s in SHOTS})):
            clock = {s: {k: k + shift[s] for k in cams[s]} for s in SHOTS}
            true = {s: {k: (track.to_json(c), clock[s][k]) for k, c in cams[s].items()} for s in SHOTS}
            r = sequence.make(v, given, start, pool, FPS, true, before=BEFORE, after=AFTER)
            print(label, r["verdict"], r["why"], "\n  ", [r["times"][i] for i in (0, -1)] if r["times"] else None, {n: c["value"] for n, c in r["checks"].items() if n != "limbs keep their length"})
            print("  ", [(x["shot"], x["used"], x["why"], x.get("miss_cm"), x["stopped"] if "stopped" in x else None, x.get("pictures_with_joints")) for x in r["views"]], r.get("kicking_foot"))
            out[label] = {k: x for k, x in r.items() if k != "views"}
            out[label]["views"] = [{k: x for k, x in w.items() if k not in ("cameras", "camera")} for w in r["views"]]
            J2 = {s: dict(kept[s].joints) for s in SHOTS}
            times = np.arange(-75, 16) / FPS
            h = hips(J2, cams, clock, times)
            m = [x for x in h if x]
            each = {s: round(float(np.median([x["miss_cm"][s] for x in m if s in x["miss_cm"]])), 1) for s in SHOTS}
            print("   hips", len(m), "of", len(h), "miss cm", each, "worst", max(max(x["miss_cm"].values()) for x in m), "without one view cm, middle and worst", np.median([x["without_one_view_cm"] for x in m if x["without_one_view_cm"]]), max(x["without_one_view_cm"] or 0 for x in m))
            out[label]["hips"], out[label]["hips_miss_cm"] = m, each
    (OUT / "motion.json").write_text(json.dumps(out))
    pickle.dump(({s: {k: track.to_json(c) for k, c in w.items()} for s, w in cams.items()}, {s: {k: (q.tolist(), c.tolist()) for k, (q, c) in j.items()} for s, j in J2.items()}), open(OUT / "motion_in.pkl", "wb"))
