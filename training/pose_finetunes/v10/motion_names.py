#!/usr/bin/env python3
"""The single pictures of a kick's motion in which a model names the ankles (or knees) the other way round from ViTPose's finished 3D motion, before any correction. Asks nobody at Roboflow:
reads the answers kept by pipeline/live/motion_sides_check.py; needs pipeline/live/vitpose_server.py running.

    pipeline/workflow/.venv/bin/python -B training/pose_finetunes/v10/motion_names.py CLIP NAME ...        NAME: ours (run C), ours-c, c4, or any recorded one   -> motion_names.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parents[2] / "pipeline/live")]
import motion_sides_check as S  # noqa: E402

CONF = .5         # both ankles this sure, or the picture is not counted. 93 pictures on Lamine Yamal, as in pipeline/live/motion_sides.md
PARTS = {"ankles": (15, 16), "knees": (13, 14)}


def other(a, b, part, least):
    """-> True named the other way, False the same, None cannot be told"""
    i = list(PARTS[part])
    if min(a[1][i].min(), b[1][i].min()) < least: return None
    return bool(np.linalg.norm(a[0][i] - b[0][i[::-1]], axis=1).sum() < np.linalg.norm(a[0][i] - b[0][i], axis=1).sum())


def motion(clip, model, pool):
    """Against ViTPose's finished 3D motion, seen in each view: there ViTPose's own wrong single pictures are mended. -> {shot: {picture: (xy, conf)}} twice: the model's own names, and that motion"""
    by = json.loads((S.M.OUT / ("%s-from-vitpose-vitpose.seq.json" % clip)).read_text()); x = np.array(by["times"]); J = np.array([[[np.nan] * 3 if p is None else p for p in P] for P in by["joints"]], float)
    folder = dict((m, f) for m, r, f in S.runs() if r == "1").get(model); id_ = folder / "model.txt" if folder else None; A, B, real = {}, {}, S.sequence.window.settle
    S.joints.ask, S.sequence.HOSTED_WAIT = S.kept, 600.0; S.at.update(folder=folder, may_ask=False); told = S.told(J, x)
    def settle(T, at, times, fps, *rest):
        A.clear(); B.clear()      # only the views of the last round were used
        for t, (s, o) in zip(T, at):
            legs = t.swapped["legs"]; k = S.sequence.body3d.order(0, 1); xy, cf = t.xy.copy(), t.conf.copy(); xy[legs], cf[legs] = xy[legs][:, k], cf[legs][:, k]      # as the model named them
            when = (t.c - o) * s / fps; m = [int(np.argmin(np.abs(x - w))) for w in when]; near = [abs(x[i] - w) <= .5 / fps + 1e-6 for i, w in zip(m, when)]
            A[t.shot] = {q: (xy[n], cf[n]) for n, q in enumerate(t.k)}; B[t.shot] = {q: (c.px(J[m[n]]), np.ones(17) * near[n]) for n, (q, c) in enumerate(zip(t.k, t.cam))}
        return told(T, at, times, fps, *rest)
    S.sequence.window.settle = settle
    try: body, views, film = S.start(clip); r = S.sequence.build(S.M.finish.stored_video(film), views, body, pool, motion=id_.read_text() if id_ and id_.is_file() else model, sides="window")
    except KeyError: pass          # told gives no facts; all that is needed was taken above
    finally: S.sequence.window.settle = real
    return A, B


if __name__ == "__main__":
    clip, names = sys.argv[1], sys.argv[2:]; f = HERE / "motion_names.json"; D = json.loads(f.read_text()) if f.is_file() else {}
    with ProcessPoolExecutor(4, initializer=S.M.solve.warm) as pool:
        list(pool.map(abs, range(8)))
        for m in names:
            A, B = motion(clip, m, pool); row = {}
            for part, least, name in [(p, c, p + n) for p in PARTS for c, n in ((CONF, ""), (0, ", however unsure"))]:
                q = {s: {int(k): other(A[s][k], B[s][k], part, least) if np.isfinite(B[s][k][0][list(PARTS[part])]).all() else None for k in A[s]} for s in A}
                row[name] = dict(verdicts=q, other_way=sum(x is True for v in q.values() for x in v.values()), of=sum(x is not None for v in q.values() for x in v.values()), by_view={s: [sum(x is True for x in v.values()), sum(x is not None for x in v.values())] for s, v in q.items()})
            D["%s %s" % (clip, m)] = row; f.write_text(json.dumps(D, indent=1)); print(clip, m, {k: (v["other_way"], v["of"], v["by_view"]) for k, v in row.items()}, flush=True)
