"""Test 2: the kick shots without a camera, solved from the stored body of the other views. -> refused.json, work/pictures/, work/sheet_*.jpg
    pipeline/workflow/.venv/bin/python -B pipeline/live/cam_from_body/refused.py        (after hold.py)"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "1")
import cv2
import numpy as np

import fit as F
from collect import LOOKS, ROOT, RUN, stored, videos
from hold import accepted, arrays, looked, of_person, solve_view

PICS = LOOKS.parent / "pictures"
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (5, 11), (6, 12), (5, 6), (11, 12), (15, 17), (16, 18)]


def paint_check(im, camera):
    """What judge.py's evidence can say: the body camera pulled onto paint near its lines (cam/elsewhere.py settle), and the share of paint under it."""
    import solve
    solve.warm()
    import assign as A
    import elsewhere
    import ptz_track as track
    try:
        q = A.score(A.Evidence(im), track.from_json(camera), 5.0)
        r = elsewhere.settle(im, camera)
        return dict(paint_share=None if q["P"] is None else round(float(q["P"]), 2), settled=r["accepted"], markings=r["markings"], pull_px=r["pull_px"], why=r["why"])
    except Exception as error:  # noqa: BLE001
        return dict(failed=repr(error)[:150])


def sketch(im, g, X, xy, text):
    import solve
    solve.warm()
    from common import cam_of
    from draw import draw
    out = im.copy()
    try:
        draw(out, cam_of(g["camera"]), (0, 255, 255), 2)
    except Exception:  # noqa: BLE001
        pass
    c = g["camera"]
    p = F.project(np.array(c["position"]), np.array(c["rotation"]), c["focal"], np.nan_to_num(X))
    ok = ~np.isnan(X[:, 0])
    pt = lambda q: tuple(int(np.clip(v, -9999, 9999)) for v in q)       # noqa: E731
    for a, b in BONES:
        if ok[a] and ok[b]:
            cv2.line(out, pt(p[a]), pt(p[b]), (255, 90, 0) if a % 2 else (0, 140, 255), 3, cv2.LINE_AA)
    for q in xy[5:]:
        if not np.isnan(q[0]):
            cv2.circle(out, pt(q), 5, (255, 255, 255), 2, cv2.LINE_AA)
    for i, t in enumerate(text):
        for col, th in (((0, 0, 0), 7), ((255, 255, 255), 2)):
            cv2.putText(out, t, (20, 45 + 42 * i), 0, 1.15, col, th, cv2.LINE_AA)
    return out


def job(a):
    clip, n, frame, body, seq, im = a
    X, m = arrays(body, seq)
    t = time.time()
    r = looked(clip, n)
    if r is None:
        return clip, n, dict(failed="no joints"), None
    got = solve_view(clip, n, X, m)
    if not got["used"]:
        return clip, n, dict(failed="no fit"), im
    out = dict(used=got["used"], stops=r["stops"], background=r["background"], pictures_background=len(r["H"]))
    for f in "ABC":
        if got.get(f):
            g, why = got[f], accepted(got[f])
            out[f] = dict({k: g.get(k) for k in ("camera", "naming", "miss_px", "miss_pct", "distance", "sd_rel", "other", "speed", "shift", "pictures", "by_name", "cost")}, why_not=why)
    g = got[got["used"]]
    out["paint"] = paint_check(im, g["camera"])
    p = g["camera"]["position"]
    q = r["people"][got["A"]["person"]]
    out["seconds"] = round(time.time() - t, 1)
    pic = sketch(im, g, X, of_person(q)[0], ["%s shot %d (%s) %s" % (clip, n, got["used"], "ACCEPTED" if not accepted(g) else "refused: " + "; ".join(accepted(g))), "at %.0f %.0f %.0f m, %.0f m away (sd %.0f%%), f %.0f, fit %.1f%%, x%.2f" % (*p, g["distance"], 100 * min(9.99, g["sd_rel"]), g["camera"]["focal"], g["miss_pct"], g.get("speed") or 1)])
    return clip, n, out, pic


def main():
    from finish import stored_video
    PICS.mkdir(parents=True, exist_ok=True)
    V, jobs = videos(), []
    for c in RUN:
        S, video = stored(c), stored_video(V[c])
        for n, f in sorted(S["contact"].items()):
            if n not in S["cams"]:
                im = video.grab([f])[f]
                jobs.append((c, n, f, S["body"], S["seq"], im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080))))
    out, pics = {}, []
    with ProcessPoolExecutor(10) as run:
        for c, n, r, pic in run.map(job, jobs):
            out.setdefault(c, {})[str(n)] = r
            print(c, n, r.get("failed") or (r["used"], r[r["used"]]["why_not"], r["paint"]), flush=True)
            if pic is not None:
                cv2.imwrite(str(PICS / ("%s_%d.jpg" % (c, n))), pic, [cv2.IMWRITE_JPEG_QUALITY, 88])
                pics.append(cv2.resize(pic, (960, 540), interpolation=cv2.INTER_AREA))
    for k in range(0, len(pics), 8):
        t = pics[k:k + 8]
        t += [np.zeros_like(t[0])] * (-len(t) % 2)
        cv2.imwrite(str(LOOKS.parent / ("sheet_refused_%d.jpg" % (k // 8 + 1))), np.vstack([np.hstack(t[i:i + 2]) for i in range(0, len(t), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    Path(__file__).with_name("refused.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item()) + "\n")


if __name__ == "__main__":
    main()
