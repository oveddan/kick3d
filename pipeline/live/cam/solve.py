"""One camera from one picture, in a worker process: solve("learned" | "classical", picture, networks' answer) -> plain dict."""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALT_SCORE = 0.5         # a second-best camera that passes every check is only taken if it explains the picture at least this well


def warm():
    """Loads everything a worker needs. The heavy imports happen here, not when the runner imports this file."""
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    sys.dont_write_bytecode = True
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import assign, judge, learned_solve, draw      # noqa: F401,E401
    return True


def confirm(ev, r, reach=7, most=2.5):
    """The best camera sometimes comes from the detected lines and not from the paint search, and the judge refuses those unread.
    Look for real paint where this camera says the markings are; markings found within `most` px count as confirmed. The camera is not moved."""
    import numpy as np
    import paint
    import assign as A
    feats = {}
    for n in paint.NAMES:
        if n == "corner_arc":
            continue
        try:
            p = paint.snap(ev.im, r["cam"], n, reach=reach)
        except Exception:  # noqa: BLE001
            p = None
        if p is not None and len(p):
            feats[n] = np.asarray(p)[:: max(1, len(p) // 60)]
    per = A.S.per_feature(r["cam"], feats)
    feats = {n: p for n, p in feats.items() if per[n] <= most}
    return dict(r, feats=feats, stage="snapped", per={n: per[n] for n in feats})


def choose(ev, r):
    """(camera record, judgement). First the best-scoring camera, then the same one confirmed on paint, then the next best. The limits are judge.py's."""
    from judge import judge
    j = judge(r)
    if r is None or j["accepted"]:
        return r, dict(j, choice="best")
    if r["stage"] != "snapped":
        c = confirm(ev, r)
        k = judge(c)
        if k["accepted"]:
            return c, dict(k, choice="best, confirmed on paint")
    for other in r["others"]:
        if other["check"]["S"] >= ALT_SCORE:
            k = judge(other)
            if k["accepted"]:
                return other, dict(k, choice="second best")
    return r, j


def about_markings(r, most=12):
    """The markings a camera rests on, for showing: {"markings": {name: [[x, y], ...]}, "on_paint": whether they were confirmed on real paint}.
    At most `most` points each, in pixels of 1920x1080."""
    if r is None:
        return dict(markings={}, on_paint=False)
    import numpy as np
    some = {n: np.asarray(p, float).reshape(-1, 2) for n, p in r["feats"].items()}
    some = {n: p[np.unique(np.linspace(0, len(p) - 1, min(most, len(p))).round().astype(int))] for n, p in some.items() if len(p)}
    return dict(markings={n: p.round(1).tolist() for n, p in some.items()}, on_paint=r["stage"] == "snapped")


def solve(kind, im, rec=None, picture=None):
    warm()
    import cv2
    import assign as A
    import learned_solve as B
    from common import cam_json
    from draw import draw
    t = time.time()
    if im.shape[:2] != (1080, 1920):            # the camera is always given for a 1920x1080 picture
        im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    try:
        ev = A.Evidence(im)
        r = A.classical(im, ev)[0] if kind == "classical" else B.solve(ev, rec)[2]
        r, j = choose(ev, r)
    except Exception as error:  # noqa: BLE001
        return dict(accepted=False, why=[repr(error)[:200]], score=None, camera=None, kind=kind, seconds=round(time.time() - t, 1))
    if j["accepted"] and picture:
        cv2.imwrite(picture, draw(im.copy(), r["cam"], (255, 255, 0), 2), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return dict(accepted=j["accepted"], why=j.get("why"), score=round(r["check"]["S"], 3) if r else None, camera=cam_json(r["cam"]) if j["accepted"] else None, found=cam_json(r["cam"]) if r else None,
                kind=kind, choice=j.get("choice"), seconds=round(time.time() - t, 1), **about_markings(r))


def sketch(im, camera, picture):
    """The picture with a camera's markings drawn on it, for looking at."""
    warm()
    import cv2
    from common import cam_of
    from draw import draw
    im = im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(picture, draw(im.copy(), cam_of(camera), (255, 255, 0), 2), [cv2.IMWRITE_JPEG_QUALITY, 88])
