"""The saved design as one hosted request a shot:  run_exact.py [clip:n ...], or all picked shots. Frames are cut here and sent as pictures. Writes out/exact/<clip>_<n>.json"""
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import ask
import cv2
import designs
import shots

HERE = shots.HERE
SPEC = json.loads((HERE / "kick3d-contact-exact.json").read_text())
SIZES, MOST = ((1280, 80), (1280, 60), (960, 80), (960, 60)), 14e6      # the first that fits: a request of 19 MB (14 MB of JPEG) was taken, one of 24 MB refused with HTTP 413
KEEP = shots.OUT / "exact"


def one(s):
    path = KEEP / ("%s_%d.json" % (s["clip"], s["n"]))
    if path.is_file():
        return json.loads(path.read_text())
    clip = lambda f: int(min(max(round(f), s["a"]), s["b"]))      # noqa: E731
    numbers = list(range(clip(s["coarse"] - designs.BACK * s["fps"]), clip(s["coarse"] + designs.AHEAD * s["fps"]) + 1))
    t = time.time()
    g = shots.film(s["clip"]).grab(numbers, SIZES[0][0])
    for width, quality in SIZES:
        pictures = [ask.jpg(g[f] if g[f].shape[1] <= width else cv2.resize(g[f], (width, round(width * g[f].shape[0] / g[f].shape[1])), interpolation=cv2.INTER_AREA), quality) for f in numbers]
        if sum(map(len, pictures)) <= MOST:
            break
    cutting = time.time() - t
    rows, seconds = ask.post(SPEC, {"frames": [ask.b64(p) for p in pictures], "numbers": numbers, "words": s["about"] or ""}, 600)
    r = rows[0]
    for name in ("search_sheet", "last_sheet"):
        if r.get(name):
            (KEEP / ("%s_%d_%s.jpg" % (s["clip"], s["n"], name))).write_bytes(base64.b64decode(r[name]["value"]))
    out = dict(clip=s["clip"], n=s["n"], truth=s["truth"], live=s["live"], coarse=s["coarse"], frames=len(numbers), size=[width, quality], megabytes=round(sum(map(len, pictures)) / 1e6, 1), rows=len(rows),
               cut_seconds=round(cutting, 1), seconds=round(seconds, 1), **{k: r[k] for k in ("frame", "confidence", "kicker_box", "why")})
    path.write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    KEEP.mkdir(parents=True, exist_ok=True)
    todo = [s for c in shots.clips.NAME for s in shots.shots(c) if not sys.argv[1:] or "%s:%d" % (c, s["n"]) in sys.argv[1:]]
    for s in todo:
        shots.film(s["clip"])

    def safe(s):
        try:
            return one(s)
        except RuntimeError as e:
            return dict(clip=s["clip"], n=s["n"], error=str(e)[:500])
    with ThreadPoolExecutor(3) as pool:
        for r in pool.map(safe, todo):
            print(r, flush=True)
    print(ask.count)
