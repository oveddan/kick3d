"""Both designs on the picked shots of every clip:  score.py [dev|rest|all] [halving|sheets ...]. Answers already on disk are not asked again. Writes out/<design>.json"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import ask
import designs
import shots


def one(job):
    name, s = job
    trace = []
    frame, sure, log = getattr(designs, name)(s, trace=trace)
    return dict(design=name, clip=s["clip"], n=s["n"], truth=s["truth"], live=s["live"], coarse=s["coarse"], frame=frame, sure=sure, calls=sum(c for c, _ in log), seconds=round(sum(t for _, t in log), 1), trace=trace)


if __name__ == "__main__":
    which, names = sys.argv[1], sys.argv[2:] or ["halving", "sheets"]
    todo = [s for c in shots.clips.NAME for s in shots.shots(c) if which == "all" or (which == "dev") == ((c, s["n"]) in shots.TUNED_ON)]
    for s in todo:
        shots.film(s["clip"])
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(one, [(d, s) for d in names for s in todo]))
    for d in names:
        mine = [r for r in rows if r["design"] == d]
        (shots.OUT / ("%s_%s.json" % (d, which))).write_text(json.dumps(mine))
        for r in mine:
            print(d, r["clip"], r["n"], "truth", r["truth"], "live", r["live"], "->", r["frame"], "" if None in (r["truth"], r["frame"]) else "%+d" % (r["frame"] - r["truth"]), r["sure"], r["calls"], r["seconds"], r["trace"])
        known = [r for r in mine if r["truth"] is not None]
        print("==", d, "given %d/%d, right %d/%d known, %.1f calls and %.0f s a shot" % (sum(r["frame"] is not None for r in mine), len(mine), sum(r["frame"] is not None and abs(r["frame"] - r["truth"]) <= 2 for r in known), len(known), sum(r["calls"] for r in mine) / len(mine), sum(r["seconds"] for r in mine) / len(mine)))
    print(ask.count)
