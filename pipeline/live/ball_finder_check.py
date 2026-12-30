#!/usr/bin/env python3
"""Who should look for the ball: SAM 3, our detector, or both? Runs only the ball step, on stored runs of all seven clips. The numbers of ball_finder.md.

    KICK3D_KEYHELPER=http://127.0.0.1:8798 pipeline/workflow/.venv/bin/python -B pipeline/live/ball_finder_check.py try N [clip ...]     one timed try of sam3 and of both; nothing reused
    ... unseen [clip ...]     `detector` and `both` with a detector that never saw the clip; SAM 3's answers are those of try 1, so there is no time
    ... table                 what is stored

`detector` is not asked separately: it is the first half of `both`, so its answers and the time to get them are those of `both`, and only its own 3D is run again.
Stops before the key helper has fewer than LEAVE calls left. Writes to pipeline/live/out/ball-finder/."""
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ball  # noqa: E402

OUT, LEAVE = HERE / "out" / "ball-finder", 120
AFTER = "cam-diagnosis/body-after/"         # the 3D steps run again with the cameras of cam/elsewhere.py
RUNS = {"yamal": "cam-check-yamal", **{n: AFTER + n for n in ("pulisic", "ronaldo", "seriea", "bellingham", "vinicius", "debruyne")}}
MOST = 200                                  # calls one clip's try can take, about
F1, F2 = ("3d-sports/kick-pose-v9-ball-f%d-2-rfdetr-small-t1" % k for k in (1, 2))
UNSEEN = {"seriea": F1, "bellingham": F1, "pulisic": F1, "debruyne": F2, "ronaldo": F2, "yamal": ball.DETECTOR}      # training/ball_detector/build.py: who never saw whom


def left():
    s = ball.client.status()["services"]["roboflow"]
    return s["limit"] - s["calls"]


def keep(clip, kind, n, r, **more):
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(dict(clip=clip, kind=kind, n=n, at=time.strftime("%H:%M:%S"), **more, event=r)) + "\n")
    c, l = r["contact"] or {}, r["launch"] or {}
    print(clip, kind, n, r["verdict"], "views", c.get("n_views"), "of", len(r["views"]), "miss", c.get("miss_cm"), "speed", l.get("speed_ms"), l.get("use"), "| %.1f s" % r["seconds"], "detector", r["detector_calls"], "sam3", r["sam3_calls"],
          r.get("backup"), r.get("spent"), r["why"], {v["shot"]: v["why"] for v in r["views"] if not v["at_contact"]}, more, flush=True)


def one_try(n, clip):
    given = ball.stored(HERE / "out" / RUNS[clip])
    for finder in ("sam3", "both") if n % 2 else ("both", "sam3"):
        folder = OUT / ("%s_%s_%d" % (clip, finder, n))
        if folder.exists():
            raise SystemExit("%s is there already: a try must start with nothing" % folder)
        r = ball.place(**given, cache=folder, finder=finder)
        keep(clip, finder, n, r)
        if finder == "both" and r.get("spent") and not r["backup"]["detector_failed"]:
            d = ball.place(**given, cache=folder, finder="detector")
            if d["calls"]:
                raise SystemExit("the detector was asked again")
            keep(clip, "detector", n, dict(d, detector_calls=r["detector_calls"], seconds=round(r["spent"]["pictures and the detector"] + d["spent"]["3D"], 2)))


def wake():
    """One call to each model, timed: the detector's first call after a rest is slow."""
    grass = ball.np.full((400, 400, 3), (60, 140, 60), ball.np.uint8)
    for who in (ball.Detector(), ball.Sam(), ball.Detector(), ball.Sam()):
        t = time.time()
        who.masks(grass)
        print("%s: one call, %.2f s" % (who.name, time.time() - t), flush=True)


def unseen(clip):
    """Pictures from before contact are not asked about: nothing in the 3D step uses their masks."""
    given, folder = ball.stored(HERE / "out" / RUNS[clip]), OUT / ("%s_unseen" % clip)
    shutil.copytree(OUT / ("%s_sam3_1" % clip), folder, dirs_exist_ok=True)
    ball.DETECTOR, plain, asked, sam = UNSEEN[clip], ball.ask, [], ball.Sam.masks
    ball.ask = lambda look, who: plain(look, who) if look["n"] >= 0 or who.name == "SAM 3" else ([], 0)
    ball.Sam.masks = lambda self, part: (asked.append(1), sam(self, part))[1]
    for finder in ("detector", "both"):        # in this order: `both` does not wait for a model that is waking up
        asked.clear()
        r = ball.place(**given, cache=folder, finder=finder)
        keep(clip, "unseen " + finder, 1, r, model=ball.DETECTOR, sam3_answers=len(asked))
    ball.ask, ball.Sam.masks = plain, sam


def table():
    rows = {}
    for line in (OUT / "results.jsonl").read_text().splitlines():
        x = json.loads(line)
        rows.setdefault((x["clip"], x["kind"]), []).append(x)
    for clip in RUNS:
        for kind in ("sam3", "detector", "both", "unseen detector", "unseen both"):
            if kind.startswith("unseen") and (clip, kind) in rows:
                rows[clip, kind] = rows[clip, kind][-1:]
            for x in rows.get((clip, kind), [])[:1]:
                all_of = [y["event"] for y in rows[clip, kind]]
                s = sorted(e["seconds"] for e in all_of)
                say = {(e["verdict"], (e["contact"] or {}).get("n_views"), (e["contact"] or {}).get("miss_cm"), (e["launch"] or {}).get("speed_ms"), (e["launch"] or {}).get("use")) for e in all_of}
                print("%-10s %-15s" % (clip, kind), sorted(say, key=str), "| s: %.1f" % statistics.median(s), s, "| detector", [e["detector_calls"] for e in all_of], "sam3", [e["sam3_calls"] or y.get("sam3_answers", 0) for e, y in zip(all_of, rows[clip, kind])],
                      "|", [(e["backup"]["views"], e["backup"]["everything"], e["backup"]["failed"], e["backup"]["detector_failed"]) for e in all_of if e.get("backup")])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    what, more = sys.argv[1], sys.argv[2:]
    n = int(more.pop(0)) if what == "try" else None
    if what == "table":
        return table()
    if what == "try":
        wake()
    for clip in more or RUNS:
        if left() < LEAVE + MOST * (what == "try" and clip != "vinicius"):
            raise SystemExit("stopped before %s: the key helper has %d calls left" % (clip, left()))
        one_try(n, clip) if what == "try" else unseen(clip)
    print("calls left at the helper:", left())


if __name__ == "__main__":
    main()
