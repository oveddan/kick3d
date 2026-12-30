#!/usr/bin/env python3
"""The camera step with and without --cam-parallel (and --other-frames), through run.py's own code, on the contact frames of the stored runs. No keys, no outside calls.

    pipeline/workflow/.venv/bin/python -B pipeline/live/cam_parallel_check.py [CLIP ...] [--rounds 2]     runs what is missing, then the table
    pipeline/workflow/.venv/bin/python -B pipeline/live/cam_parallel_check.py table

Two schedules. replay: each shot's camera starts when its contact frame came in the stored run, as in a live run. burst: all shots at once.
Writes only to pipeline/live/out/cam-parallel-check/."""
import argparse
import json
import statistics
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out" / "cam-parallel-check"
CLIPS = {"yamal": ("cam-check-yamal", "7fq5-PfVlCg/source.f299.mp4"), "seriea": ("all-clips/seriea-clean", "4ow3pfN9g88/source.mp4"),
         "bellingham": ("all-clips/bellingham-clean", "yfbTTmvIGG0/source.mp4"), "vinicius": ("all-clips/vinicius-clean", "PfofPAS4M2I/source.mp4"),
         "debruyne": ("all-clips/debruyne-clean", "RNVDMLhgVbk/source.f137.mp4"), "pulisic": ("all-clips/pulisic", "pulisic-bicycle-kick.mp4"),
         "ronaldo": ("all-clips/ronaldo", "Nt8198a0acA/source.f616.mp4")}
WAYS = [(s, o, p) for s in ("replay", "burst") for o in ("off", "on") for p in ("serial", "parallel")]


def one(clip, schedule, other, way, file):
    """One clip, one way, in a fresh process: run.Run as main() makes it, except that nothing outside is asked and the contact frames are given."""
    sys.path[:0] = [str(HERE)]
    import run as chain
    import models
    models.Models = lambda *a: argparse.Namespace(spent=0, calls=0)
    folder, video = CLIPS[clip]
    events = [json.loads(x) for x in (HERE / "out" / folder / "events.jsonl").read_text().splitlines()]
    shots = [e for e in events if e["step"] == "cuts"][-1]["shots"]
    contact = {e["shot"]: (e["frame"], e["t"]) for e in events if e["step"] == "contact" and e["frame"] is not None}
    sys.path[:0] = [str(ROOT / "workflow" / "cuts"), str(ROOT / "step1" / "pick")]       # as in run.main: the clash of the two `common` needs it
    out = file.with_suffix("")
    r = chain.Run(argparse.Namespace(out=out, video=ROOT.parent / "video" / video, cap=0, pose="rfdetr", motion_pose="vitpose", sides="view", before=.5, after=.25,
                                     cam_parallel=way == "parallel", other_frames=other == "on"))
    for w in r.warm:
        w.result()
    for _ in r.video.scan():
        pass
    solves, submit = [], r.cams.submit

    def watched(f, *a, **k):
        job = submit(f, *a, **k)
        if f is chain.cam.solve:
            solves.append((a[0], zlib.crc32(a[1].tobytes()), zlib.crc32(json.dumps(a[2]).encode()), job))
        return job
    r.cams.submit = watched
    first, t0, took = min(t for _, t in contact.values()), time.time(), {}

    def shot(n):
        frame, t = contact[n]
        if schedule == "replay":
            time.sleep(max(0, t0 + t - first - time.time()))
        a = time.time()
        try:
            r.camera(n, shots[n], frame)
        except Exception as error:  # noqa: BLE001        as run.kick
            r.note("camera", shot=n, frame=frame, accepted=False, camera=None, score=None, why=["failed: %s" % str(error)[:200]])
        took[n] = (a - t0, time.time() - t0)
    with ThreadPoolExecutor(48) as pool:
        list(pool.map(shot, contact))
    cams = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
    rows = [dict(kind=k, picture=p, marks=m, **{x: j.result()[x] for x in ("accepted", "score", "why", "choice", "found", "camera", "seconds") if x in j.result()}) for k, p, m, j in solves]
    busy, end = 0, 0
    for a, b in sorted(took.values()):          # the time in which at least one camera was being worked on
        busy += max(0, b - max(a, end)); end = max(end, b)
    file.write_text(json.dumps(dict(busy_s=busy, took=took, cameras={e["shot"]: {k: v for k, v in e.items() if k != "t"} for e in cams}, solves=rows)))
    for pool in (r.cams, r.net):
        for p in list(pool._processes.values()):
            p.kill()
    if way == "parallel":
        r.cams.close()
    chain.os._exit(0)


def answer(c):
    """What a shot's camera event says, without the times."""
    return {k: c.get(k) for k in ("frame", "accepted", "method", "choice", "solved_at", "score", "camera")}


def key(rows):
    return {(r["kind"], r["picture"], r["marks"]): {k: r.get(k) for k in ("accepted", "score", "why", "choice", "found", "camera")} for r in rows}


def table():
    got = {}
    for f in OUT.glob("*.json"):
        clip, schedule, other, way, n = f.stem.split("_")
        got.setdefault((clip, schedule, other), {}).setdefault(way, []).append(json.loads(f.read_text()))
    for schedule in ("replay", "burst"):
        for other in ("off", "on"):
            print("\n%s, --other-frames %s\nclip        shots  same  accepted s/p  step seconds s/p  one shot, middle s/p  worst s/p  rounds" % (schedule, other))
            for clip in CLIPS:
                g = got.get((clip, schedule, other), {})
                if set(g) != {"serial", "parallel"}:
                    continue
                a, every = g["serial"][0], [x for v in g.values() for x in v]
                bad = {n for x in every for n in a["cameras"] if answer(x["cameras"][n]) != answer(a["cameras"][n])}
                why = {n for x in every for n in a["cameras"] if x["cameras"][n].get("why") != a["cameras"][n].get("why")}
                yes = lambda x: sum(c["accepted"] for c in x["cameras"].values())      # noqa: E731
                t = lambda w, f: statistics.median(f([b - s for s, b in x["took"].values()]) for x in g[w])      # noqa: E731
                step = [statistics.median(x["busy_s"] for x in g[w]) for w in ("serial", "parallel")]
                print("%-11s %4d  %4d  %5d / %-5d  %6.1f / %-6.1f  %8.1f / %-8.1f  %6.1f / %-6.1f  %d+%d%s%s" % (
                    clip, len(a["cameras"]), len(a["cameras"]) - len(bad), yes(a), yes(g["parallel"][0]), *step, t("serial", statistics.median), t("parallel", statistics.median),
                    t("serial", max), t("parallel", max), len(g["serial"]), len(g["parallel"]), "  DIFFERENT %s" % sorted(bad) if bad else "", "  other why %s" % sorted(why) if why else ""))
    truth, seen, off, marks = {}, {"learned": 0, "classical": 0}, [], {}
    for (clip, _, _), g in sorted(got.items()):         # every single solve, accepted or not, against the serial one on the same picture and the same marks
        for x in g.get("serial", []):
            for k, v in key(x["solves"]).items():
                if truth.setdefault((clip, k), v) != v:
                    off.append(("serial against serial", clip, k))
    for (clip, _, _), g in sorted(got.items()):
        for x in g.get("parallel", []):
            for k, v in key(x["solves"]).items():
                if (clip, k) not in truth:
                    marks[clip] = marks.get(clip, 0) + 1
                    continue
                seen[k[0]] += 1
                if truth[clip, k] != v:
                    off.append(("parallel against serial", clip, k, truth[clip, k], v))
    print("\nsingle solves compared:", seen, " different pictures:", {k: len({t for t in truth if t[1][0] == k}) for k in seen}, " without a serial partner:", marks, " different answers:", len(off))
    for x in off[:10]:
        print(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--one", nargs=5, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        return one(*args.one[:4], Path(args.one[4]))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.what != ["table"]:
        for n in range(args.rounds):
            for clip in args.what or CLIPS:
                for schedule, other, way in WAYS if n % 2 == 0 else [(s, o, "parallel" if w == "serial" else "serial") for s, o, w in WAYS]:
                    file = OUT / ("%s_%s_%s_%s_%d.json" % (clip, schedule, other, way, n))
                    if not file.exists():
                        t = time.time()
                        with open(file.with_suffix(".log"), "w") as log:
                            code = subprocess.run([sys.executable, "-B", __file__, "--one", clip, schedule, other, way, str(file)], stdout=log, stderr=log).returncode
                        print(file.stem, "exit", code, "%.0f s" % (time.time() - t), "load %.1f" % __import__("os").getloadavg()[0], flush=True)
    table()


if __name__ == "__main__":
    main()
