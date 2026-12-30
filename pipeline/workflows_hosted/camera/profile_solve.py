"""Where does the solver's time go? One laptop core, the ten contact frames, no change to pipeline/live/cam: its functions are wrapped with a clock.
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/camera/profile_solve.py      -> out/profile_solve.json"""
import json
import os
import sys
import time
from pathlib import Path

for k in ("OMP", "OPENBLAS", "MKL"):
    os.environ[k + "_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "live/cam"))
import solve  # noqa: E402

solve.warm()
import cv2  # noqa: E402
import assign as A  # noqa: E402
import judge as J  # noqa: E402
import learned_solve as B  # noqa: E402

FRAMES = ["ronaldo_431", "ronaldo_1176", "ronaldo_1458", "ronaldo_2704", "ronaldo_3160", "pulisic_273", "pulisic_2664", "pulisic_3206", "pulisic_3654", "pulisic_3912"]
MARKS = json.loads((ROOT / "autocam/work/learned.json").read_text())["MV"]
LOG = []        # (function, seconds, the function that called it)
STACK = []


def clock(module, name, label=None):
    f = getattr(module, name)
    label = label or name

    def g(*a, **k):
        STACK.append(label); t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            STACK.pop(); LOG.append((label, time.perf_counter() - t, STACK[-1] if STACK else ""))
    setattr(module, name, g)


clock(A, "Evidence"); clock(A, "detect"); clock(A, "uprights"); clock(B, "starts"); clock(B, "by_names"); clock(B, "polish")
clock(A, "snap_refine"); clock(A, "score"); clock(solve, "choose"); clock(J, "judge"); clock(J, "resolve", "resolve (left-out)"); clock(J, "spread")
clock(B, "resolve", "resolve (start)"); clock(A, "resolve", "resolve (inside a try)"); clock(A.paint, "snap", "paint.snap"); clock(A, "name_lines")
clock(cv2, "solvePnPGeneric", "PnP")

rows = {}
for n in FRAMES:
    im = cv2.imread(str(ROOT / ("autocam/work/frames/%s.png" % n)))
    LOG.clear(); t = time.perf_counter(); a = solve.solve("learned", im, MARKS[n]); total = time.perf_counter() - t
    s = {}
    for name, sec, parent in LOG:
        s.setdefault(name + (" < " + parent if parent else ""), []).append(sec)
    rows[n] = dict(total=round(total, 2), accepted=a["accepted"], why=a["why"], parts={k: dict(calls=len(v), sum=round(sum(v), 3), longest=round(max(v), 3)) for k, v in s.items()})
    top = lambda k: sum(sum(v) for q, v in s.items() if q.split(" < ")[0] == k)    # noqa: E731
    big = lambda k: max([max(v) for q, v in s.items() if q.split(" < ")[0] == k] or [0])    # noqa: E731
    cnt = lambda k: sum(len(v) for q, v in s.items() if q.split(" < ")[0] == k)    # noqa: E731
    print("%-13s total %.2f | evidence %.2f | starts %.2f (PnP %d calls %.2f, resolve %d %.2f) | by_names %d: %.2f, longest %.2f | polish %.2f (snap_refine %d: %.2f, longest %.2f) | choose %.2f (left-out %d: %.2f)" % (
        n, total, top("Evidence"), top("starts"), cnt("PnP"), top("PnP"), cnt("resolve (start)"), top("resolve (start)"), cnt("by_names"), top("by_names"), big("by_names"),
        top("polish"), cnt("snap_refine"), top("snap_refine"), big("snap_refine"), top("choose"), cnt("resolve (left-out)"), top("resolve (left-out)")), flush=True)
(HERE / "out/profile_solve.json").write_text(json.dumps(rows, indent=1))
