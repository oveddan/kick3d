"""The solver's independent pieces on many cores, against the serial solver: ten contact frames, laptop and hosted, every timing twice.
    KICK3D_KEYHELPER=... pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/camera/parallel_solve.py [laptop | hosted | clip | table]      -> out/parallel_solve.json"""
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import solver_block
from send import HERE, ROOT, post, spec

OUT = HERE / "out/parallel_solve.json"
FRAMES = ["ronaldo_431", "ronaldo_1176", "ronaldo_1458", "ronaldo_2704", "ronaldo_3160", "pulisic_273", "pulisic_2664", "pulisic_3206", "pulisic_3654", "pulisic_3912"]
SERIAL = 'a = solve.solve("learned", cv2.imread(sys.argv[2] + "/picture.png"), json.load(open(sys.argv[2] + "/marks.json")))\nprint("ANSWER" + json.dumps(dict(a, import_s=round(u - t, 2), solve_s=round(time.time() - u, 2))))'
PARALLEL = 'import parallel_run\na = parallel_run.solve(cv2.imread(sys.argv[2] + "/picture.png"), json.load(open(sys.argv[2] + "/marks.json")), %d)\nparallel_run.finish("ANSWER" + json.dumps(dict(a, import_s=round(u - t, 2), solve_s=round(time.time() - u, 2))))'


def parallel_code(workers=16):
    """solver_block's block with one file more and one call changed."""
    code, _ = solver_block.code()
    head, rest = code.split("\n", 1)
    assert rest.count(SERIAL) == 1 and head.startswith("FILES = {")
    files = dict(eval(head[8:]), **{"live/cam/parallel_run.py": (ROOT / "live/cam/parallel_run.py").read_text()})
    return "FILES = " + repr(files) + "\n" + rest.replace(SERIAL, PARALLEL % workers)


def inputs(n):
    marks = json.loads((ROOT / "autocam/work/learned.json").read_text())["MV"][n]
    return {"picture": base64.b64encode((ROOT / ("autocam/work/frames/%s.png" % n)).read_bytes()).decode(), "marks": marks}


def laptop(code, n):
    here = {}
    exec(code, here)
    x = inputs(n)
    return here["run_text"](None, x["picture"], x["marks"])["camera"]


def hosted(code, n, what):
    s, a, t = post(what + " " + n, spec(code, ["picture", "marks"], ["camera"], "run_text"), inputs(n))
    return dict(a["camera"], request_s=t) if s == 200 else {"error": [s, a]}


def apart(a, b):
    """Two camera records: metres between their places, degrees between their directions, and the change of focal length in parts per million."""
    if not a or not b:
        return None if a or b else "no camera in either"
    turn = 2 * np.arcsin(np.linalg.norm(np.array(a["rotation"]) - b["rotation"]) / np.sqrt(8))       # exact for tiny angles, where the arc cosine of the trace is not
    return dict(m=round(float(np.linalg.norm(np.array(a["position"]) - b["position"])), 4), deg=round(float(np.degrees(turn)), 4), focal_ppm=round(abs(a["focal"] / b["focal"] - 1) * 1e6, 1), same_digits=a == b)


def table(rows):
    f = lambda v, k: "/".join("%5.1f" % x[k] if k in x else "  err" for x in v)     # noqa: E731
    print("frame          laptop 1 core | laptop parallel | hosted 1 core (request) | hosted parallel (request) | accepted | parallel against serial")
    for n in FRAMES:
        r = rows.get(n, {}); g = lambda k: r.get(k, [])     # noqa: E731
        every = [x for v in r.values() for x in v]
        base = (g("laptop serial") or [{}])[0]
        print("%-13s %s | %s | %s (%s) | %s (%s) | %s | %s" % (n, f(g("laptop serial"), "solve_s"), f(g("laptop parallel"), "solve_s"), f(g("hosted serial"), "solve_s"), f(g("hosted serial"), "request_s"),
              f(g("hosted parallel"), "solve_s"), f(g("hosted parallel"), "request_s"), sorted({str(x.get("accepted")) for x in every}),
              {k: [apart(base.get("found"), x.get("found")) for x in g(k)] for k in ("laptop parallel", "hosted serial", "hosted parallel") if g(k)}))


def main(what):
    rows = json.loads(OUT.read_text()) if OUT.exists() else {}
    if what == "table":
        return table(rows)
    serial, par = solver_block.code()[0], parallel_code()
    if what == "clip":      # every view of a clip at the same time, as the chain would send them: the ten frames, then the ten and three again
        out = {}
        for k in (6, 13):
            t = time.time()
            with ThreadPoolExecutor(k) as pool:
                a = list(pool.map(lambda n: (n, hosted(par, n, "%d at once" % k)), (FRAMES + FRAMES[:3])[:k] if k > 10 else ["ronaldo_431", "ronaldo_1176", "ronaldo_1458", "pulisic_273", "pulisic_2664", "pulisic_3206"]))
            out["%d views at once" % k] = dict(wall_s=round(time.time() - t, 1), views=[dict(frame=n, accepted=x.get("accepted"), solve_s=x.get("solve_s"), request_s=x.get("request_s"), error=x.get("error")) for n, x in a])
            print(json.dumps(out["%d views at once" % k]), flush=True)
        rows["clip"] = rows.get("clip", []) + [out]
    else:
        for n in FRAMES:
            r = rows.setdefault(n, {})
            for k, code in (("serial", serial), ("parallel", par)):
                r[what + " " + k] = [laptop(code, n) if what == "laptop" else hosted(code, n, k) for _ in range(2)]
            print(n, {k: [(x.get("accepted"), x.get("solve_s"), x.get("steps"), x.get("error"), (x.get("why") or [""])[0][:200]) for x in v] for k, v in r.items() if k.startswith(what)}, flush=True)
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if sys.argv[1:] else "table")
