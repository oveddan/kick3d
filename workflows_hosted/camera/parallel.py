"""Five views at once: does the hosted solver slow down?   And where between 15 and 30 MB does a request become too large?"""
import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor

import solver_block
from send import HERE, ROOT, post, spec

MARKS = json.loads((ROOT / "autocam/work/learned.json").read_text())["MV"]
code, _ = solver_block.code()
out = {}


def one(n):
    text = base64.b64encode((ROOT / ("autocam/work/frames/%s.png" % n)).read_bytes()).decode()
    s, a, t = post("at once " + n, spec(code, ["picture", "marks"], ["camera"], "run_text"), {"picture": text, "marks": MARKS[n]})
    return n, s, a["camera"].get("accepted") if s == 200 else a[:300], a["camera"].get("solve_s") if s == 200 else None, t


t = time.time()
with ThreadPoolExecutor(5) as pool:
    out["five at once"] = list(pool.map(one, ["ronaldo_431", "ronaldo_1176", "ronaldo_1458", "pulisic_273", "pulisic_3206"]))
out["all five, s"] = round(time.time() - t, 1); print(out, flush=True)
for mb in (19.5, 21.5, 25):
    s, a, sec = post("input %g MB" % mb, spec("def run(self, n):\n    return {'n': len(n)}\n", ["n"], ["n"]), {"n": "a" * int(mb * 1e6)})
    out["body of %g MB" % mb] = [s, str(a)[:200], sec]; print(mb, s, str(a)[:200], sec, flush=True)
    if s != 200: break
(HERE / "out/parallel.json").write_text(json.dumps(out, indent=1))
