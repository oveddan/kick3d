"""After the real run: agreement of each decision model with experiments/first_kick/sequence/decision_truth.json (AI agent by eye), whether high probability means
more often right, and stability when the options are listed in reverse order.   uv run -q python experiments/first_kick/sequence/decisions_eval.py [raw_decisions dir]"""
import json, sys
from pathlib import Path
import numpy as np
from seqcommon import SEQ
D = Path(sys.argv[1]) if len(sys.argv) > 1 else SEQ / "raw_decisions"
truth = json.load(open(SEQ / "decision_truth.json"))["crops"]
def load(m, c, var):
    v, k = (c[:-2], int(c[-2:])) if False else (c.rstrip("+-0123456789"), int(c[len(c.rstrip("+-0123456789")):]))
    f = D / f"{m}__{v}__{k:+d}__{var}.json"
    return json.load(open(f))["summary"] if f.exists() else None
for m in ("jev", "gemdec", "luna"):
    rows = []
    for c, t in truth.items():
        s = load(m, c, "fwd")
        if s is None: continue
        for q, y in t.items():
            p = s["noul"].get(q)
            if y is not None and p is not None: rows.append((q, p, y))
    if not rows: print(m, ": no usable answers (format failed or no decisions saved)"); continue
    ok = [(p > .5) == y for _, p, y in rows]; conf = [(p > .9 or p < .1) for _, p, _ in rows]
    hi = [o for o, c in zip(ok, conf) if c]; lo = [o for o, c in zip(ok, conf) if not c]
    print(f"{m}: agree {sum(ok)}/{len(ok)}; confident (p>0.9 or <0.1) {sum(hi)}/{len(hi)} right; not confident {sum(lo)}/{len(lo)} right")
    for q in ("player_present", "whole_body_inside", "defender_covers_hips"):
        r = [(p > .5) == y for qq, p, y in rows if qq == q]; print(f"   {q}: {sum(r)}/{len(r)}")
    st = []
    for f in D.glob(f"{m}__*__rev.json"):
        a = json.load(open(f))["summary"]; b = json.load(open(str(f).replace("__rev", "__fwd")))["summary"]
        for j, pr in a["leg"].items():
            if j in b["leg"] and pr and b["leg"][j]: st.append(max(pr, key=pr.get) == max(b["leg"][j], key=b["leg"][j].get))
        if a["usable"] is not None and b["usable"] is not None: st.append(abs(a["usable"] - b["usable"]) < 0.5)
    print(f"   stability (reversed option order, same winner / usable score within 0.5): {sum(st)}/{len(st)}")
    bx = [(f.name, json.load(open(f))["summary"]["box"]) for f in D.glob(f"{m}__*__box.json") if json.load(open(f))["summary"]["box"]]
    if bx: print(f"   player boxes returned: {len(bx)}; median box area as fraction of crop {np.median([(b['bottom']-b['top'])*(b['right']-b['left']) for _, b in bx]):.2f}")
