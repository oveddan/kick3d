"""SAM 3's masks -> one ball per picture, or none. No network.  pipeline/workflow/.venv/bin/python -B training/ball_detector/label.py
Per shot: masks of a ball's size there are candidates; the chain of candidates over time that is surest, moves smoothly and stays off the ankles wins."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; W = HERE / "work"; sys.path.insert(0, str(HERE))
load = lambda p: json.loads(Path(p).read_text())


def candidates(r, found):
    out = []
    for m in sorted(found, key=lambda m: -m["conf"]):
        b = np.array(m["box"]); c = (b[:2] + b[2:]) / 2; d = 0.22 * r["ppm"]; round_ = m["area"] / max(1, m["short"] * m["long"])
        if any(np.linalg.norm(c - o["c"]) < 0.4 * d for o in out): continue                       # the same thing twice
        if not 0.5 * d <= m["short"] <= 2.2 * d or m["long"] > (2.4 if r["t"] < 0 else 6) * d or round_ < 0.55: continue
        boot = min(np.linalg.norm(c - a) for a in np.array(r["ankles"])) / r["ppm"] if r["ankles"] else 9
        x, y, s = r["crop"]; edge = min(b[0] - x, b[1] - y, x + s - b[2], y + s - b[3]) < 1.5
        out.append(dict(c=c, box=m["box"], conf=m["conf"], short=m["short"] / d, long=m["long"] / d, fill=round_, boot=boot, edge=bool(edge), id=r["id"], t=r["t"], ppm=r["ppm"]))
    return out


def chain(rows, C):
    """Best path: conf - 0.25 each, less for a mask on an ankle, less for a jump faster than 35 m/s (the camera's own turn is in that)."""
    best = []
    for r in rows:
        for c in C[r["id"]]:
            own = c["conf"] - 0.25 - (0.25 if c["boot"] < 0.18 and c["conf"] < 0.6 else 0); c["score"], c["back"] = own, None
            for o in best:
                dt = c["t"] - o["t"]
                if dt <= 0 or dt > 0.5: continue
                v = np.linalg.norm(c["c"] - o["c"]) / c["ppm"] / dt; size = abs(np.log(c["short"] / o["short"])); s = o["score"] + own - 0.02 * max(0, v - 12) - 0.3 * size
                if v < 45 and s > c["score"]: c["score"], c["back"] = s, o
        best += C[r["id"]]
    if not best: return []
    c = max(best, key=lambda c: c["score"]); out = []
    while c: out.append(c); c = c["back"]
    return out[::-1]


def main():
    found = {k: v for f in (W / "sam").glob("*.json") for k, v in load(f)["found"].items()}; rows = [r for r in load(W / "looks.json") if r["id"] in found]; shots = {}
    for r in rows: shots.setdefault(r["shot"], []).append(r)
    L = {}
    for s, g in shots.items():
        g.sort(key=lambda r: r["t"]); C = {r["id"]: candidates(r, found[r["id"]]) for r in g}; path = chain(g, C); got = {c["id"]: c for c in path}
        for r in g:
            c = got.get(r["id"]); others = [dict(box=o["box"], conf=o["conf"]) for o in C[r["id"]] if o is not c and o["conf"] >= 0.5]; L[r["id"]] = dict(shot=s, t=r["t"], crop=r["crop"], ppm=r["ppm"], ball=None, others=others)
            if c: L[r["id"]]["ball"] = {k: (v if isinstance(v, (list, bool)) else round(float(v), 3)) for k, v in c.items() if k in ("box", "conf", "short", "long", "fill", "boot", "edge")}
    (W / "auto.json").write_text(json.dumps(L)); return L


if __name__ == "__main__":
    import sheet
    L = main(); have = {k: v for k, v in L.items() if v["ball"]}; print("asked", len(L), "ball", len(have), "sure (0.5)", sum(v["ball"]["conf"] >= .5 for v in have.values()), "with another sure ball", sum(bool(v["others"]) for v in L.values()))
    ids = sorted(L); n = 88
    for k in range(0, len(ids), n):
        sheet.tiles([(i, L[i]["crop"], ([(L[i]["ball"]["box"], (0, 255, 0) if L[i]["ball"]["conf"] >= .5 else (0, 165, 255), "%.2f" % L[i]["ball"]["conf"])] if L[i]["ball"] else []) + [(o["box"], (255, 0, 255), "%.2f" % o["conf"]) for o in L[i]["others"]]) for i in ids[k:k + n]], "auto_%d.jpg" % (k // n), 11, 180)
