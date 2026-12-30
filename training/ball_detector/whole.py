"""How big the whole ball is, shot by shot, and which pictures need their mask again. No network. Used by remask.py and redraw.py.
label.py's d = 0.22 m x pixels per metre is a guess from the kicker's height and is 0.8 to 2 times off by shot. So d is only the start: the size used is the middle one of the seven
round, open masks nearest in time in the same shot. The same numbers for every clip."""
import collections, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; W = HERE / "work"; load = lambda p: json.loads(Path(p).read_text())
LOOK = {r["id"]: r for r in load(W / "looks.json")}; FOUND = {}; JOB = {}
for f in sorted((W / "sam").glob("*.json")):
    for k, v in load(f)["found"].items(): FOUND[k] = v; JOB[k] = f.stem
LABEL = {r["id"]: r for r in load(W / "labels_v1.json" if (W / "labels_v1.json").exists() else W / "labels.json")}
NEAR = 4                                                        # frames from contact
off = lambda i: LOOK[i]["frame"] - LOOK[i]["contact"]
mid = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def mask_of(i, box=None):
    """The stored numbers of the mask that made this label."""
    box = box or LABEL[i]["boxes"][0][0]; g = [m for m in FOUND.get(i, []) if max(abs(a - b) for a, b in zip(m["box"], box)) < 1.5]; return max(g, key=lambda m: m["conf"]) if g else None


def ankle(i, c): r = LOOK[i]; return min(np.linalg.norm(c - np.array(a)) for a in r["ankles"]) / r["ppm"] if r["ankles"] else 9


REF = collections.defaultdict(list)                             # shot: [(t, diameter of a round open ball)]
for i, r in LABEL.items():
    if i in LOOK and r["boxes"]:
        m = mask_of(i)
        if m and m["short"] >= .85 * m["long"] and m["area"] >= .70 * m["short"] * m["long"] and m["conf"] >= .5 and ankle(i, mid(m["box"])) > .30: REF[r["shot"]].append((r["t"], 2 * np.sqrt(m["area"] / np.pi)))


SHORT = collections.defaultdict(list)                           # shot: short sides of the sure masks, for a shot with no round open ball
for i, r in LABEL.items():
    if i in LOOK and r["boxes"]:
        m = mask_of(i)
        if m and m["conf"] >= .5: SHORT[r["shot"]].append(m["short"])


def size(i):
    """(diameter of the whole ball in px, how many open balls that rests on). None in the shot: the middle short side of its sure masks (3 or more), or else 1.3 d."""
    r = LOOK[i]; g = sorted(REF[r["shot"]], key=lambda q: abs(q[0] - r["t"]))[:7]
    if g: return float(np.median([q[1] for q in g])), len(g)
    return (float(np.median(SHORT[r["shot"]])) if len(SHORT[r["shot"]]) >= 3 else 1.3 * .22 * r["ppm"]), 0


def kind(i):
    """open: a whole ball already; streak: blurred along its path; part: something is missing."""
    m = mask_of(i); D, n = size(i)
    if m is None: return "no mask"
    if m["short"] >= .80 * D and m["long"] <= 1.25 * D and m["short"] >= .82 * m["long"]: return "open"
    if m["short"] >= .75 * D and m["long"] > 1.25 * D: return "streak"
    return "part"


if __name__ == "__main__":
    ids = [i for i, r in LABEL.items() if i in LOOK and r["boxes"]]; K = {i: kind(i) for i in ids}; print(len(ids), collections.Counter(K.values()), "near", collections.Counter(K[i] for i in ids if abs(off(i)) <= NEAR))
    for s in sorted({LOOK[i]["shot"] for i in ids}): g = [i for i in ids if LOOK[i]["shot"] == s]; print(s, len(g), "refs", len(REF[s]), "D/d %.2f" % np.median([size(i)[0] / (.22 * LOOK[i]["ppm"]) for i in g]), dict(collections.Counter(K[i] for i in g)))
    need = {i for i in ids if K[i] in ("part", "no mask")} | {i for i in LOOK if abs(off(i)) <= NEAR}; print("need a mask", len(need), "calls", len({JOB[i] for i in need}), "near only", len({JOB[i] for i in LOOK if abs(off(i)) <= NEAR}))
