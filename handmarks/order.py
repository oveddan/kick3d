"""The order in which the page shows the 36 pictures: live, side, front in turn, phases mixed, so stopping early leaves a balanced set.

    python3 handmarks/order.py          writes order.json and the copy of it in web/app.js (a server already running only hands out
                                        the web files, so the page carries its own copy; a test keeps the two equal)

Every 12 pictures hold 4 of each angle, and for each angle at least one approach, one inverted/contact and one landing.
The three pictures of one round are of three different phases. The selection itself (frames.json) is not touched.
"""
import json, random, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261223
VIEWS = ("live", "side", "front")


def make(frames):
    rng = random.Random(SEED); left = {v: {} for v in VIEWS}; out = []
    for f in frames: left[f["view"]].setdefault(f["phase"], []).append(f["id"])
    for v in VIEWS:
        for ids in left[v].values(): rng.shuffle(ids)
    fourth = dict(zip(VIEWS, rng.sample(range(3), 3)))      # the block in which this angle shows a second inverted/contact, not a take-off
    extra = {v: ["inverted/contact" if b == fourth[v] else "take-off" for b in range(3)] for v in VIEWS}
    for block in range(3):
        while True:
            cols = [rng.sample(["approach", "inverted/contact", "landing", extra[v][block]], 4) for v in VIEWS]
            if all(len(set(r)) == 3 for r in zip(*cols)): break
        out += [left[v][p].pop() for r in zip(*cols) for v, p in zip(VIEWS, r)]
    return out


def main():
    d = json.loads((HERE / "frames.json").read_text()); order = make(d["frames"])
    (HERE / "order.json").write_text(json.dumps(dict(note="presentation order only, made by handmarks/order.py", seed=SEED, frames_sha256=d["sha256"], order=order), indent=1))
    p = HERE / "web/app.js"; s, n = re.subn(r"(?m)^const ORDER = .*$", lambda _: "const ORDER = " + json.dumps(order) + ";", p.read_text()); assert n == 1
    p.write_text(s); phase = {f["id"]: f["phase"] for f in d["frames"]}
    for i in range(0, 36, 3): print([(x, phase[x]) for x in order[i:i + 3]])


if __name__ == "__main__": main()
