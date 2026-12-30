"""Write plan.json: every disagreement of ours/transnetv2, plus the two seeded random samples."""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "bench"))
from score import load_labels, match, tolerance_frames  # noqa: E402

SEED, N, GAP = 20261221, 15, 100
DETS = ["ours", "pyscenedetect_adaptive", "pyscenedetect_content", "transnetv2"]
labels = load_labels(HERE.parent / "testset")
plan, agreed, gaps = [], [], []
for vid, d in labels.items():
    tr, tol = d["transitions"], tolerance_frames(float(d["fps"]))
    preds = {n: json.loads((HERE.parent / "bench" / "pred" / n / f"{vid}.json").read_text()) for n in DETS}
    found = {n: match(tr, preds[n], tol) for n in DETS}
    for i, g in enumerate(tr):
        by = [n for n in ("ours", "transnetv2") if i not in found[n]]
        a, b = g["first"], g["last"]
        if by:
            pad = 6 if b - a < 6 else 8
            fr = list(range(max(0, a - pad), b + pad + 1, 1 if b - a < 8 else 2))
            plan.append(dict(name=f"miss_{vid}_{a}", video=d["video"], frames=fr, mark=[a, b], kind="miss", by=by, vid=vid))
        if all(i in found[n] for n in DETS):
            agreed.append((vid, g))
    for n in ("ours", "transnetv2"):
        for j, p in enumerate(preds[n]):
            if j not in found[n].values():
                plan.append(dict(name=f"false_{vid}_{p['first']}", video=d["video"], frames=list(range(p["first"] - 8, p["first"] + 8)),
                                 mark=[p["first"], p["last"]], kind="false", by=[n], vid=vid))
    marks = sorted([(t["first"], t["last"]) for t in tr] + [(p["first"], p["last"]) for n in DETS for p in preds[n]])
    end = -1
    for a, b in marks + [(d["frame_count"], d["frame_count"])]:
        if a - end - 1 >= GAP:
            gaps.append((vid, end + 1, a - 1))
        end = max(end, b)
rng = random.Random(SEED)
print("agreed by all four:", len(agreed), " clean stretches:", len(gaps), "frames in them", sum(b - a + 1 for _, a, b in gaps))
for vid, g in rng.sample(agreed, N):
    a, b = g["first"], g["last"]
    st = 1 if b - a < 8 else 3
    plan.append(dict(name=f"agree_{vid}_{a}", video=labels[vid]["video"], frames=list(range(max(0, a - 6), b + 6 + (a != b) * 3, st)),
                     mark=[a, b], kind="agree", vid=vid))
for vid, a, b in rng.sample(gaps, N):
    plan.append(dict(name=f"gap_{vid}_{a}", video=labels[vid]["video"],
                     frames=sorted(set(range(a, b + 1, max(4, (b - a) // 47))) | {b}), cols=8, kind="gap", vid=vid, span=[a, b]))
# Not sampled: every "unsure" label the disagreements do not already cover, the black frame, and two suspicious spots in the gaps.
for vid, a, b, st, mark in [("6VGnwUTpIVg", 2278, 2307, 1, [2287, 2301]), ("nQh0yHggxbQ", 2054, 2079, 1, [2060, 2073]),
                            ("PfofPAS4M2I", 2496, 2519, 1, [2503, 2513]), ("6VGnwUTpIVg", 4220, 4268, 2, [4229, 4268]),
                            ("6VGnwUTpIVg", 2024, 2041, 1, [2031, 2033]), ("nQh0yHggxbQ", 5388, 5417, 1, None),
                            ("nQh0yHggxbQ", 3211, 3222, 1, [3217, 3217]), ("pulisic-bicycle-kick", 772, 783, 1, None)]:
    plan.append(dict(name=f"extra_{vid}_{mark[0] if mark else a + 3}", video=labels[vid]["video"], frames=list(range(a, b + 1, st)),
                     mark=mark or [-1, -1], cols=6, kind="extra", vid=vid))
(HERE / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
for p in plan:
    print(p["name"], p.get("by", ""), p.get("mark", p.get("span")), len(p["frames"]))
