"""Rescore ours and transnetv2 under the audited labels. Uses pipeline/step1/bench/score.py unchanged. Writes rescored.json.

    uv run -q --with numpy python pipeline/step1/audit/rescore.py
"""
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "bench"))
from score import load_labels, prf, score_video, total  # noqa: E402

BENCH = HERE.parent / "bench"
C = json.loads((HERE / "corrections.json").read_text())
ORIG = {v: d for v, d in load_labels(HERE.parent / "testset").items()}
FIXED = copy.deepcopy(ORIG)
for e in C["boundary_edits"]:
    t = next(t for t in FIXED[e["video_id"]]["transitions"] if [t["first"], t["last"]] == e["old"])
    t["first"], t["last"] = e["new"]
NEUTRAL = copy.deepcopy(FIXED)
TWICE = {}
for c in C["convention_choices"]:
    if c["choice"] == "optional":
        next(t for t in NEUTRAL[c["video_id"]]["transitions"] if [t["first"], t["last"]] == c["label"])["type"] = "optional"
    else:
        TWICE[c["video_id"]] = c["label"]
PRED = {n: {v: json.loads((BENCH / "pred" / n / f"{v}.json").read_text()) for v in ORIG} for n in ("ours", "transnetv2")}


def rows(labels, preds, tol=2.0, neutral=False):
    out = {}
    for v, d in labels.items():
        r = score_video(d["transitions"], preds[v], float(d["fps"]), tol, ("optional",))
        if neutral and v in TWICE:
            a, b = TWICE[v]
            extra = [p for p in r["false_alarms"] if a <= p["first"] <= b][:1]  # one second detection is accepted, no more
            if extra:
                r["false_alarms"].remove(extra[0])
                r.update(prf(r["tp"], r["fp"] - 1, r["fn"]))
        out[v] = r
    return out


def show(name, rs, keep=lambda v: True):
    t = total([r for v, r in rs.items() if keep(v)])
    print(f"  {name:11s} P {t['precision']:.3f} R {t['recall']:.3f} F1 {t['f1']:.3f}  TP {t['tp']} FP {t['fp']} FN {t['fn']}")
    return {k: t[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")}


def bootstrap(a, b, n=20000, seed=1):
    rng, vs, d = random.Random(seed), list(a), []
    for _ in range(n):
        s = [rng.choice(vs) for _ in vs]
        f = [prf(*(sum(x[v][k] for v in s) for k in ("tp", "fp", "fn")))["f1"] for x in (a, b)]
        d.append(f[1] - f[0])
    return {"mean": float(np.mean(d)), "p2.5": float(np.percentile(d, 2.5)), "p97.5": float(np.percentile(d, 97.5)),
            "share_transnet_ahead": float(np.mean(np.array(d) > 0)), "share_tied": float(np.mean(np.array(d) == 0))}


res = {}
for name, lab, neu in (("original", ORIG, False), ("audited", FIXED, False), ("audited_neutral_conventions", NEUTRAL, True)):
    print(name)
    r = {n: rows(lab, PRED[n], neutral=neu) for n in PRED}
    res[name] = {n: show(n, r[n]) for n in PRED}
    res[name]["per_video_errors_fp_fn"] = {v: {n: [r[n][v]["fp"], r[n][v]["fn"]] for n in PRED} for v in ORIG}
    print("  without 6VGnwUTpIVg")
    res[name]["without_6VGnwUTpIVg"] = {n: show(n, r[n], lambda v: v != "6VGnwUTpIVg") for n in PRED}
    res[name]["bootstrap_f1_gap_over_videos"] = bootstrap(r["ours"], r["transnetv2"])
    print("  gap bootstrap", res[name]["bootstrap_f1_gap_over_videos"])
print("tolerance sweep, audited")
res["tolerance_sweep"] = {}
for tol in (0, 1, 2, 3, 4):
    print(" tol at 25 fps", tol)
    res["tolerance_sweep"][tol] = {n: show(n, rows(FIXED, PRED[n], tol)) for n in PRED}

probs = BENCH / "pred" / "transnetv2_probs"
if probs.is_dir():
    def runs(p, th):
        f = np.concatenate([[False], p > th, [False]])
        e = np.flatnonzero(f[1:] != f[:-1])
        out = []
        for a, z in zip(e[::2], e[1::2]):
            a, b = int(a), int(z) - 1
            if b - a + 1 > 2:
                out.append(dict(first=a, last=b, type=None))
            elif b + 1 < len(p):
                out.append(dict(first=b + 1, last=b + 1, type=None))
        return out
    print("transnetv2 threshold sweep, audited (fitted on this test set: a hint, not a result)")
    res["threshold_sweep"] = {}
    for th in (0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
        pr = {v: runs(np.load(probs / f"{v}.npz")["single"].ravel(), th) for v in ORIG}
        if th == 0.5:
            assert all([(p["first"], p["last"]) for p in pr[v]] == [(p["first"], p["last"]) for p in PRED["transnetv2"][v]] for v in ORIG)
        rr = rows(FIXED, pr)
        res["threshold_sweep"][th] = show(str(th), rr)
        res["threshold_sweep"][th]["false_alarms"] = {v: [[p["first"], p["last"]] for p in r["false_alarms"]] for v, r in rr.items() if r["false_alarms"]}
        res["threshold_sweep"][th]["misses"] = {v: [[p["first"], p["last"]] for p in r["misses"]] for v, r in rr.items() if r["misses"]}
        print("      false", res["threshold_sweep"][th]["false_alarms"], "missed", res["threshold_sweep"][th]["misses"])
(HERE / "rescored.json").write_text(json.dumps(res, indent=1) + "\n")
