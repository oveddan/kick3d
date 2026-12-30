"""Three diagnostics read from the stored fits (Pulisic). No fitter is run.

    pipeline/workflow/.venv/bin/python experiments/body/bodyfit/jointed/diagnostics.py    # writes diagnostics.json here
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import jointed as J  # noqa: E402  (for the bone list, the joint order and the ankle limits)
import numpy as np  # noqa: E402

I, FEET = J.I, J.HN.FEET


def dist(d):
    if not d.size:
        return None
    return dict(n=int(d.size), median_cm=round(float(np.median(d)), 2), p90_cm=round(float(np.percentile(d, 90)), 2), max_cm=round(float(d.max()), 2))


def main():
    C = np.load(HERE.parent / "control/fits.npz")
    Z = np.load(HERE / "fits.npz")
    for k in ("folds", "hide", "joints", "offsets"):
        assert np.array_equal(C[k], Z[k]), k
    names = [str(n) for n in C["folds"]]
    scheme = np.array([n.split()[0] for n in names])          # none, angle, window, marked
    X = {"current": C["X_current"], "control": C["X_control"], "jointed": Z["X_jointed"]}
    X = {m: x.astype(float) for m, x in X.items()}

    # 1. control against jointed, the same foot joint at the same moment in the same test. Hidden = hidden in at least one angle.
    fj = [I[n] for n in FEET]
    d = np.linalg.norm(X["control"][:, :, fj] - X["jointed"][:, :, fj], axis=-1) * 100      # (tests, T, 4)
    hidden = C["hide"].any(-1)
    paired = {}
    for label, pick in (("all tests", scheme != "none"), ("one angle", scheme == "angle"), ("windows", scheme == "window"), ("one marked moment", scheme == "marked"),
                        ("nothing hidden", scheme == "none")):
        paired[label] = {w: dict(all=dist(d[m]), ankles=dist(d[m][:, :2]), toes=dist(d[m][:, 2:]))
                         for w, m in (("hidden", hidden & pick[:, None]), ("shown", ~hidden & pick[:, None]))}

    # 2. how much each bone's length changes over the clip, as a percent of its mean in that fit
    rigid = {}
    bones = [f"{a}-{b}" for a, b in J.TREE_BONES]
    limb = [k for k, (a, b) in enumerate(J.TREE_BONES) if b.split("_")[-1] in ("elbow", "wrist", "knee", "ankle", "toe")]
    for m, x in X.items():
        L = np.stack([J.bone_lengths(q) for q in x])          # (tests, T, bones)
        sd = L.std(1) / L.mean(1) * 100
        rng = np.ptp(L, axis=1) / L.mean(1) * 100
        rigid[m] = {}
        for label, pick in (("all tests", slice(None)), ("nothing hidden", [names.index("none")])):
            s, r = sd[pick], rng[pick]
            w = int(r.max(0).argmax())
            rigid[m][label] = {g: dict(sd_pct=dict(median=round(float(np.median(s[:, ks])), 2), worst=round(float(s[:, ks].max()), 2)),
                                       range_pct=dict(median=round(float(np.median(r[:, ks])), 2), worst=round(float(r[:, ks].max()), 2)))
                               for g, ks in (("all bones", list(range(len(bones)))), ("arm and leg bones", limb))}
            rigid[m][label]["widest bone"] = bones[w]
            rigid[m][label]["median by bone, range_pct"] = {b: round(float(v), 2) for b, v in zip(bones, np.median(r, 0))}

    # 3. ankle angle (shin to foot) outside the soft limit
    lo, hi = J.LIMITS["ankle"]
    ankle = {}
    for m in ("control", "jointed"):
        ankle[m] = {}
        for side in ("right", "left"):
            k, a, t = (X[m][:, :, I[f"{side}_{p}"]] for p in ("knee", "ankle", "toe"))
            u, w = k - a, t - a
            c = (u * w).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(w, axis=-1)
            th = np.degrees(np.arccos(np.clip(c, -1, 1)))
            ex = np.maximum(np.maximum(lo - th, th - hi), 0)          # (tests, T)
            one = lambda e: dict(tests_outside=int((e > 0).any(1).sum()), tests=len(e), tests_pct=round(float((e > 0).any(1).mean() * 100), 1),
                                 pairs_outside=int((e > 0).sum()), pairs=int(e.size), pairs_pct=round(float((e > 0).mean() * 100), 1),
                                 pairs_over_5deg_pct=round(float((e > J.SIG_LIMIT).mean() * 100), 1), worst_excess_deg=round(float(e.max()), 1))
            ankle[m][side] = dict(one(ex), nothing_hidden=one(ex[[names.index("none")]]))

    out = dict(clip="Pulisic", paired_foot_distance_control_vs_jointed=paired, bone_length_change=rigid, ankle_outside_limit=dict(limit_deg=[lo, hi], **ankle))
    (HERE / "diagnostics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
