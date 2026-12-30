"""(d) Spread as a flag "this joint is a guess", against the model's own confidence at the same number of flags; and arm drop against plain on the joints both have. STOCK model.
    pipeline/workflow/.venv/bin/python -B pipeline/live/covariance/flag.py"""
import json

import numpy as np

import cov
import compare
import honest

hand, checked = honest.rows()
out = dict(model="STOCK RF-DETR, local", limit="spread over 7.7 % of his height (10 cm)", bad="more than 10 % of his height off")
for name, S in (("36 hand-marked pictures, ankles", hand), ("person-checked pictures, 12 joints", checked), ("of these Lamine Yamal", [r for r in checked if r["clip"] == "yamal"])):
    a = [r for r in S if r["spread"] > 7.7]
    b = sorted(S, key=lambda r: r["conf"])[:len(a)]
    bad = lambda q: sum(r["miss"] > 10 for r in q)     # noqa: E731
    out[name] = dict(joints=len(S), bad=bad(S), flagged=len(a), bad_among_flagged_by_spread=bad(a), bad_among_as_many_by_confidence=bad(b), wrong_leg=sum(r["wrong_leg"] for r in S), wrong_leg_flagged=sum(r["wrong_leg"] for r in a))
for clip in ("pulisic", "pulisic-hand"):
    views, _, _ = compare.start(clip)
    J, T = {}, compare.M.score3d.truth()
    for arm in ("plain", "drop"):
        with cov.arm(arm):
            r = cov.body3d.solve(views)
        J[arm] = {n: 100 * float(np.linalg.norm(np.subtract(p, T[n]))) for n, p in zip(r["names"][5:], r["joints"][5:]) if p}
    both = [n for n in J["plain"] if n in J["drop"]]
    out["contact, " + clip] = dict(joints_both_have=len(both), **{a + "_middle_cm": round(float(np.median([J[a][n] for n in both])), 1) for a in J}, joint_by_joint={n: [round(J["plain"][n]), round(J["drop"][n]) if n in J["drop"] else None] for n in J["plain"]})
(cov.HERE / "flag_stock.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
