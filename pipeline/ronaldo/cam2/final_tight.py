"""Tight shot, final: shared position + lens bend from the frames with most lines, then rotation + zoom of every frame from its own paint plus the
tracked background to its neighbours (1, 3 and 6 frames away), snapped twice. Held-out: leave one marking out everywhere, solve all again, measure it.
    -> work/tight_final.json"""
import json, sys
from solve2 import *  # noqa: F401,F403
from flow2 import Pngs, links, fc
from mark_tight import collect
import paint
BLURRED = range(1717, 1740)                    # fast tilt: the box front and the arc are smeared to 25-40 px, found with a wider window
SPOT = range(1732, 1746)                       # few lines here and they are parallel: the spot alone fixes the position along them, so look for it widely and keep it
GROUPS = [(1579, 1588), (1655, 1691), (1717, 1759)]
RICH = [1582, 1583, 1584, 1585, 1586, 1660, 1661, 1662, 1667, 1668, 1669, 1670, 1671, 1672, 1673, 1674, 1684, 1685, 1686, 1687, 1688, 1689, 1690, *range(1720, 1734, 2), 1736, 1738, 1740, 1742]


def gather(im, k, cam, reach):
    F = collect(im, cam, reach)
    if k in BLURRED:
        paint.BLUR[0] = 25
        for n in ("box_front", "arc"):
            p = paint.snap(im, cam, n, reach=32 if reach > 5 else 9)
            if p is not None: F[n] = p
        paint.BLUR[0] = 5
    if k in SPOT:
        p = paint.snap_spot(im, cam, 32)
        if p is not None: F["penalty_spot"] = p
    return F


def flow_links(L, lo, hi, kd, bad):
    out = []; L.kd = kd
    for k in range(lo, hi):
        for j in (1, 3, 6):
            if k + j > hi: continue
            if j == 1 or all(len(L.get(m, m + 1)[0]) >= 20 for m in range(k, k + j)):
                p, q = L.get(k, k + j)
                if len(p) >= 25: out.append((k, k + j, p, q))
                elif j == 1: bad.append((k, k + 1, len(p)))
    return out


def per_group(F, S, piv, kd, LK, drop=()):
    out = {}
    for g, lk in zip(GROUPS, LK):
        s = {k: c for k, c in S.items() if g[0] <= k <= g[1]}; out |= solve(F, s, drop=drop, kd=kd, pivot=piv, links=lk, nfev=40)["cams"]
    return out


if __name__ == "__main__":
    V = Pngs(); M = json.loads((HERE / "work/marks_tight.json").read_text())["frames"]; ks = [k for a, b in GROUPS for k in range(a, b + 1) if str(k) in M]
    F = {k: {n: np.array(p) for n, p in M[str(k)]["features"].items()} for k in ks}; S = {k: UJ(M[str(k)]["camera"]) for k in ks}; L = links("tight", "all")
    r = solve({k: F[k] for k in RICH}, {k: S[k] for k in RICH}); print("shared", r["pivot"].round(2), round(r["kd"], 4))
    bad = []; LK = [flow_links(L, *g, r["kd"], bad) for g in GROUPS]; L.save(); print("weak one-frame links (a, b, points):", sorted(set(bad)))
    for it in range(4):
        S = {k: mk(np.log(c.focal), rvec(c.rotation), r["pivot"], r["kd"], 0) for k, c in S.items()}; C = per_group(F, S, r["pivot"], r["kd"], LK)
        F = {k: gather(V.get(k), k, C[k], 7 if it == 0 else 5) for k in ks}
        F = {k: {n: p for n, p in f.items() if rms(C[k], n, p) < (40 if it == 0 or (n == "penalty_spot" and k in SPOT) else 8)} for k, f in F.items()}
        r = solve({k: F[k] for k in RICH}, {k: C[k] for k in RICH}); S = C; print(it, "shared", r["pivot"].round(2), round(r["kd"], 4), round(r["cost"], 1), flush=True)
    C = per_group(F, {k: mk(np.log(c.focal), rvec(c.rotation), r["pivot"], r["kd"], 0) for k, c in C.items()}, r["pivot"], r["kd"], LK)
    rl = solve({k: F[k] for k in RICH}, {k: C[k] for k in RICH}, lever=None); print("free lens offset", round(rl["lever"], 2), "cost", round(rl["cost"], 1), "against", round(r["cost"], 1))
    H = {k: {} for k in ks}
    for n in sorted({n for f in F.values() for n in f}):
        q = solve({k: F[k] for k in RICH}, {k: C[k] for k in RICH}, drop=(n,)); D = per_group(F, {k: mk(np.log(c.focal), rvec(c.rotation), q["pivot"], q["kd"], 0) for k, c in C.items()}, q["pivot"], q["kd"], LK, drop=(n,))
        for k in ks:
            if n in F[k]: H[k][n] = rms(D[k], n, F[k][n])
        v = [H[k][n] for k in ks if n in H[k]]; print("left out", n, len(v), "frames, median %.2f p90 %.2f px" % (np.median(v), np.percentile(v, 90)), "position", q["pivot"].round(2), flush=True)
    (HERE / "work/tight_final.json").write_text(json.dumps(dict(pivot=r["pivot"].tolist(), kd=r["kd"], lever_free=rl["lever"], weak_links=sorted(set(bad)), frames={str(k): dict(camera=J(C[k]), features={n: np.round(p, 2).tolist() for n, p in F[k].items()}, used={n: rms(C[k], n, p) for n, p in F[k].items()}, heldout=H[k]) for k in ks})))
    for k in ks[::3]: print(k, round(C[k].focal), {n: (round(rms(C[k], n, p), 1), round(H[k][n], 1)) for n, p in F[k].items()})
