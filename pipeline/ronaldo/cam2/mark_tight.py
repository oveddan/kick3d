"""Tight follow shot: by-eye anchors (eye_tight.py) -> snapped paint in the anchors and, where the background tracks hold, in their neighbours.
Per frame: rotation + zoom from the tracked picture, snap to paint, refit (position held), snap again. Then one joint solve, and a second round of snapping.
    -> work/marks_tight.json"""
import json, sys
from solve2 import *  # noqa: F401,F403
from flow2 import Pngs, links, fc, ROOT
import paint
from paint import snap
from eye_tight import EYE
USE = ["goal_line", "six_left", "six_front", "box_left", "box_front", "touch_left", "arc", "post_left", "post_right", "crossbar", "penalty_spot"]
RANGES = [(1578, 1600, 1584), (1645, 1701, 1670), (1645, 1701, 1688), (1716, 1768, 1720), (1716, 1768, 1728), (1716, 1768, 1740)]


def collect(im, cam, reach, win=None): return {n: s for n in USE if (s := snap(im, cam, n, reach=reach, win=win)) is not None}


def show(k, c, F, *a): print(k, *a, round(c.focal), {n: (len(p), round(rms(c, n, p), 1)) for n, p in F.items()}, flush=True)


if __name__ == "__main__":
    V = Pngs(); S = {int(k): UJ(c) for k, c in json.loads((HERE / "work/ti_start.json").read_text()).items()}; L = links("tight", "all"); F = {}
    for it, reach in enumerate((22, 10, 6, 5)):                    # anchors: snap, joint solve, snap closer
        F = {k: collect(V.get(k), c, reach) for k, c in S.items()}
        if it == 0:
            for k in F: F[k] = {n: p for n, p in F[k].items()} | {n: np.array(p, float) for n, p in EYE[k].items() if n not in F[k] and (k, n) not in {(1584, "six_front"), (1728, "arc"), (1688, "touch_left")}}
        r = solve(F, S, kd=0.0); S = r["cams"]; print("anchors", reach, r["pivot"].round(2), round(r["cost"], 1))
    for k in S: show(k, S[k], F[k], "anchor")
    piv = r["pivot"]; cams, feats, src = dict(S), dict(F), {k: "anchor" for k in S}
    for lo, hi, a in RANGES:
        for step in (1, -1):
            k = a + step
            while lo <= k <= hi:
                p, q = L.get(k - step, k); c0 = cams[k - step]
                if len(p) < 20: print("link", k - step, k, "fails:", len(p), "points"); break
                x = fc.relative(p, q, c0.focal, 0.0)[0]; c1 = mk(np.log(c0.focal) + x[3], rvec(fc.rodrigues(x[:3]) @ c0.rotation), piv, 0.0, 0.0); c = c1
                for reach in (9, 5):
                    G = collect(V.get(k), c, reach); c = refit(G, c1, piv) if "refit" in globals() else solve({k: G}, {k: c1}, kd=0.0, pivot=piv)["cams"][k] if len(G) >= 2 else c1
                G = collect(V.get(k), c, 5); near = abs(k - a)
                if k in S or (k in src and src[k][1] <= near if isinstance(src.get(k), tuple) else False): k += step; continue
                cams[k], feats[k], src[k] = c, G, (a, near); show(k, c, G, len(p)); k += step
    L.save()
    (HERE / "work/marks_tight.json").write_text(json.dumps({"pivot": piv.tolist(), "frames": {str(k): dict(camera=J(cams[k]), anchor=src[k] if isinstance(src[k], str) else src[k][0], features={n: np.round(p, 2).tolist() for n, p in feats[k].items()}) for k in sorted(cams)}}))
