"""Pitch-level shot: my by-eye marks -> snapped paint in every frame (marks_pitch.json in work/).
  1. EYE: marks read off enlarged crops (frame -> marking -> pixels), used for the first camera and as an independent check of the snaps
  2. walk outwards from 3156, frame to frame: rotation + zoom from tracked background, then snap to paint, refit, snap again
"""
import json, sys
import numpy as np
from solve2 import *  # noqa: F401,F403
from flow2 import ROOT
import paint
from paint import snap, NAMES
from flow2 import Pngs, links, fc
paint.LIMIT.update(box_front=0.5, arc=-1.0)
SKIP = {"box_left", "box_right", "touch_left", "touch_right", "six_left", "corner_arc", "post_left"}     # never seen as clean paint in this shot
USE = [n for n in NAMES if n not in SKIP]
EYE = {
    3132: {"box_front": [(1670, 691), (1915, 697)]},
    3144: {"box_front": [(1440, 682), (1800, 692)], "arc": [(1737, 677), (1913, 691)]},
    3156: {"goal_line": [(0, 835), (576, 941), (960, 1012)], "six_right": [(597, 941), (960, 880), (1440, 802)], "six_front": [(0, 698), (960, 768), (1440, 802)],
           "penalty_spot": [(895, 700)], "box_front": [(1352, 682.7), (1697, 693)], "arc": [(1707, 682.7), (1857, 700)]},
    3168: {"box_front": [(1337, 694), (1535, 698)], "arc": [(1643, 691), (1804, 705)]},
    3180: {"box_front": [(1343, 699.6), (1535, 704)], "arc": [(1665, 701), (1813, 713.5)]},
    3192: {"box_front": [(1417, 703.5), (1643, 711)], "arc": [(1665, 702.6), (1909, 718)]},
}
FIRST, LAST = 3102, 3212


def collect(im, cam, reach):
    return {n: s for n in USE if (s := snap(im, cam, n, reach=reach)) is not None}


if __name__ == "__main__":
    V = Pngs(); old = json.loads((ROOT / "ronaldo/cameras.json").read_text())["views"]["pitch_level"]["frames"]; o = {e["frame"]: UJ(e["camera"]) for e in old.values() if e["camera"]}[3156]
    r = solve({3156: EYE[3156]}, {3156: o}, kd=0.0); c = r["cams"][3156]
    for reach in (9, 6, 5):
        F = collect(V.get(3156), c, reach); r = solve({3156: F}, {3156: c}); c = r["cams"][3156]; print(3156, c.position.round(3), round(c.focal), round(r["kd"], 4), {n: (len(p), round(rms(c, n, p), 1)) for n, p in F.items()})
    cams, feats = {3156: c}, {3156: F}; L = links("pitch_level", "all", r["kd"]); piv, kd = c.position, r["kd"]
    for rng in (range(3157, LAST + 1), range(3155, FIRST - 1, -1)):
        for k in rng:
            p = k - rng.step; a, b = L.get(p, k); c0 = cams[p]
            x = fc.relative(a, b, c0.focal, kd)[0] if len(a) >= 15 else np.zeros(4)
            c = mk(np.log(c0.focal) + x[3], rvec(fc.rodrigues(x[:3]) @ c0.rotation), c0.position, kd, 0.0)
            for reach in (9, 6):
                F = collect(V.get(k), c, reach)
                if len(F) < 2: break
                c = solve({k: F}, {k: c}, kd=kd, pivot=piv)["cams"][k]
            cams[k], feats[k] = c, collect(V.get(k), c, 6)
            print(k, len(a), round(c.focal), {n: (len(q), round(rms(c, n, q), 1)) for n, q in feats[k].items()}, flush=True)
    L.save()
    (HERE / "work/marks_pitch.json").write_text(json.dumps({"kd": kd, "frames": {str(k): dict(camera=J(cams[k]), features={n: np.round(p, 2).tolist() for n, p in feats[k].items()}) for k in sorted(feats)}}))
