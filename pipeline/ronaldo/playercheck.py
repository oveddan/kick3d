"""Independent check at player height: triangulate his by-eye joint marks (marks.json) at the contact instant from the
solved shots and measure how far the 3D points land from the marks in each view.

    uv run python pipeline/ronaldo/playercheck.py [view ...]     (default: every shot with marks)

Two numbers per view: `all` (point triangulated from all listed views, then projected back) and `loo` (triangulated
from the OTHER views only, then projected into this one: a view's own mark does not pull the point). Errors are px and
% of his height in that view (a 1.85 m vertical segment at his hip, projected). Writes work/playercheck.json.
"""
import json
import sys

import numpy as np

from common import HERE, cam_of
from pitchcam.camera import triangulate

M = json.load(open(HERE / "marks.json"))
views = sys.argv[1:] or [k for k in M if not k.startswith("_")]
cams = {v: cam_of(json.load(open(HERE / "work" / f"{v}_solved.json"))["frames"][str(M[v]["frame"])]["camera"]) for v in views}
JOINTS = ["head", "hip", "kick_ankle", "other_ankle"]
out = {"views": views, "joints": {}, "per_view": {}}
pts = {}
for j in JOINTS:
    P, err = triangulate([cams[v] for v in views], np.array([M[v][j] for v in views], float))
    pts[j] = P
    out["joints"][j] = dict(xyz=np.round(P, 3).tolist())
for v in views:
    c = cams[v]
    hip = pts["hip"]
    g = np.array([hip[0], hip[1], 0.0])
    hpx = float(np.linalg.norm(c.project(np.array([g]))[0] - c.project(np.array([g + [0, 0, 1.85]]))[0]))
    rec = dict(height_px=round(hpx, 1))
    for j in JOINTS:
        e_all = float(np.linalg.norm(c.project(pts[j][None])[0] - M[v][j]))
        others = [w for w in views if w != v]
        e_loo = None
        if len(others) >= 2:
            Q, _ = triangulate([cams[w] for w in others], np.array([M[w][j] for w in others], float))
            e_loo = float(np.linalg.norm(c.project(Q[None])[0] - M[v][j]))
        rec[j] = dict(all_px=round(e_all, 1), loo_px=None if e_loo is None else round(e_loo, 1))
    rec["median_all_px"] = round(float(np.median([rec[j]["all_px"] for j in JOINTS])), 1)
    rec["median_all_pct"] = round(100 * rec["median_all_px"] / hpx, 1)
    lo = [rec[j]["loo_px"] for j in JOINTS if rec[j]["loo_px"] is not None]
    rec["median_loo_px"] = round(float(np.median(lo)), 1) if lo else None
    rec["median_loo_pct"] = round(100 * rec["median_loo_px"] / hpx, 1) if lo else None
    out["per_view"][v] = rec
    print(f"{v:12s} height {hpx:6.0f} px  all {rec['median_all_px']:6.1f} px {rec['median_all_pct']:5.1f}%   leave-one-out {rec['median_loo_px']} px {rec['median_loo_pct']}%",
          {j: (rec[j]['all_px'], rec[j]['loo_px']) for j in JOINTS})
print({j: np.round(p, 2).tolist() for j, p in pts.items()})
name = "playercheck" + ("" if len(sys.argv) == 1 else "_" + "_".join(views))
json.dump(out, open(HERE / "work" / f"{name}.json", "w"), indent=1)
