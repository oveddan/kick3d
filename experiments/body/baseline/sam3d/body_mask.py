"""Write a rough 'this is him' mask beside each crop of an out folder: our own 3D body projected into the picture, drawn as thick limbs.
Run after a --dry-run and before the real run; run_sam3d.py sends <id>_mask.png as mask_url when it exists. Stands in for a segmentation model."""
import sys, json, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common as C
out = Path(sys.argv[1]); idx = json.loads((out / "index.json").read_text())
ref = C.load_reference(); views = C.load_views()
for e in idx["entries"]:
    z = float(e.get("zoom", 1) or 1); x0, y0, x1, y1 = e["crop"]; W, H = int((x1 - x0) * z), int((y1 - y0) * z)
    cam = views[e["view"]][str(e["offset"])]["camera"]
    P = (np.array([C.project(cam, ref[e["offset"]][n]) for n in C.OURS]) - [x0, y0]) * z
    h = np.linalg.norm(P.max(0) - P.min(0)); t = max(3, int(h * 0.09))
    m = np.zeros((H, W), np.uint8)
    for a, b in C.SKEL:
        cv2.line(m, tuple(P[C.IDX[a]].astype(int)), tuple(P[C.IDX[b]].astype(int)), 255, t)
    torso = np.array([P[C.IDX[n]] for n in ("left_shoulder", "right_shoulder", "right_hip", "left_hip")]).astype(np.int32)
    cv2.fillPoly(m, [torso], 255); m = cv2.dilate(m, np.ones((t, t), np.uint8))
    cv2.circle(m, tuple(P[C.IDX["head"]].astype(int)), int(t * 1.3), 255, -1)
    cv2.imwrite(str(out / "crops" / f"{e['id']}_mask.png"), m)
    print(e["id"], "mask", m.shape, int((m > 0).mean() * 100), "% white")
