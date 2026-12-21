"""journal/img/32-ronaldo-cameras.jpg: each solved shot at two moments, pitch template (yellow) and goal frame (cyan)
drawn over the footage at full resolution (900 x 506 crops between him and the goal). At contact also his by-eye marks (magenta) and
the 3D joints triangulated from the five kept shots (green).
    uv run python ronaldo/check_picture.py
"""
import json

import cv2
import numpy as np

from common import HERE, ROOT, SHOTS, T, Frames, cam_of, sample_feature

M = json.load(open(HERE / "marks.json"))
J = json.load(open(HERE / "work" / "playercheck_live_high_wide_behind_side_slow_pitch_level.json"))["joints"]
C = json.load(open(HERE / "cameras.json"))["views"]
PICK = {"live": 405, "high_wide": 1140, "behind": 1430, "side_slow": 2670, "low_goal": 2905, "pitch_level": 3135}
F = Frames()
tiles = []
for shot, other in PICK.items():
    for f in (SHOTS[shot]["contact"], other):
        e = C[shot]["frames"][str(f - SHOTS[shot]["contact"])]
        cam = cam_of(e["camera"])
        im = F.get(f).copy()
        for n in list(T.lines) + list(T.curves):
            q, ok = sample_feature(cam, n, 400)
            col = (255, 255, 0) if n in ("post_left", "post_right", "crossbar") else (0, 230, 255)
            pts = q[ok]
            for a, b in zip(pts[:-1], pts[1:]):
                if np.linalg.norm(b - a) < 200 and np.isfinite(a).all() and np.isfinite(b).all():
                    cv2.line(im, tuple(np.int32(a)), tuple(np.int32(b)), col, 1, cv2.LINE_AA)
        q, ok = sample_feature(cam, "penalty_spot")
        if ok[0]:
            cv2.circle(im, tuple(np.int32(q[0])), 5, (0, 230, 255), 1)
        hip = np.array(J["hip"]["xyz"])
        centre = cam.project(hip[None])[0]
        if f == SHOTS[shot]["contact"] and shot in M:
            for j in ("head", "hip", "kick_ankle", "other_ankle"):
                cv2.drawMarker(im, tuple(np.int32(M[shot][j])), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
                p = cam.project(np.array([J[j]["xyz"]]))[0]
                cv2.circle(im, tuple(np.int32(p)), 6, (0, 255, 0), 2)
        goal = cam.project(np.array([[0.0, 0.0, 1.2]]))[0]
        if np.isfinite(goal).all() and np.isfinite(centre).all() and np.abs(goal - centre).max() < 1100:
            centre = (centre + goal) / 2  # show the goal frame too where it is near
        if not np.isfinite(centre).all():
            centre = np.array([960, 540])
        x0 = int(np.clip(centre[0] - 450, 0, 1920 - 900)); y0 = int(np.clip(centre[1] - 253, 0, 1080 - 506))
        t = im[y0:y0 + 506, x0:x0 + 900].copy()
        lab = f"{shot} {f} ({f - SHOTS[shot]['contact']:+d})  {e['verdict']}  paint {e['paint_rms_px']} px  held-out {e.get('heldout_rms_px')} px"
        cv2.rectangle(t, (0, 0), (900, 26), (0, 0, 0), -1)
        cv2.putText(t, lab, (6, 19), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
out = ROOT / "journal" / "img" / "32-ronaldo-cameras.jpg"
cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
small = cv2.resize(np.vstack(rows), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
cv2.imwrite("/private/tmp/claude-501/s/178127138616/scratchpad/ron_cam/check_small.jpg", small)
print(out)
