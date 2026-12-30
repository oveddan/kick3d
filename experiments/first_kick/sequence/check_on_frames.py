"""Draw the fitted skeleton over the marked frames x 4 views as one contact sheet (player crops from experiments/first_kick/sequence/players.json).
  uv run -q python experiments/first_kick/sequence/check_on_frames.py [kick.json] [out.jpg]      default: scene/kick.json -> experiments/first_kick/sequence/check_on_frames.jpg
Green joints = seen (>= 2 views), orange = estimated, ball = yellow. Views dropped by the line check are shown greyed out. Camera per frame from experiments/first_kick/sequence/cameras.json;
the fitted per-view time offset is not applied here (the drawing is the skeleton at the marked time)."""
import json, sys
import cv2, numpy as np
from seqcommon import *
from cameras import cam_from_json
pos = [a for a in sys.argv[1:] if not a.startswith("--") and (sys.argv[sys.argv.index(a) - 1] not in ("--views", "--offsets"))]
opt = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
kick = json.load(open(pos[0] if pos else ROOT / "scene/kick.json")); outp = pos[1] if len(pos) > 1 else str(SEQ / "check_on_frames.jpg")
SHOW_VIEWS = opt("--views", ",".join(VIEWS)).split(","); SHOW_OFFSETS = [int(x) for x in opt("--offsets", ",".join(map(str, OFFSETS))).split(",")]
camj = json.load(open(SEQ / "cameras.json"))["views"]; boxes = load_players(); T = 200
frames = {f["offset"]: f for f in kick["frames"]}; bones = kick["bones"]; rows = []
for v in SHOW_VIEWS:
    row = []
    for k in SHOW_OFFSETS:
        if (v, k) in NOSHOT:
            im = np.zeros((T, T, 3), np.uint8); cv2.putText(im, f"{v} {k:+d}: not in shot", (4, 14), 0, 0.4, (0, 255, 255), 1, cv2.LINE_AA); row.append(im); continue
        x, y, s = boxes[v][str(k)]; im = cv2.imread(str(frame_png(v, k))); sc = T / s
        im = cv2.resize(im[y:y + s, x:x + s], (T, T), interpolation=cv2.INTER_AREA)
        cam = cam_from_json(camj[v][str(k)]["camera"]); fr = frames[k]; J = {n: j for n, j in fr["joints"].items() if j}
        if J:
            names = list(J); px = cam.project(np.array([J[n]["xyz"] for n in names])); pt = {n: ((p[0] - x) * sc, (p[1] - y) * sc) for n, p in zip(names, px)}
            for a, b in bones:
                if a in pt and b in pt and np.isfinite(pt[a]).all() and np.isfinite(pt[b]).all():
                    cv2.line(im, (int(pt[a][0]), int(pt[a][1])), (int(pt[b][0]), int(pt[b][1])), (255, 255, 255), 1, cv2.LINE_AA)
            for n, p in pt.items():
                if np.isfinite(p).all(): cv2.circle(im, (int(p[0]), int(p[1])), 3, (0, 200, 0) if J[n]["status"] == "seen" else (0, 140, 255), -1, cv2.LINE_AA)
        if fr["ball"]:
            p = cam.project(np.array([fr["ball"]]))[0]; cv2.circle(im, (int((p[0] - x) * sc), int((p[1] - y) * sc)), 6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(im, f"{v} {k:+d}", (4, 14), 0, 0.45, (0, 255, 255), 1, cv2.LINE_AA); row.append(im)
    rows.append(np.hstack(row))
cv2.imwrite(outp, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82]); print("wrote", outp)
