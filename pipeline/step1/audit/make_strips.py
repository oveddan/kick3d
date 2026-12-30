"""Rebuild the audit strips. Decodes each video once from frame 0, never seeks.

    uv run -q --with opencv-python-headless --with numpy python pipeline/step1/audit/make_strips.py [name-prefix ...]

Reads plan.json: [{"name", "video", "frames": [...], "cols", "mark": [first, last]}]. Marked frames get a red label.
Also writes measures.json: for each strip, mean absolute grey difference between each frame and the one before it.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W = 320


def main():
    plan = [p for p in json.loads((HERE / "plan.json").read_text())
            if not sys.argv[1:] or any(p["name"].startswith(a) for a in sys.argv[1:])]
    by = defaultdict(list)
    for p in plan:
        by[p["video"]].append(p)
    mpath = HERE / "measures.json"
    measures = json.loads(mpath.read_text()) if mpath.exists() else {}
    for video, items in by.items():
        want = {f for p in items for f in p["frames"]}
        spans = [(min(p["frames"]), max(p["frames"])) for p in items]
        cap = cv2.VideoCapture(str(ROOT.parent / video))
        got, diff, prev = {}, {}, None
        for i in range(max(want) + 1):
            ok, fr = cap.read()
            if not ok:
                break
            if any(a - 1 <= i <= b for a, b in spans):
                g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                if prev is not None and prev[0] == i - 1:
                    diff[i] = round(float(np.abs(g - prev[1]).mean()), 2)
                prev = (i, g)
            if i in want:
                got[i] = cv2.resize(fr, (W, round(fr.shape[0] * W / fr.shape[1])), interpolation=cv2.INTER_AREA)
        missing = sorted(want - set(got))
        if missing:
            raise SystemExit(f"{video}: {len(missing)} wanted frames were not decoded, first {missing[0]}")
        for p in items:
            a, b = p.get("mark", (-1, -2))
            tiles = []
            for f in p["frames"]:
                t = got[f].copy()
                cv2.rectangle(t, (0, 0), (66, 20), (0, 0, 200) if a <= f <= b else (0, 0, 0), -1)
                cv2.putText(t, str(f), (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(t)
            c = p.get("cols", 4)
            while len(tiles) % c:
                tiles.append(np.zeros_like(tiles[0]))
            img = np.vstack([np.hstack(tiles[k:k + c]) for k in range(0, len(tiles), c)])
            cv2.imwrite(str(HERE / f"{p['name']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            measures[p["name"]] = {str(f): diff[f] for f in range(min(p["frames"]) , max(p["frames"]) + 1) if f in diff}
        print(video, len(items), flush=True)
    mpath.write_text(json.dumps(measures) + "\n")


if __name__ == "__main__":
    main()
