"""Ask the local ViTPose service for the frames between the labelled pictures. Free. -> dense.json, kept between runs.
    pipeline/workflow/.venv/bin/python -B training/labels/track_check/ask_dense.py"""
import json, sys, time
from pathlib import Path
import cv2
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "pipeline/live"), str(ROOT / "pipeline/live/cam")]
from joints import PoseError, look_vitpose
from sequence import differ

J = lambda p: json.loads(Path(p).read_text())
EXTRA, HOLE, FAR, WEAK = 5, 4, 0.35, 0.35
out_file = HERE / "dense.json"
out = J(out_file) if out_file.exists() else {}
have = {p.stem for p in (ROOT / "training/labels/corrections").glob("*.json")}
tracks, shots = J(ROOT / "training/labels/work/tracks.json"), {}
for p in J(ROOT / "training/labels/pictures.json")["pictures"]:
    shots.setdefault(p["shot"], []).append(p)
shots = {s: L for s, L in shots.items() if any(p["id"] in have for p in L) and s not in out}
videos = {}
for s, L in shots.items():
    videos.setdefault(L[0]["video"], []).append(s)
start, asked = time.time(), 0
for video, names in videos.items():
    c, at = cv2.VideoCapture(str(ROOT / video)), 0
    for s in sorted(names, key=lambda s: min(p["frame"] for p in shots[s])):
        labelled = {p["frame"] for p in shots[s]}
        tr = {int(k): v for k, v in tracks[s].items()}
        ks, rows, lost = np.array(sorted(tr)), {}, {}
        a, b = min(labelled) - EXTRA, max(labelled) + EXTRA
        assert at <= a, s
        while at < a:
            assert c.grab()
            at += 1
        for f in range(a, b + 1):
            ok, im = c.read()
            at += 1
            if not ok:
                break
            if f in labelled:
                continue
            i = np.searchsorted(ks, f)
            if f in tr:
                box, xy = np.array(tr[f]["box"]), np.array(tr[f]["xy"])
            elif 0 < i < len(ks) and ks[i] - ks[i - 1] <= HOLE:
                w = (f - ks[i - 1]) / (ks[i] - ks[i - 1])
                box, xy = ((1 - w) * np.array(tr[ks[i - 1]][k]) + w * np.array(tr[ks[i]][k]) for k in ("box", "xy"))
            else:
                lost[f] = "no box"
                continue
            for t in range(4):
                try:
                    people = look_vitpose(im, [float(v) for v in box])["people"]
                    break
                except PoseError as e:
                    if t == 3:
                        raise
                    time.sleep(5)
            asked += 1
            tall = np.linalg.norm(np.ptp(xy[5:], 0))
            p = min(people, key=lambda p: differ(p["xy"], xy, tall) - 0.3 * p["score"])
            if p["score"] < WEAK or differ(p["xy"], xy, tall) > FAR:
                lost[f] = "score %.2f, %.2f from the track" % (p["score"], differ(p["xy"], xy, tall))
                continue
            rows[f] = dict(xy=np.round(p["xy"], 1).tolist(), conf=np.round(p["conf"], 3).tolist(), turn=p["turn"])
        out[s] = dict(rows=rows, lost=lost)
        out_file.write_text(json.dumps(out))
        print(s, len(rows), "lost", len(lost), "asked", asked, "%.0f s" % (time.time() - start), flush=True)
