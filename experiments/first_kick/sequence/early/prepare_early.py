"""Early batch (preparation only): frames, per-frame cameras with the paint check, for offsets -90 .. -40 every 5 frames in live, side and front.
Everything goes to experiments/first_kick/sequence/early/; nothing the running marking process reads is touched.
  uv run -q python experiments/first_kick/sequence/early/prepare_early.py
Cameras: the -36 camera of experiments/first_kick/sequence/cameras.json, then SIFT background registration chained outwards (-40, -45, ..., -90), same method and paint check as cameras.py."""
import json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[3] / "pipeline"))
from seqcommon import CONTACT, ROOT, VIDEO
import cameras as C
EARLY = tuple(range(-90, -39, 5)); VIEWS3 = ("live", "side", "front")


def fpng(v, k): return HERE / "frames" / f"{v}_{k:+d}.png"


def extract():
    want = {CONTACT[v] + k: (v, k) for v in VIEWS3 for k in EARLY}; cap = cv2.VideoCapture(str(VIDEO))
    for n in range(max(want) + 1):
        ok, f = cap.read(); assert ok
        if n in want: cv2.imwrite(str(fpng(*want[n])), f)


def main():
    if not all(fpng(v, k).exists() for v in VIEWS3 for k in EARLY): extract()
    base = json.load(open(HERE.parent / "cameras.json"))["views"]; out = {"note": "early cameras: chained from the -36 camera, position fixed", "views": {}}
    for v in VIEWS3:
        mask = cv2.imread(str(ROOT / f"experiments/first_kick/timing/masks/{v}.png"), 0) > 0
        order = [-36] + sorted(EARLY, reverse=True)   # -36, -40, -45, ... -90
        imgs = {k: cv2.imread(str(HERE.parent / "frames" / f"{v}_{k:+d}.png")) if k == -36 else cv2.imread(str(fpng(v, k))) for k in order}
        feats = {k: C.features(i, mask) for k, i in imgs.items()}; cams = {-36: C.cam_from_json(base[v]["-36"]["camera"])}; rows = {}
        for a, b in zip(order[:-1], order[1:]):
            _, p, q, n = C.match(feats[a], feats[b]); cams[b], rms, med = C.register_camera(cams[a], p, q)
            grey = imgs[b].min(axis=2); lrms, per, nn, _ = C.line_error(cams[b], grey)
            rows[b] = dict(offset=b, frame=CONTACT[v] + b, camera=C.cam_to_json(cams[b]), registration_rms_px=rms, n_matches=int(len(p)), check=dict(line_rms_px=lrms, per_line_rms=per))
            print(f"{v:5s} {b:+d}: lines {sorted(per)} rms {None if lrms is None else round(lrms, 2)}  reg rms {rms:.2f} n={len(p)}", flush=True)
        out["views"][v] = rows
    (HERE / "cameras_early.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
