"""Rough square player box [x, y, side] (frame px) per view and marked offset -> experiments/first_kick/sequence/players.json, and experiments/first_kick/sequence/players_sheet.jpg.
Boxes were set by hand from experiments/first_kick/sequence/sheet.jpg (wide context) and a first auto-proposal sheet, then generous margins added so he is fully
inside; the contact boxes of live/side/front are those of experiments/first_kick/consensus/mark.py. Low uses 1080-square crops (he is large and partly leaves the frame).
The mark-making script still places each crop via the per-frame camera registration only for the +-registration sanity check; the box is what is cropped."""
import json
import cv2, numpy as np
from seqcommon import *
BOX = {
 "live": {-12: [375, 455, 260], -8: [378, 455, 260], -4: [381, 455, 260], 0: [395, 465, 240], 4: [378, 404, 300], 8: [382, 384, 300], 12: [386, 414, 300]},
 "side": {-12: [822, 329, 280], -8: [858, 376, 280], -4: [846, 341, 280], 0: [900, 395, 220], 4: [846, 353, 280], 8: [846, 376, 280], 12: [836, 382, 280]},
 "front": {-12: [340, 555, 330], -8: [377, 545, 330], -4: [385, 510, 320], 0: [400, 510, 300], 4: [380, 480, 330], 8: [375, 455, 340], 12: [375, 455, 340]},
 "low": {-12: [560, 0, 1080], -8: [560, 0, 1080], -4: [640, 0, 1080], 0: [520, 0, 1080], 4: [360, 0, 1080], 8: [360, 0, 1080], 12: [300, 0, 1080]},
}
EARLY = {  # -36 .. -16, set by eye from the wide early sheet (player centre +- 20 px); he is small and upright there, so the boxes are smaller
 "live": {-36: [361, 405, 240], -32: [361, 407, 240], -28: [364, 420, 240], -24: [370, 432, 240], -20: [370, 435, 240], -16: [372, 445, 240]},
 "side": {-36: [865, 390, 220], -32: [865, 390, 220], -28: [865, 390, 220], -24: [865, 390, 220], -20: [865, 385, 220], -16: [855, 380, 230]},
 "front": {-36: [40, 535, 330], -32: [106, 535, 330], -28: [123, 535, 330], -24: [206, 535, 330], -20: [256, 535, 330], -16: [290, 535, 330]},
 "low": {k: [560, 0, 1080] for k in (-36, -32, -28, -24, -20, -16)},   # placeholders: not in shot, never used
}
for _v in BOX: BOX[_v].update(EARLY[_v])
BOX["side"][0] = [846, 347, 280]   # the contact crop of experiments/first_kick/consensus/ (220 px) was tighter than its neighbours: same roomy size now
for _v, _d in BOX.items():            # the new in-between frames: mean of the two neighbouring hand-set boxes (centre and size), rounded
    base = {k: list(b) for k, b in _d.items()}
    for _k, (_a, _b) in {-6: (-8, -4), -2: (-4, 0), 2: (0, 4), 6: (4, 8)}.items():
        A, B = base[_a], base[_b]; side = max(A[2], B[2]); cx = (A[0] + A[2] / 2 + B[0] + B[2] / 2) / 2; cy = (A[1] + A[3 - 1] * 0 + A[2] / 2 + B[1] + B[2] / 2) / 2
        _d[_k] = [int(round(min(max(cx - side / 2, 0), 1920 - side))), int(round(min(max(cy - side / 2, 0), 1080 - side))), side]
    _d.update({k: _d[k] for k in sorted(_d)})
BOX = {v: {k: d[k] for k in OFFSETS} for v, d in BOX.items()}
assert all(0 <= x and 0 <= y and x + s <= 1920 and y + s <= 1080 for d in BOX.values() for x, y, s in d.values())


if __name__ == "__main__":
    (SEQ / "players.json").write_text(json.dumps({v: {str(k): b for k, b in d.items()} for v, d in BOX.items()}, indent=1))
    rows = []
    for v in VIEWS:
        row = []
        for k in [o for o in OFFSETS if (v, o) not in NOSHOT]:
            x, y, s = BOX[v][k]; im = cv2.imread(str(frame_png(v, k)))
            t = cv2.resize(im[y:y + s, x:x + s], (240, 240)); cv2.putText(t, f"{v}{k:+d} {s}", (4, 16), 0, 0.5, (0, 255, 255), 1); row.append(t)
        rows.append(np.hstack(row))
    W = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows]
    cv2.imwrite(str(SEQ / "players_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 75])
