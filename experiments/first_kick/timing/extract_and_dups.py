"""Step 1: exact frames contact-2..+2 for the four views, and a duplicate / blend check over contact-10..+10.

Usage: uv run -q python experiments/first_kick/timing/extract_and_dups.py
Writes experiments/first_kick/timing/frames/<view>_<frame>.png (contact +-2, lossless), experiments/first_kick/timing/dups.json, experiments/first_kick/timing/masks/<view>.png (static graphics),
and keeps the +-10 window as npz in work/ (not in git).

Per consecutive pair (k-1 -> k):
  d_full   mean |difference| of grey images outside the static-graphics mask (grey levels; a repeated frame is ~0 up to codec noise)
  d_crop   the same inside the player crop used for marking (the player moves even where the pan is smooth)
  shift    background shift at the image centre, from a RANSAC homography on SIFT matches (px); 0 for a repeated frame
  blend    for frame k: weight a in  f_k ~ a W(f_{k-1}) + (1-a) W(f_{k+1})  (W = warp by background homography), the residual of that
           blend, and the best single-neighbour residual. A true blend has 0.15 < a < 0.85 and a residual clearly below both singles.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import CONTACT, CROPS, OFFSETS, ROOT, SCRATCH, TIMING, VIEWS, WINDOW, decode_windows, features, match, static_mask


def main():
    (TIMING / "frames").mkdir(exist_ok=True)
    (TIMING / "masks").mkdir(exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    win = decode_windows()
    report = {}
    for v, c in CONTACT.items():
        ref = cv2.imread(str(ROOT / f"experiments/first_kick/frames/bicycle/{v}.png"))
        same = bool(np.array_equal(ref, win[v][c]))
        print(f"{v}: contact frame {c} identical to experiments/first_kick/frames/bicycle/{v}.png: {same}")
        assert same, f"{v}: decoded frame {c} differs from experiments/first_kick/frames/bicycle/{v}.png"
        for k in (0, *OFFSETS):
            cv2.imwrite(str(TIMING / "frames" / f"{v}_{c + k}.png"), win[v][c + k])
        order = list(range(c - WINDOW, c + WINDOW + 1))
        imgs = [win[v][f] for f in order]
        mask = static_mask(imgs)
        cv2.imwrite(str(TIMING / "masks" / f"{v}.png"), mask.astype(np.uint8) * 255)
        grey = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in imgs]
        ox, oy, s = CROPS[v]
        feats = [features(i, mask) for i in imgs]
        rows = []
        for i in range(1, len(order)):
            d = np.abs(grey[i].astype(np.int16) - grey[i - 1].astype(np.int16))
            dfull = float(d[~mask].mean())
            dcrop = float(d[oy:oy + s, ox:ox + s][~mask[oy:oy + s, ox:ox + s]].mean())
            try:
                h, _, _, _ = match(feats[i - 1], feats[i])
                sh = cv2.perspectiveTransform(np.array([[[960.0, 540.0]]]), h)[0, 0] - [960, 540]
                shift = [float(sh[0]), float(sh[1])]
            except Exception:
                shift = [float("nan")] * 2
            rows.append(dict(frame=order[i], k=order[i] - c, d_full=dfull, d_crop=dcrop, shift=shift, shift_norm=float(np.hypot(*shift))))
        # blends
        blends = []
        for i in range(1, len(order) - 1):
            try:
                hp = match(feats[i - 1], feats[i])[0]
                hn = match(feats[i + 1], feats[i])[0]
            except Exception:
                continue
            wp = cv2.warpPerspective(grey[i - 1], hp, (1920, 1080)).astype(np.float32)
            wn = cv2.warpPerspective(grey[i + 1], hn, (1920, 1080)).astype(np.float32)
            ok = (cv2.warpPerspective(np.full_like(grey[i], 255), hp, (1920, 1080)) > 0) & (cv2.warpPerspective(np.full_like(grey[i], 255), hn, (1920, 1080)) > 0)
            ok &= ~mask
            ok[oy:oy + s, ox:ox + s] = False  # player region excluded: the player is not background
            ok = cv2.erode(ok.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            f = grey[i].astype(np.float32)[ok]
            a_, b_ = wp[ok], wn[ok]
            den = ((a_ - b_) ** 2).sum()
            a = float(np.clip(((f - b_) * (a_ - b_)).sum() / den, -0.5, 1.5)) if den > 0 else 0.5
            r = lambda x: float(np.sqrt(np.mean((f - x) ** 2)))
            blends.append(dict(frame=order[i], k=order[i] - c, a=a, r_blend=r(a * a_ + (1 - a) * b_), r_prev=r(a_), r_next=r(b_)))
            rows[i - 1]["lap_var"] = float(cv2.Laplacian(grey[i], cv2.CV_64F)[~mask].var())
        report[v] = dict(contact=c, pairs=rows, blends=blends, static_mask_fraction=float(mask.mean()))
        # one-line summary
        dm = np.array([r["d_full"] for r in rows])
        print(f"  mask {mask.mean() * 100:.1f}% of frame; median d_full {np.median(dm):.2f}")
        print("   k:     " + " ".join(f"{r['k']:>5d}" for r in rows))
        print("   d_full " + " ".join(f"{r['d_full']:5.2f}" for r in rows))
        print("   d_crop " + " ".join(f"{r['d_crop']:5.2f}" for r in rows))
        print("   shift  " + " ".join(f"{r['shift_norm']:5.1f}" for r in rows))
        print("   blend a" + " ".join(f"{b['a']:5.2f}" for b in blends) + "   (k=" + ",".join(str(b['k']) for b in blends[:1]) + "...)")
        print("   rb/min " + " ".join(f"{b['r_blend'] / min(b['r_prev'], b['r_next']):5.2f}" for b in blends))
        np.savez_compressed(SCRATCH / f"{v}_window.npz", frames=np.array(order), **{f"f{f}": win[v][f] for f in order})
    (TIMING / "dups.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
