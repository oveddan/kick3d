"""Contact sheets and boundary strips for hand-labelling shot boundaries.

Frames are read strictly sequentially (no seeking), so the printed index is the
0-based decode order, i.e. CAP_PROP_POS_FRAMES before the read.

  python make_sheets.py info  VIDEO...
  python make_sheets.py dense VIDEO NAME STEP [--width 160 --cols 8 --rows 10 --start A --end B]
  python make_sheets.py strip VIDEO NAME F1 [F2 ...] [--pad 12]   (F may be A-B)
  python make_sheets.py timeline VIDEO NAME
        one pixel column per frame (top: each row averaged across the picture;
        bottom: the centre column), for reading by eye; nothing is thresholded
"""
import argparse
import os
import sys

import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sheets")


def frames(path, check=True):
    """(index, picture) in decode order. A read that fails before the reported frame count is an error, not the end."""
    cap = cv2.VideoCapture(path)
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield i, img
        i += 1
    if not i:
        raise SystemExit(f"no frames could be decoded from {path}")
    if check and i < reported:
        raise SystemExit(f"{path}: decoding stopped after {i} of {reported} reported frames")


def thumb(img, i, width):
    t = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])),
                   interpolation=cv2.INTER_AREA)
    s = width / 160 * 0.45
    cv2.rectangle(t, (0, 0), (int(len(str(i)) * 19 * s) + 4, int(26 * s)), (0, 0, 0), -1)
    cv2.putText(t, str(i), (2, int(21 * s)), cv2.FONT_HERSHEY_SIMPLEX, s * 1.1,
                (0, 255, 255), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(t, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(255, 0, 255))


def grid(thumbs, cols):
    blank = np.zeros_like(thumbs[0])
    thumbs = thumbs + [blank] * (-len(thumbs) % cols)
    return np.vstack([np.hstack(thumbs[k:k + cols]) for k in range(0, len(thumbs), cols)])


def save(name, img):
    path = os.path.join(OUT, name)
    if not cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise SystemExit(f"could not write {path}")
    print(name, img.shape[1], "x", img.shape[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["info", "dense", "strip", "timeline"])
    p.add_argument("args", nargs="+")
    p.add_argument("--width", type=int, default=160)
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--rows", type=int, default=10)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=10 ** 9)
    p.add_argument("--pad", type=int, default=12)
    p.add_argument("--every", type=int, default=1, help="strip: keep every Nth frame of a range")
    p.add_argument("--crop", help="strip: x0,y0,x1,y1 as fractions of the picture")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if a.cmd == "info":
        for path in a.args:
            cap = cv2.VideoCapture(path)
            reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w, h = int(cap.get(3)), int(cap.get(4))
            n = sum(1 for _ in frames(path, check=False))  # info is where a short decode gets reported
            print(f"{path}: {w}x{h} fps={fps:.3f} frames_decoded={n} reported={reported} "
                  f"dur={f'{n / fps:.2f}s' if fps else 'unknown'} size={os.path.getsize(path) / 1e6:.1f}MB")
        return

    path, name = a.args[0], a.args[1]
    if a.cmd == "timeline":
        cols = []
        for i, img in frames(path):
            avg = cv2.resize(img, (1, 70), interpolation=cv2.INTER_AREA)
            mid = cv2.resize(img[:, img.shape[1] // 2:img.shape[1] // 2 + 1], (1, 70),
                             interpolation=cv2.INTER_AREA)
            cols.append(np.vstack([avg, np.zeros((2, 1, 3), np.uint8), mid]))
        per, rows = 1200, []
        for k in range(0, len(cols), per):
            row = np.hstack(cols[k:k + per])
            row = cv2.copyMakeBorder(row, 16, 4, 0, per - row.shape[1], cv2.BORDER_CONSTANT)
            for x in range(0, per, 100):
                cv2.line(row, (x, 10), (x, 15), (255, 255, 255), 1)
                cv2.putText(row, str(k + x), (x + 2, 11), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, (0, 255, 255), 1)
            rows.append(row)
        save(f"{name}.jpg", np.vstack(rows))
    elif a.cmd == "dense":
        step = int(a.args[2])
        buf, page = [], 0
        for i, img in frames(path):
            if i > a.end:
                break
            if i >= a.start and (i - a.start) % step == 0:
                buf.append(thumb(img, i, a.width))
                if len(buf) == a.cols * a.rows:
                    save(f"{name}_{page:02d}.jpg", grid(buf, a.cols))
                    buf, page = [], page + 1
        if buf:
            save(f"{name}_{page:02d}.jpg", grid(buf, a.cols))
    else:
        ranges = []
        for f in a.args[2:]:
            lo, _, hi = f.partition("-")
            ranges.append((int(lo) - a.pad, int(hi or lo) + a.pad))
        keep = {k for lo, hi in ranges for k in range(lo, hi + 1, a.every)}
        def crop(img):
            if not a.crop:
                return img
            x0, y0, x1, y1 = map(float, a.crop.split(","))
            h, w = img.shape[:2]
            return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        got = {i: thumb(crop(img), i, a.width) for i, img in frames(path) if i in keep}
        # one block of rows per range, several blocks per page, a red bar between blocks
        page, blocks, rows = 0, [], 0
        for lo, hi in ranges:
            tiles = [got[k] for k in range(lo, hi + 1, a.every) if k in got]
            if not tiles:
                print(f"skipping range {lo}-{hi} (with padding): no frames there", file=sys.stderr)
                continue
            block = grid(tiles, a.cols)
            r = block.shape[0] // tiles[0].shape[0]
            if blocks and rows + r > a.rows:
                save(f"{name}_{page:02d}.jpg", np.vstack(blocks))
                page, blocks, rows = page + 1, [], 0
            bar = np.zeros((6, block.shape[1], 3), np.uint8)
            bar[:, :, 2] = 255
            blocks.append(np.vstack([block, bar]))
            rows += r
        if blocks:
            save(f"{name}_{page:02d}.jpg", np.vstack(blocks))


if __name__ == "__main__":
    main()
