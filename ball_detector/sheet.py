"""Contact sheets in work/, to look at. tiles([(id, crop [x0, y0, side], boxes [(box, colour, text)])], file, columns, tile size)"""
from pathlib import Path
import cv2, numpy as np
W = Path(__file__).resolve().parent / "work"


def tiles(items, name, cols=8, size=240):
    out = []
    for i, (x, y, s), boxes in items:
        im = cv2.imread(str(W / "frames" / (i + ".jpg"))); h, w = im.shape[:2]; x, y, s = int(x), int(y), int(s); p = np.zeros((s, s, 3), np.uint8); a, b, c, d = max(x, 0), max(y, 0), min(x + s, w), min(y + s, h); p[b - y:d - y, a - x:c - x] = im[b:d, a:c]
        z = size / s; p = cv2.resize(p, (size, size), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)
        for q, colour, text in boxes:
            u = [int((q[0] - x) * z) - 2, int((q[1] - y) * z) - 2, int((q[2] - x) * z) + 2, int((q[3] - y) * z) + 2]; cv2.rectangle(p, tuple(u[:2]), tuple(u[2:]), colour, 1); cv2.putText(p, text, (u[0], max(u[1] - 2, 9)), 0, .34, colour, 1, cv2.LINE_AA)
        cv2.putText(p, i, (3, size - 4), 0, .36, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(p, i, (3, size - 4), 0, .36, (255, 255, 255), 1, cv2.LINE_AA); out.append(p)
    while len(out) % cols: out.append(np.zeros((size, size, 3), np.uint8))
    cv2.imwrite(str(W / name), np.vstack([np.hstack(out[k:k + cols]) for k in range(0, len(out), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
