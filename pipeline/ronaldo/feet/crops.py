"""Enlarged video crops with a pixel grid in full-frame coordinates, for marking boots by eye. Nothing from any model or fit is drawn. crops.py DEST SHOT SCALE frame[:x0:y0:x1:y1] ..."""
import sys
from pathlib import Path
import cv2, numpy as np
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "ronaldo/auto"))
import lib as L
BOX = {(e["shot"], e["frame"]): e["person_box"] for e in L.load(ROOT / "ronaldo/auto/index.json")["entries"]}


def crop(im, box, sc, step=20, text=""):
    x0, y0, x1, y1 = (int(v) for v in box); x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(L.W, x1), min(L.H, y1)
    a = cv2.resize(im[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC); g = a.copy()
    for x in range(-(-x0 // step) * step, x1, step): cv2.line(g, (int((x - x0 + .5) * sc), 0), (int((x - x0 + .5) * sc), a.shape[0]), (255, 255, 255), 1)
    for y in range(-(-y0 // step) * step, y1, step): cv2.line(g, (0, int((y - y0 + .5) * sc)), (a.shape[1], int((y - y0 + .5) * sc)), (255, 255, 255), 1)
    a = cv2.addWeighted(a, .78, g, .22, 0); big = step * 2 if sc * step < 60 else step
    for x in range(-(-x0 // big) * big, x1, big): L.label(a, "", 0); cv2.putText(a, str(x), (int((x - x0 + .5) * sc) + 2, 11), 0, .38, (0, 255, 255), 1, cv2.LINE_AA)
    for y in range(-(-y0 // big) * big, y1, big): cv2.putText(a, str(y), (1, int((y - y0 + .5) * sc) - 2), 0, .38, (0, 255, 255), 1, cv2.LINE_AA)
    L.label(a, text, a.shape[0] - 8); return a


if __name__ == "__main__":
    dest, shot, sc = sys.argv[1], sys.argv[2], float(sys.argv[3]); V = L.Video(); T = []
    for q in sys.argv[4:]:
        p = [int(float(v)) for v in q.split(":")]; b = p[1:]
        if len(b) != 4: b = BOX[shot, p[0]]; b = [b[0] - 45, b[1] - 45, b[2] + 45, b[3] + 45]
        T.append(crop(V.get(p[0]), b, sc, text=f"{shot} {p[0]}"))
    h = max(t.shape[0] for t in T); w = max(t.shape[1] for t in T); T = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in T]
    n = max(1, int(1960 // w)); 
    while len(T) % n: T.append(np.zeros_like(T[0]))
    cv2.imwrite(dest, np.vstack([np.hstack(T[i:i + n]) for i in range(0, len(T), n)])); print(cv2.imread(dest).shape)
