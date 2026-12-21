"""Shared helpers for the timing experiment: exact frame decoding, static-graphics masks, background registration."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TIMING = ROOT / "timing"
VIDEO = ROOT / "video/pulisic-bicycle-kick.mp4"
SCRATCH = Path("/private/tmp/claude-501/s/633156717247/scratchpad/timing")
CONTACT = {"live": 273, "side": 3206, "front": 2664, "low": 3654}
VIEWS = tuple(CONTACT)
CROPS = {"live": (395, 465, 240), "side": (900, 395, 220), "front": (400, 510, 300), "low": (760, 300, 600)}  # same as consensus/mark.py
OFFSETS = (-2, -1, 1, 2)
WINDOW = 10
SIZE = (1920, 1080)


def decode_windows(window=WINDOW):
    """Decode the video sequentially from frame 0 (so frame numbers are exact) and keep contact +- window for every view.
    Returns {view: {frame number: BGR image}}."""
    want = {v: set(range(c - window, c + window + 1)) for v, c in CONTACT.items()}
    last = max(max(s) for s in want.values())
    cap = cv2.VideoCapture(str(VIDEO))
    out = {v: {} for v in CONTACT}
    for n in range(last + 1):
        ok, f = cap.read()
        if not ok:
            raise RuntimeError(f"video ended at frame {n}")
        for v, s in want.items():
            if n in s:
                out[v][n] = f
    return out


def static_mask(frames, grey=None):
    """Pixels that do not change between neighbouring frames while the picture as a whole does (broadcast graphics, logo).
    frames: list of consecutive BGR images. Returns bool array, True = static graphic."""
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.int16) for f in frames]
    d = [np.abs(a - b) for a, b in zip(g[:-1], g[1:])]
    level = np.array([x.mean() for x in d])
    busy = [x for x, m in zip(d, level) if m >= np.median(level)]  # skip repeated frames
    small = np.mean([x <= 1 for x in busy], axis=0) >= 0.95
    small = cv2.morphologyEx(small.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # keep only static regions that are big enough to be graphics, not just flat sky/shadow: they must contain texture
    gr = g[len(g) // 2].astype(np.uint8)
    tex = cv2.Laplacian(gr, cv2.CV_16S)
    tex = (np.abs(tex) > 6).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(small)
    keep = np.zeros_like(small)
    for i in range(1, n):
        blob = lab == i
        if stats[i, cv2.CC_STAT_AREA] > 400 and tex[blob].mean() > 0.02:
            keep[blob] = 1
    keep[:110, :450] = 1  # broadcaster logo, as in solve_front
    return cv2.dilate(keep, np.ones((9, 9), np.uint8)).astype(bool)


SIFT = cv2.SIFT_create(5000)
FLANN = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))


def features(image, mask=None):
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    m = np.full(g.shape, 255, np.uint8)
    if mask is not None:
        m[mask] = 0
    return SIFT.detectAndCompute(g, m)


def match(fa, fb, ratio=0.75, thresh=1.5):
    """Background matches a -> b: RANSAC homography, moving players fall out. Returns (H, pa, pb, n_candidates)."""
    (ka, da), (kb, db) = fa, fb
    m = [x for x, y in FLANN.knnMatch(da, db, k=2) if x.distance < ratio * y.distance]
    p = np.float32([ka[x.queryIdx].pt for x in m])
    q = np.float32([kb[x.trainIdx].pt for x in m])
    h, inl = cv2.findHomography(p, q, cv2.RANSAC, thresh)
    inl = inl.ravel().astype(bool)
    return cv2.findHomography(p[inl], q[inl], 0)[0], p[inl].astype(float), q[inl].astype(float), len(m)
