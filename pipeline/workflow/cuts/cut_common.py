"""Pieces shared by the cut-detector blocks (pasted ahead of each block's run function by build_cut_workflow.py)."""

import cv2
import numpy as np


def fingerprint(bgr):
    """(colour histogram summing to 1, grey picture 0..1) of a frame shrunk to 64x36."""
    small = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel()
    return hist / hist.sum(), cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def hist_dist(a, b):
    return 0.5 * np.abs(a - b).sum(-1)  # 0 identical .. 1 disjoint; works on one pair or stacks of pairs


def grey_dist(a, b):
    return np.abs(a - b).mean((-1, -2))  # 0 identical .. 1 black against white


def blend_residual(grey, c, s):
    """How badly frame mid-points between c-s and c+s fail to be a cross-fade of the two ends: ~0 for a dissolve,
    large for pans and zooms (measured: dissolves 0.2-0.4, pans/zooms 0.57-0.68)."""
    a, d = grey[c - s], grey[c + s] - grey[c - s]
    out = []
    for k in range(c - s + 2, c + s - 1, 2):
        m = grey[k] - a
        alpha = np.clip((m * d).sum() / max(float((d * d).sum()), 1e-6), 0, 1)
        out.append(np.abs(m - alpha * d).mean() / max(float(np.abs(d).mean()), 1e-6))
    return float(np.mean(out)) if out else 1.0


def frames_for(seconds, fps, floor=2):
    return max(floor, int(round(seconds * (fps or 25.0))))


def video_state(self, image, make):
    """House pattern (byte_tracker v3, frame_delay): one state per video_identifier on self; a frame number that goes
    backwards means the identifier was reused by a new stream, so that video starts again."""
    md = image.video_metadata
    states = getattr(self, "cut_states", None)
    if states is None:
        states = self.cut_states = {}
    fn = getattr(md, "frame_number", None)
    st = states.get(md.video_identifier)
    if st is None or (fn is not None and st["last_frame"] is not None and fn < st["last_frame"]):
        st = states[md.video_identifier] = make()
        st["fresh"] = True
    else:
        st["fresh"] = False
    st["last_frame"] = fn
    return st, getattr(md, "fps", None)
