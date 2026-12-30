"""Helpers for solving one camera over a whole shot: chains of background homographies, and carrying known
template lines from a solved frame to any other frame of the shot so they can be snapped onto the paint there.

A chain stores the homography between each pair of neighbouring frames; `compose` multiplies them to reach any
frame from any other (in either direction). Composed over many frames they drift a little, which is why carried
lines are only start points for `snap`, never observations themselves.
"""

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from pitchcam.camera import Camera
from pitchcam.template import Template

Chain = Mapping[tuple[int, int], np.ndarray]
"""{(a, b): 3x3 homography taking pixels of frame a to frame b} for neighbouring frames a < b."""


def compose(chain: Chain, frames: Sequence[int], a: int, b: int) -> np.ndarray:
    """Homography from frame `a` to frame `b`, both in `frames` (the sorted frames the chain links)."""
    i, j = frames.index(a), frames.index(b)
    h = np.eye(3)
    if i <= j:
        for s, t in zip(frames[i:j], frames[i + 1 : j + 1]):
            h = chain[(s, t)] @ h
    else:
        for s, t in zip(frames[j:i][::-1], frames[j + 1 : i + 1][::-1]):
            h = np.linalg.inv(chain[(s, t)]) @ h
    return h / h[2, 2]


def map_pixels(h: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pixels, np.float64).reshape(1, -1, 2), h)[0]


def carry_lines(camera: Camera, template: Template, h: np.ndarray, size, margin: float = 8, samples: int = 200,
                names: Sequence[str] | None = None, min_length: float = 60) -> dict[str, np.ndarray]:
    """Template lines as `camera` sees them, moved by homography `h` into another frame and cut to that frame.

    Returns {line name: (N, 2) polyline} for lines with at least `min_length` pixels inside the frame (less
    `margin`). Each polyline keeps only its inside samples, in order.
    """
    out = {}
    lo, hi = np.full(2, margin), np.array(size, float) - margin
    for n in names or template.lines:
        a, b = (np.array(p, float) for p in template.lines[n])
        pts = a + np.linspace(0, 1, samples)[:, None] * (b - a)
        px = camera.project(pts)
        ok = np.isfinite(px).all(1)
        if ok.sum() < 2:
            continue
        q = map_pixels(h, px[ok])
        inside = np.all((q >= lo) & (q <= hi), axis=1)
        q = q[inside]
        if len(q) >= 2 and np.linalg.norm(q[-1] - q[0]) >= min_length:
            out[n] = q
    return out
