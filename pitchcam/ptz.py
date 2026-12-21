"""One pan-tilt-zoom camera seen in several frames of the same shot.

A broadcast camera on a fixed head turns and zooms but does not move, so every frame of a shot shares one
camera position (and, here, one lens distortion), while rotation and focal length change per frame. Solving the
frames together pools their lines: a frame that sees only part of the goal still pins the shared position through
the others.

Two kinds of evidence:
- pixels on named template lines in each frame (as in `solve_camera`);
- optional background matches between two frames (stands, boards). Because the camera only turns, a match says
  nothing about the position but ties the two frames' rotations and focal lengths together.

Distortion is shared in IMAGE-PLANE units, so it is the same lens bend whatever the zoom: a pixel at radius r
(undistorted, from the image centre) moves outwards by a fraction `kd * (r / 1000 px)^2`. It is bounded, because a
long-lens fit can otherwise trade it for focal length and distance.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from pitchcam.camera import Camera, line_distances, solve_camera
from pitchcam.template import Template

Match = tuple[int, int, np.ndarray, np.ndarray]
"""(frame i, frame j, (N, 2) pixels in i, (N, 2) the same scene points in j)."""


def ptz_camera(position, rotation, focal, size, kd: float = 0.0) -> Camera:
    """A Camera whose distortion is `kd` per (1000 px)^2 of image radius."""
    return Camera(float(focal), np.asarray(rotation, float), np.asarray(position, float), tuple(size), kd * focal**2 / 1e6)


def image_kd(camera: Camera) -> float:
    """The camera's distortion in the image-plane units used here."""
    return camera.k1 * 1e6 / camera.focal**2


@dataclass(frozen=True)
class PTZSolution:
    cameras: list[Camera]
    position: np.ndarray
    kd: float
    rms: float
    """Pixels, over all (frame, line) pairs, each line counting equally."""
    per_line: list[dict[str, float]]
    match_rms: float | None
    """Pixels, background matches transferred between frames."""


def _pack(position, kd, cameras: Sequence[Camera]) -> np.ndarray:
    x = [np.asarray(position, float), [kd]]
    for c in cameras:
        x += [[np.log(c.focal)], cv2.Rodrigues(c.rotation)[0].ravel()]
    return np.concatenate(x)


def _unpack(x: np.ndarray, size, n: int) -> list[Camera]:
    position, kd = x[:3], x[3]
    out = []
    for i in range(n):
        f, r = x[4 + 4 * i], x[5 + 4 * i : 8 + 4 * i]
        out.append(ptz_camera(position, cv2.Rodrigues(r)[0], np.exp(f), size, kd))
    return out


def transfer(a: Camera, b: Camera, pixels: np.ndarray) -> np.ndarray:
    """Where pixels of camera `a` land in camera `b` when both share a position (pure rotation and zoom)."""
    d = a.rays(np.atleast_2d(pixels))
    return b.project(b.position + d)


def _residuals(x, observed, template, size, matches, match_weight, fixed_position=None):
    if fixed_position is not None:
        x = np.concatenate([fixed_position, x])
    cams = _unpack(x, size, len(observed))
    r = [line_distances(cams[i], p, template.lines[n]) / np.sqrt(len(p)) for i, obs in enumerate(observed) for n, p in obs.items()]
    for i, j, pi, pj in matches:
        e = (transfer(cams[i], cams[j], pi) - pj).ravel()
        r.append(np.nan_to_num(e, nan=1e3) * np.sqrt(match_weight / len(pi)))
    return np.concatenate(r) if r else np.zeros(1)


def _fit_one(observed, template, size, start: Camera, others: Sequence[Camera], matches, match_weight):
    """Refine one frame's rotation and focal (position and distortion fixed) from its lines and matches to fixed
    frames, starting from `start` and from each of `others` (keeping the best)."""
    fixed = _pack(start.position, image_kd(start), [])

    def res(x):
        cam = _unpack(np.concatenate([fixed, x]), size, 1)[0]
        r = [line_distances(cam, p, template.lines[n]) / np.sqrt(len(p)) for n, p in observed.items()]
        for other, pi, pj in matches:  # pixels pi in `other`, pj in this frame
            r.append(np.nan_to_num((transfer(other, cam, pi) - pj).ravel(), nan=1e3) * np.sqrt(match_weight / len(pi)))
        return np.concatenate(r) if r else np.zeros(1)

    best = None
    for s in [start, *others]:
        x0 = _pack(start.position, image_kd(start), [s])[4:]
        lo, hi = np.full(4, -np.inf), np.full(4, np.inf)
        lo[0], hi[0] = x0[0] - 1.5, x0[0] + 1.5  # focal within a factor of 4.5 of the start
        fit = least_squares(res, x0, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=1.0)
        best = fit if best is None or fit.cost < best.cost else best
    return _unpack(np.concatenate([fixed, best.x]), size, 1)[0]


def initial_cameras(observed: Sequence[Mapping[str, np.ndarray]], template: Template, size, matches: Sequence[Match] = ()) -> list[Camera]:
    """Start values: solve frames that can stand alone, take the best one's position, then fit every frame's
    rotation and focal at that position, reaching frames that cannot stand alone through matches."""
    alone = {}
    for i, obs in enumerate(observed):
        try:
            alone[i] = solve_camera(obs, template, size)
        except ValueError:
            pass
    if not alone:
        raise ValueError("no frame has enough crossing lines to start from")
    best = min(alone.values(), key=lambda s: s.rms).camera
    cams: dict[int, Camera] = {}
    for i, s in alone.items():
        start = ptz_camera(best.position, s.camera.rotation, s.camera.focal, size)
        cams[i] = _fit_one(observed[i], template, size, start, [], [], 0)
    todo = [i for i in range(len(observed)) if i not in cams]
    while todo:
        progress = False
        for j in list(todo):
            links = [(cams[i], pi, pj) for i, k, pi, pj in matches if k == j and i in cams]
            links += [(cams[k], pj, pi) for i, k, pi, pj in matches if i == j and k in cams]
            if not links:
                continue
            other = links[0][0]
            # start from the linked frame, turned and zoomed by the homography between them (h ~ Kj Rj Ri^T Ki^-1)
            h, _ = cv2.findHomography(links[0][1], links[0][2], 0)
            h = h / h[2, 2]
            focal = other.focal * np.sqrt(abs(np.linalg.det(h[:2, :2])))
            k = lambda f: np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
            u, _, vt = np.linalg.svd(np.linalg.inv(k(focal)) @ h @ k(other.focal) @ other.rotation)
            rotation = u @ vt * np.sign(np.linalg.det(u @ vt))
            start = ptz_camera(other.position, rotation, focal, size, image_kd(other))
            cams[j] = _fit_one(observed[j], template, size, start, [other], links, 2.0)
            todo.remove(j)
            progress = True
        if not progress:
            raise ValueError(f"frames {todo} have too few lines and no matches to a solved frame")
    return [cams[i] for i in range(len(observed))]


def solve_ptz(
    observed: Sequence[Mapping[str, np.ndarray]],
    template: Template,
    size: tuple[int, int],
    matches: Sequence[Match] = (),
    *,
    distortion: float = 0.0,
    match_weight: float = 2.0,
    start: Sequence[Camera] | None = None,
    fixed_position: np.ndarray | None = None,
) -> PTZSolution:
    """Solve one shared position (and distortion within +-`distortion`) plus rotation and focal per frame.

    `observed[i]` is {line name: (N, 2) pixels} for frame i. `match_weight` is how many lines' worth one frame
    pair's matches count. `start` gives start cameras (else `initial_cameras`). `fixed_position` holds the position.
    """
    cams = list(start) if start is not None else initial_cameras(observed, template, size, matches)
    position = cams[0].position if fixed_position is None else np.asarray(fixed_position, float)
    kd0 = float(np.clip(np.median([image_kd(c) for c in cams]), -distortion, distortion))
    x0 = _pack(position, kd0, cams)
    lo, hi = np.full(len(x0), -np.inf), np.full(len(x0), np.inf)
    lo[3], hi[3] = -distortion - 1e-12, distortion + 1e-12
    if fixed_position is not None:
        x0, lo, hi = x0[3:], lo[3:], hi[3:]
    fp = None if fixed_position is None else position
    # each frame's residuals depend only on the shared parameters and that frame's (or the matched pair's) own
    rows = [(len(p), (i,)) for i, obs in enumerate(observed) for p in obs.values()] + [(2 * len(pi), (i, j)) for i, j, pi, _ in matches]
    sparsity = np.zeros((sum(n for n, _ in rows), 4 + 4 * len(observed)), bool)
    r = 0
    for n, frames in rows:
        sparsity[r : r + n, :4] = True
        for i in frames:
            sparsity[r : r + n, 4 + 4 * i : 8 + 4 * i] = True
        r += n
    if fp is not None:
        sparsity = sparsity[:, 3:]
    fit = least_squares(_residuals, x0, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=1.0, jac_sparsity=sparsity if r else None,
                        args=(observed, template, size, matches, match_weight, fp), max_nfev=2000)
    x = fit.x if fp is None else np.concatenate([fp, fit.x])
    cams = _unpack(x, size, len(observed))
    per_line = [{n: float(np.sqrt(np.mean(line_distances(c, p, template.lines[n]) ** 2))) for n, p in obs.items()} for c, obs in zip(cams, observed)]
    rms = float(np.sqrt(np.mean([v**2 for d in per_line for v in d.values()])))
    m = [np.linalg.norm(transfer(cams[i], cams[j], pi) - pj, axis=1) for i, j, pi, pj in matches]
    match_rms = float(np.sqrt(np.mean(np.concatenate(m) ** 2))) if m else None
    return PTZSolution(cams, x[:3].copy(), float(x[3]), rms, per_line, match_rms)


def ray_offset(a: Camera, b: Camera, point: np.ndarray) -> float:
    """How far (metres) camera `b`'s sight line through the pixel where `a` sees `point` passes from `point`.

    This is what matters for triangulation: two cameras can disagree about range yet agree about the ray.
    """
    px = a.project(np.atleast_2d(point))
    d = b.rays(px)[0]
    v = np.asarray(point, float) - b.position
    return float(np.linalg.norm(v - (v @ d) * d))
