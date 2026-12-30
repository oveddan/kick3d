"""A pinhole camera with one radial distortion term, and the solver that finds it from known lines.

`solve_camera` takes pixels lying on named template lines. It does not need to know WHERE along a line
a pixel is, so half-hidden lines and lines that leave the frame still count. Start values come from
the corners where observed lines cross; the refinement then uses every pixel.

The principal point is assumed to be the image centre, which a cropped broadcast could break.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares

from pitchcam.template import Template

UNDISTORT_STEPS = 20


@dataclass(frozen=True)
class Camera:
    focal: float
    """Pixels."""
    rotation: np.ndarray
    """3x3, world to camera (x right, y down, z forward)."""
    position: np.ndarray
    """Camera centre in template metres."""
    size: tuple[int, int]
    k1: float = 0.0
    k2: float = 0.0
    """Second radial term (r^4), normalised coordinates."""
    principal: tuple[float, float] | None = None
    """Principal point in pixels; None means the image centre."""

    @property
    def centre(self) -> np.ndarray:
        if self.principal is not None:
            return np.array(self.principal, dtype=float)
        return np.array(self.size, dtype=float) / 2

    def _bend(self, r2: np.ndarray) -> np.ndarray:
        return 1 + self.k1 * r2 + self.k2 * r2**2

    @property
    def projection(self) -> np.ndarray:
        """3x4 matrix for undistorted pixels."""
        k = np.array([[self.focal, 0, self.centre[0]], [0, self.focal, self.centre[1]], [0, 0, 1]])
        return k @ np.column_stack([self.rotation, -self.rotation @ self.position])

    def depth(self, points: np.ndarray) -> np.ndarray:
        return ((np.atleast_2d(points) - self.position) @ self.rotation.T)[:, 2]

    def project(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) metres to (N, 2) pixels; NaN behind the camera."""
        cam = (np.atleast_2d(points) - self.position) @ self.rotation.T
        xy = cam[:, :2] / np.where(cam[:, 2:] > 0.05, cam[:, 2:], np.nan)
        r2 = (xy**2).sum(1, keepdims=True)
        return self.focal * xy * self._bend(r2) + self.centre

    def normalise(self, pixels: np.ndarray) -> np.ndarray:
        """(N, 2) pixels to undistorted normalised coordinates."""
        bent = (np.atleast_2d(pixels) - self.centre) / self.focal
        xy = bent
        for _ in range(UNDISTORT_STEPS if (self.k1 or self.k2) else 0):
            xy = bent / self._bend((xy**2).sum(1, keepdims=True))
        return xy

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Unit directions in the world for (N, 2) pixels."""
        xy = self.normalise(pixels)
        d = np.column_stack([xy, np.ones(len(xy))]) @ self.rotation
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def on_ground(self, pixels: np.ndarray, height: float = 0.0) -> np.ndarray:
        """Where pixels meet the horizontal plane at `height`."""
        d = self.rays(pixels)
        return self.position + d * ((height - self.position[2]) / d[:, 2])[:, None]


@dataclass(frozen=True)
class Solution:
    camera: Camera
    rms: float
    """Pixels, over all fitted line pixels."""
    per_line: dict[str, float]


def _intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Where two fitted image lines cross."""

    def fit(p: np.ndarray) -> np.ndarray:
        c = p.mean(0)
        n = np.linalg.svd(p - c)[2][1]
        return np.append(n, -n @ c)

    x = np.cross(fit(a), fit(b))
    return None if abs(x[2]) < 1e-3 else x[:2] / x[2]


def _corners(observed: Mapping[str, np.ndarray], template: Template) -> tuple[np.ndarray, np.ndarray]:
    """Template points where two observed lines meet in 3D, and their pixels."""
    world, pixels = [], []
    for a, b in combinations(observed, 2):
        (p, p2), (q, q2) = (np.array(template.lines[n], dtype=float) for n in (a, b))
        u, v = p2 - p, q2 - q
        n = np.cross(u, v)
        if np.linalg.norm(n) < 1e-6 or abs((q - p) @ n) / np.linalg.norm(n) > 1e-6:
            continue
        s, t = np.linalg.lstsq(np.column_stack([u, -v]), q - p, rcond=None)[0]
        if not (-1e-6 <= s <= 1 + 1e-6 and -1e-6 <= t <= 1 + 1e-6):
            continue
        pixel = _intersection(observed[a], observed[b])
        if pixel is not None:
            world.append(p + s * u)
            pixels.append(pixel)
    return np.array(world), np.array(pixels)


def _unpack(x: np.ndarray, size: tuple[int, int]) -> Camera:
    return Camera(float(np.exp(x[0])), cv2.Rodrigues(x[1:4])[0], x[4:7].copy(), size, float(x[7]) if len(x) > 7 else 0.0)


def line_distances(camera: Camera, pixels: np.ndarray, line) -> np.ndarray:
    """Signed pixel distance from each (undistorted) pixel to the projected 3D line."""
    ends = (np.array(line, dtype=float) - camera.position) @ camera.rotation.T
    n = np.cross(ends[0], ends[1])
    n = n / (np.linalg.norm(n[:2]) + 1e-12)
    xy = camera.normalise(pixels)
    return camera.focal * (xy @ n[:2] + n[2])


def solve_camera(
    observed: Mapping[str, np.ndarray], template: Template, size: tuple[int, int], distortion: bool = False
) -> Solution:
    """Find the camera from {line name: (N, 2) pixels on that line}. Each line counts equally."""
    world, pixels = _corners(observed, template)
    if len(world) < 4:
        raise ValueError(f"need 4 corners where observed lines cross to start, found {len(world)}")

    def residuals(x: np.ndarray) -> np.ndarray:
        cam = _unpack(x, size)
        return np.concatenate(
            [line_distances(cam, p, template.lines[n]) / np.sqrt(len(p)) for n, p in observed.items()]
        )

    best = None
    for focal in np.geomspace(0.5, 12, 16) * size[0]:
        k = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]])
        try:
            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(world, pixels, k, None, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            continue
        for rvec, tvec in zip(rvecs, tvecs) if ok else ():
            rotation = cv2.Rodrigues(rvec)[0]
            position = (-rotation.T @ tvec).ravel()
            if position[2] <= 0:
                continue
            start = np.concatenate([[np.log(focal)], rvec.ravel(), position])
            fit = least_squares(residuals, start, x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=200)
            cam = _unpack(fit.x, size)
            if cam.position[2] > 0 and (cam.depth(world) > 0).all() and (best is None or fit.cost < best.cost):
                best = fit
    if best is None:
        raise ValueError("no camera above the ground sees these lines")
    if distortion:
        best = least_squares(residuals, np.append(best.x, 0.0), x_scale="jac", loss="soft_l1", f_scale=1.0)
    cam = _unpack(best.x, size)
    errors = {n: line_distances(cam, p, template.lines[n]) for n, p in observed.items()}
    per_line = {n: float(np.sqrt(np.mean(e**2))) for n, e in errors.items()}
    return Solution(cam, float(np.sqrt(np.mean([v**2 for v in per_line.values()]))), per_line)


def refine_camera(
    observed: Mapping[str, np.ndarray], template: Template, start: Camera, *, k2: bool = False, principal: bool = False,
    principal_bound: float = 150.0,
) -> Solution:
    """Refine a solved camera with a richer lens: optionally a second radial term and a free principal point (within
    `principal_bound` pixels of the image centre). Same residuals as `solve_camera`, each line counting equally."""
    size = start.size
    c0 = np.array(size, float) / 2

    def unpack(x):
        i = 8
        kk2 = x[i] if k2 else 0.0
        i += k2
        pp = tuple(c0 + x[i : i + 2]) if principal else None
        return Camera(float(np.exp(x[0])), cv2.Rodrigues(x[1:4])[0], x[4:7].copy(), size, float(x[7]), float(kk2), pp)

    def residuals(x):
        cam = unpack(x)
        return np.concatenate([line_distances(cam, p, template.lines[n]) / np.sqrt(len(p)) for n, p in observed.items()])

    x0 = [np.log(start.focal), *cv2.Rodrigues(start.rotation)[0].ravel(), *start.position, start.k1]
    lo, hi = [-np.inf] * 8, [np.inf] * 8
    if k2:
        x0.append(start.k2)
        lo.append(-np.inf), hi.append(np.inf)
    if principal:
        off = (start.centre - c0) if start.principal is not None else np.zeros(2)
        x0 += list(off)
        lo += [-principal_bound] * 2
        hi += [principal_bound] * 2
    fit = least_squares(residuals, np.array(x0, float), bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=2000)
    cam = unpack(fit.x)
    per_line = {n: float(np.sqrt(np.mean(line_distances(cam, p, template.lines[n]) ** 2))) for n, p in observed.items()}
    return Solution(cam, float(np.sqrt(np.mean([v**2 for v in per_line.values()]))), per_line)


def triangulate(cameras: list[Camera], pixels: np.ndarray, sigmas: np.ndarray | None = None):
    """One 3D point from one pixel per camera: the point with the least (weighted) reprojection error.

    Returns the point and each camera's error in pixels.
    """
    pixels = np.asarray(pixels, dtype=float)
    weight = 1 / (np.ones(len(cameras)) if sigmas is None else np.asarray(sigmas, dtype=float))
    a, b = np.zeros((3, 3)), np.zeros(3)
    for cam, px in zip(cameras, pixels):
        d = cam.rays(px)[0]
        m = np.eye(3) - np.outer(d, d)
        a, b = a + m, b + m @ cam.position

    def residuals(x: np.ndarray) -> np.ndarray:
        return np.concatenate([(c.project(x)[0] - p) * w for c, p, w in zip(cameras, pixels, weight)])

    x = least_squares(residuals, np.linalg.solve(a, b)).x
    return x, np.array([np.linalg.norm(c.project(x)[0] - p) for c, p in zip(cameras, pixels)])
