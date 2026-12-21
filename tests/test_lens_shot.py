"""Richer lens refinement, and carrying lines through a chain of homographies."""

import numpy as np
import pytest

from pitchcam.camera import Camera, line_distances, refine_camera, solve_camera
from pitchcam.shot import carry_lines, compose, map_pixels
from pitchcam.template import soccer_penalty_area
from tests.test_camera import SIZE, look_at, observe

T = soccer_penalty_area()


def wide(k1=-0.12, k2=0.03, principal=(985.0, 520.0)):
    c = look_at((-30, 6, 9), (8, -2, 0), 1100)
    return Camera(c.focal, c.rotation, c.position, SIZE, k1, k2, principal)


def test_camera_round_trip_with_k2_and_principal_point():
    cam = wide()
    pts = np.array([[8.0, -4, 0.5], [3, 2, 0], [11, 0, 0]])
    px = cam.project(pts)
    rays = cam.rays(px)
    back = (pts - cam.position) / np.linalg.norm(pts - cam.position, axis=1, keepdims=True)
    assert np.abs(rays - back).max() < 1e-6


def test_refine_recovers_second_term_and_principal_point():
    truth = wide()
    seen = observe(truth, T)
    start = solve_camera(seen, T, SIZE, distortion=True).camera
    found = refine_camera(seen, T, start, k2=True, principal=True)
    assert found.rms < 0.05
    assert np.linalg.norm(found.camera.centre - truth.centre) < 1.0
    assert found.camera.k2 == pytest.approx(truth.k2, abs=0.005)
    assert np.linalg.norm(found.camera.position - truth.position) < 0.05


def test_refine_without_extras_keeps_a_plain_camera_plain():
    truth = look_at((20, -60, 18), (10, 0, 0), 2200, k1=-0.1)
    seen = observe(truth, T)
    found = refine_camera(seen, T, solve_camera(seen, T, SIZE, distortion=True).camera)
    assert found.camera.k2 == 0 and found.camera.principal is None and found.rms < 1e-3


def test_compose_runs_both_ways():
    rng = np.random.default_rng(0)
    frames = [10, 11, 12, 13]
    chain = {}
    for a, b in zip(frames[:-1], frames[1:]):
        h = np.eye(3) + rng.normal(0, 1e-3, (3, 3))
        h[:2, 2] += rng.normal(0, 20, 2)
        chain[(a, b)] = h
    p = np.array([[100.0, 200], [900, 500]])
    fwd = map_pixels(compose(chain, frames, 10, 13), p)
    step = p
    for a, b in zip(frames[:-1], frames[1:]):
        step = map_pixels(chain[(a, b)], step)
    assert np.abs(fwd - step).max() < 1e-6
    assert np.abs(map_pixels(compose(chain, frames, 13, 10), fwd) - p).max() < 1e-6


def test_carry_lines_through_a_pure_rotation_lands_on_the_other_frames_lines():
    pos = np.array([12.0, -35, 1.5])
    a, b = look_at(pos, (3, -2, 1), 6000), look_at(pos, (4, -4, 1), 6500)
    k = lambda c: np.array([[c.focal, 0, SIZE[0] / 2], [0, c.focal, SIZE[1] / 2], [0, 0, 1]])
    h = k(b) @ b.rotation @ a.rotation.T @ np.linalg.inv(k(a))
    carried = carry_lines(a, T, h, SIZE)
    assert carried, "something should be in view"
    for n, q in carried.items():
        assert np.abs(line_distances(b, q, T.lines[n])).max() < 1e-6
