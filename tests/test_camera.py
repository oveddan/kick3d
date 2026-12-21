"""Simulated cameras: make one, draw noisy pixels along the lines it sees, and recover it."""

import numpy as np
import pytest

from pitchcam.camera import Camera, solve_camera, triangulate
from pitchcam.template import padel_court, soccer_penalty_area

SIZE = (1920, 1080)


def look_at(position, target, focal, k1=0.0) -> Camera:
    position, target = np.array(position, float), np.array(target, float)
    z = (target - position) / np.linalg.norm(target - position)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return Camera(focal, np.array([x, np.cross(z, x), z]), position, SIZE, k1)


def observe(camera, template, names=None, noise=0.0, seed=0):
    rng, seen = np.random.default_rng(seed), {}
    for name, (a, b) in template.lines.items():
        if names and name not in names:
            continue
        points = np.array(a, float) + np.linspace(0, 1, 400)[:, None] * (np.array(b, float) - a)
        px = camera.project(points)
        px = px[np.all((px >= 0) & (px < SIZE), axis=1)]
        if len(px) >= 10:
            seen[name] = px + rng.normal(0, noise, px.shape)
    return seen


SIDE = look_at((20, -60, 18), (10, 0, 0), 3000)
HIGH_SIDE = look_at((14, -50, 25), (9, 0, 0), 2600)
BEHIND = look_at((-45, 2, 20), (8, 0, 0), 2800)


@pytest.mark.parametrize("camera", [SIDE, HIGH_SIDE, BEHIND])
def test_exact_pixels_give_the_exact_camera(camera):
    found = solve_camera(observe(camera, soccer_penalty_area()), soccer_penalty_area(), SIZE)
    assert found.rms < 1e-3
    assert np.linalg.norm(found.camera.position - camera.position) < 0.01
    assert found.camera.focal == pytest.approx(camera.focal, rel=1e-4)


@pytest.mark.parametrize("camera", [SIDE, HIGH_SIDE, BEHIND])
def test_one_pixel_noise_keeps_the_goal_area_accurate(camera):
    template = soccer_penalty_area()
    found = solve_camera(observe(camera, template, noise=1.0), template, SIZE).camera
    truth = np.array([[11.0, -4, 0], [8, 2, 0], [14, -8, 0]])
    assert np.abs(found.on_ground(camera.project(truth)) - truth).max() < 0.05


def test_distortion_is_recovered():
    camera = look_at((20, -60, 18), (10, 0, 0), 2200, k1=-0.15)
    found = solve_camera(observe(camera, soccer_penalty_area()), soccer_penalty_area(), SIZE, distortion=True)
    assert found.camera.k1 == pytest.approx(-0.15, abs=0.01)


def test_the_same_solver_works_on_a_padel_court():
    camera = look_at((-17, 0, 7), (0, 0, 0), 1500)
    found = solve_camera(observe(camera, padel_court(), noise=0.5), padel_court(), SIZE)
    assert np.linalg.norm(found.camera.position - camera.position) < 0.15


def test_too_few_lines_is_refused():
    template = soccer_penalty_area()
    with pytest.raises(ValueError, match="need 4 corners"):
        solve_camera(observe(SIDE, template, {"box_front", "box_right"}), template, SIZE)


def test_triangulation_recovers_a_knee():
    knee, cameras = np.array([8.0, -4.0, 0.5]), [SIDE, HIGH_SIDE, BEHIND]
    point, errors = triangulate(cameras, np.array([c.project(knee)[0] for c in cameras]))
    assert np.linalg.norm(point - knee) < 1e-4 and errors.max() < 1e-3
