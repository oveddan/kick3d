"""Simulated pan-tilt-zoom shots: one camera position, several rotations and zooms."""

import numpy as np
import pytest

from pitchcam.ptz import image_kd, ptz_camera, ray_offset, solve_ptz, transfer
from pitchcam.template import soccer_penalty_area
from tests.test_camera import SIZE, look_at, observe

T = soccer_penalty_area()
FAR = np.array([95.0, 3.0, 14.0])
"""A long-lens camera far up the pitch, looking at the goal, like a reverse-angle broadcast camera."""


def shot(kd=0.0):
    out = []
    for target, focal in [((4, 0, 1), 5000), ((6, -4, 0.5), 6500), ((3, 5, 1), 8000), ((7, -7, 0.8), 9000)]:
        c = look_at(FAR, target, focal)
        out.append(ptz_camera(FAR, c.rotation, focal, SIZE, kd))
    return out


def background_matches(cams, i, j, n=150, seed=0):
    """Points on the far stands seen in both frames."""
    rng = np.random.default_rng(seed)
    pts = np.column_stack([rng.uniform(-30, -5, 4 * n), rng.uniform(-40, 40, 4 * n), rng.uniform(0, 15, 4 * n)])
    a, b = cams[i].project(pts), cams[j].project(pts)
    ok = np.all((a >= 0) & (a < SIZE) & (b >= 0) & (b < SIZE), axis=1)
    return (i, j, a[ok][:n], b[ok][:n])


def test_exact_lines_give_the_shared_position():
    cams = shot()
    found = solve_ptz([observe(c, T) for c in cams], T, SIZE)
    assert found.rms < 1e-3
    assert np.linalg.norm(found.position - FAR) < 0.05
    assert [c.focal for c in found.cameras] == pytest.approx([c.focal for c in cams], rel=1e-4)


def test_a_frame_too_poor_to_stand_alone_is_reached_through_background_matches():
    cams = shot()
    obs = [observe(c, T) for c in cams]
    obs[3] = {k: v for k, v in obs[3].items() if k in ("goal_line", "six_front")}
    found = solve_ptz(obs, T, SIZE, [background_matches(cams, 2, 3)])
    assert found.cameras[3].focal == pytest.approx(9000, rel=1e-3)
    assert np.abs(found.cameras[3].rotation - cams[3].rotation).max() < 1e-4


def test_bounded_distortion_is_recovered_and_the_bound_holds():
    cams = shot(kd=0.004)
    obs = [observe(c, T) for c in cams]
    assert solve_ptz(obs, T, SIZE, distortion=0.01).kd == pytest.approx(0.004, abs=2e-4)
    assert abs(solve_ptz(obs, T, SIZE, distortion=0.002).kd) <= 0.002 + 1e-9


def test_noisy_lines_keep_rays_near_the_penalty_spot_accurate():
    cams = shot()
    found = solve_ptz([observe(c, T, noise=1.0, seed=s) for s, c in enumerate(cams)], T, SIZE)
    for p in ([8.0, -6.0, 0.0], [8.0, -6.0, 1.5]):
        assert ray_offset(cams[1], found.cameras[1], np.array(p)) < 0.05


def test_transfer_between_frames_of_one_position():
    cams = shot()
    pts = np.array([[-20.0, 3, 5], [-10, -8, 2]])
    a = cams[0].project(pts)
    assert np.allclose(transfer(cams[0], cams[1], a), cams[1].project(pts), atol=1e-6)
    assert image_kd(ptz_camera(FAR, cams[0].rotation, 7000, SIZE, 0.003)) == pytest.approx(0.003)
