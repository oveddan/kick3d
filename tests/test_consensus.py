import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments/first_kick/consensus"))
import combine  # noqa: E402
import mark  # noqa: E402


def test_rotation_mapping_matches_real_rotation():
    """A dot at grid (200, 700) in the upright crop, rotated with cv2 clockwise, maps back to (200, 700)."""
    n = 1100
    img = np.zeros((n, n), np.uint8)
    cv2.circle(img, (int(200 / 1000 * n), int(700 / 1000 * n)), 20, 255, -1)
    rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    ys, xs = np.nonzero(rot)
    uv = [xs.mean() / n * 1000, ys.mean() / n * 1000]
    assert np.allclose(mark.rot_back(uv), [200, 700], atol=3)
    assert np.allclose(mark.rot_fwd([200, 700]), uv, atol=3)


def test_grid_frame_roundtrip():
    for v, (ox, oy, s) in mark.CROPS.items():
        assert mark.grid_to_frame(v, [0, 0]) == [ox, oy]
        assert np.allclose(mark.frame_to_grid(v, mark.grid_to_frame(v, [123, 456])), [123, 456])


def test_swap_detected_convention():
    truth = [200, 700]
    assert np.linalg.norm(np.array([700, 200])[::-1] - truth) == 0


def test_consensus_drops_outlier_and_uses_median():
    pts = {"a": (500, 500), "b": (504, 498), "c": (498, 503), "d": (502, 501), "e": (600, 600)}
    c = combine.consensus_point(pts)
    assert c["dropped"] == ["e"] and len(c["kept"]) == 4
    assert np.allclose(c["xy"], [501, 500.5], atol=1.5)


def test_consensus_needs_three_models():
    assert combine.consensus_point({"a": (0, 0), "b": (1, 1)}) is None
    # two agree, third far away: dropped, only two left -> no joint
    assert combine.consensus_point({"a": (500, 500), "b": (501, 500), "c": (700, 700)}) is None


def test_floor_keeps_close_points_when_mad_is_zero():
    c = combine.consensus_point({"a": (500, 500), "b": (500, 500), "c": (500, 500), "d": (509, 500)})
    assert c["dropped"] == []  # 9 < 12 grid-unit floor


def test_sigma_floor_in_pixels():
    assert abs(combine.sigma_px("low", 0.0) - 10 * 600 / 1000) < 1e-9
    assert abs(combine.sigma_px("live", 100.0) - 100 / np.sqrt(2) * 0.24) < 1e-9
