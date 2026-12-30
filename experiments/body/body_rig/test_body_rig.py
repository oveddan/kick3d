"""Small tests, no video and no stored run: experiments/body/body_rig/.venv/bin/python -B experiments/body/body_rig/test_body_rig.py"""
import unittest

import numpy as np

import fit
from banded import Sums
from evidence import Cameras, ViewEvidence
from rig import POINT_NAMES, Frames, Rig, frames_from_points

RIG = Rig()
UPRIGHT = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)    # looks along x, his left is +y


def camera_at(place, count: int) -> Cameras:
    """`count` pictures of a camera that looks at a point one metre above the penalty spot."""
    place = np.array(place, float)
    forward = np.array([11.0, 0, 1]) - place
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    turn = np.stack([right, np.cross(forward, right), forward])
    return Cameras(np.tile(place, (count, 1)), np.tile(turn, (count, 1, 1)),
                   np.full(count, 4000.0), np.full(count, 0.1))


class RigTest(unittest.TestCase):
    """Units, axes, limb lengths, the banded step, and a pose found again."""

    def test_units_and_axes(self):
        """Centimetres, y up to metres, z up, and back."""
        inside = RIG.points(np.zeros((1, len(RIG.names))))
        frames = Frames(UPRIGHT[None], np.array([[11.0, 0, 0]]), 1.0)
        world = frames.to_world(inside)
        np.testing.assert_allclose(frames.to_rig(world), inside, atol=1e-6)
        at = dict(zip(POINT_NAMES, world[0]))
        self.assertTrue(1.5 < at["nose"][2] < 1.7)
        self.assertGreater(at["left_hip"][1], at["right_hip"][1])
        self.assertGreater(at["left_big_toe"][0], at["left_heel"][0])
        self.assertTrue(0 <= at["left_big_toe"][2] < 0.03)

    def test_rebase_changes_no_point(self):
        """A frame laid on the root again holds the same body."""
        parameters = np.random.default_rng(1).normal(0, 0.2, (4, len(RIG.names)))
        parameters[:, RIG.is_size] = 0.1
        frames = Frames(np.tile(UPRIGHT, (4, 1, 1)), np.zeros((4, 3)), 1.05)
        moved, same = RIG.rebase(frames, parameters)
        np.testing.assert_allclose(moved.to_world(RIG.points(same)),
                                   frames.to_world(RIG.points(parameters)), atol=1e-5)

    def test_banded_step_is_the_full_solution(self):
        """The step equals that of the whole matrix written out."""
        random, instants, size, border = np.random.default_rng(2), 5, 3, 2
        whole = random.normal(size=(60, instants * size + border))
        whole = whole.T @ whole + 5 * np.eye(whole.shape[1])
        for one in range(instants):
            for other in range(instants):
                if abs(one - other) > 2:
                    whole[one * size:(one + 1) * size, other * size:(other + 1) * size] = 0
        whole += 60 * np.eye(len(whole))
        pull, sums = random.normal(size=len(whole)), Sums(instants, size, border)
        cut = instants * size
        for apart in range(3):
            for one in range(instants - apart):
                other = one + apart
                sums.blocks[apart, one] = whole[other * size:(other + 1) * size,
                                                one * size:(one + 1) * size]
        sums.pull, sums.corner_pull = pull[:cut].reshape(instants, size), pull[cut:]
        sums.side, sums.corner = whole[:cut, cut:].reshape(instants, size, border), whole[cut:, cut:]
        found = np.concatenate([part.ravel() for part in sums.step(0.0)])
        np.testing.assert_allclose(found, np.linalg.solve(whole, pull), atol=1e-5)

    def test_made_up_kick_is_found_again(self):
        """Three made-up cameras, one of which names the legs the wrong way round in a third of its
        pictures."""
        times, count = np.arange(-8, 9) / 25, 17
        parameters = np.zeros((count, len(RIG.names)))
        swing = np.linspace(0, 1, count)
        for name, first, last in (("r_upleg_rz", 0.4, -0.9), ("r_knee_bend", 1.6, 0.2),
                                  ("l_knee_bend", 0.3, 0.4), ("l_uparm_rz", 0.1, 0.6),
                                  ("r_elbow_bend", 0.3, 0.9)):
            parameters[:, RIG.place[name]] = first + (last - first) * swing
        middle = np.stack([10 + swing, 0 * swing, 0.1 + 0 * swing], 1)
        body = Frames(np.tile(UPRIGHT, (count, 1, 1)), middle, 1.04).to_world(
            RIG.points(parameters))
        views = []
        for shot, place in enumerate([(-10, 30, 8), (45, 25, 6), (15, -40, 10)]):
            cameras = camera_at(place, count)
            pixels = cameras.project(body[:, :19])
            if shot == 1:
                pixels[4:9] = pixels[4:9][:, fit.MIRRORED["legs"]]
            views.append(ViewEvidence(shot, 1.0, np.arange(-8, 9), times, cameras, pixels,
                                      np.ones((count, 19))))
        answer = fit.fit_views(views, times, rig=RIG)
        points = np.array(answer["points"])
        off = 100 * np.linalg.norm(points[:, 5:19] - body[:, 5:19], axis=-1)
        self.assertLess(np.median(off), 2)
        self.assertLess(off.max(), 8)
        self.assertEqual(answer["exchanged"]["1"]["legs"], list(range(-4, 1)))
        shins = np.linalg.norm(points[:, 14] - points[:, 16], axis=-1)
        self.assertLess(np.ptp(shins), 0.001)

    def test_frames_from_points(self):
        """The frame laid on a standing body stands."""
        body = Frames(UPRIGHT[None], np.zeros((1, 3)), 1.0).to_world(
            RIG.points(np.zeros((1, len(RIG.names)))))
        turn = frames_from_points(RIG, body, 1.0).turn[0]
        self.assertGreater(np.trace(turn.T @ UPRIGHT), 2.98)


if __name__ == "__main__":
    unittest.main()
