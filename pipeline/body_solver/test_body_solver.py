"""Tests on a made-up player seen by three made-up cameras: no stored run is needed.

    pipeline/workflow/.venv/bin/python -B -m unittest discover -s pipeline/body_solver
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import body  # noqa: E402
import ball_touch  # noqa: E402
import solver  # noqa: E402
from evidence import MIRRORED_LEGS, Cameras, ViewEvidence  # noqa: E402
from fit import body_fields, event_of_solver, touches_in  # noqa: E402
from own_checks import SPEEDS_CHECK, check_fitted_body  # noqa: E402

COUNT, STEP = 21, 0.02
TIMES = (np.arange(COUNT) - 10) * STEP
GRASS_TO_HIPS = 0.95


def made_up_pose(runs: float = 4, swings: float = 0.6) -> body.Pose:
    """A player who runs along x, m/s, and swings his right leg, by so many radians to each side, and bends it."""
    still = np.zeros((COUNT, 19, 3))
    left, up = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    middle = np.array([10.0, 0, GRASS_TO_HIPS])
    for side, sign in ((0, 1), (1, -1)):
        still[:, body.HIPS[side]] = middle + 0.1 * sign * left
        still[:, body.KNEE_POINTS[side]] = middle + 0.1 * sign * left - 0.42 * up
        still[:, body.ANKLES[side]] = middle + 0.1 * sign * left - 0.84 * up
        still[:, body.TOES[side]] = still[:, body.ANKLES[side]] + [-0.17, 0, -0.08]
        still[:, body.SHOULDERS[side]] = middle + 0.18 * sign * left + 0.5 * up
        still[:, body.ELBOW_POINTS[side]] = middle + 0.25 * sign * left + 0.23 * up
        still[:, body.WRISTS[side]] = middle + 0.25 * sign * left + [-0.1, 0, 0.0]
    still[:, 0:5] = middle + 0.75 * up
    pose = body.pose_from_points(still)
    step = np.zeros((COUNT, body.COLUMNS))
    step[:, 0] = -runs * TIMES
    phase = np.linspace(0, np.pi, COUNT)
    step[:, body.TURN_COLUMNS.start + 3 * (body.LEFT_HIP + 1) + 1] = swings * np.cos(phase)
    step[:, body.ANGLE_COLUMNS.start + body.KNEES[1]] = 1.2 * np.sin(phase)
    return pose.moved(step)


def looking_at(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rows right, down, forward."""
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(forward, right), forward])


def made_up_views(points: np.ndarray) -> list[ViewEvidence]:
    """What three cameras see of the points, exactly."""
    views = []
    for number, place in enumerate(([10, 25, 6], [-15, -12, 5], [30, -18, 7])):
        position = np.array(place, float)
        cameras = Cameras(np.tile(position, (COUNT, 1)),
                          np.tile(looking_at(position, np.array([10, 0, 1.0])), (COUNT, 1, 1)),
                          np.full(COUNT, 4000.0), np.zeros(COUNT))
        views.append(ViewEvidence(shot=number, score=1.0, offsets=np.arange(COUNT) - 10,
                                  times=TIMES.copy(), cameras=cameras,
                                  pixels=cameras.project(points), confidence=np.ones((COUNT, 19))))
    return views


class TestBody(unittest.TestCase):
    """body.py"""

    def test_slopes_are_those_of_the_points(self) -> None:
        """The written-out slopes against small moves."""
        pose, move = made_up_pose(), np.random.default_rng(0).normal(size=(COUNT, body.COLUMNS))
        _, by_pose, by_length = body.points_of(pose, body.USUAL_LENGTHS, True)
        ahead, back = (body.points_of(pose.moved(sign * 1e-6 * move), body.USUAL_LENGTHS)
                       for sign in (1, -1))
        np.testing.assert_allclose((by_pose @ move[:, None, :, None])[..., 0],
                                   (ahead - back) / 2e-6, atol=1e-6)
        longer = np.random.default_rng(1).normal(size=len(body.USUAL_LENGTHS))
        ahead, back = (body.points_of(pose, body.USUAL_LENGTHS + sign * 1e-6 * longer)
                       for sign in (1, -1))
        np.testing.assert_allclose(by_length @ longer, (ahead - back) / 2e-6, atol=1e-6)


class TestSolver(unittest.TestCase):
    """solver.py on a body whose truth is known."""

    def setUp(self) -> None:
        self.truth = body.points_of(made_up_pose(), body.USUAL_LENGTHS)
        self.views = made_up_views(self.truth)

    def assert_true(self, solved: solver.Solved) -> None:
        """Legs within 1 cm at every instant, arms within 5: the pull to a usual posture moves
        shoulders and elbows by up to 3 cm even from the true start."""
        off = np.linalg.norm(solved.points - self.truth, axis=-1)
        self.assertLess(off[:, 13:].max(), 0.01)
        self.assertLess(off[:, 5:].max(), 0.05)

    def test_finds_the_body(self) -> None:
        """From starts that jitter by 5 cm: an arm must not end up twisted, nor the arms exchanged."""
        for seed in range(2, 6):
            noise = np.random.default_rng(seed).normal(scale=0.03, size=self.truth.shape)
            self.assert_true(solver.solve(self.views, TIMES, self.truth + noise))

    def test_lengths_are_held(self) -> None:
        """Whatever the pictures say."""
        noise = np.random.default_rng(3).normal(scale=8, size=(COUNT, 19, 2))
        self.views[1].pixels = self.views[1].pixels + noise
        points = solver.solve(self.views, TIMES, self.truth).points
        for upper, lower in ((11, 13), (13, 15), (12, 14), (14, 16), (5, 7), (7, 9)):
            length = np.linalg.norm(points[:, upper] - points[:, lower], axis=1)
            self.assertLess(np.ptp(length), 1e-9)

    def test_exchanged_legs_are_found(self) -> None:
        """One view calls the left leg right in seven pictures."""
        wrong = slice(3, 10)
        self.views[2].pixels[wrong] = self.views[2].pixels[wrong][:, MIRRORED_LEGS]
        solved = solver.solve(self.views, TIMES, self.truth)
        self.assertEqual(solved.exchanged[2]["legs"], list(range(-7, 0)))
        self.assertEqual(solved.exchanged[0]["legs"], [])
        self.assert_true(solved)

    def test_a_broken_start_is_mended(self) -> None:
        """A hip and a foot a metre off for some instants, and a foot that is missing."""
        start = self.truth.copy()
        start[14:, 12] += [1.0, 0, 0]
        start[4:8, 16] += [0, 1.0, 0]
        start[12:16, 15] = np.nan
        self.assert_true(solver.solve(self.views, TIMES, start))

    def test_knees_do_not_bend_forward(self) -> None:
        """The pictures show a knee bent the wrong way: the body does not follow."""
        pose = made_up_pose()
        pose.angles[:, body.KNEES[0]] = -0.8
        views = made_up_views(body.points_of(pose, body.USUAL_LENGTHS))
        solved = solver.solve(views, TIMES, self.truth)
        self.assertGreater(solved.pose.angles[:, body.KNEES[0]].min(), np.radians(-15))

    def test_unseen_joint_is_not_called_measured(self) -> None:
        """An ankle that one view alone sees."""
        for view in self.views[1:]:
            view.confidence[:, [16, 18]] = 0
        solved = solver.solve(self.views, TIMES, self.truth)
        self.assertFalse(solved.measured[:, 16].any())
        self.assertTrue(solved.measured[:, 15].all())


TOUCH = 12                      # the instant at which he plays the ball
KICKS = dict(runs=0, swings=1.2)    # he stands on his left foot meanwhile
RIGHT_FOOT = [body.ANKLES[1], body.TOES[1]]


class TestBallTouch(unittest.TestCase):
    """The ball places a foot that one view alone sees."""

    def setUp(self) -> None:
        """The right leg is seen by the first view alone; the others guess it, half a metre off."""
        self.truth = body.points_of(made_up_pose(**KICKS), body.USUAL_LENGTHS)
        self.views = made_up_views(self.truth)
        middle = self.truth[TOUCH, RIGHT_FOOT].mean(0)
        self.touch = ball_touch.Touch(float(TOUCH), middle + [-0.1, 0, 0], 0.03)
        self.start = self.truth.copy()

    def guess_the_leg(self) -> None:
        """What the pose model gives for a leg behind another player."""
        away = self.truth + np.array([0.3, 0.4, 0])
        for view in self.views[1:]:
            guessed = [body.KNEE_POINTS[1], *RIGHT_FOOT]
            view.pixels[:, guessed] = view.cameras.project(away)[:, guessed]
            view.confidence[:, guessed] = 0.2

    def bring_nearer_to_the_camera(self, metres: float) -> None:
        """The ball, on the line of sight of the one view that sees the foot."""
        towards = self.views[0].place - self.touch.place
        self.touch.place = self.touch.place + metres * towards / np.linalg.norm(towards)

    def off(self, solved: solver.Solved) -> float:
        """Metres from the right ankle to where it is, at the touch."""
        return float(np.linalg.norm(solved.points[TOUCH, 16] - self.truth[TOUCH, 16]))

    def test_the_foot_goes_to_the_ball(self) -> None:
        """And is never said to be measured there."""
        self.guess_the_leg()
        without = solver.solve(self.views, TIMES, self.start)
        solved = solver.solve(self.views, TIMES, self.start, [self.touch])
        played = solved.feet_at_ball[0]
        self.assertEqual((played.foot, played.views, played.is_measured, played.is_placed), (1, 1, False, True))
        apart = solved.points[TOUCH, RIGHT_FOOT].mean(0) - self.touch.place
        self.assertLess(np.linalg.norm(apart), solver.BALL_TO_FOOT + solver.OUT_OF_REACH)
        self.assertLess(self.off(solved), self.off(without))
        self.assertTrue(solved.from_ball[TOUCH, RIGHT_FOOT].all())
        self.assertFalse(solved.measured[solved.from_ball].any())
        self.assertEqual(solved.views_that_saw[solved.from_ball].max(), 0)

    def test_no_speed_is_told_of_a_placed_foot(self) -> None:
        """Neither at the instants it is placed in, nor as the peak."""
        self.guess_the_leg()
        solved = solver.solve(self.views, TIMES, self.start, [self.touch])
        told = body_fields(solved, dict(kicking_foot="right_ankle"))
        self.assertIsNone(told["foot_speed"][TOUCH])
        self.assertIsNone(told["peak_foot_speed"])
        self.assertIsNotNone(body_fields(solved, dict(kicking_foot="left_ankle"))["peak_foot_speed"])

    def test_a_measured_foot_is_named_and_not_moved(self) -> None:
        """Three views see it: the body is the same to the last digit."""
        without = solver.solve(self.views, TIMES, self.start)
        solved = solver.solve(self.views, TIMES, self.start, [self.touch])
        self.assertEqual(solved.feet_at_ball[0].foot, 1)
        self.assertFalse(solved.from_ball.any())
        np.testing.assert_array_equal(solved.points, without.points)

    def test_a_touch_after_the_last_instant_places_nothing(self) -> None:
        """The body stops one instant before it: the foot is named, and not said to be placed."""
        self.guess_the_leg()
        views = made_up_views(self.truth)
        for view, guessed in zip(views, self.views):
            view.pixels, view.confidence = guessed.pixels, guessed.confidence
        without = solver.solve(views, TIMES[:TOUCH], self.start[:TOUCH])
        solved = solver.solve(views, TIMES[:TOUCH], self.start[:TOUCH], [self.touch])
        self.assertFalse(solved.from_ball.any())
        self.assertFalse(any(played and played.is_placed for played in solved.feet_at_ball))
        np.testing.assert_array_equal(solved.points, without.points)

    def test_a_ball_out_of_reach_moves_nothing(self) -> None:
        """On the line of sight of the one view that sees the foot, but 1.5 m nearer to its camera."""
        self.guess_the_leg()
        without = solver.solve(self.views, TIMES, self.start)
        self.bring_nearer_to_the_camera(1.5)
        solved = solver.solve(self.views, TIMES, self.start, [self.touch])
        self.assertEqual(solved.feet_at_ball, [None])
        self.assertFalse(solved.from_ball.any())
        np.testing.assert_array_equal(solved.points, without.points)

    def test_the_reach_is_no_wider_than_twice_what_the_place_may_be_off(self) -> None:
        """The ball half a metre nearer to the camera still places the foot, and one 0.8 m nearer does not."""
        for metres, is_placed in ((0.5, True), (0.8, False)):
            self.setUp()
            self.guess_the_leg()
            self.bring_nearer_to_the_camera(metres)
            self.touch.miss = 0.09
            played = solver.solve(self.views, TIMES, self.start, [self.touch]).feet_at_ball[0]
            self.assertEqual(played is not None and played.is_placed, is_placed)

    def test_a_place_that_may_be_off_pulls_less(self) -> None:
        self.guess_the_leg()
        far = {}
        for self.touch.miss in (0.03, 0.09):
            solved = solver.solve(self.views, TIMES, self.start, [self.touch])
            self.assertTrue(solved.feet_at_ball[0].is_placed)
            far[self.touch.miss] = np.linalg.norm(solved.points[TOUCH, RIGHT_FOOT].mean(0) - self.touch.place)
        self.assertLess(far[0.03], far[0.09] - 0.001)

    def test_a_place_known_too_badly_only_names_the_foot(self) -> None:
        """Just over a tenth of a metre is too badly."""
        self.guess_the_leg()
        self.touch.miss = 0.11
        solved = solver.solve(self.views, TIMES, self.start, [self.touch])
        self.assertEqual((solved.feet_at_ball[0].foot, solved.feet_at_ball[0].is_placed), (1, False))
        self.assertFalse(solved.from_ball.any())

    def test_two_views_from_one_place_do_not_measure(self) -> None:
        """A camera and its replay see the foot from the same side: the ball still places it."""
        self.guess_the_leg()
        again = made_up_views(self.truth)[0]
        again.shot = 3
        self.assertEqual(solver.numbered_places([*self.views, again]), [0, 1, 2, 0])
        played = solver.solve([*self.views, again], TIMES, self.start, [self.touch]).feet_at_ball[0]
        self.assertEqual((played.foot, played.views, played.is_placed), (1, 1, True))

    def test_a_header_is_nobodys_foot(self) -> None:
        """The ball at his head."""
        self.guess_the_leg()
        self.touch.place = self.truth[TOUCH, 0] + [0.15, 0, 0.1]
        solved = solver.solve(self.views, TIMES, self.start, [self.touch])
        self.assertEqual(solved.feet_at_ball, [None])
        self.assertFalse(solved.from_ball.any())


class TestFootAtBall(unittest.TestCase):
    """ball_touch.py: left and right ankle in the pictures of a touch."""

    @staticmethod
    def said(misses: list, confidence: list, speeds: list, seconds: tuple = (-0.08, -0.06, -0.04, -0.02, 0, 0.02, 0.04),
             after: list | None = None) -> ball_touch.FootAtBall | None:
        """One row a view, left and right: how far the ankle is from the ball at the touch, how fast it moves
        along the picture up to the touch, and after it. seconds: of the pictures, from the touch."""
        step, taken = 1 / 50, np.array(seconds, float)
        views, count = len(misses), len(taken)
        moved = (np.minimum(taken, 0)[None, :, None] * np.array(speeds, float)[:, None]
                 + np.maximum(taken, 0)[None, :, None] * np.array(after or speeds, float)[:, None])
        aside = np.repeat(np.array(misses, float)[:, None], count, 1)
        sights = ball_touch.Sights(
            np.repeat(np.arange(views), count), np.tile(10 + taken / step, views),
            np.stack([moved, aside], -1).reshape(-1, 2, 2), np.repeat(np.array(confidence, float), count, 0))
        touch = ball_touch.Touch(10.0, np.zeros(3), 0.03)
        return ball_touch.foot_at_ball(touch, sights, list(range(views)), step)

    def test_the_swinging_foot(self) -> None:
        """Both lines pass near the ball: the foot that moves plays it."""
        self.assertEqual(self.said([[0.08, 0.05]], [[0.9, 0.9]], [[1, 10]]).foot, 1)
        self.assertEqual(self.said([[0.08, 0.05]], [[0.9, 0.9]], [[10, 1]]).foot, 0)

    def test_the_nearer_foot_is_no_answer(self) -> None:
        """Neither swings, in one view or in two."""
        self.assertIsNone(self.said([[0.4, 0.1]], [[0.9, 0.9]], [[1, 1]]))
        self.assertIsNone(self.said([[0.4, 0.1]] * 2, [[0.9, 0.9]] * 2, [[1, 1]] * 2))

    def test_few_pictures_a_second(self) -> None:
        """25 of them, none at the touch, and 17: the swing is as long as with 50."""
        for seconds in ((-0.09, -0.05, -0.01, 0.03), (-0.12, -0.06, 0, 0.06)):
            self.assertEqual(self.said([[0.08, 0.05]], [[0.9, 0.9]], [[1, 7]], seconds).foot, 1)

    def test_too_few_pictures_for_a_speed(self) -> None:
        """Then the standing foot, which is the nearer one, is not taken for the kicking one."""
        for seconds in ((-0.09, -0.01, 0.04), (-0.06, -0.04, -0.02, 0, 0.02), (-0.2, -0.04, 0, 0.04)):
            self.assertIsNone(self.said([[0.05, 0.4]], [[0.9, 0.9]], [[1, 7]], seconds))
            self.assertIsNone(self.said([[0.4, 0.1]], [[0.9, 0.9]], [[1, 7]], seconds))

    def test_only_the_swing_before_the_touch_counts(self) -> None:
        """Earlier the other foot was the fast one: it has landed since."""
        seconds = np.arange(-0.2, 0.05, 0.02)
        left = np.where(seconds < -0.09, (seconds + 0.08) * 12, 0)
        from_ball = np.stack([np.stack([left, 7 * seconds], 1), np.full((len(seconds), 2), 0.05)], -1)
        sights = ball_touch.Sights(np.zeros(len(seconds), int), 20 + seconds * 50, from_ball,
                                   np.full((len(seconds), 2), 0.9))
        played = ball_touch.foot_at_ball(ball_touch.Touch(20.0, np.zeros(3), 0.03), sights, [0], 1 / 50)
        self.assertEqual(played.foot, 1)

    def test_a_guess_is_not_a_view(self) -> None:
        """It neither measures a foot nor speaks against it."""
        played = self.said([[0.4, 0.1], [0.7, 0.8]], [[0.9, 0.9], [0.2, 0.2]], [[1, 7]] * 2)
        self.assertEqual((played.foot, played.views), (1, 1))

    def test_a_speed_from_mostly_guesses_is_none(self) -> None:
        """Three sure pictures of seven, which are enough where there are only four."""
        count, seconds = 7, np.arange(-6, 1) / 50
        from_ball = np.stack([np.stack([seconds * 0, 7 * seconds], 1), np.full((count, 2), 0.05)], -1)
        since_touch, pictures = seconds * 0.6, np.arange(count)
        confidence = np.full((count, 2), 0.9)
        confidence[1:5] = 0.1
        sights = ball_touch.Sights(np.zeros(count, int), 10 + seconds * 50, from_ball, confidence)
        self.assertIsNone(ball_touch.ankle_speed(sights, since_touch, pictures, 1))
        self.assertIsNotNone(ball_touch.ankle_speed(sights, since_touch, np.array([0, 1, 5, 6]), 1))

    def test_a_sure_view_speaks_against_it(self) -> None:
        self.assertIsNone(self.said([[0.4, 0.1], [0.7, 0.8]], [[0.9, 0.9], [0.9, 0.9]], [[1, 7]] * 2))

    def test_a_swinging_foot_need_not_have_arrived(self) -> None:
        """The pictures stop a little before the touch; the standing foot is as near."""
        self.assertEqual(self.said([[0.33, 0.34]], [[0.9, 0.9]], [[1, 7]], (-0.08, -0.06, -0.04, -0.02)).foot, 1)

    def test_a_swinging_foot_far_from_the_ball(self) -> None:
        self.assertIsNone(self.said([[0.9, 0.7]], [[0.9, 0.9]], [[1, 10]]))

    def test_the_other_foot_is_clearly_nearer(self) -> None:
        self.assertIsNone(self.said([[0.05, 0.4]], [[0.9, 0.9]], [[1, 10]]))

    def test_two_views_have_different_feet_swinging(self) -> None:
        self.assertIsNone(self.said([[0.4, 0.1], [0.4, 0.1]], [[0.9, 0.9]] * 2, [[1, 10], [10, 1]]))

    def test_the_other_foot_swings_after_the_touch(self) -> None:
        """What moved before it was the standing foot landing: the touch is a picture off."""
        self.assertIsNone(self.said([[0.1, 0.1]], [[0.9, 0.9]], [[7, 1]], after=[[1, 10]]))

    def test_the_other_foot_is_not_seen(self) -> None:
        """It may be the one that swings, too blurred to be found."""
        self.assertIsNone(self.said([[0.4, 0.1]], [[0.2, 0.9]], [[1, 10]]))

    def test_a_joint_wrong_in_one_picture_is_no_swing(self) -> None:
        """The left ankle put on the right one, once."""
        from_ball = np.zeros((5, 2, 2))
        from_ball[2, 0] = [0.6, 0]
        sights = ball_touch.Sights(np.zeros(5, int), np.arange(6.0, 11), from_ball, np.full((5, 2), 0.9))
        self.assertEqual(ball_touch.speeds_before(sights, (sights.instant - 10) / 50), {0: (0.0, 0.0)})


class TestOwnChecks(unittest.TestCase):
    """own_checks.py"""

    def setUp(self) -> None:
        """The made-up player, fitted to three exact views."""
        truth = body.points_of(made_up_pose(), body.USUAL_LENGTHS)
        self.views = made_up_views(truth)
        self.solved = solver.solve(self.views, TIMES, truth)
        self.at_contact = truth[COUNT // 2, :17]

    def failed(self) -> list[str]:
        """The checks that the fitted body fails."""
        motion = dict(n_views=[3] * COUNT, fps=1 / STEP, kicking_foot="right_ankle",
                      checks={SPEEDS_CHECK: dict(ok=True)},
                      views=[dict(shot=view.shot, speed=1.0, shift=0.0) for view in self.views])
        given = [dict(shot=view.shot, clock={str(offset): offset for offset in view.offsets})
                 for view in self.views]
        checks = check_fitted_body(self.solved, self.views, motion, given, self.at_contact)[2]
        return [name.split(",")[0] for name, check in checks.items() if check["ok"] is False]

    def test_a_view_that_does_not_fit_is_found(self) -> None:
        """The body stays, and one view shows him elsewhere."""
        self.assertNotIn("miss against the pictures", self.failed())
        self.views[1].pixels = self.views[1].pixels + 60
        self.assertIn("miss against the pictures", self.failed())

    def test_another_body_at_contact_is_found(self) -> None:
        """20 cm away."""
        self.assertNotIn("same body as at contact", self.failed())
        self.at_contact = self.at_contact + [0.2, 0, 0]
        self.assertIn("same body as at contact", self.failed())


class TestEvent(unittest.TestCase):
    """fit.py"""

    def test_refused_motion_gives_nothing(self) -> None:
        """Then there is no body to start from."""
        self.assertIsNone(event_of_solver(dict(verdict="refused", joints=[]), []))

    def test_a_touch_is_put_on_the_solvers_clock(self) -> None:
        """Seconds become instants from the first."""
        touch, = touches_in(dict(ball_touches=[dict(t=0.04, place=[1, 2, 3], miss=0.08)]), TIMES)
        self.assertAlmostEqual(touch.instant, 12)
        self.assertEqual(touch.miss, 0.08)
        self.assertEqual(touches_in({}, TIMES), [])

    def test_the_touches_reach_the_solver(self) -> None:
        """And what it says of them reaches the event."""
        truth = body.points_of(made_up_pose(**KICKS), body.USUAL_LENGTHS)
        views = made_up_views(truth)
        touch = dict(t=float(TIMES[TOUCH]), place=(truth[TOUCH, RIGHT_FOOT].mean(0) + [-0.1, 0, 0]).tolist(), miss=0.03)
        motion = dict(verdict="good", times=TIMES.tolist(), joints=truth[:, :17].tolist(), fps=1 / STEP,
                      left_toe=truth[:, 17].tolist(), right_toe=truth[:, 18].tolist(), n_views=[3] * COUNT,
                      kicking_foot="right_ankle", views=[], checks={}, ball_touches=[touch])
        with mock.patch("fit.views_from_motion", return_value=views), \
                mock.patch("fit.check_fitted_body", return_value=("good", [], {})):
            event = event_of_solver(motion, [])
        self.assertEqual([each["foot"] for each in event["feet_at_ball"]], ["right"])
        self.assertEqual(np.shape(event["placed_from_ball"]), (COUNT, 19))


if __name__ == "__main__":
    unittest.main()
