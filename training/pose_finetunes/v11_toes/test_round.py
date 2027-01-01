"""The parts that can be checked without pictures:   $PYTHON -m pytest test_round.py"""
import numpy as np
import pytest

import cameras
import score
from build_sets import farthest_first, is_near_duplicate
from scored_pictures import Scored
from slots import ALL_POINTS, COCO_JOINTS, SLOTS, fit_into_slots, read_from_slots
from toe_rule import trusted_toes

SPOT = np.array([3.0, 20.0, 1.0])


def camera_at(*position: float) -> cameras.Camera:
    """A camera that looks at a point near SPOT."""
    ahead = np.array([3.0, 21.0, 0.8]) - position
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(ahead, right), ahead])
    return np.array([*position, *rotation.ravel(), 2500.0, 0.05])


CAMERAS = [camera_at(-30, 0, 9), camera_at(20, -10, 5), camera_at(40, 30, 12)]


@pytest.mark.parametrize("attempt", SLOTS)
def test_what_goes_into_a_slot_comes_out_under_its_own_name(attempt):
    points = np.array([[10 * number, number, 2] for number in range(len(ALL_POINTS))], float)
    rows = fit_into_slots(points, attempt)
    read = read_from_slots({joint: row for joint, row in zip(COCO_JOINTS, rows)}, attempt)
    for joint, row in read.items():
        assert row.tolist() == points[ALL_POINTS.index(joint)].tolist()
    assert {"left_toe", "right_toe"} <= set(read)
    assert ("left_ankle" in read) == (attempt == "b")
    assert len(rows) == 17


def test_triangulation_finds_the_point_and_the_line_passes_through_it():
    seen = np.array([cameras.project(camera, SPOT[None])[0] for camera in CAMERAS])
    assert np.allclose(cameras.triangulate(CAMERAS, seen, np.ones(3)), SPOT, atol=1e-4)
    assert cameras.distance_to_sight_line(CAMERAS[0], seen[0], CAMERAS[1], seen[1]) < 0.5
    assert cameras.distance_to_sight_line(CAMERAS[0], seen[0] + [0, 50], CAMERAS[1], seen[1]) > 10


def toes_seen(shift: float = 0.0) -> tuple[list[Scored], dict]:
    """Three pictures of one instant, the toe of the first moved down by some pixels."""
    pictures = [Scored("cameras: x", str(number), "", [0, 0, 1, 1], 200.0, {}, {}, 0, list(camera), [0.0, 0.0, 1.0])
                for number, camera in enumerate(CAMERAS)]
    found = {}
    for number, camera in enumerate(CAMERAS):
        place = cameras.project(camera, SPOT[None])[0] + [0, shift if number == 0 else 0]
        found[str(number)] = {"left_toe": np.array([*place, 0.9])}
    return pictures, found


def test_left_out_camera_measures_the_toe_and_counts_the_missing_one():
    pictures, found = toes_seen(shift=20)
    misses = score.misses_across_cameras(pictures, found, toes_seen()[1], is_reference=True)
    assert misses["line"] == []
    assert misses["point"][0] == pytest.approx(10, abs=0.1)     # 20 of 200 pixels
    assert np.isnan(misses["point"][1])                         # no right toe
    assert score.summary_of_measured(misses["point"])["coverage"] == "3 of 6"


def test_a_point_that_was_not_found_counts_as_a_big_miss():
    assert score.summary([1.0, 2.0, np.nan, 30.0])["over_10"] == 50.0


def test_toe_rule():
    ankles, toes = np.array([[50.0, 180.0], [70.0, 180.0]]), np.array([[58.0, 190.0], [78.0, 190.0]])
    film = (0.0, 0.0, 400.0, 400.0)

    def passes(toes=toes, sure=(0.9, 0.9), ankle_passes=(True, True), after=toes):
        return trusted_toes(toes, np.array(sure), ankles, np.array(ankle_passes), toes, after, 200.0, film).tolist()
    assert passes() == [True, True]
    assert passes(sure=(0.4, 0.9)) == [False, True]
    assert passes(ankle_passes=(False, True)) == [False, True]
    assert passes(toes=toes + [[60, 0], [0, 0]]) == [False, True]       # no foot is that long
    assert passes(after=None) == [False, False]
    assert passes(after=toes + [[80, 0], [0, 0]]) == [False, True]      # it jumps


def test_choice_spreads_and_keeps_the_limits():
    places_on_a_line = np.array([0.0, 1.0, 5.0, 5.1, 9.0])
    among = np.abs(np.subtract.outer(places_on_a_line, places_on_a_line))
    taken = farthest_first(among[:, :1], among, [["x", "x", "x", "x", "y"]], 3, [1])
    assert taken == [4, 2]         # 2 is 4 from both neighbors that are in; then the first clip is full


def test_near_duplicates():
    assert is_near_duplicate(0.05, 9.0)
    assert is_near_duplicate(0.3, 0.1)
    assert not is_near_duplicate(0.3, 0.9)
    assert not is_near_duplicate(2.0, 0.0)
