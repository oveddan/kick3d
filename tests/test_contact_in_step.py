"""A view whose contact frame is some pictures off is moved to the picture that fits the others."""
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "pipeline/workflows_run"))
import contact_in_step  # noqa: E402

JOINTS = np.array([[0.1 * (joint % 3), 0.3 * (joint % 2), 1.8 - 0.1 * joint]
                   for joint in range(17)])
LEANING = np.array([[0.09 * joint, 0, 0.02 * joint] for joint in range(17)])
SHOTS = (0, 3, 8)


def camera_from(side: float) -> list[float]:
    """A camera 30 m away that looks along the pitch, moved `side` metres across."""
    return [side, -30, 1, 1, 0, 0, 0, 0, -1, 0, 1, 0, 3000, 0]


def pose_at(offset: int) -> Any:
    """The kicker's joints, metres, so many pictures from contact: he moves all the time."""
    return JOINTS + LEANING * offset / 4


def view_that_is_off(shot: int, late: int) -> dict[str, Any]:
    """A view whose contact frame is `late` pictures too late."""
    camera = camera_from(shot - 4.0)
    offsets = range(-10, 11)
    people = {str(offset): [dict(xy=contact_in_step.seen_by(camera, pose_at(offset + late)))]
              for offset in offsets}
    return dict(shot=shot, score=1.0, camera=camera, people=people,
                cameras={str(offset): camera for offset in offsets})


def bodies_of(sets_of_views: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """In place of kick3d-body: the true body, and how far each view is from it."""
    bodies = []
    for views in sets_of_views:
        rows = []
        for view in views:
            camera = view["camera"]
            numbers = [*camera["position"], *np.ravel(camera["rotation"]), camera["focal"],
                       camera["k1"]]
            miss = contact_in_step.miss_of_person(
                contact_in_step.seen_by(numbers, pose_at(0)), view["people"][0])
            rows.append(dict(shot=view["shot"], used=True, miss_pct=miss))
        bodies.append(dict(verdict="rough", joints=pose_at(0).tolist(), views=rows))
    return bodies


@pytest.mark.parametrize(("late", "expected"), [(0, {}), (5, {8: -5}), (-3, {8: 3})])
def test_only_the_view_that_is_off_moves(late: int, expected: dict[int, int]) -> None:
    """By as many pictures as it is off, whichever way."""
    views = [view_that_is_off(shot, late if shot == 8 else 0) for shot in SHOTS]
    at_contact = [dict(shot=view["shot"], people=view["people"]["0"],
                       camera=contact_in_step.unpacked_camera(view["camera"])) for view in views]
    body = bodies_of([at_contact])[0]
    assert contact_in_step.find_moves(views, body, bodies_of) == expected


def test_two_views_are_too_few_to_tell() -> None:
    """Neither can be held against a body of the others."""
    views = [view_that_is_off(shot, 5 if shot == 8 else 0) for shot in (0, 8)]
    body = dict(bodies_of([[]])[0], views=[dict(shot=shot, used=True) for shot in (0, 8)])
    assert contact_in_step.find_moves(views, body, bodies_of) == {}


def test_a_refused_body_moves_nothing() -> None:
    """There is nothing to hold the views against."""
    views = [view_that_is_off(shot, 0) for shot in SHOTS]
    body = dict(verdict="refused", joints=None, views=[])
    assert contact_in_step.find_moves(views, body, bodies_of) == {}


def test_the_box_moves_with_him() -> None:
    """As far as the middle of his joints."""
    people = {"0": [dict(xy=[[10, 10], [20, 20]])], "3": [dict(xy=[[15, 12], [25, 22]])]}
    assert contact_in_step.moved_box([0, 0, 40, 60], people, 3) == [5, 2, 45, 62]
    assert contact_in_step.moved_box([0, 0, 40, 60], people, 4) == [0, 0, 40, 60]
    assert contact_in_step.in_thousandths([192, 108, 960, 540]) == [100, 100, 500, 500]


def test_a_good_body_is_left_alone() -> None:
    """Even where a view would fit better in another picture. So is one with little to gain."""
    views = [view_that_is_off(shot, 5 if shot == 8 else 0) for shot in SHOTS]
    body = dict(verdict="good", joints=pose_at(0).tolist(),
                views=[dict(shot=shot, used=True, miss_pct=0.5) for shot in SHOTS])
    assert contact_in_step.find_moves(views, body, bodies_of) == {}
    assert contact_in_step.find_moves(views, dict(body, verdict="rough"), bodies_of) == {}
