"""The eye check's notation and the crops. No pictures and no network needed."""
import random

import pytest

from build import APART, Made, crop_round, crop_without_ball, inside, split_of, touches, without_spares
from kinds import MATCH, SPARE, place
from verdicts import parse, verdicts


@pytest.mark.parametrize("text, use, right, by_hand, all_boxed", [
    ("x", False, (), None, False),
    ("-", True, (), None, True),
    ("1,3", True, (1, 3), None, True),
    ("2c", True, (2,), None, False),
    ("r@316,159", True, (), (316.0, 159.0), True),
    ("r@247,217 1,3c", True, (1, 3), (247.0, 217.0), False),
])
def test_parse(text, use, right, by_hand, all_boxed):
    assert parse(text) == (use, right, by_hand, all_boxed)


def test_parse_refuses_an_empty_verdict():
    with pytest.raises(ValueError):
        parse("c")


def test_every_chosen_picture_has_one_verdict():
    assert len(verdicts()) == 708


def test_a_crop_never_cuts_a_ball():
    assert inside([[95, 50, 115, 70]], (0, 0, 100)) is None
    assert inside([[40, 50, 60, 70]], (10, 10, 100)) == [[30, 40, 50, 60]]
    assert inside([[400, 50, 420, 70]], (0, 0, 100)) == []


def label(all_boxed):
    return dict(size=[1920, 1080], balls=[dict(box=[600, 500, 620, 520])], unsure=[[700, 500, 720, 520]],
                all_boxed=all_boxed)


def test_a_close_crop_leaves_out_places_that_were_not_settled():
    chance = random.Random(1)
    for _ in range(50):
        square, boxes = crop_round(label(False), [600, 500, 620, 520], chance)
        assert len(boxes) == 1 and not touches(label(False)["unsure"], square)


def test_a_crop_without_a_ball_has_none():
    chance = random.Random(1)
    for _ in range(50):
        assert not touches([[600, 500, 620, 520]], crop_without_ball(label(True), chance))


def test_validation_is_one_run_apart_from_training():
    split = split_of([dict(id=str(frame), clip="modric", frame=frame) for frame in range(0, 120, 3)])
    valid = [int(name) for name, part in split.items() if part == "valid"]
    train = [int(name) for name, part in split.items() if part == "train"]
    assert max(valid) - min(valid) == 3 * (len(valid) - 1)
    assert min(abs(one - other) for one in valid for other in train) >= APART


MATCH_BOX, SPARE_BOX = [600.0, 500.0, 620.0, 520.0], [700.0, 500.0, 720.0, 520.0]
BOTH = dict(id="modric_00001", balls=[dict(box=MATCH_BOX), dict(box=SPARE_BOX)])
KINDS = {place("modric_00001", MATCH_BOX): MATCH, place("modric_00001", SPARE_BOX): SPARE}


def made(square):
    boxes = [ball["box"] for ball in BOTH["balls"]]
    return Made("whole" if square is None else "ball1", None, square, boxes if square is None else inside(boxes, square))


def test_a_picture_with_both_balls_keeps_the_match_box_only():
    kept, dropped = without_spares(made(None), BOTH, KINDS)
    assert (kept.boxes, dropped) == ([MATCH_BOX], 1)
    kept, dropped = without_spares(made((500, 400, 300)), BOTH, KINDS)
    assert (kept.boxes, dropped) == ([[100, 100, 120, 120]], 1)


def test_a_picture_with_only_a_spare_ball_is_left_out():
    assert without_spares(made((650, 450, 200)), BOTH, KINDS) == (None, 1)


def test_a_picture_with_only_the_match_ball_or_no_ball_stays_as_it_is():
    for square in ((500, 450, 180), (0, 0, 200)):
        picture = made(square)
        assert without_spares(picture, BOTH, KINDS) == (picture, 0)
