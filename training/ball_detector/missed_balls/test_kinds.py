"""Match balls and spare ones: which box is which, and how a find on each is counted. No pictures and no network needed."""
from typing import Any

import pytest

from kinds import MATCH, SPARE, kind_of, kinds_from
from split_score import Case, pictures_with_both, split_table, split_verdict, visible_part

MATCH_BALL, SPARE_BALL = [100.0, 100.0, 120.0, 120.0], [300.0, 100.0, 320.0, 120.0]
WHOLE, LEFT_HALF, RIGHT_HALF = (0, 0, 400), (0, 0, 200), (200, 0, 200)


def case(crop: tuple[int, int, int] = WHOLE, target_kind: str = MATCH, name: str = "clip_00001", **changes: Any) -> Case:
    return Case(**dict(dict(group="held out", row="clip", name=name, kind="missed", crop=crop, truths=[], ball_like=[],
                            picture=lambda: None, matches=[MATCH_BALL], spares=[SPARE_BALL], target_kind=target_kind), **changes))


def find(box: list[float], confidence: float = 0.9) -> dict[str, Any]:
    return dict(box=box, conf=confidence)


ELSEWHERE = [200.0, 300.0, 220.0, 320.0]


@pytest.mark.parametrize("finds, expected", [
    ([find(MATCH_BALL)], "found"),
    ([find(MATCH_BALL, 0.9), find(SPARE_BALL, 0.6)], "found"),
    ([find(SPARE_BALL, 0.9), find(MATCH_BALL, 0.6)], "took a spare"),  # the pipeline would follow the spare
    ([find(ELSEWHERE)], "false find"),
    ([find(MATCH_BALL, 0.4)], "missed"),
    ([], "missed"),
])
def test_the_surest_find_decides(finds: list[dict[str, Any]], expected: str) -> None:
    assert split_verdict(case(), finds, 0.5) == expected


@pytest.mark.parametrize("finds, expected", [
    ([find(SPARE_BALL)], "no match ball, took a spare"), ([find([350.0, 20.0, 360.0, 30.0])], "no match ball, false find"),
    ([], "no match ball, silent")])
def test_a_crop_without_the_match_ball(finds: list[dict[str, Any]], expected: str) -> None:
    assert split_verdict(case(RIGHT_HALF, SPARE), finds, 0.5) == expected


def test_a_second_crop_of_the_match_ball_is_not_counted_twice() -> None:
    assert split_verdict(case(WHOLE, SPARE), [find(SPARE_BALL)], 0.5) is None
    counts = split_table({"old": {"one": "found", "two": None}}, [case(name="one"), case(name="two", target_kind=SPARE)])
    assert counts == {"held out / clip": {"old": {"found": 1}}, "held out / ALL": {"old": {"found": 1}}}


def test_a_ball_cut_by_the_crop_is_compared_by_the_part_that_shows() -> None:
    ball = [100.0, 150.0, 200.0, 250.0]
    assert visible_part(ball, LEFT_HALF) == [100.0, 150.0, 200.0, 200.0]
    assert visible_part(ball, (0, 260, 100)) is None
    cut = case((0, 0, 170), matches=[ball])
    assert split_verdict(cut, [find([100.0, 150.0, 170.0, 170.0])], 0.5) == "found"


def test_pictures_with_both_balls_put_their_crops_together() -> None:
    crops = [case(LEFT_HALF, name="clip_00001"), case(RIGHT_HALF, SPARE, name="clip_00001__ball2"),
             case(name="clip_00002", spares=[])]
    answers = {"clip_00001": [find(MATCH_BALL, 0.7)], "clip_00001__ball2": [find(SPARE_BALL, 0.8)], "clip_00002": []}
    assert pictures_with_both(crops, answers, 0.5) == {"clip": {"spare ball": 1}, "ALL": {"spare ball": 1}}
    answers["clip_00001__ball2"] = []
    assert pictures_with_both(crops, answers, 0.5)["ALL"] == {"match ball": 1}


def verdict(box: list[float], content: str) -> dict[str, Any]:
    return dict(id="clip_00001", group="kept", box=box,
                raw='{"content": "%s", "what": "", "streaked": false, "box_fits": true}' % content)


def test_not_a_ball_is_not_trusted_and_an_eye_correction_wins() -> None:
    verdicts = [verdict(MATCH_BALL, "not_a_ball"), verdict(SPARE_BALL, "other_ball"), verdict(ELSEWHERE, "match_ball")]
    kinds = kinds_from(verdicts, [dict(id="clip_00001", box=ELSEWHERE, kind=SPARE)])
    assert [kind_of(kinds, "clip_00001", box) for box in (MATCH_BALL, SPARE_BALL, ELSEWHERE)] == [MATCH, SPARE, SPARE]


def test_a_box_without_a_verdict_is_an_error() -> None:
    with pytest.raises(KeyError):
        kind_of({}, "clip_00001", MATCH_BALL)
    with pytest.raises(ValueError):
        kinds_from([], [dict(id="clip_00001", box=MATCH_BALL, kind=SPARE)])
