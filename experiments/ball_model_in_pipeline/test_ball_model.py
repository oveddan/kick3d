"""The pure parts: the swap and the measures."""
import json

import measures
import swap

LINE = {step: [0.5 * step, 0.0, 0.1] for step in range(5)}


def test_the_swap_changes_only_the_detector() -> None:
    body = json.dumps({"steps": [{"model_id": swap.MODELS["current"]}, {"model_id": "another/model-1"}]}).encode()
    assert json.loads(swap.swapped(body, "new")) == {"steps": [{"model_id": swap.MODELS["new"]}, {"model_id": "another/model-1"}]}
    assert swap.swapped(body, "current") == body


def test_holes_are_counted_between_the_ends() -> None:
    assert measures.holes({0: [], 1: [], 4: [], 9: []}) == [2, 4]
    assert measures.holes({}) == []


def test_a_jump_is_faster_than_a_ball() -> None:
    assert measures.jumps(LINE) == []
    assert measures.jumps({**LINE, 5: [12.0, 0.0, 0.1]}) == [0.2]


def test_share_is_of_what_either_path_covers() -> None:
    assert measures.share_placed(LINE, {9: [0, 0, 0]}) == 0.5
    assert measures.share_placed({}, {}) is None


def test_apart_only_where_both_have_a_place() -> None:
    assert measures.apart(LINE, {4: [2.0, 3.0, 0.1], 7: [0, 0, 0]}) == {4: 3.0}


def test_place_between_instants_and_in_a_hole() -> None:
    assert measures.place_at(LINE, 0.06) == [0.75, 0.0, 0.1]
    assert measures.place_at({0: [0, 0, 0], 9: [1, 0, 0]}, 0.18) is None


def test_who_saw_the_ball_of_the_path() -> None:
    row = {"t": 0.04, "pos": [0.5, -10.0, 0.1], "finds": [{"ray": [0, 1, 0], "by": "sam3"}, {"ray": [1, 1, 0], "by": "detector"}]}
    assert measures.found_by(row, LINE) == "sam3"
    assert measures.found_by({**row, "finds": [{"ray": [0, 2, 0], "by": "detector"}]}, LINE) == "detector"
    assert measures.found_by({**row, "finds": []}, LINE) == "nobody"
