"""The second judge: where a box lands in its picture, what counts as an answer, which boxes are asked about, the counts.
No pictures of the round and no network needed."""
import numpy as np
import pytest

import judge
from judge import (UNREADABLE, boxes_to_judge, by_clip, calibration_result, key_of, parse_answer, tally)
from judge_picture import (CLOSE_WIDTHS, CONTEXT_WIDTHS, GAP, MARK_COLOR, PANEL, box_in_panel, centered_window,
                           context_window, judge_picture)

GOOD = '{"content": "%s", "what": "%s", "streaked": false, "box_fits": %s}'


def test_a_ball_far_from_the_edge_is_in_the_middle_and_large_enough():
    box = [950.0, 500.0, 962.0, 512.0]
    window = context_window(box, 1920, 1080)
    left, top, right, bottom = box_in_panel(box, window)
    assert (left + right) / 2 == pytest.approx(PANEL / 2) and (top + bottom) / 2 == pytest.approx(PANEL / 2)
    assert right - left == pytest.approx(PANEL / CONTEXT_WIDTHS) and right - left >= 60


@pytest.mark.parametrize("box", [[0.0, 0.0, 12.0, 12.0], [1905.0, 1070.0, 1920.0, 1080.0], [800.0, 300.0, 1036.0, 530.0]])
def test_the_surroundings_stay_inside_the_frame_and_hold_the_box(box):
    window = context_window(box, 1920, 1080)
    assert window.left >= 0 and window.top >= 0
    assert window.left + window.side <= 1920 and window.top + window.side <= 1080
    placed = box_in_panel(box, window)
    assert min(placed) >= -0.01 and max(placed) <= PANEL + 0.01


def test_the_close_look_is_centered_even_at_the_edge():
    window = centered_window([0.0, 0.0, 10.0, 20.0], CLOSE_WIDTHS)
    assert window == (-35.0, -30.0, 80.0)


def test_the_marks_leave_the_box_and_the_close_look_alone():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    box = [950.0, 500.0, 962.0, 512.0]
    picture = judge_picture(frame, box)
    assert picture.shape == (PANEL, 2 * PANEL + GAP, 3)
    marked = (picture == MARK_COLOR).all(axis=2)
    left, top, right, bottom = (int(value) for value in box_in_panel(box, context_window(box, 1920, 1080)))
    assert marked[:, :PANEL].any() and not marked[:, PANEL:].any()
    assert not marked[top:bottom, left:right].any()


def test_parse_answer_takes_json_with_and_without_a_fence():
    plain = parse_answer(GOOD % ("not_a_ball", "Boot", "false"))
    assert plain == dict(content="not_a_ball", what="boot", streaked=False, box_fits=False)
    assert parse_answer("```json\n" + GOOD % ("match_ball", "", "true") + "\n```")["box_fits"] is True


@pytest.mark.parametrize("text", ["", None, "a ball", "{broken", GOOD % ("football", "", "true"), '{"content": "match_ball"}'])
def test_parse_answer_does_not_guess(text):
    assert parse_answer(text)["content"] == UNREADABLE


def test_boxes_to_judge_takes_kept_boxes_and_all_proposals_of_left_out_frames():
    first, second, third = [1.0, 1.0, 9.0, 9.0], [20.0, 20.0, 29.0, 29.0], [40.0, 40.0, 49.0, 49.0]
    records = [
        dict(id="clip_a_00001", held_out=True, verdict="ball", boxes=[dict(box=first, source="sam3")]),
        dict(id="clip_a_00002", held_out=False, verdict="left out", boxes=[]),
        dict(id="clip_a_00003", held_out=False, verdict="no ball", boxes=[]),
        dict(id="clip_a_00004", held_out=False, verdict="left out, a copy of clip_a_00001", boxes=[dict(box=first, source="sam3")])]
    proposals = {"clip_a_00001": [dict(box=third, source="sam3")],
                 "clip_a_00002": [dict(box=second, source="sam3"), dict(box=third, source="3D ball")]}
    rows = boxes_to_judge(records, proposals, {"clip_a_00002": [dict(box=second, source="sam3")]})
    assert [(row["id"], row["group"], row.get("shown")) for row in rows] == [
        ("clip_a_00001", "kept", None), ("clip_a_00002", "left out", True), ("clip_a_00002", "left out", False)]
    assert {row["clip"] for row in rows} == {"clip_a"} and len({key_of(row) for row in rows}) == 3


def test_tally_by_clip():
    rows = [dict(clip="one", content="match_ball", box_fits=True), dict(clip="one", content="other_ball", box_fits=False),
            dict(clip="two", content="not_a_ball", box_fits=False)]
    assert tally(rows)["loose box"] == 1  # something that is no ball has no box to fit
    counts = by_clip(rows)
    assert list(counts) == ["one", "two", "all"]
    assert counts["one"]["boxes"] == 2 and counts["two"]["match_ball"] == 0 and counts["all"]["not_a_ball"] == 1


def test_calibration_counts_an_unsettled_answer_as_not_right():
    rows = [dict(truth="ball", made="older truth", content="other_ball"), dict(truth="ball", made="older truth", content="cannot_tell"),
            dict(truth="not a ball", made="grass", content="not_a_ball"), dict(truth="not a ball", made="grass", content="cannot_tell")]
    assert calibration_result(rows) == {"older truth": (1, 2), "grass": (1, 2)}


def test_one_failed_call_does_not_end_the_run(monkeypatch, tmp_path):
    rows = [dict(id="clip_%05d" % number, box=[1.0, 1.0, 9.0, 9.0]) for number in range(3)]
    monkeypatch.setattr(judge, "VERDICTS", tmp_path / "verdicts.json")
    monkeypatch.setattr(judge, "frame_of", lambda name: name)
    monkeypatch.setattr(judge, "judge_picture", lambda frame, box: frame)

    def ask(name: str) -> str:
        if name == "clip_00001":
            raise judge.CallFailed("HTTP 500")
        return GOOD % ("match_ball", "", "true")

    monkeypatch.setattr(judge, "ask", ask)
    assert [row["id"] for row in judge.judge_all(rows)] == ["clip_00000", "clip_00002"]
    monkeypatch.setattr(judge, "ask", lambda name: GOOD % ("not_a_ball", "boot", "false"))
    assert [row["content"] for row in judge.judge_all(rows)] == ["match_ball", "not_a_ball", "match_ball"]
