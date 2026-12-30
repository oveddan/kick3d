import json
import sys

sys.dont_write_bytecode = True
from score import load_labels, match, score_video, tolerance_frames, total  # noqa: E402


def t(first, last=None, kind="cut"):
    return {"type": kind, "first": first, "last": first if last is None else last}


def p(first, last=None):
    return {"first": first, "last": first if last is None else last, "type": None, "score": None}


def test_tolerance_scales_with_fps():
    assert [tolerance_frames(f) for f in (25, 50, 60, 30)] == [2, 4, 5, 2]


def test_hard_cut_window_edges():
    for pred, hit in ((98, 1), (102, 1), (97, 0), (103, 0)):
        assert score_video([t(100)], [p(pred)], 25)["tp"] == hit
    assert score_video([t(100)], [p(105)], 60)["tp"] == 1


def test_span_label_and_span_prediction():
    g = [t(200, 210, "dissolve")]
    assert score_video(g, [p(205)], 25)["tp"] == 1
    assert score_video(g, [p(212)], 25)["tp"] == 1
    assert score_video(g, [p(213)], 25)["tp"] == 0
    assert score_video(g, [p(190, 199)], 25)["tp"] == 1  # overlaps the widened span
    assert score_video(g, [p(190, 197)], 25)["tp"] == 0


def test_one_to_one():
    r = score_video([t(100)], [p(100), p(101)], 25)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 0) and r["false_alarms"][0]["first"] == 101
    r = score_video([t(100), t(102)], [p(101)], 25)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 0, 1)


def test_matching_is_maximal_not_just_nearest():
    assert len(match([t(100), t(103)], [p(102), p(105)], 2)) == 2


def test_metrics_per_type_and_boundary_error():
    g = [t(10), t(50), t(100, 108, "dissolve"), t(200, 205, "wipe")]
    r = score_video(g, [p(11), p(104), p(300)], 25)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 2)
    assert r["precision"] == 2 / 3 and r["recall"] == 0.5 and abs(r["f1"] - 4 / 7) < 1e-9
    assert r["per_type"] == {"cut": {"labelled": 2, "found": 1}, "dissolve": {"labelled": 1, "found": 1},
                             "wipe": {"labelled": 1, "found": 0}}
    assert r["cut_boundary_errors"] == [1]
    assert [m["first"] for m in r["misses"]] == [50, 200]


def test_ignored_types_are_optional():
    g = [t(10), t(40, 41, "flash"), t(80, 81, "flash")]
    r = score_video(g, [p(10), p(40)], 25, ignore=["flash"])
    assert (r["tp"], r["fp"], r["fn"]) == (1, 0, 0)


def test_optional_label_does_not_steal_a_required_match():
    # the required label can use either prediction, the optional one only the nearer of them
    g = [t(100), t(97, kind="flash")]
    r = score_video(g, [p(99), p(102)], 25, ignore=["flash"])
    assert (r["tp"], r["fp"], r["fn"]) == (1, 0, 0)


def test_empty_and_pooling():
    a = score_video([], [], 25)
    assert a["precision"] is None and a["recall"] is None and a["f1"] is None
    b = score_video([t(10)], [], 25)
    assert b["recall"] == 0 and b["precision"] is None and b["f1"] == 0
    c = score_video([t(10)], [p(10), p(90)], 25)
    s = total([a, b, c])
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1) and s["per_type"]["cut"] == {"labelled": 2, "found": 1}


def test_partial_testset_skips_broken_files(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"video": "video/XYZ/source.mp4", "fps": 25, "transitions": [t(5)]}))
    (tmp_path / "b.json").write_text('{"transitions": [')
    assert list(load_labels(tmp_path)) == ["XYZ"]
