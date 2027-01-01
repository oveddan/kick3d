"""The pure parts: the swap and the measures."""
import json
from pathlib import Path

import pytest

import compare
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


def store_run(data: Path, name: str, given: list | None, events: list[dict] | None, video: str) -> None:
    """A live run of the page, as far as kicks() reads it."""
    folder = data / "app/explorer/runs" / name / "out"
    folder.mkdir(parents=True)
    (folder / "motion.json").write_text(json.dumps({"given": given}))
    (folder.parent / "recorded.jsonl").write_text(json.dumps({"video": video}) + "\n")
    if events is not None:
        (folder / "events.jsonl").write_text("\n".join(map(json.dumps, events)))


def store_video(data: Path, name: str) -> str:
    """An empty film; gives its name back."""
    (data / name).parent.mkdir(parents=True, exist_ok=True)
    (data / name).touch()
    return name


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty data folder and an empty out/ for compare.py."""
    monkeypatch.setattr(compare, "DATA", tmp_path)
    monkeypatch.setattr(compare, "MOVES", tmp_path / "moves")
    monkeypatch.setattr(compare, "OUT", tmp_path / "out")
    monkeypatch.setattr(compare, "SKIPS_SAID", set())
    (tmp_path / "moves").mkdir()
    return tmp_path


def test_unknown_films_keep_their_name_and_come_last(data: Path, capsys: pytest.CaptureFixture) -> None:
    dropped = store_video(data, "video/_dropped/source-123.mp4")
    store_run(data, "3", [1], [{"step": "cuts", "frames_read": 5994, "fps": 25}], dropped)
    store_run(data, "2", [2], [{"step": "cuts", "frames_read": 100, "fps": 25}], store_video(data, "video/g4SPwv2vW4Y/source.mp4"))
    store_video(data, "video/pulisic-bicycle-kick.mp4")
    store_run(data, "1", [3], [{"step": "cuts", "frames_read": 5310, "fps": 25}], dropped)
    folder = data / "moves/one"
    folder.mkdir()
    for name in ("long_cams.pkl", "long_joints.pkl", "live_events.jsonl", "pts.json"):
        (folder / name).touch()
    (folder / "state.json").write_text(json.dumps(dict(
        video=str(data / dropped), launch_place=[1, 0, 0], shots=[1], kick_frame=7, frames_read=5994)))
    (folder / "clocks.json").write_text(json.dumps({"late": {"1": 0.1}}))
    assert [(kick.clip, kick.name) for kick in compare.kicks()] == [("Pulisic", "1"), ("g4SP", "2"), ("source-123", "3")]
    assert [move.clip for move in compare.moves()] == ["source-123"]
    assert sorted(["b", "g4SP", "a", "Serie A"], key=compare.clip_order) == ["Serie A", "g4SP", "a", "b"]
    compare.plan()
    assert "| source-123 | 1 | 1 | one |" in capsys.readouterr().out


def test_a_skipped_run_is_named_once_with_the_reason(data: Path, capsys: pytest.CaptureFixture) -> None:
    video, cuts = store_video(data, "video/new-film.mp4"), [{"step": "cuts", "frames_read": 5994, "fps": 25}]
    store_run(data, "6-good", [1], cuts, video)
    store_run(data, "5-same-inputs", [1], cuts, video)
    store_run(data, "4-no-given", None, cuts, video)
    store_run(data, "3-no-events", [2], None, video)
    store_run(data, "2-hosted-cuts", [3], [{"step": "cuts"}], video)
    store_run(data, "1-no-video", [4], cuts, "video/gone.mp4")
    assert [kick.name for kick in compare.kicks()] == ["6-good"]
    compare.kicks()
    assert capsys.readouterr().out.splitlines() == [
        "skipped 4-no-given: its motion.json has no given", "skipped 3-no-events: no events.jsonl",
        "skipped 2-hosted-cuts: no cuts event with frames_read", "skipped 1-no-video: no video found"]


def test_a_failed_kick_step_leaves_the_stored_place(data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    contact = {"contact": {"position": [1.0, 2.0, 0.1]}}
    (data / "motion.json").write_text(json.dumps({"ball": contact}))
    (data / "live_events.jsonl").write_text(json.dumps({"step": "ball", **contact}))
    monkeypatch.setattr(compare, "kicks", lambda: [compare.Kick("clip", "run", data / "motion.json", data / "film.mp4", 25.0)])
    monkeypatch.setattr(compare, "run_step", lambda *command, **more: False)
    move = compare.Move("clip", "move", data, {"launch_place": [1.0, 2.0, 0.1]}, {})
    assert compare.launch_place(move, "new") == [1.0, 2.0, 0.1]
    assert "the kick step of run FAILED" in capsys.readouterr().out


def test_a_folder_of_another_detector_is_refused(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = data / "out/whole/move/new"
    swap.check_detector(folder, "new")
    swap.claim_folder(folder, "new")
    (folder / "who.json").touch()
    move = compare.Move("clip", "move", data, {}, {})
    assert compare.make_whole(move, "new") == "clip move new: there"
    monkeypatch.setitem(swap.MODELS, "new", "3d-sports/newer-1")
    with pytest.raises(swap.OtherDetector, match="delete or move"):
        compare.make_whole(move, "new")
    with pytest.raises(swap.OtherDetector):
        compare.make_whole(move._replace(name="older"), "new", same_film=folder)
    with pytest.raises(swap.OtherDetector):
        measures.both_moves(folder.parent)
    unrecorded = data / "out/kick/run/new"
    unrecorded.mkdir(parents=True)
    (unrecorded / "kick.json").touch()
    with pytest.raises(swap.OtherDetector, match="no detector.txt"):
        compare.make_kick(compare.Kick("clip", "run", data, data, 25.0), "new")
    with pytest.raises(swap.OtherDetector):
        measures.both_kicks_there(unrecorded.parent)
