"""The pure parts: the swap and the measures."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import compare
import measures
import pictures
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
    assert measures.place_at({0: [0, 0, 0], 2: [1, 0, 0]}, 0.04) is None
    assert all(measures.place_at({step: [step, 0, 0]}, step * 0.04 + error) == [step, 0, 0] for step in range(-9, 9) for error in (-1e-12, 1e-12))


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
    monkeypatch.setattr(compare, "STARTS", {})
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


@pytest.mark.parametrize("new_answer, expected", [
    ({"contact": {"position": [3.0, 0.0, 0.1]}}, {"current": [2.0, 0.0, 0.1], "new": [3.0, 0.0, 0.1]}),
    ({"contact": None}, {"current": [1.0, 0.0, 0.1], "new": [1.0, 0.0, 0.1]}),
    (None, {"current": [1.0, 0.0, 0.1], "new": [1.0, 0.0, 0.1]})])
def test_both_detectors_start_a_move_by_the_same_rule(
        data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, new_answer: dict | None, expected: dict) -> None:
    """new_answer None: that kick step failed."""
    stored = {"contact": {"position": [1.0, 0.0, 0.1]}}
    answers, started = {"current": {"contact": {"position": [2.0, 0.0, 0.1]}}, "new": new_answer}, []

    def kick_step(command: list[str], log: Path) -> bool:
        started.append(command[1])
        if answers[command[1]]:
            (log.parent / "kick.json").write_text(json.dumps({"ball": answers[command[1]]}))
        return bool(answers[command[1]])

    (data / "motion.json").write_text(json.dumps({"ball": stored}))
    (data / "live_events.jsonl").write_text(json.dumps({"step": "ball", **stored}))
    monkeypatch.setattr(compare, "kicks", lambda: [compare.Kick("clip", "run", data / "motion.json", data / "film.mp4", 25.0)])
    monkeypatch.setattr(compare, "run_step", kick_step)
    move = compare.Move("clip", "move", data, {"launch_place": [1.0, 0.0, 0.1]}, {})
    with ThreadPoolExecutor(4) as pool:
        places = list(pool.map(lambda tag: compare.launch_place(move, tag), ["current", "new", "current", "new"]))
    assert places == [expected["current"], expected["new"]] * 2
    assert started == ["current", "new"]
    said = capsys.readouterr().out.splitlines()
    assert said == ([] if expected["new"] == [3.0, 0.0, 0.1] else [
        "clip run both detectors start at the stored ball: no contact place from the kick step of new"])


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
    with pytest.raises(swap.OtherDetector):
        pictures.folders_of(move)
    unrecorded = data / "out/kick/run/new"
    unrecorded.mkdir(parents=True)
    (unrecorded / "kick.json").touch()
    with pytest.raises(swap.OtherDetector, match="no detector.txt"):
        compare.make_kick(compare.Kick("clip", "run", data, data, 25.0), "new")
    with pytest.raises(swap.OtherDetector):
        measures.both_kicks_there(unrecorded.parent)


def test_finds_are_drawn_on_the_picture_they_were_made_in() -> None:
    assert pictures.shown_on({"current": {"frame": 7}, "new": {"frame": 7}}) == {"current": (7, ["current", "new"]), "new": (7, ["current", "new"])}
    assert pictures.shown_on({"new": {"frame": 8}, "current": {"frame": 7}}) == {"current": (7, ["current"]), "new": (8, ["new"])}
    assert pictures.shown_on({"new": {"frame": 8}}) == {"current": (8, ["new"]), "new": (8, ["new"])}
    assert pictures.shown_on({}) == {}


def test_no_finished_move_draws_no_paths(capsys: pytest.CaptureFixture) -> None:
    pictures.draw_paths([])
    assert "no paths.png" in capsys.readouterr().out


@pytest.mark.parametrize("new_frame, finds_drawn", [
    (7, [("current", 7, ["current", "new"]), ("new", 7, ["current", "new"])]),
    (8, [("current", 7, ["current"]), ("new", 8, ["new"])])])
def test_a_sheet_crops_each_detector_from_its_own_picture(
        data: Path, monkeypatch: pytest.MonkeyPatch, new_frame: int, finds_drawn: list) -> None:
    for tag, frame, across in (("current", 7, 0.0), ("new", new_frame, 2.0)):
        folder = data / "out/whole/move" / tag
        swap.claim_folder(folder, tag)
        (folder / "ball.json").write_text(json.dumps({"ball": [{"t": 0.04, "xyz": [across, 0, 0], "kind": "measured"}]}))
        (folder / "sightings.json").write_text(json.dumps([{"shot": 1, "t": 0.04, "frame": frame, "finds": [{"xy": [500, 500]}]}]))
    camera = SimpleNamespace(project=lambda points: points[:, :2] * 100 + 500)
    source = SimpleNamespace(grab=lambda frames: {frame: np.full((1080, 1920, 3), frame, np.uint8) for frame in frames})
    monkeypatch.setitem(sys.modules, "finish", SimpleNamespace(stored_video=lambda video: source))
    monkeypatch.setattr(pictures, "cameras_of", lambda folder: {1: {7: camera, 8: camera}})
    monkeypatch.setattr(pictures, "PICTURES", data)
    drawn, crop_of = [], pictures.crop_of

    def remember(picture: np.ndarray, middle: np.ndarray, marks: list, words: str) -> np.ndarray:
        assert [tag for _, tag, half in marks if half is None] == ["current", "new"]
        drawn.append((words.split()[-1], int(picture[0, 0, 0]), [tag for _, tag, half in marks if half]))
        return crop_of(picture, middle, marks, words)

    monkeypatch.setattr(pictures, "crop_of", remember)
    pictures.draw_sheets(compare.Move("clip", "move", data, {"video": "film.mp4", "shots": [1]}, {}), "clip")
    assert drawn == finds_drawn
    assert (data / "clip_sheet_1.jpg").exists()
