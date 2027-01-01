"""tools/kick3d on small made-up runs: what `steps`, `report` and `pictures` say, and when `run` does not start."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
COMMAND = PROJECT / "tools/kick3d/kick3d.py"
HOSTED, LOCAL = "workflow, hosted", "workflow, local"


def write_lines(file: Path, rows: list[dict]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))


def call(*arguments: object) -> subprocess.CompletedProcess:
    """The command as an agent calls it."""
    return subprocess.run([sys.executable, "-B", str(COMMAND), *map(str, arguments)], capture_output=True, text=True,
                          check=False)


def report_of(folder: Path) -> dict:
    """{step: its row}, and the rest of the report under its own names."""
    answer = call("report", folder, "--json")
    assert answer.returncode == 0, answer.stderr
    report = json.loads(answer.stdout)
    return {**report, **{row["step"]: row for row in report["rows"]}}


def events_of_a_run() -> list[dict]:
    """Three shots: 0 and 1 show the kick, 2 does not; only 0 has a camera."""
    return [
        {"t": 1.0, "step": "cuts", "shots": [[0, 99], [100, 199], [200, 299]], "fps": 50.0, "frames_read": 300},
        {"t": 2.0, "step": "pick", "shot": 0, "picked": True, "workflow": "kick3d-pick"},
        {"t": 2.0, "step": "pick", "shot": 1, "picked": True, "workflow": "kick3d-pick"},
        {"t": 2.0, "step": "pick", "shot": 2, "picked": False, "workflow": "kick3d-pick"},
        {"t": 3.0, "step": "contact", "shot": 0, "frame": 40},
        {"t": 3.0, "step": "contact", "shot": 1, "frame": 140},
        {"t": 3.0, "step": "contact", "shot": 2, "frame": 240},
        {"t": 4.0, "step": "camera", "shot": 0, "accepted": True, "score": 0.8, "frame": 40, "method": "learned"},
        {"t": 4.0, "step": "camera", "shot": 1, "accepted": False, "score": 0.2, "why": "no camera found"},
        {"t": 5.0, "step": "joints", "shot": 0, "xy": [[1, 2]], "pose_name": "A pose model"},
        {"t": 6.0, "step": "body3d", "verdict": "rough", "provisional": True, "from_shots": [0], "views": []},
        {"t": 7.0, "step": "body3d", "verdict": "good", "joints": [[0, 0, 0]], "why": [],
         "views": [{"shot": 0, "used": True}, {"shot": 1, "used": False}]},
        {"t": 8.0, "step": "body3d_seq", "verdict": "rough", "times": [-0.1, 0.0, 0.1],
         "views": [{"shot": 0, "used": True}], "why": ["views at each instant: 1 (should be 3 or more)"],
         "checks": {"views": {"ok": False, "value": 1, "limit": "3 or more"},
                    "length": {"ok": True, "value": 2, "limit": "within 8%"}}},
        {"t": 9.0, "step": "ball", "verdict": "refused", "why": ["no ball found"], "contact": None},
        {"t": 10.0, "step": "done", "seconds": 10.0, "calls": 999, "refused": ["ball"]},
    ]


@pytest.fixture(name="finished_run")
def make_finished_run(tmp_path: Path) -> Path:
    """A run of the Workflow chain that came to its end without the ball."""
    folder = tmp_path / "finished"
    write_lines(folder / "events.jsonl", events_of_a_run())
    write_lines(folder / "requests.jsonl", [
        {"workflow": "kick3d-pick", "where": HOSTED, "start": 1.0, "seconds": 1.0, "error": None},
        {"workflow": "kick3d-ball", "where": HOSTED, "start": 8.0, "seconds": 0.5, "error": None},
        {"workflow": "kick3d-ball", "where": HOSTED, "start": 8.2, "seconds": 0.8, "error": "timed out"},
        {"workflow": "contact-to-camera", "where": LOCAL, "start": 3.0, "seconds": 1.0, "error": None}])
    return folder


def test_report_says_what_each_step_made(finished_run: Path) -> None:
    report = report_of(finished_run)
    assert report["outcome"]["state"] == "refused" and "ball" in report["outcome"]["says"]
    assert report["pick"]["says"] == "2 of 3 shots show the kick: 0, 1"
    assert report["contact"]["views"] == 2, "the shot that was not picked does not count"
    assert report["camera"]["views"] == 1 and report["camera"]["why"] == ["shot 1: no camera found"]
    assert (report["body"]["state"], report["body"]["verdict"], report["body"]["views"]) == ("done", "good", 1)
    assert report["ball"]["state"] == "refused" and report["ball"]["why"] == ["no ball found"]
    assert report["fitted body"]["state"] == report["whole move"]["state"] == "not in this run"


def test_report_gives_the_limit_the_run_wrote(finished_run: Path) -> None:
    assert report_of(finished_run)["motion"]["failed_checks"] == [
        {"check": "views", "value": 1, "limit": "3 or more"}]


def test_report_counts_its_own_paid_requests(finished_run: Path) -> None:
    report = report_of(finished_run)
    assert report["outcome"]["paid_requests"] == 3, "not the key helper's count, which has other programs in it"
    assert report["ball"]["paid_requests"] == 2 and report["ball"]["failed_requests"] == 1
    assert report["ball"]["seconds"] == 1.0, "from the first start to the last end"
    assert report["camera"]["paid_requests"] == 0


def test_report_as_text_has_a_line_for_each_step(finished_run: Path) -> None:
    text = call("report", finished_run).stdout
    for step in ("cuts", "pick", "contact", "camera", "joints", "body", "motion", "ball", "scene", "whole move"):
        assert any(line.startswith(step + " ") for line in text.splitlines()), step


def test_report_of_a_run_that_was_stopped(tmp_path: Path) -> None:
    write_lines(tmp_path / "events.jsonl", events_of_a_run()[:11])
    with open(tmp_path / "events.jsonl", "a", encoding="utf-8") as file:
        file.write('{"t": 7.0, "step": "bo')
    report = report_of(tmp_path)
    assert report["outcome"]["state"] == "unfinished"
    assert report["body"]["state"] == "unfinished", "there is only an early body"
    assert report["unreadable"] == ["some lines of events.jsonl"]


def test_report_does_not_take_what_a_rerun_kept_for_its_own(tmp_path: Path) -> None:
    kept = [{"t": 9.5, "step": "body3d_solved", "verdict": "good"}, {"t": 9.6, "step": "scene", "scene": {"ball": [1]}}]
    events = events_of_a_run()
    made_again = [{"t": 20.0, "step": "body3d", "verdict": "good", "joints": [[0, 0, 0]]}, {"t": 21.0, "step": "done"}]
    write_lines(tmp_path / "first/events.jsonl", events[:12] + events[12:14] + kept + events[14:])
    write_lines(tmp_path / "again/events.jsonl", events[:10] + kept + made_again)
    first, again = report_of(tmp_path / "first"), report_of(tmp_path / "again")
    assert (first["fitted body"]["verdict"], first["scene"]["state"]) == ("good", "done")
    assert again["fitted body"]["state"] == again["scene"]["state"] == "not in this run"


def test_report_of_a_run_of_the_page_with_its_whole_move(tmp_path: Path) -> None:
    events = [*events_of_a_run(),
              {"t": 90.0, "step": "whole_done", "verdict": "rough", "seconds": 80, "paid": 7,
               "parts": {"ball": {"verdict": "good", "why": ["seen all along"]},
                         "passer": {"verdict": "none", "why": ["nobody passed it"]}}}]
    write_lines(tmp_path / "recorded.jsonl", events)
    report = report_of(tmp_path)
    assert report["whole move"]["verdict"] == "rough" and report["whole move"]["paid_requests"] == 7
    assert report["- ball"]["verdict"] == "good" and report["- passer"]["state"] == "not in this run"


def test_report_of_a_whole_move_folder_says_how_much_of_the_ball_is_known(tmp_path: Path) -> None:
    write_lines(tmp_path / "live_events.jsonl", events_of_a_run())
    (tmp_path / "timing.json").write_text(json.dumps([{"step": "ball", "seconds": 3}]))
    (tmp_path / "summary.json").write_text(json.dumps(
        {"verdict": "good", "seconds": 60, "paid": 5, "parts": {"ball": {"verdict": "good", "why": []}}}))
    (tmp_path / "scene.json").write_text(json.dumps(
        {"ball": {"points": [{"t": -2.0}, {"t": 1.0}]},
         "quality": {"ball": {"instants": 10, "measured": 7, "fitted": 2}}}))
    report = report_of(tmp_path)
    assert report["- ball"]["coverage"] == {"instants": 10, "measured": 7, "fitted": 2, "from": -2.0, "to": 1.0}
    assert report["camera"]["views"] == 1


def test_a_whole_move_of_another_run_with_the_same_name_is_not_taken(tmp_path: Path) -> None:
    write_lines(tmp_path / "runs/goal/events.jsonl", events_of_a_run())
    whole_folder = tmp_path / "pipeline/whole_move/out/goal"
    write_lines(whole_folder / "events.jsonl", [])
    (whole_folder / "summary.json").write_text(json.dumps({"verdict": "good"}))
    (whole_folder / "state.json").write_text(json.dumps({"run": str(tmp_path / "other/goal/events.jsonl")}))
    assert report_of(tmp_path / "runs/goal")["whole move"]["state"] == "not in this run"
    (whole_folder / "state.json").write_text(json.dumps({"run": str(tmp_path / "runs/goal/events.jsonl")}))
    assert report_of(tmp_path / "runs/goal")["whole move"]["verdict"] == "good"


def test_a_folder_without_a_run_is_a_wrong_command(tmp_path: Path) -> None:
    for command in ("report", "pictures"):
        answer = call(command, tmp_path)
        assert answer.returncode == 2 and "no run in" in answer.stderr


def test_pictures_puts_the_views_behind_the_3d_first(finished_run: Path) -> None:
    for name in ("contact_0.jpg", "contact_1.jpg", "camera_0_40_learned.jpg", "sheets/shot_0.jpg",
                 "sheets/shot_2.jpg", "sheets/coarse_0.jpg", "something_else.jpg"):
        file = finished_run / name
        file.parent.mkdir(exist_ok=True)
        file.touch()
    pictures = json.loads(call("pictures", finished_run, "--json").stdout)
    assert [(Path(picture["file"]).name, picture["look_first"]) for picture in pictures] == [
        ("contact_0.jpg", True), ("camera_0_40_learned.jpg", True), ("contact_1.jpg", False),
        ("shot_0.jpg", False), ("shot_2.jpg", False), ("coarse_0.jpg", False)]
    assert all(picture["check"] for picture in pictures)
    assert pictures[0]["about"] == "shot 0, frame 40" and "not picked" in pictures[4]["about"]


def test_pictures_of_a_run_without_any(finished_run: Path) -> None:
    assert call("pictures", finished_run).stdout.strip() == "No pictures in this run."


def test_steps_are_those_of_the_chain() -> None:
    steps = json.loads(call("steps", "--json").stdout)
    sys.path.insert(0, str(COMMAND.parent))
    import chain_steps
    import run_report
    in_chain = chain_steps.load_chain().STEPS
    assert [step["name"] for step in steps] == list(in_chain)
    for step in steps:
        assert step["needs"] and step["gives"] and (PROJECT / step["definition"]).is_file(), step["name"]
    with_row = [name for names in run_report.WORKFLOWS.values() for name in names]
    assert sorted(with_row) == sorted(in_chain), "every Workflow's time and cost belongs to one row of the report"


def test_run_does_not_start_into_a_folder_with_files(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.touch()
    kept = tmp_path / "out/events.jsonl"
    write_lines(kept, events_of_a_run())
    answer = call("run", video, "--out", kept.parent)
    assert answer.returncode == 2 and "is not empty" in answer.stderr
    assert kept.stat().st_size > 0


def test_run_does_not_start_without_the_video(tmp_path: Path) -> None:
    answer = call("run", tmp_path / "none.mp4", "--out", tmp_path / "out")
    assert answer.returncode == 2 and not (tmp_path / "out").exists()


def test_whole_move_does_not_start_with_a_video_outside_the_project(tmp_path: Path) -> None:
    (tmp_path / "video.mp4").touch()
    answer = call("run", tmp_path / "video.mp4", "--out", tmp_path / "out", "--whole-move")
    assert answer.returncode == 2 and "inside this project" in answer.stderr
