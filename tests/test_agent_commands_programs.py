"""tools/kick3d with made-up programs in place of the chain and the whole move: what it starts, what it ends, and with
which exit status. Nothing is asked of Roboflow."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
TOOLS = PROJECT / "tools/kick3d"
sys.path.insert(0, str(TOOLS))

import rerun  # noqa: E402
import run_chain  # noqa: E402
import services  # noqa: E402
import single_blocks  # noqa: E402

FINISHED, FAILED, WRONG, REFUSED = 0, 1, 2, 3
DONE, BODY = {"step": "done", "seconds": 1}, {"step": "body3d", "verdict": "good", "views": []}
# the command, with the programs of a test folder instead of the real ones
COMMAND = """
import sys
from pathlib import Path
here = Path(sys.argv[1])
sys.path.insert(0, %r)
import kick3d, programs, rerun, run_chain, services
run_chain.PROJECT, run_chain.SCENES = here, here / "scenes"
run_chain.CHAIN, run_chain.WHOLE_MOVE, rerun.OLDER_CHAIN = here / "chain.py", here / "whole_move.py", here / "older.py"
services.PYTHON = Path(sys.executable)
answers = iter([None, "the key helper is gone"] if (here / "helper_stops").exists() else [])
services.missing_for_a_run = lambda: next(answers, None)
services.missing_pose_service = services.missing_environment = lambda: None
services.missing_key_helper = lambda: None
programs.SECONDS_TO_END = dict.fromkeys(programs.SECONDS_TO_END, 0.5)
sys.argv = ["kick3d.py", *sys.argv[2:]]
sys.exit(kick3d.main())
""" % str(TOOLS)
# writes its events, the last one after the last thing it prints
CHAIN = """
import json, sys, time
from pathlib import Path
here, out = Path(__file__).parent, Path(sys.argv[3])
(here / "started").touch()
*most, last = (here / "events_of_chain.jsonl").read_text().splitlines()
with open(out / "events.jsonl", "w") as file:
    file.write("".join(line + "\\n" for line in most))
    file.flush()
    print("look", flush=True)
    time.sleep(0.3)
    file.write(last + "\\n")
"""
WHOLE_MOVE = """
import json, sys
from pathlib import Path
here = Path(__file__).parent
(here / "whole_started").touch()
folder = here / "pipeline/whole_move/out" / sys.argv[3]
(folder / "events.jsonl").write_text((here / "events_of_whole_move.jsonl").read_text())
(folder / "live_events.jsonl").write_text("")  # as the real one: its copy of the run's events, and that is what it names
(folder / "state.json").write_text(json.dumps({"run": str(folder / "live_events.jsonl")}))
for line in (here / "events_of_whole_move.jsonl").read_text().splitlines():
    print("EVENT " + line)
"""
# its own child does not listen to SIGTERM and writes for as long as it lives, as a program would that pays
NEVER_ENDS = """
import subprocess, sys, time
from pathlib import Path
child = "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN)\\nwhile True: open(sys.argv[1], 'a').write('x'); time.sleep(0.02)"
subprocess.Popen([sys.executable, "-c", child, str(Path(__file__).parent / "paid")])
time.sleep(60)
"""


def write_lines(file: Path, rows: list[dict]) -> None:
    file.write_text("".join(json.dumps({"t": 1.0, **row}) + "\n" for row in rows))


@pytest.fixture(name="here")
def make_project(tmp_path: Path) -> Path:
    """A folder with a video, and a chain and a whole move that go well."""
    for name, text in (("command.py", COMMAND), ("chain.py", CHAIN), ("whole_move.py", WHOLE_MOVE), ("video.mp4", "")):
        (tmp_path / name).write_text(text)
    write_lines(tmp_path / "events_of_chain.jsonl", [BODY, DONE])
    write_lines(tmp_path / "events_of_whole_move.jsonl", [{"step": "whole_done", "verdict": "good", "parts": {}}])
    return tmp_path


def start(here: Path, *arguments: object, **variables: str) -> "subprocess.Popen[str]":
    others = {name: value for name, value in os.environ.items() if not name.startswith("KICK3D_")}
    return subprocess.Popen([sys.executable, "-B", str(here / "command.py"), str(here), *map(str, arguments)], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**others, **variables},
                            # tests in the background of a shell ignore Ctrl-C, and so would this
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))


def run(here: Path, *arguments: object, **variables: str) -> tuple[int, str, str]:
    """(exit status, stdout, stderr)"""
    program = start(here, *arguments, **variables)
    said, errors = program.communicate(timeout=60)
    return program.returncode, said, errors


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("command", ["run", "whole-move"])
def test_stopping_a_command_stops_all_that_it_started(here: Path, number: int, command: str) -> None:
    if command == "run":
        (here / "chain.py").write_text(NEVER_ENDS)
        program = start(here, "run", here / "video.mp4", "--out", here / "goal")
    else:
        (here / "whole_move.py").write_text(NEVER_ENDS)
        (here / "goal").mkdir()
        write_lines(here / "goal/events.jsonl", [BODY, DONE])
        program = start(here, "whole-move", here / "goal", here / "video.mp4")
    paid, until = here / "paid", time.monotonic() + 30
    while not paid.exists() and time.monotonic() < until:
        time.sleep(0.05)
    assert paid.exists(), "it began"
    program.send_signal(number)
    _, errors = program.communicate(timeout=30)
    assert program.returncode == FAILED and "stopped" in errors
    size = paid.stat().st_size
    time.sleep(0.3)
    assert paid.stat().st_size == size, "what it started still works"


def test_events_written_after_the_last_sign_are_printed(here: Path) -> None:
    status, said, _ = run(here, "run", here / "video.mp4", "--out", here / "goal")
    assert status == FINISHED and [json.loads(line)["step"] for line in said.splitlines()] == ["body3d", "done"]


@pytest.mark.parametrize(("events", "status"), [
    ([BODY, {**DONE, "error": "no credits"}], FAILED),
    ([{**BODY, "verdict": "refused"}, DONE], REFUSED),
    ([{**BODY, "provisional": True}, DONE], REFUSED),
    ([{"step": "cuts"}, DONE], REFUSED),
    ([BODY, {"step": "ball"}], FAILED)])
def test_no_whole_move_without_an_end_and_a_body(here: Path, events: list[dict], status: int) -> None:
    write_lines(here / "events_of_chain.jsonl", events)
    assert run(here, "run", here / "video.mp4", "--out", here / "goal", "--whole-move")[0] == status
    alone, _, why = run(here, "whole-move", here / "goal", here / "video.mp4")
    assert alone == WRONG and "no whole move: " in why
    assert not (here / "whole_started").exists() and not (here / "pipeline/whole_move/out/goal").exists()


def test_a_whole_move_that_cannot_start_after_the_chain_is_not_a_wrong_command(here: Path) -> None:
    (here / "helper_stops").touch()
    status, _, errors = run(here, "run", here / "video.mp4", "--out", here / "goal", "--whole-move")
    assert status == FAILED and "the key helper is gone" in errors and "is kept in" in errors


@pytest.mark.parametrize(("end", "status"), [
    ({"parts": {"ball": {"verdict": "good"}, "passer": {"verdict": "none", "why": ["nobody passed it"]}}}, FINISHED),
    ({"parts": {"ball": {"verdict": "none", "left_out": True, "why": ["never seen"]}}}, REFUSED),
    ({"parts": {"ball": {"verdict": "good"}}, "goalkeeper": {"verdict": "refused", "why": ["not seen"]}}, REFUSED)])
def test_a_part_that_is_left_out_is_refused(here: Path, end: dict, status: int) -> None:
    write_lines(here / "events_of_whole_move.jsonl", [{"step": "whole_done", "verdict": "rough", **end}])
    assert run(here, "run", here / "video.mp4", "--out", here / "goal", "--whole-move")[0] == status
    assert sorted(file.name for file in (here / "goal").iterdir()) == ["events.jsonl", "sheets"], "nothing is added to the run"


def test_the_report_of_a_run_finds_the_whole_move_made_with_it(here: Path) -> None:
    assert run(here, "run", here / "video.mp4", "--out", here / "goal", "--whole-move")[0] == FINISHED
    rows = {row["step"]: row for row in json.loads(run(here, "report", here / "goal", "--json")[1])["rows"]}
    assert rows["whole move"]["state"] == "done" and rows["whole move"]["verdict"] == "good"


def test_a_name_with_any_scene_is_taken(here: Path) -> None:
    (here / "scenes").mkdir()
    (here / "scenes/auto-goal-full.json").touch()
    status, _, errors = run(here, "run", here / "video.mp4", "--out", here / "goal", "--whole-move")
    assert status == WRONG and "auto-goal-full.json" in errors and not (here / "started").exists()


def test_only_one_of_two_commands_gets_a_folder_and_a_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_chain, "PROJECT", tmp_path)
    run_chain.check_out(tmp_path / "goal")  # both commands pass this
    run_chain.reserve_out(tmp_path / "goal")
    with pytest.raises(run_chain.CannotStart):
        run_chain.reserve_out(tmp_path / "goal")
    with run_chain.reserved_name("goal"):
        with pytest.raises(run_chain.CannotStart), run_chain.reserved_name("goal"):
            pass
    with run_chain.reserved_name("goal"):
        pass  # free again, as nothing was made


OLDER = """
import json, os, sys
from pathlib import Path
here, out = Path(__file__).parent, Path(sys.argv[sys.argv.index("--out") + 1])
switches = sorted(name for name in os.environ if name.startswith("KICK3D_"))
(here / "asked.json").write_text(json.dumps([sys.argv[1:], switches]))
(out / "events.jsonl").write_text((here / "events_of_older.jsonl").read_text())
"""
SWITCHES = {"KICK3D_SEQUENCE": "1", "KICK3D_BALL": "1", "KICK3D_POSE": "ours", "KICK3D_KEYHELPER": "http://127.0.0.1:9",
            "KICK3D_VITPOSE": "http://127.0.0.1:9"}


def test_rerun_pays_only_for_the_ball(here: Path) -> None:
    (here / "older.py").write_text(OLDER)
    write_lines(here / "events_of_older.jsonl", [BODY, DONE])
    (here / "goal").mkdir()
    assert run(here, "rerun", here / "goal", "--out", here / "none")[0] == WRONG, "no run there"
    write_lines(here / "goal/events.jsonl", [
        {"step": "cuts", "shots": []}, {"step": "camera", "shot": 0, "accepted": True}, DONE])
    for wrong in (["--motion-model", "a/b"], ["--pose", "ours"], ["--ball"], ["--ball", "--video", here / "none.mp4"]):
        assert run(here, "rerun", here / "goal", "--out", here / "none", *wrong)[0] == WRONG
    assert not (here / "none").exists() and not (here / "asked.json").exists()

    assert run(here, "rerun", here / "goal", "--out", here / "free", **SWITCHES)[0] == FINISHED
    options, switches = json.loads((here / "asked.json").read_text())
    assert {"--no-ball", "--no-sequence"} <= set(options) and options[options.index("--pose") + 1] == "vitpose"
    assert switches == ["KICK3D_VITPOSE"], "without the key helper nothing can be paid"

    write_lines(here / "events_of_older.jsonl", [{**BODY, "verdict": "refused"}, DONE])
    assert run(here, "rerun", here / "goal", "--out", here / "paid-for", "--ball", "--video", here / "video.mp4",
               **SWITCHES)[0] == REFUSED
    options, switches = json.loads((here / "asked.json").read_text())
    assert "--ball" in options and switches == ["KICK3D_KEYHELPER", "KICK3D_VITPOSE"]


def test_the_options_of_rerun_are_those_of_the_older_chain() -> None:
    source = (PROJECT / "pipeline/live/run.py").read_text()
    for option in ("--from-run", "--out", "--pose", "--motion-pose", "--sequence", "--ball", "--before", "--after"):
        assert 'add_argument("%s"' % option in source
    assert rerun.OLDER_CHAIN == PROJECT / "pipeline/live/run.py"


def test_blocks_say_which_weights_they_need() -> None:
    assert single_blocks.weights_needed("video-to-shots") == ()
    assert single_blocks.weights_needed("contact-to-camera") == services.CAMERA_WEIGHTS
    assert single_blocks.weights_needed("contact-joints") == services.CAMERA_WEIGHTS + services.POSE_WEIGHTS
    assert single_blocks.weights_needed("kick3d-pick") == ()
    known = {weights.name for weights in services.check.parts.WEIGHTS}
    assert {*services.CAMERA_WEIGHTS, *services.POSE_WEIGHTS} == known


def test_a_block_does_not_start_without_its_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import kick3d
    (tmp_path / "video.mp4").touch()
    monkeypatch.setattr(services, "missing_weights", lambda names: "no weights: %s" % ", ".join(names) if names else None)
    monkeypatch.setattr(single_blocks, "ask_workflow", lambda *_: pytest.fail("it started"))
    monkeypatch.setattr(kick3d.programs, "end_orderly", lambda: None)
    monkeypatch.setattr(sys, "argv", ["kick3d.py", "camera", str(tmp_path / "video.mp4"), "--frame", "3"])
    assert kick3d.main() == WRONG


@pytest.mark.parametrize(("calls", "seconds_left", "trouble"), [
    (0, 80_000, None), (900, 80_000, "too few calls are left"), (0, 3_000, "not more than 2 hours")])
def test_a_helper_that_is_about_to_stop_is_not_enough(monkeypatch: pytest.MonkeyPatch, calls: int, seconds_left: int,
                                                      trouble: str | None) -> None:
    status = {"services": {"roboflow": {"calls": calls, "limit": 1_000, "available": True}}, "seconds_left": seconds_left}
    monkeypatch.setattr(services.check.demo_setup, "fetch_json", lambda *_: status)
    monkeypatch.setenv("KICK3D_KEYHELPER", "http://127.0.0.1:9")
    monkeypatch.delenv("KICK3D_MOST_CALLS", raising=False)
    missing = services.missing_key_helper()
    assert missing is None if trouble is None else trouble in missing
