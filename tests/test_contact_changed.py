"""A contact that is changed ends everything that was worked out from the old one: each later step is
asked again, about the new frame. Every answer is made up here; nobody is asked."""
import copy
import functools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import tests.test_workflow_order as order
from tests.test_contact_judge import BOTH, CHAINS, JudgedWorkflows
from tests.test_workflow_order import our_own_model_draws  # noqa: F401  (a fixture)
from tests.workflow_engine import ROOT, runner

sys.path.insert(0, str(ROOT / "pipeline/workflows_run"))
import contact_in_step  # noqa: E402

MOVED_SHOT, MOVE = 1, -5
OFF = runner.ContactSettings()
JUDGE_ALONE = runner.ContactSettings(judge=True)
# Without the judge the contact of shot 1 is 142; asked again after its verdict, 151.
CASES = [(OFF, 142), (JUDGE_ALONE, 151), (BOTH, 151)]


class WorkflowsWithFrames(JudgedWorkflows):
    """Every answer about a view carries the contact frame it was made from, and the body is good
    only once the contact of shot 1 was moved."""

    good_frame = 0
    refused_frame: int | None = None  # no camera is found there

    def ask(self, name: str, inputs: dict[str, Any], asked_definitions: list[str]) -> Any:
        return super().ask(name, copy.deepcopy(inputs), asked_definitions)

    def answer_contact_to_camera(self, shot: int, inputs: Any) -> Any:
        answer = super().answer_contact_to_camera(shot, inputs)
        if inputs["frame"] == self.refused_frame:
            return dict(answer, view={}, found=dict(answer["found"], accepted=False))
        if answer["view"]:
            answer["view"]["camera"]["position"] = [inputs["frame"], 0, 5]
        return answer

    def answer_kicker_crops(self, shot: int, inputs: Any) -> Any:
        return dict(rows=[dict(offset=0, corner=[inputs["view"]["contact"]], expected=[])])

    def answer_kicker_joints(self, shot: int, inputs: Any) -> Any:
        return dict(looks=[dict(offset=0, corner=[inputs["view"]["contact"]], expected=[],
                                people=[])])

    def answer_view_to_numbers(self, shot: int, inputs: Any) -> Any:
        contact = inputs["view"]["contact"]
        assert {look["corner"][0] for look in inputs["seen"]} == {contact}
        return dict(toe_note="", numbers=dict(shot=shot, looks=len(inputs["seen"]), people={},
                                              contact=contact, cameras={}))

    def answer_kick3d_body(self, shot: Any, inputs: Any) -> Any:
        answer = super().answer_kick3d_body(shot, inputs)
        places = {view["shot"]: view["camera"]["position"][0] for view in inputs["views"]}
        answer["body"]["verdict"] = (
            "good" if places.get(MOVED_SHOT, self.good_frame) == self.good_frame else "rough")
        return answer


def run_with_move(folder: Path, chain_class: type, settings: Any, first_frame: int,
                  monkeypatch: pytest.MonkeyPatch, **more: Any) -> Any:
    """A whole run in which the other views move the contact of shot 1."""
    monkeypatch.setattr(WorkflowsWithFrames, "good_frame", first_frame + MOVE)
    for name, value in more.items():
        monkeypatch.setattr(WorkflowsWithFrames, name, value)
    monkeypatch.setattr(order, "FakeWorkflows", WorkflowsWithFrames)
    monkeypatch.setattr(runner, "CONTACT_BY_VIEWS", True)
    monkeypatch.setattr(contact_in_step, "find_moves", lambda *_: {MOVED_SHOT: MOVE})
    run = order.RunInBackground(folder, functools.partial(chain_class, contact_settings=settings), [])
    run.job.result(order.LONGEST_WAIT)
    return run


def frames_in(name: str, inputs: dict[str, Any]) -> set[int]:
    """The contact frames of shot 1 that a request rests on."""
    if name == "contact-to-camera":
        return {inputs["frame"]} if inputs["n"] == MOVED_SHOT else set()
    if name == "kick3d-body":
        return {view["camera"]["position"][0] for view in inputs["views"]
                if view["shot"] == MOVED_SHOT}
    views = [inputs["view"]] if "view" in inputs else inputs.get("views") or []
    return {view["contact"] for view in views if view["shot"] == MOVED_SHOT}


@pytest.mark.parametrize("vitpose", [False, True])
@pytest.mark.parametrize("settings, first_frame", CASES)
@pytest.mark.parametrize("chain_class", CHAINS)
def test_everything_after_a_moved_contact_is_made_again(
        tmp_path: Path, chain_class: type, settings: Any, first_frame: int, vitpose: bool,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Also after the judge had the same contact asked for again: first its word, then the move."""
    monkeypatch.setattr(runner, "VITPOSE_DRAWS", vitpose)
    run = run_with_move(tmp_path / "run", chain_class, settings, first_frame, monkeypatch)
    new_frame = first_frame + MOVE
    requests = run.workflows.inputs
    [start] = [place for place, (name, inputs) in enumerate(requests)
               if name == "contact-to-camera" and inputs["frame"] == new_frame]
    after = {name: set().union(*(frames_in(name, inputs) for asked, inputs in requests[start:]
                                 if asked == name)) for name, _ in requests[start:]}
    joints = {"contact-joints", "kicker-joints"} if vitpose else {"contact-toes", "kicker-crops"}
    for name in joints | {"contact-to-camera", "follow-camera", "view-to-numbers", "kick3d-body",
                          "kick3d-motion-further", "kick3d-ball", "kick3d-combine"}:
        assert after[name] == {new_frame}, name
    # the page is told the same, each event after the contact it belongs to
    told = [(event["step"], event["frame"]) for event in run.events()
            if event.get("shot") == MOVED_SHOT and event["step"] in ("contact", "camera", "joints")]
    last_contact = max(place for place, (step, _) in enumerate(told) if step == "contact")
    assert told[last_contact] == ("contact", new_frame)
    assert sorted(told[last_contact + 1:]) == [("camera", new_frame), ("joints", new_frame)]
    for body in [event for event in run.events("body3d") if not event.get("provisional")]:
        assert [view["frame"] for view in body["views"] if view["shot"] == MOVED_SHOT] == [new_frame]
    assert json.loads((run.out / ("trace_%d.json" % MOVED_SHOT)).read_text())["centre"] == new_frame
    # the other views are not asked again
    others = [inputs["n"] for name, inputs in requests[start:] if name == "contact-to-camera"]
    assert others == [MOVED_SHOT]
    if settings.judge:
        names = [name for name, _ in requests]
        last_judging = len(names) - 1 - names[::-1].index("kick3d-contact-judge")
        assert last_judging < names.index("contact-to-camera")


@pytest.mark.parametrize("chain_class", CHAINS)
def test_a_moved_view_without_a_camera_is_used_no_more(tmp_path: Path, chain_class: type,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """The camera of the old frame does not stand in for it."""
    run = run_with_move(tmp_path / "run", chain_class, OFF, 142, monkeypatch, refused_frame=137)
    assert [event["accepted"] for event in run.events("camera") if event["shot"] == MOVED_SHOT] == [
        True, False]
    assert MOVED_SHOT not in run.workflows.views_of_body + run.workflows.views_of_motion
    assert MOVED_SHOT not in json.loads((run.out / "scene.json").read_text())["shots"]


@pytest.mark.parametrize("chain_class", CHAINS)
def test_a_view_the_judge_drops_leaves_nothing(tmp_path: Path, chain_class: type,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """Shot 2 is still a pass in the second try: no step after the contact ever hears of it."""
    monkeypatch.setattr(order, "FakeWorkflows", JudgedWorkflows)
    run = order.RunInBackground(tmp_path / "run",
                                functools.partial(chain_class, contact_settings=JUDGE_ALONE), [])
    run.job.result(order.LONGEST_WAIT)
    for name, inputs in run.workflows.inputs:
        if name in ("contact-to-camera", "follow-camera", "view-to-numbers"):
            assert JudgedWorkflows.shot_of(name, inputs) != 2
    assert 2 not in run.workflows.views_of_body + run.workflows.views_of_motion
    assert not [event for event in run.events("joints") if event["shot"] == 2]
    assert not (run.out / "trace_2.json").exists()


WITHOUT_OUTDATED = """
import json, sys
sys.path.insert(0, sys.argv[1])
from live_run import without_outdated
events = json.loads(sys.argv[2])
lines, kept = without_outdated(list(map(json.dumps, events)), events)
assert list(map(json.loads, lines)) == kept
print(json.dumps([[event["step"], event.get("frame")] for event in kept]))
"""


def what_counts(events: list[dict[str, Any]]) -> list[list[Any]]:
    """What the whole move reads of these events, in a program of its own."""
    done = subprocess.run([sys.executable, "-B", "-c", WITHOUT_OUTDATED,
                           str(ROOT / "pipeline/whole_move"), json.dumps(events)],
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def test_the_whole_move_reads_nothing_of_an_old_contact() -> None:
    """Camera and joints of that view, and the body of all; the other view stays."""
    first = [dict(step="contact", shot=0, frame=40), dict(step="camera", shot=0, frame=40),
             dict(step="contact", shot=1, frame=140), dict(step="camera", shot=1, frame=140),
             dict(step="joints", shot=1, frame=140), dict(step="body3d")]
    told_again = [dict(step="contact", shot=1, frame=140)]
    assert len(what_counts(first + told_again)) == 7  # the same frame: nothing has changed
    moved = [dict(step="contact", shot=1, frame=137), dict(step="camera", shot=1, frame=137)]
    assert what_counts(first + moved) == [["contact", 40], ["camera", 40], ["contact", 140],
                                          ["contact", 137], ["camera", 137]]
