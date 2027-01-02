"""The contact step with its two switches: what is asked, what the judge's answer does, and that
nothing changes without them. Every answer is made up here; nobody is asked."""
import argparse
import functools
import hashlib
import itertools
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import tests.test_workflow_order as order
from tests.test_workflow_order import (FakeWorkflows,
                                       our_own_model_draws)  # noqa: F401  (a fixture)
from tests.workflow_engine import ROOT, block_alone, load_definition, run_one_row, runner

sys.path.insert(0, str(ROOT / "pipeline/workflows_run"))
import contact_corrections  # noqa: E402
import contact_judge  # noqa: E402

BOX = [400, 480, 600, 520]  # top, left, bottom, right in thousandths
RIGHT = dict(event="scoring_contact", timing="on_time", number_at_contact=0, player="blue, 7", feedback="")
A_PASS = dict(event="assist", timing="cannot_tell", number_at_contact=None, player="blue, 10",
              feedback="The chosen frame shows a cross.")
GONE = dict(RIGHT, event="no_contact", feedback="")
CHAINS = [runner.KickChain, runner.EarlyKickChain, runner.PerShotKickChain]
BOTH = runner.ContactSettings(goal_words=True, judge=True)


def contact(frame: int | None, confidence: float = 0.9) -> dict[str, Any]:
    """An answer of the exact step."""
    return dict(frame=frame, confidence=confidence, kicker_box=BOX, why=None if frame else "none seen")


# ---- the sheet
def test_a_row_has_the_contact_in_the_middle_and_stays_in_its_shot() -> None:
    """0.2 s apart; no picture of the next shot."""
    row = contact_judge.plan_row(contact(110), [95, 125, "cut"], 25)
    assert row["frames"] == [95, 100, 105, 110, 115, 120, 125]
    row = contact_judge.plan_row(contact(110), [101, 119, "cut"], 25)
    assert row["frames"] == [None, None, 105, 110, 115, None, None]


@pytest.mark.parametrize("frame, shot_range, place", [
    (110, [0, 239, "cut"], 5), (0, [0, 239, "cut"], 0), (239, [0, 239, "cut"], 11), (103, [100, 107, "cut"], 5)])
def test_the_overview_shows_the_whole_shot_with_the_contact(frame: int, shot_range: list[Any],
                                                            place: int) -> None:
    """In the order of time and inside the shot, also in one of eight pictures."""
    overview = contact_judge.plan_row(contact(frame), shot_range, 25)["overview"]
    assert len(overview) == 12 and overview == sorted(overview) and overview[place] == frame
    assert shot_range[0] <= overview[0] and overview[-1] <= shot_range[1]


@pytest.mark.parametrize("box", [BOX, [0, 0, 900, 300], [900, 980, 1000, 1000]])
def test_what_is_shown_lies_in_the_frame(box: list[int]) -> None:
    """Also for a kicker at the edge, or a very large one. Width and height are the same part."""
    left, top, across, down = contact_judge.plan_row(dict(contact(110), kicker_box=box), [0, 200],
                                                     25)["window"]
    assert across == down and 0.35 <= across <= 0.8
    assert 0 <= left <= 1 - across and 0 <= top <= 1 - down


# ---- its answer
def test_an_answer_is_read_by_row_number() -> None:
    """Rows in another order, one missing, one with an event nobody knows."""
    said = [dict(A_PASS, row=3, number_at_contact=9), dict(RIGHT, row=1), dict(RIGHT, row=4, event="goal"), "?"]
    verdicts = contact_judge.read_verdicts(said, 4)
    assert [verdict["event"] for verdict in verdicts] == [
        "scoring_contact", "cannot_tell", "assist", "cannot_tell"]
    assert verdicts[2]["number_at_contact"] is None  # no picture has that number


@pytest.mark.parametrize("verdict, wrong", [
    (RIGHT, False), (dict(RIGHT, timing="late", number_at_contact=-2), False), (A_PASS, True),
    (GONE, True), (contact_judge.unknown_verdict(), False)])
def test_only_another_event_is_asked_for_again(verdict: dict[str, Any], wrong: bool) -> None:
    """The judge's word on the timing moves nothing, and a doubt keeps the contact."""
    assert contact_judge.is_wrong(verdict) is wrong


def test_the_feedback_is_a_sentence_even_without_one() -> None:
    """It goes behind a prompt."""
    assert contact_judge.feedback_sentence(A_PASS) == (
        "A first answer was judged wrong: The chosen frame shows a cross.")
    assert contact_judge.feedback_sentence(GONE).endswith("nobody touches the ball in the chosen frame")


# ---- what follows
def test_a_wrong_contact_is_replaced_or_dropped() -> None:
    """Right ones stay as they are."""
    first = {shot: contact(100 * shot + 40) for shot in (1, 2, 3, 4, 5)}
    second = {3: contact(345), 4: contact(445), 5: contact(None)}
    contacts, rows = contact_judge.decide(
        first, {1: RIGHT, 2: RIGHT, 3: A_PASS, 4: A_PASS, 5: GONE}, second, {3: RIGHT, 4: A_PASS})
    assert [contacts[shot]["frame"] for shot in first] == [140, 240, 345, None, None]
    assert contacts[1] is first[1]
    assert [row["outcome"] for row in rows] == ["kept", "kept", "fixed", "dropped", "dropped"]
    assert "asked again: assist" in contacts[4]["why"] and "none seen" in contacts[5]["why"]


def test_no_view_judged_wrong_is_kept_to_have_enough() -> None:
    """Two views of different events give a wrong body. A doubt keeps its view."""
    first = {1: contact(140), 2: contact(240), 3: contact(340)}
    contacts, rows = contact_judge.decide(
        first, {1: GONE, 2: A_PASS, 3: contact_judge.unknown_verdict()},
        {1: contact(145), 2: contact(None)}, {1: contact_judge.unknown_verdict()})
    assert [contacts[shot]["frame"] for shot in first] == [None, None, 340]
    assert contact_judge.why_too_few(contacts, rows).startswith(
        "the views do not show the same contact")


def test_few_views_without_a_drop_are_not_the_judges_doing() -> None:
    """Then the later steps say themselves why they refuse."""
    contacts, rows = contact_judge.decide({1: contact(140)}, {1: RIGHT}, {}, {})
    assert contact_judge.why_too_few(contacts, rows) is None


# ---- candidates
def test_near_frames_are_one_moment() -> None:
    """At 25 pictures a second, 0.6 s are 15."""
    assert contact_judge.different_moments([100, 110, 130, 84, 120], 25, 0.6) == [0, 2, 3]


def test_no_sheet_has_more_rows_than_the_judge_can_see() -> None:
    """The rows of a shot stay together, every shot is there once, and later sheets have right
    contacts beside the others."""
    sheets = contact_judge.plan_sheets(dict.fromkeys(range(13), 1), [])
    assert sorted(map(len, sheets)) == [6, 7] and sorted(sum(sheets, [])) == list(range(13))
    rows = {1: 2, 4: 3, 6: 3}
    sheets = contact_judge.plan_sheets(rows, [0, 2, 3, 5])
    for sheet in sheets:
        assert sum(rows.get(shot, 1) for shot in sheet) <= contact_judge.MOST_ROWS
        assert {0, 2, 3} <= set(sheet)
    assert sorted(shot for sheet in sheets for shot in sheet if shot in rows) == [1, 4, 6]


DOUBT = contact_judge.unknown_verdict()


@pytest.mark.parametrize("verdicts, chosen", [
    ([RIGHT, A_PASS], 0), ([A_PASS, RIGHT], 1), ([A_PASS, GONE, RIGHT], 2), ([A_PASS, GONE], None),
    ([DOUBT, A_PASS], 0), ([DOUBT, RIGHT], 1), ([A_PASS, DOUBT], None), ([RIGHT, RIGHT], 0),
    ([RIGHT], 0), ([A_PASS], None)])
def test_the_candidate_that_shows_the_scoring_contact_is_chosen(
        verdicts: list[dict[str, Any]], chosen: int | None) -> None:
    """In doubt the likeliest stays; where none is right there is a new search."""
    assert contact_judge.choose(verdicts) == chosen


# ---- the blocks
@pytest.mark.parametrize("answer, expected", [
    ('{"seen": "scoring_contact", "contact_tile": 2}', (20, "scoring_contact", None)),
    ('```json\n{"ball_in_net_tile": 3, "seen": "scoring_contact", "contact_tile": 2}\n```',
     (20, "scoring_contact", 30)),
    ('{"seen": "pass_or_cross_only", "contact_tile": null}', (None, "pass_or_cross_only", None)),
    ('{"seen": "uncertain", "contact_tile": 2}', (None, "uncertain", None)),
    ('{"seen": "scoring_contact", "contact_tile": 9}', (None, "scoring_contact", None)),
    ("no idea", (None, None, None))])
def test_the_rough_answer_may_be_none(answer: str, expected: tuple[Any, ...]) -> None:
    """With the keys of both prompts."""
    row = run_one_row(block_alone("kick3d-contact-goal", "coarse", {"frames": "list_of_values",
                                                                 "tile_answer": "string"}),
                      tile_answer=[answer], frames=[[10, 20, 30]])
    assert (row["frame"], row["seen"], row["ball_in_net"]) == expected


@pytest.mark.parametrize("answer, candidates", [
    ('{"candidates": [{"contact_tile": 3, "shows": "shot at goal"}, {"contact_tile": 1, "shows": "pass"}]}',
     [(30, "shot at goal"), (10, "pass")]),
    ('{"candidates": [{"contact_tile": 9, "shows": "x"}, "?", {"contact_tile": 2}]}', [(20, None)]),
    ('{"candidates": []}', []), ('{"seen": "scoring_contact", "contact_tile": 2}', [(20, None)])])
def test_the_rough_answer_may_name_several(answer: str, candidates: list[Any]) -> None:
    """The first is the rough frame. A prompt that asks for one tile gives one."""
    row = run_one_row(block_alone("kick3d-contact-goal", "coarse", {"frames": "list_of_values",
                                                                 "tile_answer": "string"}),
                      tile_answer=[answer], frames=[[10, 20, 30]])
    assert [(one["frame"], one["shows"]) for one in row["candidates"]] == candidates
    assert row["frame"] == (candidates[0][0] if candidates else None)


@pytest.mark.parametrize("answer, rows, same", [
    ('{"rows": [{"row": 1}], "same_contact_in_all_rows": null}', [{"row": 1}], None),
    ('{"rows": [], "same_contact_in_all_rows": false}', [], False), ("sorry", [], None)])
def test_the_judges_rows_are_taken_out(answer: str, rows: list[Any], same: bool | None) -> None:
    """Whatever it wrote."""
    row = run_one_row(block_alone("kick3d-contact-judge", "read", {"answer": "string"}), answer=[answer])
    assert (row["rows"], row["same_contact_in_all_rows"]) == (rows, same)


def test_the_exact_step_has_the_words_of_the_rough_prompt() -> None:
    """One definition of the contact, in two places."""
    [prompt] = [wanted["default_value"] for wanted in load_definition("kick3d-contact-goal")["inputs"]
                if wanted["name"] == "prompt"]
    words = runner.WORDS_ABOUT_THE_SCORING_CONTACT.removeprefix("The main kick is ")
    for sentence in words.split(". "):
        assert sentence.removeprefix("the scoring contact: ").rstrip(".") in prompt.replace("\n", " ")


# ---- the chain
class JudgedWorkflows(FakeWorkflows):
    """Shot 1 and 2 are passes at first. Asked again, 1 is right and 2 is still a pass."""

    judge_fails = False
    candidates_of_shot: dict[int, list[int]] = {}  # frames after the usual rough one

    def __init__(self, hold: Any) -> None:
        super().__init__(hold)
        self.definitions = {name: load_definition(name)
                            for name in ("kick3d-contact-goal", "kick3d-contact-judge")}
        self.inputs: list[tuple[str, dict[str, Any]]] = []
        self.judged_frames: list[int] = []

    def ask(self, name: str, inputs: dict[str, Any], asked_definitions: list[str]) -> Any:
        self.inputs.append((name, inputs))
        return super().ask(name, inputs, asked_definitions)

    def given(self, name: str) -> list[dict[str, Any]]:
        """The inputs of every request to this definition."""
        return [inputs for asked, inputs in self.inputs if asked == name]

    @staticmethod
    def shot_of(name: str, inputs: dict[str, Any]) -> int | None:
        return FakeWorkflows.shot_of(
            "kick3d-contact" if name == "kick3d-contact-goal" else name, inputs)

    def answer_kick3d_contact_goal(self, shot: int, inputs: Any) -> Any:
        if shot == order.SHOT_WITHOUT_TILE:
            return dict(frame=None, seen="pass_or_cross_only", ball_in_net=None, candidates=[])
        named = [dict(frame=100 * shot + 40 + later, shows="a kick")
                 for later in self.candidates_of_shot.get(shot, [0])]
        return dict(frame=named[0]["frame"], seen="scoring_contact", ball_in_net=None,
                    candidates=named)

    def answer_kick3d_contact_exact(self, shot: int, inputs: Any) -> Any:
        answer = super().answer_kick3d_contact_exact(shot, inputs)
        if answer["frame"] and "A first answer was judged wrong: " in inputs["words"]:
            answer["frame"] += 9
        return answer

    def answer_judge_sheet(self, _: Any, inputs: Any) -> Any:
        self.judged_frames = [row["frames"][3] for row in inputs["rows"]]
        return dict(sheet=dict(type="base64", value=order.A_PICTURE))

    def answer_kick3d_contact_judge(self, *_: Any) -> Any:
        if self.judge_fails:
            raise RuntimeError("no answer")
        rows = [dict(A_PASS if frame in (142, 242, 251) else RIGHT, row=number)
                for number, frame in enumerate(self.judged_frames, start=1)]
        return dict(rows=rows, same_contact_in_all_rows=False)


def run_chain(folder: Path, chain_class: type, settings: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A whole run with these settings."""
    monkeypatch.setattr(order, "FakeWorkflows", JudgedWorkflows)
    run = order.RunInBackground(folder, functools.partial(chain_class, contact_settings=settings), [])
    run.job.result(order.LONGEST_WAIT)
    return run


# sha256 of the definitions that are sent with these requests, as they were before the switches
AS_BEFORE = {
    "kick3d-contact": "7a3e034b2669f342874a8e463bbbf9c27b2aae95ac7bd19dcb0e9830bc51b404",
    "kick3d-contact-exact": "1308764220ab474472959fdfd11e7b7cc1919f0e2cc57e07da84594d4ccf1759"}


@pytest.mark.parametrize("chain_class", CHAINS)
def test_without_the_switches_the_requests_are_what_they_were(
        tmp_path: Path, chain_class: type, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same definitions, byte for byte, with the same inputs, and no others."""
    run = run_chain(tmp_path / "run", chain_class, runner.ContactSettings(), monkeypatch)
    for name, before in AS_BEFORE.items():
        file = ROOT / "pipeline" / runner.STEPS[name][1]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == before
    for inputs in run.workflows.given("kick3d-contact"):
        assert inputs == dict(sheet=[dict(type="base64", value=order.A_PICTURE)],
                              frames=[[inputs["frames"][0][0]]])
    words = "words" if chain_class is runner.KickChain else ""
    for inputs in run.workflows.given("kick3d-contact-exact"):
        assert inputs == dict(frames=[], numbers=inputs["numbers"], words=words)
    asked = {name for name, _ in run.workflows.asked}
    assert not asked & {"kick3d-contact-goal", "judge-sheet", "kick3d-contact-judge"}
    assert not run.events("contact_judged") and not (run.out / runner.CORRECTIONS_FILE).exists()


def test_the_switches_are_off_by_default() -> None:
    """Nothing in the environment turns them on here."""
    assert runner.CONTACT_SETTINGS == (False, False, None, None)


@pytest.mark.parametrize("chain_class", CHAINS)
def test_a_shot_may_have_no_scoring_contact(tmp_path: Path, chain_class: type,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """Then it gets no camera, and the events say why. The others are told which contact is meant."""
    run = run_chain(tmp_path / "run", chain_class, runner.ContactSettings(goal_words=True), monkeypatch)
    [event] = [event for event in run.events("contact") if event["shot"] == order.SHOT_WITHOUT_TILE]
    assert event["frame"] is None
    assert event["why"] == "no scoring contact in this shot: only a pass or a cross is seen"
    assert {inputs["words"] for inputs in run.workflows.given("kick3d-contact-exact")} == {
        runner.WORDS_ABOUT_THE_SCORING_CONTACT}
    assert not run.workflows.given("kick3d-contact") and not run.events("contact_judged")


@pytest.mark.parametrize("chain_class", CHAINS)
def test_the_judge_has_the_wrong_ones_asked_again(tmp_path: Path, chain_class: type,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """One is fixed, one is dropped, before any camera is looked for."""
    run = run_chain(tmp_path / "run", chain_class, BOTH, monkeypatch)
    last = {event["shot"]: event["frame"] for event in run.events("contact")}
    assert {shot: last[shot] for shot in order.PICKED_SHOTS} == {0: 42, 1: 151, 2: None, 3: None,
                                                                 4: None, 5: 542}
    order_of_calls = [name for name, _ in run.workflows.asked]
    last_judging = max(place for place, name in enumerate(order_of_calls)
                       if name == "kick3d-contact-judge")
    assert order_of_calls.count("kick3d-contact-judge") == 2
    assert order_of_calls.index("contact-to-camera") > last_judging
    assert sorted(inputs["frame"] for inputs in run.workflows.given("contact-to-camera")) == [42, 151, 542]
    again = [inputs for inputs in run.workflows.given("kick3d-contact-goal")
             if inputs["prompt"].endswith("A first answer was judged wrong: The chosen frame shows a cross.")]
    assert sorted(inputs["frames"][0][0] // 100 for inputs in again) == [1, 2]
    stored = json.loads((run.out / runner.CORRECTIONS_FILE).read_text())
    assert {row["shot"]: row["outcome"] for row in stored["shots"]} == {
        0: "kept", 1: "fixed", 2: "dropped", 5: "kept"}
    assert [row["shot"] for row in stored["without_contact"]] == [3, 4]
    assert len(run.events("contact_judged")) == 4
    assert run.events("body3d")[-1]["verdict"] == "good"


class CandidateWorkflows(JudgedWorkflows):
    """Of shot 0 the first of two candidates is right, of shot 1 the second, of shot 2 neither but a
    new search; shot 5 has one."""

    candidates_of_shot = {0: [0, 20], 1: [0, 5, 20], 2: [0, 20]}

    def answer_contact_frames(self, shot: int, inputs: Any) -> Any:
        return dict(pictures=[], numbers=[inputs["coarse"]])

    def answer_kick3d_contact_exact(self, shot: int, inputs: Any) -> Any:
        answer = super().answer_kick3d_contact_exact(shot, inputs)
        if answer["frame"]:
            answer["frame"] += inputs["numbers"][0] - (100 * shot + 40)
        return answer

    def answer_kick3d_contact_judge(self, *_: Any) -> Any:
        rows = [dict(RIGHT if frame in (42, 162, 251, 542) else A_PASS, row=number)
                for number, frame in enumerate(self.judged_frames, start=1)]
        return dict(rows=rows, same_contact_in_all_rows=False)


WHAT_IS_OPENED = """
import json, sys
opened = []
sys.addaudithook(lambda event, given: opened.append(str(given[0])) if event == "open" else None)
sys.path.insert(0, sys.argv[1])
import run
print(json.dumps([[path for path in opened if path.endswith(".txt")],
                  [name for name in sys.modules if name.startswith("contact_")]]))
"""


def test_a_default_run_needs_no_new_file() -> None:
    """Neither the question for candidates, which may be missing, nor the code of the switches."""
    environment = {name: value for name, value in os.environ.items() if not name.startswith("KICK3D_")}
    done = subprocess.run([sys.executable, "-B", "-c", WHAT_IS_OPENED,
                           str(ROOT / "pipeline/workflows_run")],
                          capture_output=True, text=True, check=True, env=environment)
    assert json.loads(done.stdout.splitlines()[-1]) == [[], []]


class Stop(Exception):
    """Ends `main` where the test has seen enough."""


@pytest.mark.parametrize("judge, times_read", [(True, 1), (False, 0)])
def test_the_question_for_candidates_is_read_before_a_run_starts(
        tmp_path: Path, judge: bool, times_read: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run may not open files beside its own once it has started."""
    def stop(_: Path) -> None:
        raise Stop

    runner.question_for_candidates.cache_clear()
    monkeypatch.setattr(runner, "CONTACT_SETTINGS", runner.ContactSettings(judge=judge))
    monkeypatch.setattr(runner, "read_arguments",
                        lambda: argparse.Namespace(wait=False, out=tmp_path / "run"))
    monkeypatch.setattr(runner, "forbid_stored_runs", stop)
    with pytest.raises(Stop):
        runner.main()
    assert runner.question_for_candidates.cache_info().misses == times_read
    assert '"candidates"' in runner.question_for_candidates()


# ---- requests that fail
def fail_sometimes(name: str, which: list[int], monkeypatch: pytest.MonkeyPatch,
                   is_meant: Any = lambda inputs: True) -> None:
    """The requests of these numbers, counted from 0, to a definition fail."""
    answer, numbers = getattr(JudgedWorkflows, name), itertools.count()

    def answer_or_fail(self: Any, shot: Any, inputs: Any) -> Any:
        if is_meant(inputs) and next(numbers) in which:
            raise RuntimeError("the connection was lost")
        return answer(self, shot, inputs)

    monkeypatch.setattr(JudgedWorkflows, name, answer_or_fail)


def judged_outcomes(run: Any) -> dict[int, tuple[str, int | None]]:
    """{shot: (what came of it, the frame that counts)} of the corrections file."""
    stored = json.loads((run.out / runner.CORRECTIONS_FILE).read_text())
    return {row["shot"]: (row["outcome"], row["kept_frame"]) for row in stored["shots"]}


AS_USUAL = {0: ("kept", 42), 1: ("fixed", 151), 2: ("dropped", None), 5: ("kept", 542)}
KEPT = {**AS_USUAL, 1: ("request_failed", 142), 2: ("request_failed", 242)}


@pytest.mark.parametrize("failing, outcomes", [([1], AS_USUAL), ([1, 2], KEPT), ([0], AS_USUAL)])
@pytest.mark.parametrize("chain_class", CHAINS)
def test_a_failed_judging_drops_no_view(tmp_path: Path, chain_class: type, failing: list[int],
                                        outcomes: dict[int, Any],
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """Request 0 is the first judging, 1 the second. One failure is made good by asking again; two
    leave the contact as it was first found, and the file says so."""
    fail_sometimes("answer_kick3d_contact_judge", failing, monkeypatch)
    run = run_chain(tmp_path / "run", chain_class, BOTH, monkeypatch)
    assert judged_outcomes(run) == outcomes
    last = {event["shot"]: event["frame"] for event in run.events("contact")}
    assert {shot: last[shot] for shot in outcomes} == {
        shot: frame for shot, (_, frame) in outcomes.items()}
    for event in run.events("contact_judged"):
        assert ("failed" in (event["reason"] or "")) == (event["outcome"] == "request_failed")
    contact_corrections.table(contact_corrections.read_runs([tmp_path]))


@pytest.mark.parametrize("failing, outcome", [([0], ("fixed", 151)),
                                              ([0, 1], ("request_failed", 142))])
def test_a_failed_second_search_drops_no_view(tmp_path: Path, failing: list[int], outcome: Any,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """That of shot 1. Shot 2 was looked for again and is still wrong: it is dropped."""
    fail_sometimes("answer_kick3d_contact_goal", failing, monkeypatch, lambda inputs: (
        "judged wrong" in inputs["prompt"] and inputs["frames"][0][0] // 100 == 1))
    run = run_chain(tmp_path / "run", runner.KickChain, BOTH, monkeypatch)
    assert judged_outcomes(run) == {**AS_USUAL, 1: outcome}


def test_candidates_that_nobody_saw_are_not_called_wrong() -> None:
    """The first is wrong, and the request about the other failed. A right new one still counts."""
    candidates = {1: [contact(140), contact(160)]}
    verdicts = {1: [A_PASS, contact_judge.failed_request()]}
    contacts, [row] = contact_judge.decide_between(candidates, verdicts, {1: contact(None)}, {})
    assert contacts[1]["frame"] == 140
    assert (row["outcome"], row["chosen_candidate"]) == ("request_failed", 1)
    contacts, [row] = contact_judge.decide_between(candidates, verdicts, {1: contact(145)}, {1: RIGHT})
    assert (contacts[1]["frame"], row["outcome"]) == (145, "fixed")


# ---- more than one sheet
@pytest.mark.parametrize("wrong, shown, same", [
    ((), [[42, 242], [42, 142, 242], [42, 242, 542]], True),
    ((42,), [[42, 242], [142, 242, 542]], True),
    ((42, 242), [[42, 242], [142, 542]], None)])
def test_every_sheet_has_contacts_of_the_first(tmp_path: Path, wrong: tuple[int, ...],
                                               shown: list[list[int]], same: bool | None,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """Those it was sure of. Without one the sheets are not tied together, and nobody knows whether
    all show the same contact."""
    sheet_frames = threading.local()  # two sheets may be drawn at once

    def draw(self: Any, _: Any, inputs: Any) -> Any:
        sheet_frames.now = [row["frames"][3] for row in inputs["rows"]]
        return dict(sheet=dict(type="base64", value=order.A_PICTURE))

    def judge(self: Any, *_: Any) -> Any:
        rows = [dict(A_PASS if frame in wrong else RIGHT, row=number)
                for number, frame in enumerate(sheet_frames.now, start=1)]
        return dict(rows=rows, same_contact_in_all_rows=True)

    monkeypatch.setattr(contact_judge, "MOST_ROWS", 3)
    monkeypatch.setattr(contact_judge, "ROWS_BESIDE", 2)
    monkeypatch.setattr(JudgedWorkflows, "answer_judge_sheet", draw)
    monkeypatch.setattr(JudgedWorkflows, "answer_kick3d_contact_judge", judge)
    run = run_chain(tmp_path / "run", runner.KickChain, BOTH, monkeypatch)
    sheets = [[row["frames"][3] for row in inputs["rows"]]
              for inputs in run.workflows.given("judge-sheet")]
    assert sheets[0] == shown[0] and sorted(sheets[1:len(shown)]) == shown[1:]
    stored = json.loads((run.out / runner.CORRECTIONS_FILE).read_text())
    assert stored["same_contact_in_all_rows"] is same


def test_the_contacts_on_time_are_the_surest() -> None:
    """A doubtful or wrong one is never compared with."""
    late = dict(RIGHT, timing="late")
    assert contact_judge.surest({1: [late], 2: [A_PASS, RIGHT], 3: [RIGHT], 4: [RIGHT], 5: [DOUBT]}
                                ) == {2: 1, 3: 0}
    assert contact_judge.surest({1: [late], 2: [A_PASS]}) == {1: 0}


# ---- a late shot
@pytest.mark.parametrize("chain_class", CHAINS)
def test_the_judge_does_not_wait_for_ever(tmp_path: Path, chain_class: type,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """The others go on without the late one, which is judged beside them once it comes."""
    monkeypatch.setattr(runner, "SECONDS_AFTER_THE_OTHERS", 0.5)
    monkeypatch.setattr(order, "FakeWorkflows", JudgedWorkflows)
    late = ("kick3d-contact-exact", 5)
    run = order.RunInBackground(tmp_path / "run",
                                functools.partial(chain_class, contact_settings=BOTH), [late])
    run.wait_until(lambda: {0, 1} <= {event["shot"] for event in run.events("camera")
                                      if event["accepted"]})
    run.release[late].set()
    run.job.result(order.LONGEST_WAIT)
    assert judged_outcomes(run) == AS_USUAL
    sheets = [[row["frames"][3] for row in inputs["rows"]]
              for inputs in run.workflows.given("judge-sheet")]
    assert sheets == [[42, 142, 242], [42, 151, 251], [42, 151, 542]]
    assert {event["shot"]: event["judged_in_pass"] for event in run.events("contact_judged")} == {
        0: 1, 1: 1, 2: 1, 5: 2}
    assert run.chain.used_shots() == [0, 1]  # no camera is found for 5


@pytest.mark.parametrize("most_rows, sheets", [
    (16, [[42, 62, 142, 162, 242, 262, 542], [42, 162, 251, 542]]),
    (6, [[42, 142, 242, 542], [42, 162, 262, 542], [42, 162, 251, 542]])])
@pytest.mark.parametrize("chain_class", CHAINS)
def test_the_judge_chooses_among_the_candidates_of_a_shot(
        tmp_path: Path, chain_class: type, most_rows: int, sheets: list[list[int]],
        monkeypatch: pytest.MonkeyPatch) -> None:
    """On one sheet if they fit, else the others only of a shot whose first is wrong. A new search is
    made only where none is right."""
    monkeypatch.setattr(contact_judge, "MOST_ROWS", most_rows)
    monkeypatch.setattr(order, "FakeWorkflows", CandidateWorkflows)
    run = order.RunInBackground(tmp_path / "run", functools.partial(
        chain_class, contact_settings=runner.ContactSettings(judge=True)), [])
    run.job.result(order.LONGEST_WAIT)
    shown = [[row["frames"][3] for row in inputs["rows"]]
             for inputs in run.workflows.given("judge-sheet")]
    assert shown == sheets
    last = {event["shot"]: (event["frame"], event["coarse"]) for event in run.events("contact")}
    assert {shot: last[shot] for shot in (0, 1, 2, 5)} == {
        0: (42, 40), 1: (162, 160), 2: (251, 240), 5: (542, 540)}
    searches = [inputs["prompt"] for inputs in run.workflows.given("kick3d-contact-goal")]
    assert len([prompt for prompt in searches if "judged wrong" in prompt]) == 1
    assert not run.workflows.given("kick3d-contact")
    stored = json.loads((run.out / runner.CORRECTIONS_FILE).read_text())["shots"]
    assert [(row["shot"], row["outcome"], row["chosen_candidate"], len(row["candidates"]))
            for row in stored] == [(0, "kept", 1, 2), (1, "another_candidate", 2, 2),
                                   (2, "fixed", None, 2), (5, "kept", 1, 1)]
    assert stored[1]["candidates"][1] == dict(frame=162, coarse=160, shows="a kick",
                                              event="scoring_contact")
    cameras = {event["shot"]: event["frame"] for event in run.events("camera")}
    assert (cameras[0], cameras[1], cameras[2]) == (42, 162, 251)


@pytest.mark.parametrize("chain_class", CHAINS)
def test_with_too_few_views_left_every_later_step_says_why(
        tmp_path: Path, chain_class: type, monkeypatch: pytest.MonkeyPatch) -> None:
    """And nobody is asked for a body of views that were judged wrong."""
    def all_wrong(self: Any, *_: Any) -> Any:
        rows = [dict(A_PASS, row=number) for number in range(1, len(self.judged_frames) + 1)]
        return dict(rows=rows, same_contact_in_all_rows=False)

    monkeypatch.setattr(JudgedWorkflows, "answer_kick3d_contact_judge", all_wrong)
    run = run_chain(tmp_path / "run", chain_class, BOTH, monkeypatch)
    assert all(event["frame"] is None for event in run.events("contact")[-4:])
    for step in ("body3d", "body3d_seq", "ball"):
        event = run.events(step)[-1]
        assert event["verdict"] == "refused"
        assert event["why"] == [contact_judge.TOO_FEW_VIEWS]
    assert not {"contact-to-camera", "kick3d-body", "kick3d-motion-further"} & {
        name for name, _ in run.workflows.asked}
    stored = json.loads((run.out / runner.CORRECTIONS_FILE).read_text())
    assert stored["why_no_3d"] == contact_judge.TOO_FEW_VIEWS


@pytest.mark.parametrize("chain_class", CHAINS)
def test_without_an_answer_of_the_judge_the_contacts_stay(
        tmp_path: Path, chain_class: type, monkeypatch: pytest.MonkeyPatch) -> None:
    """The run goes on as without it, and the file says that nobody judged them."""
    monkeypatch.setattr(JudgedWorkflows, "judge_fails", True)
    run = run_chain(tmp_path / "run", chain_class, BOTH, monkeypatch)
    last = {event["shot"]: event["frame"] for event in run.events("contact")}
    assert (last[0], last[1], last[2]) == (42, 142, 242)
    assert {outcome for outcome, _ in judged_outcomes(run).values()} == {"request_failed"}


def test_the_step_by_itself_gives_what_the_chain_finds(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """`find_contacts`, as the eval calls it."""
    (tmp_path / "out").mkdir()
    workflows = JudgedWorkflows({})
    workflows.events = runner.Events(tmp_path / "out")
    shots = [[100 * shot, 100 * shot + 99, "cut"] for shot in range(6)]
    found = runner.find_contacts(Path("video"), shots, 25, tmp_path / "out", BOTH,
                                 workflows=workflows)
    assert {shot: row["frame"] for shot, row in found.contacts.items()} == {
        0: 42, 1: 151, 2: None, 3: None, 4: None, 5: 542}
    assert [row["outcome"] for row in found.corrections] == ["kept", "fixed", "dropped", "kept"]
    # the table over runs reads what was written
    runs = contact_corrections.read_runs([tmp_path])
    text = contact_corrections.table(runs)
    assert "1 runs, 4 contacts judged, 2 called wrong" in text
    assert "fixed | assist | video shot 1 | 142 -> 151 | A first answer was judged wrong" in text
