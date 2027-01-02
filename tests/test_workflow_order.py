"""The order in which run.py starts the steps. Every answer is made up here; nobody is asked."""
import base64
import contextlib
import io
import itertools
import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.workflow_engine import block_alone, engine, run_one_row, runner

PICKED_SHOTS = {0, 1, 2, 3, 4, 5}       # of eight. 6 and 7 are not picked
SHOT_WITHOUT_TILE = 3                   # the rough contact names no tile
SHOT_WITHOUT_CONTACT = 4                # the exact contact finds none
SHOT_WITHOUT_CAMERA = 5
SHOTS_WITH_VIEW = [0, 1, 2]
SHOT_COUNT = 8
LONGEST_WAIT = 20                       # seconds, for an answer that is held back
A_PICTURE = base64.b64encode(b"a picture").decode()
A_GOOD_MOTION = dict(verdict="good", views=[], times=[0], joints=[[[0, 0, 0]]])
A_GOOD_BODY = dict(verdict="good", joints=[[0, 0, 0]], doubtful=[], checks={})


@pytest.fixture(autouse=True)
def our_own_model_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests follow the hosted pose model, which has more steps, unless they say otherwise."""
    monkeypatch.setattr(runner, "VITPOSE_DRAWS", False)


class FakeWorkflows:
    """Answers as the definitions do, always the same. `hold` keeps an answer back until its Event.

    hold: {(definition, shot or None): Event}. asked: (definition, shot) in the order asked.
    """

    def __init__(self, hold: dict[tuple[str, int | None], threading.Event]) -> None:
        self.thread_pool = ThreadPoolExecutor(64)
        self.hold = hold
        self.hosted_slots = self.camera_slots = self.remembered = None      # not used here
        self.is_out_of_credits, self.why_refused = False, None
        self.asked: list[tuple[str, int | None]] = []
        self.body = A_GOOD_BODY
        self.views_of_body: list[int] = []
        self.views_of_motion: list[int] = []

    def as_picture_input(self, jpeg_text: str) -> dict[str, str]:
        """A picture as it is."""
        return dict(type="base64", value=jpeg_text)

    def ask(self, name: str, inputs: dict[str, Any], asked_definitions: list[str]) -> Any:
        """The made-up answer."""
        shot = self.shot_of(name, inputs)
        self.asked.append((name, shot))
        if (name, shot) in self.hold:
            assert self.hold[name, shot].wait(LONGEST_WAIT), "%s of %s never came" % (name, shot)
        asked_definitions.append(name)
        return getattr(self, "answer_" + name.replace("-", "_"))(shot, inputs)

    def ask_contact_picture(self, video: str, frame: int,
                            asked_definitions: list[str]) -> dict[str, str]:
        """A picture."""
        self.asked.append(("contact picture", frame // 100))
        return dict(value=A_PICTURE)

    def ask_in_batches(self, name: str, rows: list[Any], fields: dict[str, str],
                       asked_definitions: list[str]) -> list[Any]:
        """One answer a row."""
        return [dict(people=[]) for _ in rows]

    @staticmethod
    def shot_of(name: str, inputs: dict[str, Any]) -> int | None:
        """The shot a request is about: shot N holds the frames from 100 N on."""
        if "view" in inputs:
            return inputs["view"]["shot"]
        if name == "kick3d-pick" and len(inputs["shots"]) == 1:
            return inputs["shots"][0]["n"]
        if name == "kick3d-contact":
            return inputs["frames"][0][0] // 100
        if name == "kick3d-contact-exact":
            return inputs["numbers"][0] // 100
        if name == "contact-frames":
            return inputs["shot"][0] // 100
        if name == "kick3d-picture":
            return round(inputs["kicker_box"][0][1] / 1.08)         # see box_in_pixels
        return inputs.get("n")

    def answer_video_to_shots(self, *_: Any) -> Any:
        shots = [[100 * shot, 100 * shot + 99, "cut"] for shot in range(SHOT_COUNT)]
        return dict(shots=shots, fps=25, frames=100 * SHOT_COUNT)

    def answer_sheet_frames(self, shot: int, _: Any) -> Any:
        return dict(pictures=[], row=dict(shot=shot, frames=[100 * shot + 40]))

    def answer_kick3d_sheets(self, _: Any, inputs: Any) -> Any:
        return dict(sheet=A_PICTURE, coarse=A_PICTURE, shot=dict(n=inputs["row"]["shot"]))

    def answer_kick3d_pick(self, _: Any, inputs: Any) -> Any:
        return dict(picks=[dict(shot=shot["n"], picked=shot["n"] in PICKED_SHOTS, why="",
                                kind="live", description="words") for shot in inputs["shots"]])

    def answer_kick3d_contact(self, shot: int, _: Any) -> Any:
        return dict(frame=None if shot == SHOT_WITHOUT_TILE else 100 * shot + 40)

    def answer_contact_frames(self, shot: int, _: Any) -> Any:
        return dict(pictures=[], numbers=[100 * shot])

    def answer_kick3d_contact_exact(self, shot: int, _: Any) -> Any:
        if shot == SHOT_WITHOUT_CONTACT:
            return dict(frame=None, confidence=0, kicker_box=None, why="no contact seen")
        box = [shot, 0, 1, 1]
        return dict(frame=100 * shot + 42, confidence=1, kicker_box=box, why=None,
                    boxes_seen=dict(six_frames=[], contact_frame=[100 * shot + 42, box]))

    def answer_contact_to_camera(self, shot: int, inputs: Any) -> Any:
        accepted = shot != SHOT_WITHOUT_CAMERA
        view = dict(shot=shot, contact=inputs["frame"], score=1,
                    camera=dict(position=[10 * shot, 0, 5]),
                    box=runner.box_in_pixels([shot, 0, 1, 1]))
        return dict(jpeg=dict(value=A_PICTURE), view=view if accepted else {},
                    found=dict(frame=inputs["frame"], accepted=accepted))

    def answer_kick3d_picture(self, *_: Any) -> Any:
        return dict(people=[dict(xy=[], conf=[])], ball=None)

    def answer_contact_toes(self, _: Any, inputs: Any) -> Any:
        return dict(people=inputs["people"], note="")

    def answer_contact_joints(self, *_: Any) -> Any:
        return dict(people=[dict(xy=[], conf=[])])

    def answer_kicker_joints(self, *_: Any) -> Any:
        return dict(looks=[dict(offset=0, corner=[0, 0], expected=[], people=[])])

    def answer_follow_camera(self, *_: Any) -> Any:
        return dict(failed="", rings=[[0]])

    def answer_kicker_crops(self, *_: Any) -> Any:
        return dict(rows=[dict(offset=0, corner=[0, 0], expected=[])])

    def answer_view_to_numbers(self, shot: int, inputs: Any) -> Any:
        return dict(numbers=dict(shot=shot, looks=len(inputs["seen"])), toe_note="")

    def answer_kick3d_body(self, _: Any, inputs: Any) -> Any:
        assert all(view["people"] for view in inputs["views"])
        self.views_of_body = [view["shot"] for view in inputs["views"]]
        return dict(body=dict(self.body, n_views=len(self.views_of_body),
                              views=[dict(shot=shot, used=True) for shot in self.views_of_body]))

    def answer_kick3d_motion_further(self, _: Any, inputs: Any) -> Any:
        """The first time it asks for shot 0 further out, as for a slow replay."""
        self.views_of_motion = [view["shot"] for view in inputs["views"]]
        looks_of_shot_0 = inputs["views"][0]["looks"]
        return dict(motion=A_GOOD_MOTION, body={}, ball_looks=[],
                    further={"0": [-9, 9]} if looks_of_shot_0 == 1 else {})

    def answer_kick3d_ball(self, *_: Any) -> Any:
        return dict(ball=dict(verdict="good"), streak_looks=[], flight=None)

    def answer_kick3d_combine(self, _: Any, inputs: Any) -> Any:
        return dict(scene=dict(shots=[view["shot"] for view in inputs["views"]]))


class RunInBackground:
    """A chain at work in a thread of its own, with the answers in `held` kept back."""

    def __init__(self, folder: Path, chain_class: type, held: list[tuple[str, int | None]],
                 cutoff_seconds: float | None = None) -> None:
        self.out = folder
        (folder / "sheets").mkdir(parents=True)
        self.release = {key: threading.Event() for key in held}
        self.workflows = FakeWorkflows(self.release)
        self.chain = chain_class(Path("video"), folder, "local", self.workflows,
                                 runner.Events(folder), cutoff_seconds)
        self.job = ThreadPoolExecutor(1).submit(self.chain.run)

    def wait_until_asked(self, name: str, shot: int | None) -> None:
        """Waits until this definition was asked about this shot."""
        self.wait_until(lambda: (name, shot) in self.workflows.asked)

    @staticmethod
    def wait_until(is_so: Any) -> None:
        """Waits, but not for ever."""
        give_up_at = time.time() + LONGEST_WAIT
        while not is_so():
            assert time.time() < give_up_at
            time.sleep(0.01)

    def events(self, step: str | None = None) -> list[dict[str, Any]]:
        """The events so far, of one step or all."""
        lines = (self.out / "events.jsonl").read_text().splitlines()
        return [event for event in map(json.loads, lines) if step in (None, event["step"])]


THE_PICK = ("kick3d-pick", None)


def without_times(event: dict[str, Any]) -> dict[str, Any]:
    """An event without what may differ between two orders."""
    return {key: value for key, value in event.items() if key not in ("t", "seconds", "provisional")}


@pytest.mark.parametrize("last_answer", [None, ("kick3d-contact-exact", 6),
                                         ("contact-to-camera", 7), ("kick3d-contact-exact", 0),
                                         THE_PICK])
def test_both_orders_use_the_same_shots(tmp_path: Path, last_answer: Any) -> None:
    """The same answers give the same views, scene and events of the picked shots, whichever answer
    comes last. Only the early bodies are extra."""
    normal = RunInBackground(tmp_path / "normal", runner.KickChain, [])
    normal.job.result(LONGEST_WAIT)
    # the pick is held back too, or a shot that it drops may never get as far as `last_answer`
    early = RunInBackground(tmp_path / "early", runner.EarlyKickChain,
                            [THE_PICK, last_answer] if last_answer else [])
    if last_answer:
        early.wait_until_asked(*last_answer)
        early.release[THE_PICK].set()
        time.sleep(0.2)
        early.release[last_answer].set()
    early.job.result(LONGEST_WAIT)
    for run in (normal, early):
        assert run.chain.used_shots() == SHOTS_WITH_VIEW
        assert run.workflows.views_of_body == run.workflows.views_of_motion == SHOTS_WITH_VIEW
        assert json.loads((run.out / "scene.json").read_text()) == dict(shots=SHOTS_WITH_VIEW)
    about_picked = [
        sorted((json.dumps(without_times(event), sort_keys=True) for event in run.events()
                if event.get("shot", 0) in PICKED_SHOTS and "from_shots" not in event))
        for run in (normal, early)
    ]
    assert about_picked[0] == about_picked[1]
    assert not any("provisional" in event for event in normal.events())


def test_early_work_does_not_wait_for_the_pick(tmp_path: Path) -> None:
    """Contact, camera, joints and numbers of every shot come before the pick; the body does not.
    What was written before the pick is provisional, and nothing follows about a shot not picked."""
    run = RunInBackground(tmp_path / "run", runner.EarlyKickChain, [THE_PICK])
    for shot in (0, 1, 2, 6, 7):
        run.wait_until_asked("view-to-numbers", shot)
    run.wait_until(lambda: len(run.events("joints")) == 5)
    before = run.events()[1:]           # all but the cuts
    assert before and all(event["provisional"] is True for event in before)
    assert ("kick3d-body", None) not in run.workflows.asked
    run.release[THE_PICK].set()
    run.job.result(LONGEST_WAIT)
    after = run.events()[1 + len(before):]
    assert {event["shot"] for event in after if event["step"] == "pick"} == set(range(SHOT_COUNT))
    assert not any("provisional" in event for event in after)
    assert not [event for event in after if event["step"] != "pick" and event.get("shot") in (6, 7)]


def test_an_unpicked_shot_is_not_waited_for(tmp_path: Path) -> None:
    """Its exact contact never answers, and the run ends all the same."""
    unpicked = ("kick3d-contact-exact", 6)
    run = RunInBackground(tmp_path / "run", runner.EarlyKickChain, [unpicked])
    run.job.result(LONGEST_WAIT)
    assert run.chain.used_shots() == SHOTS_WITH_VIEW
    run.release[unpicked].set()


def test_the_body_does_not_wait_for_the_pictures_round_contact(tmp_path: Path) -> None:
    """The body comes while a view is still being followed; the motion waits for that view."""
    following = ("follow-camera", 1)
    run = RunInBackground(tmp_path / "run", runner.EarlyKickChain, [following])
    run.wait_until(lambda: run.events("body3d"))
    assert run.workflows.views_of_body == SHOTS_WITH_VIEW
    assert not run.events("body3d_seq")
    run.release[following].set()
    run.job.result(LONGEST_WAIT)
    assert run.workflows.views_of_motion == SHOTS_WITH_VIEW


@pytest.mark.parametrize("chain_class", [runner.KickChain, runner.EarlyKickChain])
def test_the_cutoff_leaves_out_a_late_shot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           chain_class: type) -> None:
    """With enough views ready the late shot is left out, and its answer is ignored when it comes."""
    monkeypatch.setattr(runner, "VIEWS_ENOUGH", 2)
    late = ("kick3d-contact-exact", 1)
    run = RunInBackground(tmp_path / "run", chain_class, [late], cutoff_seconds=0.3)
    run.job.result(LONGEST_WAIT)
    assert run.chain.late_shots == [1]
    assert run.workflows.views_of_body == run.workflows.views_of_motion == [0, 2]
    count = len(run.events())
    run.release[late].set()
    time.sleep(0.3)
    assert len(run.events()) == count and run.chain.used_shots() == [0, 2]


def test_the_cutoff_waits_while_there_are_too_few_views(tmp_path: Path) -> None:
    """Two views ready are fewer than VIEWS_ENOUGH: the late shot is waited for."""
    late = ("kick3d-contact-exact", 1)
    run = RunInBackground(tmp_path / "run", runner.EarlyKickChain, [late], cutoff_seconds=0.1)
    run.wait_until_asked(*late)
    time.sleep(0.8)
    assert not run.job.done() and not run.events("body3d")
    run.release[late].set()
    run.job.result(LONGEST_WAIT)
    assert run.chain.used_shots() == SHOTS_WITH_VIEW and run.chain.late_shots == []


def test_early_bodies_are_shown_and_feed_nothing(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """While shot 2 is waited for, the page gets a provisional body from the others; the final one
    and the motion come from all views."""
    monkeypatch.setattr(runner, "VIEWS_FOR_EARLY_BODY", 2)
    late = ("kick3d-contact-exact", 2)
    run = RunInBackground(tmp_path / "run", runner.EarlyKickChain, [late])
    run.wait_until(lambda: run.events("body3d"))
    assert not run.events("body3d_seq_started")
    run.release[late].set()
    run.job.result(LONGEST_WAIT)
    first, *_, last = run.events("body3d")
    assert first["provisional"] is True and first["from_shots"] == [0, 1]
    assert "provisional" not in last and "from_shots" not in last
    assert set(first) - {"provisional", "from_shots"} == set(last)
    assert run.workflows.views_of_motion == SHOTS_WITH_VIEW
    run.chain.show_early_body([0, 1])   # one that comes after the final body
    assert run.events("body3d")[-1] == last


def failing(*names: str) -> dict[str, Any]:
    """The checks of a body, with these failing."""
    return {"a check": dict(ok=True), "only told": dict(ok=None),
            **{name: dict(ok=False) for name in names}}


@pytest.mark.parametrize("change, shown", [
    ({}, True),
    (dict(verdict="rough", checks=failing("left and right limbs alike")), True),
    (dict(verdict="refused", joints=None), False),
    (dict(n_views=2), False),
    (dict(doubtful=["a joint"] * 7), False),
    (dict(checks=failing("left is left")), False),
    (dict(checks=failing("left and right limbs alike", "left is left in every view")), False),
])
def test_only_a_sure_body_is_shown_early(change: dict[str, Any], shown: bool) -> None:
    """The checks that kick3d-body reports decide."""
    assert runner.may_be_shown_early(dict(A_GOOD_BODY, n_views=3) | change) is shown


def test_an_unsure_early_body_is_not_written(tmp_path: Path) -> None:
    """It is asked for, but the page never hears of it."""
    late = ("kick3d-contact-exact", 2)
    run = RunInBackground(tmp_path / "run", runner.EarlyKickChain, [late])
    run.wait_until(lambda: {0, 1} <= set(run.chain.used_shots()))
    run.release[late].set()
    run.job.result(LONGEST_WAIT)
    run.chain.events.final_steps.clear()
    run.workflows.body = dict(A_GOOD_BODY, checks=failing("left is left"))
    run.chain.show_early_body(SHOTS_WITH_VIEW)
    assert not [event for event in run.events("body3d") if event.get("provisional")]


def test_the_mild_checks_are_checks_of_the_body() -> None:
    """Their names are written as kick3d-body writes them."""
    definition = (runner.ROOT / runner.STEPS["kick3d-body"][1]).read_text()
    assert all(json.dumps(name).strip('"') in definition for name in runner.MILD_CHECKS)


# ---- one pipeline a shot
@pytest.mark.parametrize("last_answer", [None, ("kick3d-pick", 0), ("kick3d-pick", 7),
                                         ("kick3d-contact-exact", 2), ("contact-to-camera", 1),
                                         ("kick3d-picture", 0), ("follow-camera", 2)])
def test_a_pipeline_a_shot_uses_the_same_shots(tmp_path: Path, last_answer: Any) -> None:
    """The same answers give the same views, scene and final events as the normal order, whichever
    answer comes last."""
    normal = RunInBackground(tmp_path / "normal", runner.KickChain, [])
    normal.job.result(LONGEST_WAIT)
    run = RunInBackground(tmp_path / "per_shot", runner.PerShotKickChain,
                          [last_answer] if last_answer else [])
    if last_answer:
        run.wait_until_asked(*last_answer)
        time.sleep(0.3)
        run.release[last_answer].set()
    run.job.result(LONGEST_WAIT)
    assert run.chain.used_shots() == SHOTS_WITH_VIEW and run.chain.late_shots == []
    assert json.loads((run.out / "scene.json").read_text()) == dict(shots=SHOTS_WITH_VIEW)
    for step in ("contact", "camera", "body3d", "body3d_seq", "ball", "scene"):
        about_step = [
            sorted(json.dumps({key: value for key, value in without_times(event).items()
                               if key not in ("parts", "where", "workflow")}, sort_keys=True)
                   for event in one.events(step)
                   if event.get("shot", 0) in PICKED_SHOTS and "from_shots" not in event)
            for one in (normal, run)
        ]
        assert about_step[0] == about_step[1], step


def test_no_shot_waits_for_another(tmp_path: Path) -> None:
    """Shot 0 gets its joints while its own label, its own camera and the sheets of shot 1 are still
    to come."""
    held = [("kick3d-pick", 0), ("contact-to-camera", 0), ("sheet-frames", 1)]
    run = RunInBackground(tmp_path / "run", runner.PerShotKickChain, held)
    run.wait_until(lambda: 0 in {event["shot"] for event in run.events("joints")})
    assert (run.out / "contact_0.jpg").is_file()
    assert all(event["provisional"] for event in run.events("joints") if event["shot"] == 0)
    for event in run.release.values():
        event.set()
    run.job.result(LONGEST_WAIT)
    assert run.chain.used_shots() == SHOTS_WITH_VIEW


def test_a_dropped_shot_is_not_worked_on(tmp_path: Path) -> None:
    """Its label comes before its rough contact: the exact contact is never asked for."""
    held = ("kick3d-contact", 6)
    run = RunInBackground(tmp_path / "run", runner.PerShotKickChain, [held])
    run.job.result(LONGEST_WAIT)
    run.release[held].set()
    time.sleep(0.3)
    assert ("kick3d-contact-exact", 6) not in run.workflows.asked
    assert [event["step"] for event in run.events() if event.get("shot") == 6] == ["sheet", "pick"]


def test_failed_labels_and_sheets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A shot without a label is kept, one without sheets is dropped; both events say why."""
    def fail_for_some(self: Any, shot: int, inputs: Any) -> Any:
        if shot == 0:
            raise RuntimeError("no answer")
        return answer_pick(self, shot, inputs)

    def fail_for_one(self: Any, _: Any, inputs: Any) -> Any:
        if inputs["row"]["shot"] == 1:
            raise RuntimeError("no sheet")
        return answer_sheets(self, _, inputs)

    answer_pick, answer_sheets = FakeWorkflows.answer_kick3d_pick, FakeWorkflows.answer_kick3d_sheets
    monkeypatch.setattr(FakeWorkflows, "answer_kick3d_pick", fail_for_some)
    monkeypatch.setattr(FakeWorkflows, "answer_kick3d_sheets", fail_for_one)
    run = RunInBackground(tmp_path / "run", runner.PerShotKickChain, [])
    run.job.result(LONGEST_WAIT)
    label_by_shot = {event["shot"]: event for event in run.events("pick")}
    assert label_by_shot[0]["picked"] and "no answer" in label_by_shot[0]["why"]
    assert not label_by_shot[1]["picked"] and "no sheet" in label_by_shot[1]["why"]
    assert run.chain.used_shots() == [0, 2]


def test_a_straggler_is_reported_as_late(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing finishes for a while and enough views are ready: the run ends without the last shot."""
    monkeypatch.setattr(runner, "SECONDS_AFTER_THE_OTHERS", 0.6)
    monkeypatch.setattr(runner, "VIEWS_WITHOUT_STRAGGLERS", 2)
    late = ("kick3d-pick", 1)
    run = RunInBackground(tmp_path / "run", runner.PerShotKickChain, [late])
    run.job.result(LONGEST_WAIT)
    assert run.chain.late_shots == [1] and run.chain.used_shots() == [0, 2]
    [event] = run.events("late")
    assert event["shot"] == 1 and "provisional" not in event
    run.release[late].set()


def test_body_motion_and_ball_are_shown_early(tmp_path: Path) -> None:
    """While shot 2 is waited for, all three come from the others; the final ones from all."""
    late = ("kick3d-contact-exact", 2)
    run = RunInBackground(tmp_path / "run", runner.PerShotKickChain, [late])
    run.workflows.body = dict(A_GOOD_BODY, joints=[[0, 0, 0]])
    run.wait_until(lambda: run.events("body3d_seq") and run.events("ball"))
    for step in runner.STEPS_SHOWN_EARLY:
        assert all(event["provisional"] and event["from_shots"] == [0, 1]
                   for event in run.events(step))
    run.release[late].set()
    run.job.result(LONGEST_WAIT)
    assert all("provisional" not in run.events(step)[-1] for step in runner.STEPS_SHOWN_EARLY)
    assert run.workflows.views_of_motion == SHOTS_WITH_VIEW


def test_the_same_question_is_sent_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also when it is asked again before the answer is in. A failure is not remembered."""
    sent = []

    def answer_slowly(self: Any, name: str, inputs: Any, asked_definitions: list[str]) -> Any:
        sent.append(inputs)
        time.sleep(0.1)
        if len(sent) == 1:
            raise RuntimeError("the first one fails")
        return [len(sent)]

    monkeypatch.setattr(runner.Workflows, "_ask_now", answer_slowly)
    monkeypatch.setattr(runner, "load_modules", lambda: None)
    monkeypatch.setattr(runner.Workflows, "calls_counted", lambda self: 0)
    workflows = runner.Workflows(tmp_path, runner.Events(tmp_path))
    workflows.remembered = {"kick3d-body"}
    with pytest.raises(RuntimeError):
        workflows.ask_rows("kick3d-body", dict(views=[1]), [])
    with ThreadPoolExecutor(4) as threads:
        same = [threads.submit(workflows.ask_rows, "kick3d-body", dict(views=[1]), [])
                for _ in range(4)]
    assert [job.result() for job in same] == [[2]] * 4 and len(sent) == 2
    workflows.ask_rows("kick3d-body", dict(views=[2]), [])
    workflows.ask_rows("kick3d-contact", dict(views=[1]), [])
    workflows.ask_rows("kick3d-contact", dict(views=[1]), [])
    assert len(sent) == 5


def test_a_motion_far_from_the_body_is_not_shown() -> None:
    """The middle joint decides, at the instant nearest to contact."""
    body = dict(joints=[[0, 0, 1], None, [0, 0, 0]])
    motion = dict(times=[-0.2, 0.01], joints=[[[9, 9, 9]] * 3, [[0, 0.1, 1], [5, 5, 5], [0, 0.1, 0]]])
    assert runner.is_near_body(motion, body)
    assert not runner.is_near_body(dict(motion, times=[0.01, -0.2]), body)
    assert not runner.is_near_body(dict(times=[], joints=None), body)


def test_two_views_must_pass_every_other_check() -> None:
    """Two views always fail the checks that count views."""
    body = dict(A_GOOD_BODY, n_views=2, checks=failing(*runner.CHECKS_THAT_COUNT_VIEWS))
    assert runner.may_be_shown_from_two_views(body)
    assert not runner.may_be_shown_from_two_views(
        dict(body, checks=failing("views", "left is left in every view")))
    definition = (runner.ROOT / runner.STEPS["kick3d-body"][1]).read_text()
    assert all(name in definition for name in runner.CHECKS_THAT_COUNT_VIEWS)


NAMES = ["left_hip", "right_hip", "left_wrist", "left_ear"]
HIPS = [[0, 0, 1], [0.2, 0, 1]]


def test_a_joint_too_far_away_is_sent_as_missing() -> None:
    """In a body and in a motion; a raised arm stays. What was given is not changed."""
    raised, far = [0.1, 0, 2.3], [16.5, -56.5, 12.6]
    body = dict(names=NAMES, joints=[*HIPS, far, None], left_toe=[0, 9, 0], doubtful=["left_ear"])
    cleaned = runner.without_far_joints(body)
    assert cleaned["joints"] == [*HIPS, None, None] and cleaned["left_toe"] is None
    assert cleaned["doubtful"] == ["left_ear", "left_wrist", "left_toe"]
    assert body["joints"][2] == far
    motion = dict(names=NAMES, times=[0, 1], joints=[[*HIPS, raised, None], [*HIPS, raised, far]])
    cleaned = runner.without_far_joints(motion)
    assert cleaned["joints"] == [[*HIPS, raised, None], [*HIPS, raised, None]]
    assert cleaned["too_far"] == {"left_ear": [1]}
    assert runner.without_far_joints(cleaned) is cleaned


@pytest.mark.parametrize("early, final, replaced", [
    (["good", "rough"], "rough", dict(verdict="good", from_shots=[0])),
    (["rough", "good", "good"], "refused", dict(verdict="good", from_shots=[2])),
    (["rough"], "rough", None), (["rough"], "good", None), ([], "refused", None),
])
def test_a_final_body_worse_than_one_shown_before_says_so(
        tmp_path: Path, early: list[str], final: str, replaced: dict | None) -> None:
    """It names the best one shown, the last of equals."""
    events = runner.Events(tmp_path)
    for number, verdict in enumerate(early):
        events.write("body3d", [], verdict=verdict, provisional=True, from_shots=[number])
    events.write("body3d", [], verdict=final)
    last = [json.loads(line) for line in open(tmp_path / "events.jsonl")][-1]
    assert last["verdict"] == final and last.get("replaces_provisional") == replaced


def test_a_body_names_the_views_that_fail_its_check() -> None:
    """Those over the limit of one view, else over that of the middle view; none if it passes."""
    def found(ok: bool, *misses: float) -> list[tuple]:
        views = [dict(shot=shot, used=True, miss_pct=miss) for shot, miss in enumerate(misses)]
        body = dict(checks={runner.CHECK_OF_MISSES: dict(ok=ok)},
                    views=[*views, dict(shot=9, used=False, miss_pct=50)])
        return [(row["shot"], row["limit_pct"]) for row in runner.views_that_miss(body)]
    assert found(False, 13.1, 3.7, 1.6, 9.0) == [(0, 8), (3, 8)]
    assert found(False, 5, 6, 1) == [(1, 4), (0, 4)]
    assert found(True, 5, 1, 1) == []
    assert runner.views_that_miss(dict(verdict="refused", views=[])) == []


@pytest.mark.parametrize("verdict, wait, step, why", [
    ("good", 0, "body3d_solved", None),
    ("refused", 0, "body_solver_failed", "failed: the fitted body is refused: too bent"),
    (None, 0, "body_solver_failed", "failed: no fit"),
    ("good", 5, "body_solver_failed", "took over 0.5 seconds"),
])
def test_the_body_solver_holds_nothing_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          verdict: str | None, wait: float, step: str,
                                          why: str | None) -> None:
    """One event whatever happens, which names the Workflow; `stop` does not wait for a slow one."""
    class Solver:
        """In place of the Workflows."""

        def ask(self, name: str, inputs: dict, asked: list) -> dict:
            """An answer, late or not at all."""
            assert name == "body-solver" and set(inputs) == {"motion", "views", "at_contact"}
            time.sleep(wait)
            if verdict is None:
                raise RuntimeError("no fit")
            return dict(event=dict(verdict=verdict, why=["too bent"], joints=[]))

    monkeypatch.setattr(runner, "MOST_SECONDS_OF_BODY_SOLVER", 0.5)
    motion = runner.MotionResult(A_GOOD_MOTION, None, [])
    solver = runner.BodySolver(Solver(), runner.Events(tmp_path))
    solver.start(motion)
    solver.thread.join(LONGEST_WAIT)
    [event] = map(json.loads, open(tmp_path / "events.jsonl"))
    assert (event["step"], event["workflow"], event["where"]) == (step, "body-solver", runner.LOCAL)
    assert why is None or event["why"] == [why]
    monkeypatch.setattr(runner, "MOST_SECONDS_OF_BODY_SOLVER", 60)
    wait, solver = 60, runner.BodySolver(Solver(), runner.Events(tmp_path))
    solver.start(motion)
    started = time.time()
    solver.stop()
    assert time.time() - started < 2
    assert "stopped" in json.loads((tmp_path / "events.jsonl").read_text())["why"][0]


OUT_OF_CREDITS = "Roboflow refused the call: the workspace is out of credits"
TOO_MANY_CALLS = "Roboflow refused the call: too many calls at once"


class RefusingService:
    """In place of hosted.py: refuses every call, with the text it raises for that."""

    URL = "https://a.service"

    def __init__(self, status: int) -> None:
        self.status, self.calls = status, 0

    def run(self, name: str, inputs: dict) -> None:
        """Refuses."""
        self.calls += 1
        raise RuntimeError('%s: HTTP %d {"status": %d, "message": "%s"}'
                           % (name, self.status, self.status, "x" * 900))


def workflows_that_are_refused(folder: Path, status: int) -> Any:
    """The real class, without the engine and its workers, before such a service."""
    workflows = runner.Workflows.__new__(runner.Workflows)
    workflows.modules = SimpleNamespace(hosted=RefusingService(status), client=engine.client)
    workflows.requests = open(folder / "requests.jsonl", "w")
    workflows.requests_lock, workflows.remembered = threading.Lock(), set()
    workflows.call_numbers = itertools.count(1)
    workflows.events = SimpleNamespace(write_call=lambda call: None)
    workflows.hosted_slots = threading.Semaphore(8)
    workflows.why_refused, workflows.is_out_of_credits = None, False
    return workflows


@pytest.mark.parametrize("status, sentence, calls", [(402, OUT_OF_CREDITS, 1),
                                                     (429, TOO_MANY_CALLS, 2)])
def test_a_refusal_by_roboflow_is_told_in_plain_words(tmp_path: Path, status: int, sentence: str,
                                                      calls: int) -> None:
    """The rough contact, early in the chain, then the body solver. The page's field has the
    sentence, `detail` the text. Without credits the second call is not sent."""
    workflows, events = workflows_that_are_refused(tmp_path, status), runner.Events(tmp_path)
    chain = runner.KickChain(Path("video"), tmp_path, "local", SimpleNamespace(
        ask=workflows.ask, thread_pool=None), events)
    sheet_job = Future()
    sheet_job.set_result(dict(frames=[40], coarse=A_PICTURE))
    with pytest.raises((RuntimeError, runner.Refused)):
        chain.find_rough_contact(0, sheet_job, [])
    solver = runner.BodySolver(workflows, events)
    solver.definition = "kick3d-body-solver"
    solver.start(runner.MotionResult(A_GOOD_MOTION, None, []))
    solver.thread.join(LONGEST_WAIT)
    rough, solved = map(json.loads, open(tmp_path / "events.jsonl"))
    assert (rough["step"], solved["step"]) == ("rough_contact", "body_solver_failed")
    assert rough["why"] == sentence and solved["why"] == [sentence]
    assert all("HTTP %d" % status in event["detail"] for event in (rough, solved))
    assert workflows.modules.hosted.calls == calls
    assert workflows.is_out_of_credits is (status == 402)


@pytest.mark.parametrize("chain_class", [runner.KickChain, runner.EarlyKickChain,
                                         runner.PerShotKickChain])
@pytest.mark.parametrize("step", ["kick3d-contact-exact", "kick3d-picture",
                                  "kick3d-motion-further", "kick3d-ball"])
def test_a_run_ends_when_the_credits_do(tmp_path: Path, chain_class: type, step: str) -> None:
    """Whichever step meets it, the run stops, and what it stops with is the sentence."""
    held = [(step, None if "motion" in step or "ball" in step else 1)]
    run = RunInBackground(tmp_path / "run", chain_class, held)
    run.wait_until_asked(*held[0])

    def refuse(*_: Any) -> None:
        """The service's own words."""
        run.workflows.why_refused = "%s: HTTP 402 {...}" % step
        run.workflows.is_out_of_credits = True
        raise RuntimeError(run.workflows.why_refused)
    setattr(run.workflows, "answer_" + step.replace("-", "_"), refuse)
    run.release[held[0]].set()
    with pytest.raises(runner.Refused) as stopped:
        run.job.result(LONGEST_WAIT)
    assert runner.in_plain_words(str(stopped.value)) == OUT_OF_CREDITS
    if step in ("kick3d-contact-exact", "kick3d-picture"):
        assert not run.events("body3d_seq_started")


def test_only_the_reasons_of_an_event_are_put_in_plain_words() -> None:
    """The rest of a list stays, and an event without a refusal comes back as it is."""
    raw = "failed: x: HTTP 429 {}"
    event = runner.with_plain_words(dict(why=["one view", raw], shot=2))
    assert event == dict(why=["one view", TOO_MANY_CALLS], shot=2, detail=raw)
    plain = dict(why=None, failed="HTTP 4290", toe_note="")
    assert runner.with_plain_words(plain) is plain


def test_the_box_is_the_one_of_the_camera_step() -> None:
    """run.py makes the kicker's box itself, digit for digit as the View block does."""
    kicker_box = [313, 477, 688, 571]
    answer = run_one_row(block_alone("contact-to-camera", "view"), n=1, shot=[0, 9, "cut"],
                         found=dict(accepted=True, frame=3, camera={}, score=1),
                         kicker_box=kicker_box)
    assert answer["view"]["box"] == runner.box_in_pixels(kicker_box)


@pytest.mark.parametrize("chain_class", [runner.KickChain, runner.EarlyKickChain,
                                         runner.PerShotKickChain])
def test_sheets_and_rough_contacts_are_told_a_shot_at_a_time(tmp_path: Path,
                                                             chain_class: type) -> None:
    """In every order, before the labels, with the place of the picture."""
    held = [("kick3d-pick", shot) for shot in (None, *range(SHOT_COUNT))]
    run = RunInBackground(tmp_path / "run", chain_class, held)
    run.wait_until(lambda: len(run.events("rough_contact")) == SHOT_COUNT)
    assert not run.events("pick")
    for event in run.release.values():
        event.set()
    sheets = {event["shot"]: event for event in run.events("sheet")}
    rough = {event["shot"]: event for event in run.events("rough_contact")}
    assert set(sheets) == set(rough) == set(range(SHOT_COUNT))
    assert sheets[1]["workflow"] == "kick3d-sheets" and sheets[1]["where"] == runner.LOCAL
    assert rough[1]["workflow"] == "kick3d-contact" and rough[1]["frame"] == 140
    assert rough[1]["sheet"] == "sheets/coarse_1.jpg" and rough[1]["tile_box"] == [0, 0, 480, 270]
    assert rough[SHOT_WITHOUT_TILE]["tile_box"] is None and rough[SHOT_WITHOUT_TILE]["why"]
    run.job.result(LONGEST_WAIT)


# ---- ViTPose instead of our own model
@pytest.mark.parametrize("chain_class", [runner.KickChain, runner.EarlyKickChain,
                                         runner.PerShotKickChain])
@pytest.mark.parametrize("vitpose_answers", [True, False])
def test_vitpose_draws_the_joints_or_our_model_does(
        tmp_path: Path, vitpose_answers: bool, chain_class: Any,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """No hosted pose model is asked, unless ViTPose does not answer. Then the event says why."""
    def no_answer(*_: Any) -> Any:
        raise RuntimeError("ViTPose did not start")

    monkeypatch.setattr(runner, "VITPOSE_DRAWS", True)
    if not vitpose_answers:
        monkeypatch.setattr(FakeWorkflows, "answer_contact_joints", no_answer)
        monkeypatch.setattr(FakeWorkflows, "answer_kicker_joints", no_answer)
    run = RunInBackground(tmp_path / "run", chain_class, [])
    run.job.result(LONGEST_WAIT)
    asked = {name for name, _ in run.workflows.asked}
    assert ("kick3d-picture" in asked) != vitpose_answers
    assert ("kicker-crops" in asked) != vitpose_answers
    assert run.chain.used_shots() == SHOTS_WITH_VIEW
    joints = run.events("joints")
    assert {event["pose_name"] for event in joints} == {
        runner.VITPOSE_NAME if vitpose_answers else runner.POSE_NAME}
    assert all((event["pose_note"] is None) == vitpose_answers for event in joints)
    boxes = {event["shot"]: event["kicker_box"] for event in run.events("contact")}
    assert boxes[0] == [0, 0, 1, 1] and boxes[SHOT_WITHOUT_CONTACT] is None
    seen = {event["shot"]: event.get("boxes_seen") for event in run.events("contact")}
    assert seen[1] == dict(six_frames=[], contact_frame=[142, [1, 0, 1, 1]])


def test_joints_of_nobody_are_no_kicker() -> None:
    """The fifth surest joint decides. Without any there is nothing to judge by. The same numbers as
    in tests/explorer/kicker_found.test.ts."""
    limit = runner.LEAST_CONFIDENCE_OF_KICKER
    assert (limit, runner.SUREST_JOINTS) == (0.3, 5)
    assert runner.is_kicker(dict(conf=[limit] * 17))
    assert not runner.is_kicker(dict(conf=[limit - 0.01] * 17))
    # cut off by the edge of the picture: only his legs are sure
    assert runner.is_kicker(dict(conf=[0.1] * 11 + [0.75, 0.8, 0.85, 0.85, 0.89, 0.8]))
    assert not runner.is_kicker(dict(conf=[0.1] * 13 + [0.9] * 4))
    assert runner.is_kicker(dict(conf=[]))


@pytest.mark.parametrize("answers, asked_for, frame, refused", [
    ([(60, "at the boot")], [100], 60, None),
    ([(60, "not yet")], [100], 60, None),
    ([(60, None)], [100], 60, None),
    ([(None, None)], [100], None, None),
    ([(60, "gone"), (40, "at the boot")], [100, 60], 40, [60]),
    ([(60, "gone"), (50, "gone"), (40, "at the boot")], [100, 60, 50], 40, [60, 50]),
    # nothing before it: the first answer stays
    ([(60, "gone"), (None, None)], [100, 60], 60, None),
    # gone in all of them: the earliest is the nearest
    ([(60, "gone"), (50, "gone"), (40, "gone")], [100, 60, 50], 40, [60, 50]),
    ([(20, "gone")], [100], 20, None),
])
def test_where_the_ball_is_gone_the_pictures_before_are_looked_at(
        answers: Any, asked_for: list[int], frame: int | None, refused: Any) -> None:
    """The pictures are 1000 to 1099. answers: (place of the contact, where the ball is there)."""
    counts: list[int] = []

    def ask_about_first(count: int) -> Any:
        place, ball = answers[len(counts)]
        counts.append(count)
        return dict(frame=None if place is None else 1000 + place, ball=ball,
                    kicker_box=[400, 400, 600, 450])

    contact = runner.contact_with_ball_at_boot(ask_about_first(100), ask_about_first,
                                               list(range(1000, 1100)))
    assert counts == asked_for
    assert contact["frame"] == (None if frame is None else 1000 + frame)
    assert contact.get("looked_back_from") == (refused and [1000 + place for place in refused])


@pytest.mark.parametrize("left, pictures_between, is_same", [
    (400, 5, True), (500, 5, True), (800, 5, False), (800, 40, True)])
def test_a_look_back_does_not_change_the_player(
        left: int, pictures_between: int, is_same: bool) -> None:
    """He is 200 high. Nobody runs four times his height in five pictures."""
    after = dict(frame=1060, ball="gone", kicker_box=[400, 400, 600, 450])
    before = dict(frame=1060 - pictures_between, ball="at the boot",
                  kicker_box=[400, left, 600, left + 50])
    contact = runner.contact_with_ball_at_boot(after, lambda _: before, list(range(1000, 1100)))
    assert contact["frame"] == (before if is_same else after)["frame"]


def test_a_look_back_that_fails_loses_nothing() -> None:
    """The first answer stays."""
    def fails(_: int) -> Any:
        raise RuntimeError("no")

    first = dict(frame=1060, ball="gone", kicker_box=[400, 400, 600, 450])
    assert runner.contact_with_ball_at_boot(first, fails, list(range(1000, 1100))) == first


class LooksBack:
    """In place of the exact contact: in shot 1 the ball is gone at 140, and at the boot at 130."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.shots_asked: list[int] = []
        self.may_answer = threading.Event()
        monkeypatch.setattr(FakeWorkflows, "answer_contact_frames", self.frames)
        monkeypatch.setattr(FakeWorkflows, "answer_kick3d_contact_exact", self.exact)

    def frames(self, shot: int, _: Any) -> Any:
        """Eighty pictures."""
        return dict(pictures=list(range(80)), numbers=list(range(100 * shot, 100 * shot + 80)))

    def exact(self, shot: int, inputs: Any) -> Any:
        """The second answer about shot 1 waits for `may_answer`."""
        if len(inputs["numbers"]) < 80:
            self.shots_asked.append(shot)
            assert self.may_answer.wait(LONGEST_WAIT)
            place, ball = 30, "at the boot"
        else:
            place, ball = 40, "gone" if shot == 1 else "at the boot"
        return dict(frame=100 * shot + place, confidence=1, kicker_box=[shot, 0, shot + 1, 1],
                    why=None, ball=ball)


@pytest.mark.parametrize("looks_back, frame", [(0, 140), (2, 130)])
@pytest.mark.parametrize("chain_class", [runner.KickChain, runner.EarlyKickChain,
                                         runner.PerShotKickChain])
def test_looking_back_can_be_switched_off(tmp_path: Path, chain_class: Any, looks_back: int,
                                          frame: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Then no second request is sent, and the first answer counts."""
    contacts = LooksBack(monkeypatch)
    contacts.may_answer.set()
    monkeypatch.setattr(runner, "LOOKS_BACK", looks_back)
    run = RunInBackground(tmp_path / "run", chain_class, [])
    run.job.result(LONGEST_WAIT)
    assert contacts.shots_asked == ([1] if looks_back else [])
    assert {event["shot"]: event["frame"] for event in run.events("contact")}[1] == frame


def test_a_shot_that_looks_back_is_waited_for(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """Longer than a straggler. The time begins anew when it has its contact."""
    monkeypatch.setattr(runner, "SECONDS_AFTER_THE_OTHERS", 0.6)
    monkeypatch.setattr(runner, "VIEWS_WITHOUT_STRAGGLERS", 2)
    contacts = LooksBack(monkeypatch)
    late_camera = ("contact-to-camera", 1)
    run = RunInBackground(tmp_path / "run", runner.PerShotKickChain, [late_camera])
    RunInBackground.wait_until(lambda: contacts.shots_asked)
    time.sleep(1.5)
    assert not run.job.done() and run.chain.late_shots == []
    contacts.may_answer.set()
    run.wait_until_asked(*late_camera)
    time.sleep(0.2)
    run.release[late_camera].set()
    run.job.result(LONGEST_WAIT)
    assert run.chain.late_shots == [] and 1 in run.chain.used_shots()
    assert run.chain.shots_looking_back == []


@pytest.mark.parametrize("chain_class", [runner.KickChain, runner.EarlyKickChain,
                                         runner.PerShotKickChain])
def test_a_view_in_which_the_kicker_was_not_found_feeds_no_3d(
        tmp_path: Path, chain_class: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """ViTPose draws somebody on empty grass in one shot. The page is told, and gets no joints."""
    empty = SHOTS_WITH_VIEW[1]

    def joints(_: Any, __: Any, inputs: Any) -> Any:
        confidence = 0.04 if inputs["view"]["shot"] == empty else 0.8
        return dict(people=[dict(xy=[[1, 1]] * 17, conf=[confidence] * 17)])

    def body(_: Any, __: Any, inputs: Any) -> Any:
        rows = [dict(shot=view["shot"], used=bool(view["people"]), why=None)
                for view in inputs["views"]]
        return dict(body=dict(A_GOOD_BODY, views=rows))

    monkeypatch.setattr(runner, "VITPOSE_DRAWS", True)
    monkeypatch.setattr(FakeWorkflows, "answer_contact_joints", joints)
    monkeypatch.setattr(FakeWorkflows, "answer_kick3d_body", body)
    run = RunInBackground(tmp_path / "run", chain_class, [])
    run.job.result(LONGEST_WAIT)
    event_by_shot = {event["shot"]: event for event in run.events("joints")}
    assert event_by_shot[empty]["xy"] is None
    assert event_by_shot[empty]["why"] == runner.KICKER_NOT_FOUND
    assert event_by_shot[empty]["conf"] == [0.04] * 17
    assert event_by_shot[0]["xy"] and event_by_shot[0]["why"] is None
    assert run.workflows.views_of_motion == [0, 2]
    rows = {row["shot"]: row for row in run.events("body3d")[-1]["views"]}
    assert (rows[empty]["used"], rows[empty]["why"]) == (False, runner.KICKER_NOT_FOUND)
    assert rows[0]["used"]


@pytest.mark.parametrize("ours_kicks", [True, False])
@pytest.mark.parametrize("is_on", [True, False])
@pytest.mark.parametrize("chain_class", [runner.KickChain, runner.EarlyKickChain,
                                         runner.PerShotKickChain])
def test_our_model_is_asked_about_a_view_that_the_others_do_not_agree_with(
        tmp_path: Path, chain_class: Any, is_on: bool, ours_kicks: bool,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """ViTPose exchanges his legs in one view: the body takes our model there, and says so. The
    motion is refused with ViTPose there; with ours, it counts only if one of its feet kicks."""
    unclear = SHOTS_WITH_VIEW[0]

    def body(_: Any, __: Any, inputs: Any) -> Any:
        is_clear = any(len(view["people"]) > 1 for view in inputs["views"])
        rows = [dict(shot=view["shot"], person=len(view["people"]) - 1, used=True,
                     swapped=["legs"] if view["shot"] == unclear and not is_clear else [])
                for view in inputs["views"]]
        return dict(body=dict(A_GOOD_BODY, why=[] if is_clear else ["a leg is odd"],
                              n_views=len(rows), views=rows))

    def motion(_: Any, __: Any, inputs: Any) -> Any:
        is_ours = inputs["views"][0]["looks"] == OUR_LOOKS
        checks = {runner.CHECK_OF_KICKING_FOOT: dict(ok=ours_kicks)}
        event = dict(A_GOOD_MOTION, verdict="rough" if is_ours else "refused", checks=checks,
                     why=[], views=[dict(shot=view["shot"], used=is_ours)
                                    for view in inputs["views"]])
        return dict(motion=event, body={}, ball_looks=[], further={})

    OUR_LOOKS = 5
    monkeypatch.setattr(runner, "VITPOSE_DRAWS", True)
    monkeypatch.setattr(runner, "SECOND_OPINION_ON", is_on)
    monkeypatch.setattr(FakeWorkflows, "answer_kick3d_body", body)
    monkeypatch.setattr(FakeWorkflows, "answer_kick3d_motion_further", motion)
    monkeypatch.setattr(FakeWorkflows, "answer_kicker_crops", lambda *_: dict(
        rows=[dict(offset=offset, corner=[0, 0], expected=[]) for offset in range(OUR_LOOKS)]))
    run = RunInBackground(tmp_path / "run", chain_class, [])
    run.job.result(LONGEST_WAIT)
    asked_our_model = [shot for name, shot in run.workflows.asked if name == "kick3d-picture"]
    final_body, final_motion = run.events("body3d")[-1], run.events("body3d_seq")[-1]
    assert "provisional" not in final_body and "provisional" not in final_motion
    assert asked_our_model == ([unclear] if is_on else [])
    assert final_motion["verdict"] == ("rough" if is_on and ours_kicks else "refused")
    if not is_on:
        assert all("second_opinion" not in event for event in run.events("joints"))
        return
    row = final_body["views"][0]
    assert (row["used"], row["pose"], row["second_opinion"], row["person"]) == (
        True, "ours", True, 0)
    assert all(other["pose"] == "vitpose" and not other["second_opinion"]
               for other in final_body["views"][1:])
    sent_again = [event for event in run.events("joints") if event.get("second_opinion")]
    assert [(event["shot"], event["pose_name"]) for event in sent_again] == [
        (unclear, runner.POSE_NAME)]
    assert final_motion["views"][0]["pose"] == ("ours" if ours_kicks else "vitpose")


@pytest.mark.parametrize(("verdict", "views", "miss", "expected"), [
    ("good", 3, 20, True), ("refused", 5, 1, False), ("rough", 5, 7, True), ("rough", 5, 17, False),
    ("rough", 4, 1, False)])
def test_a_second_body_is_better_by_verdict_or_by_views_that_fit(
        verdict: str, views: int, miss: float, expected: bool) -> None:
    """More views do not make up for one that lies far off."""
    def body(verdict: str, views: int, miss: float) -> dict[str, Any]:
        return dict(verdict=verdict, why=["a check"],
                    views=[dict(shot=shot, used=True, miss_pct=miss) for shot in range(views)])

    assert runner.is_better(body(verdict, views, miss), body("rough", 4, 15)) == expected


@pytest.mark.parametrize("fails", [False, True])
def test_each_call_is_told_when_it_starts_and_when_it_ends(
        tmp_path: Path, fails: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both lines have the same number and start; requests.jsonl says the same. None after `done`."""
    def answer(self: Any, name: str, inputs: Any) -> Any:
        if fails:
            raise RuntimeError("no")
        return []

    monkeypatch.setattr(runner, "load_modules", lambda: None)
    monkeypatch.setattr(runner, "VITPOSE_DRAWS", False)
    monkeypatch.setattr(runner.Workflows, "_run_here", answer)
    events = runner.Events(tmp_path)
    workflows = runner.Workflows(tmp_path, events)

    def ask() -> None:
        with pytest.raises(RuntimeError) if fails else contextlib.nullcontext():
            workflows.ask_rows("follow-camera", {}, [])

    ask()
    events.write("done", [])
    ask()
    *calls, done = [json.loads(line) for line in open(tmp_path / "events.jsonl")]
    request = json.loads((tmp_path / "requests.jsonl").read_text().splitlines()[0])
    assert done["step"] == "done"
    begun, ended = [{key: value for key, value in call.items() if key != "t"} for call in calls]
    assert begun == dict(step="call", id=1, workflow="follow-camera", where=request["where"],
                         start=request["start"])
    assert ended == dict(begun, seconds=request["seconds"], error=request["error"])
    assert (ended["error"] is not None) == fails


def test_two_shots_from_one_place_are_one_camera_position() -> None:
    """Nearer than 3 m is one place."""
    assert runner.count_camera_positions([[0, 0, 5], [2.9, 0, 5], [40, 0, 5]]) == 2
    assert runner.count_camera_positions([]) == 0


def test_settings_say_what_is_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The names and values that the page reads."""
    monkeypatch.setattr(runner, "VITPOSE_DRAWS", True)
    monkeypatch.setattr(runner, "BODY_SOLVER_ON", False)
    monkeypatch.setenv("KICK3D_WHOLE_MOVE", "1")
    monkeypatch.setenv("KICK3D_GOALKEEPER", "0")
    runner.write_settings(runner.Events(tmp_path), SimpleNamespace(early=True, per_shot=False))
    event = json.loads((tmp_path / "events.jsonl").read_text())
    del event["t"]
    assert event == dict(step="settings", order="early", pose="vitpose",
                         pose_name=runner.VITPOSE_NAME, body_solver=False, whole_move=True,
                         goalkeeper=False)


ASKS = "kick3d-contact-exact"


@pytest.mark.parametrize("chain_class", [runner.KickChain, runner.EarlyKickChain,
                                         runner.PerShotKickChain])
def test_the_earliest_of_several_contacts_counts(tmp_path: Path, chain_class: Any,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """One ask looks in a later stretch. All are told which touch is meant."""
    rows: list[tuple[int, str]] = []

    def frames(_: Any, shot: int, inputs: Any) -> Any:
        return dict(pictures=[], numbers=[inputs["coarse"]])

    def exact(_: Any, shot: int, inputs: Any) -> Any:
        rows.append((inputs["numbers"][0] - 100 * shot, inputs["words"]))
        is_later = inputs["numbers"][0] > 100 * shot + 40
        if shot == SHOT_WITHOUT_CONTACT or (shot == 1 and not is_later):
            return dict(frame=None, confidence=0, kicker_box=None, why="no contact seen")
        return dict(frame=100 * shot + (45 if is_later else 42), confidence=1,
                    kicker_box=[shot, 0, 1, 1], why=None)

    monkeypatch.setattr(runner, "CONTACT_ASKS", 3)
    monkeypatch.setattr(FakeWorkflows, "answer_contact_frames", frames)
    monkeypatch.setattr(FakeWorkflows, "answer_kick3d_contact_exact", exact)
    run = RunInBackground(tmp_path / "run", chain_class, [])
    run.job.result(LONGEST_WAIT)
    frame_by_shot = {event["shot"]: event["frame"] for event in run.events("contact")}
    assert (frame_by_shot[0], frame_by_shot[1], frame_by_shot[2]) == (42, 145, 242)
    assert frame_by_shot[SHOT_WITHOUT_CONTACT] is None
    assert all(words.endswith(runner.WORDS_ABOUT_THE_GOAL) for _, words in rows)
    assert sum(place > 40 for place, _ in rows) * 3 == len(rows)


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("chain_class", [runner.KickChain, runner.EarlyKickChain,
                                         runner.PerShotKickChain])
def test_a_contact_that_the_other_views_move_is_told_again(
        tmp_path: Path, chain_class: Any, fails: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Contact, camera and joints come again, and the body is worked out again. If the search
    fails, the run goes on with the contacts as they were."""
    import contact_in_step
    camera = [0.0] * 14

    def moves(views: Any, body: Any, solve: Any) -> dict[int, int]:
        assert body["verdict"] == "rough"
        assert len(solve([[dict(shot=0, people=[1])], [dict(shot=1, people=[1])]])) == 2
        if fails:
            raise RuntimeError("no")
        return {1: -5}

    def numbers(_: Any, shot: int, inputs: Any) -> Any:
        return dict(numbers=dict(shot=shot, looks=len(inputs["seen"]), people={},
                                 cameras={"-5": camera}), toe_note="")

    monkeypatch.setitem(A_GOOD_BODY, "verdict", "rough")
    monkeypatch.setattr(runner, "CONTACT_BY_VIEWS", True)
    monkeypatch.setattr(contact_in_step, "find_moves", moves)
    monkeypatch.setattr(FakeWorkflows, "answer_view_to_numbers", numbers)
    run = RunInBackground(tmp_path / "run", chain_class, [])
    run.job.result(LONGEST_WAIT)
    moved = [event for event in run.events("contact") if event.get("moved_by")]
    assert [(event["shot"], event["frame"]) for event in moved] == ([] if fails else [(1, 137)])
    cameras = [event["frame"] for event in run.events("camera") if event["shot"] == 1]
    assert cameras == ([142] if fails else [142, 137])
    assert run.events("body3d")[-1]["verdict"] == "rough"
    assert run.events("body3d_seq")[-1]["verdict"] == "good"


def test_a_waiting_program_takes_its_video_from_a_line(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its clock begins when the video was asked for, not when it was loaded."""
    order = dict(video="film.mp4", out=str(tmp_path / "out"), errors=str(tmp_path / "errors.txt"),
                 asked_at=time.time() - 2)
    redirected = []
    monkeypatch.setattr(runner, "STARTED_AT", time.time() - 500)
    monkeypatch.setattr(runner, "start_everything", lambda log: "the modules")
    monkeypatch.setattr(runner.os, "dup2", lambda *files: redirected.append(files))
    monkeypatch.setattr(runner.sys, "stdin", io.StringIO(json.dumps(order) + "\n"))
    monkeypatch.setattr(runner.sys, "stderr", SimpleNamespace(fileno=lambda: 2))
    arguments = SimpleNamespace(video=None, out=None)
    assert runner.wait_for_video(arguments) == "the modules"
    assert (arguments.video, arguments.out) == (Path("film.mp4"), tmp_path / "out")
    assert 2 <= runner.seconds_since_start() < 10
    assert (tmp_path / "errors.txt").exists() and len(redirected) == 1


@pytest.mark.parametrize(("frames", "expected"), [
    ([1792, 1792, 1791], 1792), ([1791, 1792], 1792), ([1791, 1791, 1792], 1791),
    ([1799, 1792, 1810], 1792), ([2922, 2924, 2924], 2924),
    ([5], 5)])
def test_the_earliest_contact_is_the_middle_of_its_neighbours(
        frames: list[int], expected: int) -> None:
    """Two pictures apart is the same answer; further apart, the later one is wrong."""
    found = [dict(frame=frame) for frame in frames]
    assert runner.earliest_contact(found)["frame"] == expected


@pytest.mark.parametrize("ball_there", [False, True])
def test_a_ball_that_is_not_at_the_kicking_foot_is_looked_for_at_both(
        tmp_path: Path, ball_there: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The motion may name the wrong foot. The event then has the foot the ball is nearest to."""
    asked_with_foot = []

    def ball_only_at_both(_: Any, __: Any, inputs: Any) -> Any:
        foot = inputs["motion"]["kicking_foot"]
        asked_with_foot.append(foot)
        contact = dict(position=[1, 0, 2]) if ball_there and not foot else None
        return dict(ball=dict(verdict="good" if contact else "refused", contact=contact,
                              kicking_foot=foot, ankle=[1.1, 0, 2]), streak_looks=[], flight=None)

    monkeypatch.setattr(runner, "BALL_AT_BOTH_FEET", True)
    monkeypatch.setattr(FakeWorkflows, "answer_kick3d_ball", ball_only_at_both)
    chain = RunInBackground(tmp_path / "run", runner.KickChain, []).chain
    body = dict(names=["left_ankle", "right_ankle"], joints=[[0, 0, 0], [1, 0, 2]])
    answer = dict(motion=dict(kicking_foot="left_ankle"), body=body, ball_looks=[])
    ball = chain.look_for_ball(answer, [], [], [])
    assert asked_with_foot[-2:] == ["left_ankle", None]
    assert ball["kicking_foot"] == ("right_ankle" if ball_there else "left_ankle")
    assert bool(ball["contact"]) == ball_there


@pytest.mark.parametrize("right_direction", [1, -1, None])
def test_a_view_without_the_ball_is_tried_a_picture_earlier_and_later(
        tmp_path: Path, right_direction: int | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a ball that passes every check is taken; slow replays are left alone."""
    frames = [9, 10, 11]

    def good_in_one_direction(_: Any, __: Any, inputs: Any) -> Any:
        row, slow_replay = inputs["motion"]["views"][1:]
        assert slow_replay["shift"] == 0
        assert row["frames"][1] == 10 + row["shift"]
        is_good = row["shift"] == right_direction
        views = [dict(shot=0, at_contact=True), dict(shot=1, at_contact=is_good),
                 dict(shot=2, at_contact=False)]
        return dict(ball=dict(verdict="good" if is_good else "rough", views=views,
                              contact=dict(miss_cm=1), kicking_foot="left_ankle"),
                    streak_looks=[], flight=None)

    monkeypatch.setattr(runner, "BALL_IN_STEP", True)
    monkeypatch.setattr(FakeWorkflows, "answer_kick3d_ball", good_in_one_direction)
    chain = RunInBackground(tmp_path / "run", runner.KickChain, []).chain
    rows = [dict(shot=shot, shift=0, speed=0.5 if shot == 2 else 1, frames=frames, cameras=frames)
            for shot in range(3)]
    answer = dict(motion=dict(kicking_foot="left_ankle", views=rows), body={}, ball_looks=[])
    ball = chain.look_for_ball(answer, [], [], [])
    assert ball["verdict"] == ("good" if right_direction else "rough")
    assert ball.get("moved_view") == (
        dict(shot=1, pictures=right_direction) if right_direction else None)


@pytest.mark.parametrize("is_on", [True, False])
def test_labels_come_one_at_a_time_if_each_shot_is_asked_about(
        tmp_path: Path, is_on: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """One slow label holds back no other. Which shots are used does not change."""
    monkeypatch.setattr(runner, "PICK_EACH", is_on)
    if not is_on:
        run = RunInBackground(tmp_path / "run", runner.EarlyKickChain, [])
        run.job.result(LONGEST_WAIT)
        assert [asked for asked in run.workflows.asked if asked[0] == "kick3d-pick"] == [THE_PICK]
        return
    slow = ("kick3d-pick", 1)
    run = RunInBackground(tmp_path / "run", runner.EarlyKickChain, [slow])
    run.wait_until(lambda: len(run.events("pick")) == len(run.chain.shots) - 1 > 0)
    assert 1 not in [event["shot"] for event in run.events("pick")]
    assert not [event for event in run.events("body3d") if not event.get("provisional")]
    run.release[slow].set()
    run.job.result(LONGEST_WAIT)
    assert sorted(event["shot"] for event in run.events("pick") if event["picked"]) == sorted(
        PICKED_SHOTS)
    usual = RunInBackground(tmp_path / "usual", runner.KickChain, [])
    usual.job.result(LONGEST_WAIT)
    assert run.chain.used_shots() == usual.chain.used_shots()


def test_a_shot_without_a_label_of_its_own_is_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its request failed: that costs no other shot anything."""
    answer_pick = FakeWorkflows.answer_kick3d_pick

    def fail_for_shot_0(self: Any, shot: Any, inputs: Any) -> Any:
        if inputs["shots"][0]["n"] == 0:
            raise RuntimeError("no answer")
        return answer_pick(self, shot, inputs)

    monkeypatch.setattr(runner, "PICK_EACH", True)
    monkeypatch.setattr(FakeWorkflows, "answer_kick3d_pick", fail_for_shot_0)
    run = RunInBackground(tmp_path / "run", runner.EarlyKickChain, [])
    run.job.result(LONGEST_WAIT)
    label = next(event for event in run.events("pick") if event["shot"] == 0)
    assert label["picked"] and "no answer" in label["why"]
