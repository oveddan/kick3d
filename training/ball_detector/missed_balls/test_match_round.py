"""The two commands of the training without spare balls, with Roboflow played by a stand-in. No data and no network needed."""
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests

import kinds
import match_round
import roboflow_round as rounds
from guard import PULISIC_VIDEO, Rules
from match_round import Source, merged, refusals, source_of
from places import read, write

RONALDO_VIDEO, YAMAL_VIDEO = "Nt8198a0acA/source.f616.mp4", "7fq5-PfVlCg/source.f299.mp4"
RULES = Rules({RONALDO_VIDEO: {1176}}, {PULISIC_VIDEO: {243}}, {}, (1890, 2796))


def test_where_a_picture_was_cut_from() -> None:
    older = {"pfof_5_02578": dict(clip="pfof", video="video/PfofPAS4M2I/source.mp4", frame=2578)}
    assert source_of("mb_ipswich_chelsea_2_00240__ball1b.jpg", {}) == Source("ipswich_chelsea_2", "g4SPwv2vW4Y/source.f137.mp4", 240)
    for name in ("pfof_5_02578.jpg", "copy_pfof_5_02578.jpg", "pfof_5_02578__recoloured.jpg"):
        assert source_of(name, older) == Source("vinicius", "video/PfofPAS4M2I/source.mp4", 2578)
    with pytest.raises(KeyError):
        source_of("unheard_of_00001.jpg", older)


def test_all_four_refusals_and_the_test_pictures_hold_at_the_upload() -> None:
    sources = {"yamal": Source("yamal", "video/" + YAMAL_VIDEO, 5), "ronaldo": Source("ronaldo", "video/" + RONALDO_VIDEO, 1176),
               "front": Source("pulisic", PULISIC_VIDEO, 2000), "marked": Source("pulisic", PULISIC_VIDEO, 243),
               "near": Source("seriea", "4ow3pfN9g88/source.mp4", 104), "good": Source("seriea", "4ow3pfN9g88/source.mp4", 105)}
    assert refusals(sources, RULES, [("4ow3pfN9g88/source.mp4", 100)]) == {
        "yamal": "yamal", "ronaldo": "ronaldo test", "front": "pulisic front", "marked": "hand-marked",
        "near": "next to this round's test set"}


def coco(name: str, category: str = "ball") -> dict[str, Any]:
    return dict(images=[dict(id=7, file_name=name, width=100, height=100)], categories=[dict(id=3, name=category)],
                annotations=[dict(id=9, image_id=7, category_id=3, bbox=[10, 20, 5, 5])])


def test_merged_labels_keep_every_box_on_its_picture() -> None:
    together = merged([coco("one.jpg"), coco("two.jpg")])
    names = {image["id"]: image["file_name"] for image in together["images"]}
    assert [names[box["image_id"]] for box in together["annotations"]] == ["one.jpg", "two.jpg"]
    assert {box["category_id"] for box in together["annotations"]} == {0}
    with pytest.raises(ValueError):
        merged([coco("one.jpg"), coco("one.jpg")])
    with pytest.raises(ValueError):
        merged([coco("one.jpg", "player")])


@pytest.mark.parametrize("command", ["start", "finish"])
def test_without_the_helper_a_command_stops_before_anything_else(command: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KICK3D_KEYHELPER", raising=False)
    for step in ("start", "finish", "checked_sources"):
        monkeypatch.setattr(match_round, step, lambda *_: pytest.fail("went on without the helper"))
    with pytest.raises(SystemExit, match="key helper does not answer"):
        match_round.main([command])


class Service:
    """A stand-in for the SDK's workspace and its rfapi, which notes what it is asked."""

    API_URL = "http://127.0.0.1:1"

    class RoboflowError(Exception):
        status_code = 400

    def __init__(self, refuses_checkpoint: bool = False, existing: tuple[str, ...] = (), public: bool = False,
                 labels_taken: bool = True) -> None:
        self.asked: list[str] = []
        self.refuses_checkpoint, self.public, self.labels_taken = refuses_checkpoint, public, labels_taken
        self.project_list = [dict(id="3d-sports/" + name, name=name) for name in existing]

    def create_project(self, name: str, kind: str, license_name: str, annotation: str) -> SimpleNamespace:
        self.asked.append("create %s %s, labels of %s" % (name, license_name, annotation))
        return SimpleNamespace(id="3d-sports/kick-pose-v9-ball-match-x1", public=self.public, type=kind)

    def upload_dataset(self, folder: str, project: str, **options: Any) -> dict[str, Any]:
        many = len(list(Path(folder).glob("*/*.jpg")))
        self.asked.append("upload %d to %s, overwrite %s" % (many, project, options["annotation_overwrite"]))
        return dict(status="completed", result=dict(
            uploaded=many, duplicates=0, failedChunks=0, annotated=many if self.labels_taken else 0,
            annotationErrors=[] if self.labels_taken else ["Image was already annotated"] * many))

    def get_train_recipe(self, key: str, workspace: str, project: str, version: str, model_type: str) -> dict[str, Any]:
        return dict(template={})

    def create_training_v2(self, key: str, workspace: str, project: str, version: str, **options: Any) -> dict[str, Any]:
        self.asked.append("train %s/%s, %s, %d epochs, from %s" % (
            project, version, options["model_type"], options["train_recipe"]["hyperparameters"]["epochs"], options["checkpoint"]))
        if self.refuses_checkpoint and options["checkpoint"]:
            raise self.RoboflowError("no such checkpoint")
        return dict(trainingId="t1", status="queued")


@pytest.fixture
def prepared(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """One picture of each part, and a run.json that holds version 3's records."""
    parts = {}
    for title, name in (("older", "pfof_5_02578.jpg"), ("this round", "mb_modric_00138__ball1.jpg")):
        folder = tmp_path / title / "train"
        folder.mkdir(parents=True)
        (folder / name).write_bytes(b"picture")
        write(folder / "_annotations.coco.json", coco(name))
        parts[title] = match_round.Part(tmp_path / title, dict(train=[name]), {})
    write(tmp_path / "run.json", dict(version="3", training=dict(trainingId="version 3's")))
    monkeypatch.setattr(rounds, "RUN", tmp_path / "run.json")
    monkeypatch.setattr(match_round, "parts", lambda: parts)
    monkeypatch.setattr(match_round, "checked_sources", lambda: {})
    monkeypatch.setattr(match_round, "judge_older_labels", lambda: None)
    monkeypatch.setattr(match_round.calls, "count_for_match", lambda: None)
    monkeypatch.setattr(rounds, "wait_for_dataset", lambda *_: None)
    monkeypatch.setattr(rounds, "generate", lambda *given: rounds.remember(given[-1], version="1", about={}))
    monkeypatch.setattr(rounds, "verify", lambda *given: rounds.remember(given[3], verified=True))
    return tmp_path / "run.json"


def connect_to(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rounds, "connect", lambda: (service, "placeholder", service))


def test_start_goes_to_the_new_project_only_and_once(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = Service()
    connect_to(service, monkeypatch)
    match_round.start(from_coco=False)
    assert service.asked == [
        "create kick-pose-v9-ball-match-2 Private, labels of match-ball", "upload 2 to kick-pose-v9-ball-match-x1, overwrite False",
        "train kick-pose-v9-ball-match-x1/1, rfdetr-small, 40 epochs, from " + rounds.CHECKPOINT]
    records = read(prepared)
    assert records["match"]["training"]["trainingId"] == "t1" and "training_asked" not in records["match"]
    assert records["version"] == "3" and records["training"] == dict(trainingId="version 3's")
    match_round.start(from_coco=False)
    assert len(service.asked) == 3


def test_a_project_of_that_name_it_did_not_make_is_left_alone(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = Service(existing=(match_round.NAME,))
    connect_to(service, monkeypatch)
    with pytest.raises(SystemExit, match="exists already"):
        match_round.start(from_coco=False)
    assert service.asked == []


def test_nothing_is_uploaded_to_a_public_project(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = Service(public=True)
    connect_to(service, monkeypatch)
    for _ in range(2):  # and not on a second try either
        with pytest.raises(SystemExit, match="not a private"):
            match_round.start(from_coco=False)
    assert service.asked == ["create kick-pose-v9-ball-match-2 Private, labels of match-ball"]


def test_a_refused_checkpoint_stops_unless_coco_was_allowed(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = Service(refuses_checkpoint=True)
    connect_to(service, monkeypatch)
    with pytest.raises(SystemExit, match="no training was started"):
        match_round.start(from_coco=False)
    assert "training" not in read(prepared)["match"]
    match_round.start(from_coco=True)
    assert read(prepared)["match"]["training"]["started_from"] == "COCO"


def test_a_training_asked_for_without_an_answer_is_not_asked_for_again(prepared: Path) -> None:
    rounds.remember(match_round.TARGET, version="1", verified=True, training_asked=1)
    with pytest.raises(SystemExit, match="no answer came"):
        rounds.train(Service(), "placeholder", None, match_round.TARGET, False)


def test_finish_needs_a_training_and_scores_all_three_models(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="no training was started yet"):
        match_round.finish(1)
    ran: list[list[str]] = []
    monkeypatch.setattr(match_round.subprocess, "run", lambda words, check: ran.append(words))
    rounds.remember(match_round.TARGET, training=dict(trainingId="t1", status="failed"))
    with pytest.raises(SystemExit, match="nothing to score"):
        match_round.finish(1)
    rounds.remember(match_round.TARGET, training=dict(trainingId="t1", status="finished", models=["m"]))
    match_round.finish(1)
    assert ran[0][-3:] == ["old", "new", "match"]


def test_watching_stops_when_the_helper_goes_away(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rounds.remember(match_round.TARGET, version="1", training=dict(trainingId="t1", status="queued"))

    def gone(*_: Any, **__: Any) -> None:
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(rounds.requests, "get", gone)
    with pytest.raises(SystemExit, match="helper is gone"):
        rounds.watch(Service(), "placeholder", None, "60", match_round.TARGET)


def test_older_kinds_wait_for_the_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    row = dict(id="yamal_1_+14", box=[1.0, 1.0, 9.0, 9.0], raw=json.dumps(
        dict(content="other_ball", what="", streaked=False, box_fits=True)))
    monkeypatch.setattr(kinds, "answers_so_far", lambda: {"one": dict(row, group="calibration")})
    assert kinds.older_kinds() == {}
    monkeypatch.setattr(kinds, "answers_so_far", lambda: {
        "one": dict(row, group="calibration"), "two": dict(row, id="yamal_1_+16", group="older scoring")})
    assert set(kinds.older_kinds().values()) == {kinds.SPARE} and len(kinds.older_kinds()) == 2


def test_an_upload_whose_labels_were_refused_is_not_complete(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = Service(labels_taken=False)
    connect_to(service, monkeypatch)
    with pytest.raises(SystemExit, match="0 got their labels.*already annotated"):
        match_round.start(from_coco=False)
    records = read(prepared)["match"]
    assert records["upload"]["complete"] is False and "version" not in records


def test_labels_count_when_put_on_now_or_by_an_earlier_try() -> None:
    answer = dict(status="completed", failedChunks=0)
    assert match_round.upload_landed(dict(answer, uploaded=10, duplicates=0, annotated=10), 10)
    assert match_round.upload_landed(dict(answer, uploaded=0, duplicates=10, annotated=0), 10)
    assert not match_round.upload_landed(dict(answer, uploaded=10, duplicates=0, annotated=0, complete=True), 10)
    assert not match_round.upload_landed(dict(answer, uploaded=9, duplicates=0, annotated=9), 10)
    assert not match_round.upload_landed({}, 10)


def test_a_project_that_shares_labels_is_left_only_when_asked(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared = dict(project="kick-pose-v9-ball-match", version="1", upload=dict(complete=True))
    rounds.remember(match_round.TARGET, **shared)
    service = Service()
    connect_to(service, monkeypatch)
    with pytest.raises(SystemExit, match="shares its labels"):
        match_round.start(from_coco=False)
    assert service.asked == [] and read(prepared)["match"] == shared
    for _ in range(2):
        match_round.start(from_coco=False, fresh_project=True)
    records = read(prepared)
    assert len(service.asked) == 3 and records[match_round.SET_ASIDE] == shared
    assert records["match"]["annotation_group"] == match_round.ANNOTATION_GROUP and records["version"] == "3"


def test_no_project_is_made_in_an_annotation_group_in_use(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = Service()
    service.project_list = [dict(id="3d-sports/other", name="other", annotation=match_round.ANNOTATION_GROUP)]
    connect_to(service, monkeypatch)
    with pytest.raises(SystemExit, match="would share its labels"):
        match_round.start(from_coco=False)
    assert service.asked == []


@pytest.mark.parametrize("held, goes_on", [(dict(train=2, valid=1), True), (dict(train=0, valid=0), False), ({}, False)])
def test_a_version_waits_for_a_full_dataset(held: dict[str, int], goes_on: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = SimpleNamespace(raise_for_status=lambda: None, json=lambda: dict(project=dict(splits=held)))
    monkeypatch.setattr(rounds.requests, "get", lambda *_, **__: answer)
    monkeypatch.setattr(rounds.time, "sleep", lambda _: None)
    wanted = dict(train=2, valid=1)
    if goes_on:
        rounds.wait_for_dataset(Service(), "placeholder", match_round.TARGET, wanted)
    else:
        with pytest.raises(SystemExit, match="no version is made"):
            rounds.wait_for_dataset(Service(), "placeholder", match_round.TARGET, wanted)


def test_an_empty_version_fails_soon_and_is_not_gone_on_with(prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rounds.remember(match_round.TARGET, version="1")
    sleeps: list[float] = []
    monkeypatch.setattr(rounds.time, "sleep", sleeps.append)
    service = SimpleNamespace(get_version=lambda *_, **__: dict(version=dict(generating=False, progress=1, images=0, splits={})))
    with pytest.raises(SystemExit, match="0 pictures"):
        rounds.wait_for_version(service, "placeholder", match_round.TARGET)
    records = read(prepared)["match"]
    assert len(sleeps) == rounds.EMPTY_LOOKS and "version" not in records and records["empty_versions"] == ["1"]
