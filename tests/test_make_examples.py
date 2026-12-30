"""The scenes of the demo page's menu: what is filled in, what is left alone, and the files themselves."""
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT / "app/scene_format"))

import check  # noqa: E402
import make_examples  # noqa: E402
from make_examples import EXAMPLES, Example, make_example  # noqa: E402

EXAMPLE = Example(
    "example-made-up", "Made up: a shot", scene="move", kick="kick", passer_clip="none", names_from="named")
CHECKED = dict(metres_per_second=20.0, verdict="good", show=True, why=[])
UNCHECKED = dict(metres_per_second=21.0, verdict=None, show=False, why=["not checked"])
LAUNCH = dict(speed_ms=20.0, give_ms=0.8)
FOUND = [dict(name="goal line", t=0.7), dict(name="net", t=0.9)]


def made_up(name: str, roles: dict[str, str | None], speed: dict[str, Any]) -> dict[str, Any]:
    """The parts of a scene that are looked at. roles: {role: his name}."""
    return dict(
        name=name, title="A title of its own", made=dict(how="built offline", by_hand=[]),
        video=dict(path="video/one.mp4"),
        players=[dict(id=role, role=role, name=known) for role, known in roles.items()],
        ball=dict(points=[], speed_off_foot=speed),
        events=[dict(name="shot", t=0.0, player="scorer"), dict(name="net", t=0.95, player=None)],
        views=[dict(shot=3, contact_frame=100), dict(shot=4, contact_frame=None)],
        quality=dict(note="kept"))


@pytest.fixture
def move() -> dict[str, Any]:
    return made_up("move", dict(scorer=None, passer=None, keeper=None), UNCHECKED)


@pytest.fixture
def kick() -> dict[str, Any]:
    scene = made_up("kick", dict(kicker=None), CHECKED)
    return dict(scene, quality=dict(ball=dict(launch=LAUNCH)))


@pytest.fixture
def named() -> dict[str, Any]:
    return made_up("named", dict(scorer="Somebody", passer=None, keeper="Not asked for"), UNCHECKED)


def test_what_is_missing_is_filled_in(move: dict, kick: dict, named: dict) -> None:
    before = copy.deepcopy(move)
    made = make_example(EXAMPLE, move, kick, named, FOUND)
    assert (made["name"], made["title"]) == (EXAMPLE.name, EXAMPLE.title)
    assert [player["name"] for player in made["players"]] == ["Somebody", None, None]
    assert made["ball"]["speed_off_foot"] == CHECKED
    assert made["quality"]["ball"]["launch"]["give_ms"] == LAUNCH["give_ms"]
    assert made["quality"]["note"] == "kept"
    assert made["made"]["by_hand"] == ["The scorer's name is from named."]
    assert move == before


def test_an_event_that_is_there_stays_as_it_is(move: dict, kick: dict) -> None:
    made = make_example(EXAMPLE, move, kick, None, FOUND)
    assert [(event["name"], event["t"]) for event in made["events"]] == [
        ("shot", 0.0), ("goal line", 0.7), ("net", 0.95)]
    assert made["quality"]["example"]["events_filled_in"] == ["goal line"]


def test_a_name_that_is_there_stays_as_it_is(move: dict, kick: dict, named: dict) -> None:
    move["players"][0]["name"] = "Known already"
    made = make_example(EXAMPLE, move, kick, named, [])
    assert made["players"][0]["name"] == "Known already"
    assert made["made"]["by_hand"] == []


def test_a_speed_that_is_not_good_is_not_taken(move: dict, kick: dict) -> None:
    kick["ball"]["speed_off_foot"] = dict(CHECKED, verdict="rough")
    assert make_example(EXAMPLE, move, kick, None, [])["ball"]["speed_off_foot"] == UNCHECKED


def test_an_example_of_an_example_is_the_same(move: dict, kick: dict, named: dict) -> None:
    once = make_example(EXAMPLE, move, kick, named, FOUND)
    twice = make_example(EXAMPLE, once, kick, named, FOUND)
    assert {**twice, "quality": None} == {**once, "quality": None}


@pytest.mark.parametrize("part, value", [
    ("video", dict(path="video/another.mp4")), ("views", [dict(shot=3, contact_frame=300)]),
    ("views", [dict(shot=9, contact_frame=100)]),
])
def test_another_kick_is_refused(move: dict, kick: dict, part: str, value: Any) -> None:
    with pytest.raises(SystemExit, match="not the same kick"):
        make_example(EXAMPLE, move, dict(kick, **{part: value}), None, [])


def test_the_menu_offers_these_scenes_with_these_titles() -> None:
    menu = (PROJECT / "app/explorer/src/show/clip_menu.ts").read_text()
    offered = re.findall(r"\{ scene: '([^']+)', title: '([^']+)' \}", menu)
    assert offered == [(example.name, example.title) for example in EXAMPLES]


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda example: example.name)
def test_real_file_is_right_and_made_of_its_source(example: Example) -> None:
    file = make_examples.SCENES / (example.name + ".json")
    if not file.exists():
        pytest.skip("the scenes are not in git")
    made, source = json.loads(file.read_text()), make_examples.read_scene(example.scene)
    assert check.problems_with(made) == []
    assert made["title"] == example.title
    assert made["ball"]["speed_off_foot"]["verdict"] == "good"
    assert made["ball"]["points"] == source["ball"]["points"]
    assert made["views"] == source["views"]
    assert [player["joints"] for player in made["players"]] == [
        player["joints"] for player in source["players"]]
    assert {"shot", "goal line", "net"} <= {event["name"] for event in made["events"]}
