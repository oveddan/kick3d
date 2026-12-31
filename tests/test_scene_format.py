"""The `kick3d-scene` format: a small made-up scene, faults put into it, and every real file."""
import copy
import json
import sys
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np
import pytest

SCENE_FORMAT = Path(__file__).resolve().parent.parent / "app/scene_format"
sys.path.append(str(SCENE_FORMAT))

import check  # noqa: E402
import compared  # noqa: E402
import convert  # noqa: E402
import drawn  # noqa: E402
import fields  # noqa: E402
from offline_scene import describe_player  # noqa: E402
from sources import SOURCES, Source  # noqa: E402

REAL_FILES = [source.file for source in SOURCES if source.file.exists()]
PICTURE_SIZE = np.array([1920, 1080])
# At (0, -50, 2) in metres, looking along y: x is to the right and z is up in the picture.
CAMERA = [0, -50, 2, 1, 0, 0, 0, 0, -1, 0, 1, 0, 2000, 0.5]


@pytest.fixture
def scene() -> dict[str, Any]:
    """Two instants of one player who stands still, a ball, and one view."""
    body = [[1.0, 0.0, 1.0]] * 16 + [None]
    return dict(
        format=fields.FORMAT_NAME, version=fields.FORMAT_VERSION, name="made-up", title="Made up",
        made=dict(how="live run", date="2026-12-28", source="test", by_hand=[]),
        units=fields.UNITS, axes=fields.AXES, time_zero=fields.TIME_ZERO,
        video=dict(path="video/none.mp4", fps=50, width=1920, height=1080, frames=100),
        joint_names=fields.JOINT_NAMES,
        players=[dict(
            id="kicker", role="kicker", name=None, team=None, shirt_number=None,
            kicking_foot="right",
            times=[0.0, 0.02], joints=[body, body], toes=None,
            support=[[2] * 16 + [0]] * 2, score=[[0.9] * 16 + [None]] * 2, miss_cm=[1.5, None],
            verdict="good", why=[], doubtful=[])],
        ball=dict(
            points=[dict(t=0.0, xyz=[1.0, 0.0, 0.1], kind="measured")],
            speed_off_foot=dict(metres_per_second=20.0, verdict="good", show=True, why=[])),
        events=[dict(name="shot", t=0.0, player="kicker")],
        views=[dict(
            shot=0, title="Angle 1", first_frame=0, last_frame=99, contact_frame=50, speed=1.0,
            used=True, why=[], times=[0.0, 0.02], frames=[50, 51], cameras=[CAMERA, CAMERA],
            fit_px=dict(kicker=[3.5, None]))],
        sound_shot=0, quality={})


def test_a_filled_place_is_never_at_the_time_of_a_point(scene: dict[str, Any]) -> None:
    scene["ball"]["filled"] = [dict(t=0.04, xyz=[1.0, 0.0, 0.1])]
    assert check.problems_with(scene) == []
    scene["ball"]["filled"][0]["t"] = scene["ball"]["points"][0]["t"]
    assert check.problems_with(scene) == ["a filled place of the ball is at the time of a point"]


def test_right_scene_has_no_problems(scene: dict[str, Any]) -> None:
    assert check.problems_with(scene) == []


@pytest.mark.parametrize("place, value, said", [
    (["players", 0, "times"], [0.02, 0.0], "times are not rising"),
    (["players", 0, "times"], [0.0], "times and joints differ in length"),
    (["players", 0, "joints", 1], [None] * 16, "has not 17 joints"),
    (["players", 0, "verdict"], "fine", "not one of"),
    (["views", 0, "cameras", 1], CAMERA[:-1], "is not 14 numbers"),
    (["views", 0, "cameras", 1], CAMERA[3:] + CAMERA[:3], "is not 14 numbers"),
    (["views", 0, "frames"], [50], "differ in length"),
    (["players", 0, "support"], [[2] * 17], "times and support/score/miss_cm differ in length"),
    (["players", 0, "miss_cm"], [1.0] * 3, "times and support/score/miss_cm differ in length"),
    (["players", 0, "score", 1], [0.9] * 16, "support or score has not 17 numbers"),
    (["players", 0, "support", 1], [0.5] * 17, "is not a int"),
    (["views", 0, "fit_px"], {"kicker": [1.0]}, "fit_px has not one list a player"),
    (["views", 0, "fit_px"], {}, "fit_px has not one list a player"),
    (["views", 0, "fit_px", "kicker"], ["near", None], "fit_px.kicker[0] is not a float"),
    (["views", 0, "speed"], "1.0", "speed is not a float"),
    (["players", 0, "toe_support"], {"left": [2, 0], "right": [0, 0]}, "toe_support does not say"),
    (["players", 0, "toe_support"], {"left": [2, 0]}, "toe_support.right is missing"),
    (["events", 0, "player"], "keeper", "there is no player keeper"),
    (["extra"], 1, "extra is not in the format"),
])
def test_fault_is_found(scene: dict[str, Any], place: list, value: Any, said: str) -> None:
    broken = copy.deepcopy(scene)
    record = broken
    for step in place[:-1]:
        record = record[step]
    record[place[-1]] = value
    assert said in "; ".join(check.problems_with(broken))


def example_of_comparison() -> dict[str, Any]:
    """One picture with one joint, right by several cameras and wrong by a single model."""
    return dict(
        title="Wrong leg", shot=0, frame=50,
        one_picture=dict(name="A model", joints=dict(left_ankle=[10.0, 20.0])),
        several_views=dict(name="Several cameras", joints=dict(left_ankle=[40.0, 60.0])),
        hand_marks=dict(left_ankle=[40.0, 61.0]), wrong_joints=["left_ankle"],
        figures=[dict(value="51 px", label="off"), dict(value="1 px", label="off")], lines=[])


@pytest.mark.parametrize("changed, said", [
    ({}, ""),
    (dict(shot=3), "unknown shot or joint"),
    (dict(hand_marks={}), "without a hand mark"),
    (dict(hand_marks=dict(left_ankle=[40.0])), "unknown shot or joint"),
    (dict(frame=None), "frame is not a int"),
])
def test_example_is_checked(scene: dict[str, Any], changed: dict[str, Any], said: str) -> None:
    scene |= dict(
        kind="comparison", captions=dict(figures=[], lines=[]),
        examples=[example_of_comparison() | changed])
    problems = check.problems_with(scene)
    assert said in "; ".join(problems) if said else problems == []


def test_examples_belong_to_a_comparison(scene: dict[str, Any]) -> None:
    scene["examples"] = [example_of_comparison()]
    assert "no comparison" in "; ".join(check.problems_with(scene))


def test_missing_field_is_found(scene: dict[str, Any]) -> None:
    del scene["ball"]["points"][0]["kind"]
    assert check.problems_with(scene) == ["scene.ball.points[0].kind is missing"]


def test_projection_with_lens_term() -> None:
    # 10 m to the right and 2 m down at 50 m: u = 0.2, v = 0.04, bend = 1 + 0.5 * 0.0416
    pixel = check.project(CAMERA, np.array([[10.0, 0.0, 0.0]]), PICTURE_SIZE)[0]
    assert pixel == pytest.approx([960 + 400 * 1.0208, 540 + 80 * 1.0208])


def test_scene_is_held_against_the_pictures(scene: dict[str, Any]) -> None:
    body = np.array(scene["players"][0]["joints"][0][:16] + [[1.0, 0.0, 1.0]])
    seen = check.project(CAMERA, body, PICTURE_SIZE)
    right = dict(joints={"kicker": {"0": {"50": seen.tolist()}}}, ball={})
    wrong = dict(joints={"kicker": {"0": {"50": (seen + 100).tolist()}}}, ball={})
    assert check.far_off(check.compare_with_pictures(scene, right)) == []
    assert len(check.far_off(
        check.compare_with_pictures(scene, wrong), wrong_only=True)) == 1


def test_fit_is_null_where_he_was_not_found(scene: dict[str, Any]) -> None:
    body = np.array(scene["players"][0]["joints"][0][:16] + [[1.0, 0.0, 1.0]])
    seen = check.project(CAMERA, body, PICTURE_SIZE) + [3, 4]  # 5 pixels off
    fits = check.fits_in_view(
        scene["views"][0], scene["players"], {"kicker": {"0": {"51": seen.tolist()}}},
        PICTURE_SIZE)
    assert fits == {"kicker": [None, 5.0]}


# ---- How much was compared

@pytest.mark.parametrize("time, expected", [
    (0.02, (1, 1, 0.0)),  # on an instant
    (0.03, (1, 2, 0.5)),  # between two that are a usual step apart
    (0.049, (2, 2, 0.0)),  # up to half a step into the gap from 0.04 to 0.10 he stays
    (0.07, None),
    (0.091, (3, 3, 0.0)),
    (-0.009, (0, 0, 0.0)),  # half a step of grace before the first instant and after the last
    (-0.02, None),
    (0.149, (5, 5, 0.0)),
    (0.16, None),
])
def test_player_is_drawn_as_on_the_page(
        time: float, expected: tuple[int, int, float] | None) -> None:
    moment = drawn.moment_of_player([0.0, 0.02, 0.04, 0.10, 0.12, 0.14], time)
    assert moment == (expected and pytest.approx(expected))


def test_longest_gap_goes_with_a_players_own_step() -> None:
    slow = [0.0, 0.04, 0.08, 0.14, 0.18]  # one step of 0.06 s, 1.5 times the usual one
    assert drawn.moment_of_player(slow, 0.11) == pytest.approx((2, 3, 0.5))
    assert drawn.moment_of_player([0.0, 0.02, 0.04, 0.10], 0.07) is None
    assert drawn.moment_of_ball([0.0, 0.06, 0.13], 0.03) == pytest.approx((0, 1, 0.5))
    assert drawn.moment_of_ball([0.0, 0.06, 0.13], 0.10) is None
    assert drawn.moment_of_ball([0.0, 0.06], -0.01) is None


BALL_PIXEL = [1000.0, 616.0]  # of a ball at (1, 0, 0.1) in CAMERA, near enough
BODY_PIXELS = [[1000.0, 580.0]] * 17  # of a body whose joints are all at (1, 0, 1)


def add_silent_player_and_view(scene: dict[str, Any]) -> None:
    """A second player, and a second view of both, in which nothing was found."""
    scene["players"].append(dict(copy.deepcopy(scene["players"][0]), id="keeper", role="keeper"))
    for view in scene["views"]:
        view["fit_px"]["keeper"] = [None, None]
    scene["views"].append(dict(copy.deepcopy(scene["views"][0]), shot=3))


def sightings_of(joints: dict[str, Any], ball: dict[str, Any]) -> dict[str, Any]:
    """What a source found in shot 0. joints: {frame: 17 pixels} of the kicker; ball: sightings."""
    return dict(joints=dict(kicker={"0": joints}), ball={"0": ball})


def test_what_was_not_compared_is_listed(scene: dict[str, Any]) -> None:
    add_silent_player_and_view(scene)
    sightings = sightings_of({"50": BODY_PIXELS}, {"50": [BALL_PIXEL]})
    rows = check.compare_with_pictures(scene, sightings)
    counts = compared.count_compared(scene, sightings)
    assert compared.list_not_compared(counts) == [
        "kicker in shot 3 (2 pictures)", "keeper (all 2 instants)", "ball in shot 3 (1 picture)"]
    said = check.describe_fit(rows, counts)
    # One of the four instants of the two players, and one of the eight pictures of them.
    assert "compared at 25% of the players' instants (12% of the pictures)" in said
    assert "and 100% of the ball's (50%)" in said


def test_nearest_of_several_sightings_is_said(scene: dict[str, Any]) -> None:
    sightings = sightings_of({}, {"50": [[100.0, 100.0], BALL_PIXEL]})
    counts = compared.count_compared(scene, sightings)
    assert counts["ball"].nearest_of_several == 1
    assert "100% of those by the nearest of several sightings" in compared.describe_compared(counts)


def test_player_out_of_the_picture_does_not_count(scene: dict[str, Any]) -> None:
    scene["players"][0]["joints"] = [[[500.0, 0.0, 1.0]] * 17] * 2
    counts = compared.count_compared(scene, sightings_of({}, {}))
    assert sum(counts["kicker"].pictures.values()) == 0


def test_scene_without_sightings_is_its_own_state(scene: dict[str, Any]) -> None:
    rows = check.compare_with_pictures(scene, sightings_of({}, {}))
    assert check.state_of(rows, check.far_off(rows, wrong_only=True)) == "NOT COMPARED:"


def test_body_beside_the_man_is_wrong_but_not_a_fast_ball(scene: dict[str, Any]) -> None:
    aside = 12.0  # pixels: 30 cm at the 50 m of this camera
    body = [[x + aside, y] for x, y in BODY_PIXELS]
    ball = [BALL_PIXEL[0] + aside, BALL_PIXEL[1]]
    rows = check.compare_with_pictures(scene, sightings_of({"50": body}, {"50": [ball]}))
    assert [row.split(":")[0] for row in check.far_off(rows)] == [
        "shot 0, kicker", "shot 0, ball from the shot"]
    assert len(check.far_off(rows, wrong_only=True)) == 1


def test_made_up_source_is_converted_and_checked(
        scene: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        capsys: pytest.CaptureFixture[str]) -> None:
    add_silent_player_and_view(scene)
    # A view without a camera: nothing is drawn in it, so nothing is missed there.
    scene["views"][1].update(cameras=[None, None], used=False, why=["no camera was found"])
    monkeypatch.setattr("sources.SCENES", tmp_path)
    source = Source("k3d-made-up", "Made up", "built offline", "made-up")
    origin = tmp_path / "made-up.json"
    origin.write_text("{}")

    class Reader:
        """Stands in for offline_scene.py."""

        scene_file = staticmethod(lambda _: origin)
        read_parts = staticmethod(lambda _: {
            name: scene[name] for name in ("video", "players", "ball", "events", "views", "quality")
        })
        read_sightings = staticmethod(
            lambda _: sightings_of({"50": BODY_PIXELS}, {"50": [BALL_PIXEL]}))

    monkeypatch.setitem(convert.READER_BY_KIND, "built offline", Reader)
    monkeypatch.setitem(check.READER_BY_KIND, "built offline", Reader)
    convert.write_scene(source.file, convert.convert(source))
    written = json.loads(source.file.read_text())
    assert written["views"][0]["fit_px"] == {
        "kicker": [pytest.approx(0, abs=1), None], "keeper": [None, None]}
    assert check.check_file(source, print_table=False)
    line = capsys.readouterr().out
    assert line.startswith("k3d-made-up ok,")
    assert line.strip().endswith("not compared: keeper (all 2 instants)")


def test_toe_support_goes_with_the_toes(scene: dict[str, Any]) -> None:
    toe = [1.2, 0.0, 0.0]
    scene["players"][0]["toes"] = dict(left=[toe, None], right=[None, toe])
    scene["players"][0]["toe_support"] = dict(left=[3, 0], right=[0, 2])
    assert check.problems_with(scene) == []
    scene["players"][0]["toe_support"]["left"] = [0, 3]
    assert "toe_support does not say 0" in "; ".join(check.problems_with(scene))


def test_joint_placed_from_the_ball_is_not_measured(scene: dict[str, Any]) -> None:
    player = scene["players"][0]
    player["placed_from_ball"] = [{"joint": 15, "from": 0.0, "to": 0.0}]
    assert any("placed from the ball" in problem for problem in check.problems_with(scene))
    player["support"] = [[2] * 15 + [0, 0], [2] * 16 + [0]]
    assert check.problems_with(scene) == []


def test_only_players_in_the_table_get_a_name() -> None:
    source = Source(
        "made-up", "Made up", "built offline", "made-up", player_names={"passer": "Somebody"})
    verdict = dict(verdict="good", why=[])
    quality = dict(passer_joints=verdict, scorer=verdict)
    added = dict(why={}, scorer_kicking_ankle="left_ankle")
    names = {
        role: describe_player(dict(role=role, times=[], joints=[]), quality, added, source)["name"]
        for role in ("passer", "scorer")}
    assert names == {"passer": "Somebody", "scorer": None}


def test_whole_support_can_be_unknown(scene: dict[str, Any]) -> None:
    scene["players"][0].update(support=None, score=None, miss_cm=None)
    assert check.problems_with(scene) == []


def test_readme_names_every_field() -> None:
    readme = (SCENE_FORMAT / "README.md").read_text()
    names = {name for record in fields.RECORDS for name in get_type_hints(record)}
    assert [name for name in sorted(names) if f"`{name}`" not in readme] == []


@pytest.mark.skipif(not REAL_FILES, reason="scene files are not in git")
@pytest.mark.parametrize("file", REAL_FILES, ids=lambda file: file.stem)
def test_real_file(file: Path) -> None:
    assert check.problems_with(json.loads(file.read_text())) == []
