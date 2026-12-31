"""Each Python block that needs neither a model nor a picture, run by the local engine out of its
definition, gives the known answer. The large ones against stored answers of Roboflow
(tests/workflow_fixtures), the small ones against answers worked out by hand."""
import copy
import itertools
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from tests.workflow_engine import (FIXTURES, Json, Predictions, assert_same, block_alone, kit,
                                   load_definition, load_fixture, run_all_rows, run_one_row,
                                   run_step)

Body = dict[str, Json]                  # the 3D body at contact, as kick3d-body gives it
Namespace = dict[str, Any]              # what the source of a block defines, by name
Joints = NDArray[np.float64]            # shape (17, 3), metres; nan where a joint is not known
Boxes = list[list[float]]               # [left, top, right, bottom] in pixels, one a view
BoxFinder = Callable[[Namespace, dict[str, Json], Body], Boxes]

JOINT_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
               "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
               "left_wrist", "right_wrist", "left_hip", "right_hip",
               "left_knee", "right_knee", "left_ankle", "right_ankle"]
JOINT = {name: index for index, name in enumerate(JOINT_NAMES)}


# ---- the motion and the ball, against what Roboflow answered
def assert_none_left_out(event: dict[str, Json]) -> None:
    """The event says that no joint was left out."""
    assert (event["joints_left_out"], event["joints_left_out_names"]) == (0, [])


def without_left_out(event: dict[str, Json]) -> dict[str, Json]:
    """The event as it was when the answers were stored: since 2026-12-28 it also says which joints
    were left out."""
    return {key: value for key, value in event.items()
            if key not in ("joints_left_out", "joints_left_out_names")}


@pytest.fixture(scope="module")
def kick() -> dict[str, Json]:
    """Four views of De Bruyne's kick: {views, fps}."""
    stored = load_fixture("debruyne_views")
    return dict(views=stored["views"], fps=stored["fps"])


def run_motion(kick: dict[str, Json], body: Body) -> dict[str, Json]:
    """The answer of the motion's definition to these views. body: {} to have it worked out."""
    return run_step("kick3d-motion-further", **kick, sides="window", body=body)


def test_motion_of_four_views_is_the_stored_one(kick: dict[str, Json]) -> None:
    """The motion and the body that Roboflow gave; and how many pictures were used is counted
    rightly."""
    answer, want = run_motion(kick, body={}), load_fixture("motion")
    motion = answer["motion"]
    motion.pop("seconds_in_block")
    assert_none_left_out(motion)
    given = {view["shot"]: view for view in kick["views"]}
    for view in motion["views"]:
        # the stored answer is older than these counts
        assert_pictures_counted(view.pop("pictures"), given[view["shot"]])
    got = dict(motion=without_left_out(motion), body=answer["body"],
               ball_looks=answer["ball_looks"], verdict=answer["verdict"],
               further=answer["further"])
    assert_same(got, dict(motion=want["motion"], body=want["body"], ball_looks=want["ball_looks"],
                          verdict="rough", further={}))


def assert_pictures_counted(counts: dict[str, int], view: dict[str, Json]) -> None:
    """The counts of a view are those of the pictures given for it. view: as in the request."""
    people = view["people"]
    assert counts["asked"] == len(people)
    assert counts["had_people"] == sum(bool(seen) for seen in people.values())
    assert counts["had_camera"] == len(set(people) & set(view["cameras"]))
    assert 0 < counts["accepted"] <= counts["had_camera"]


def test_motion_refuses_one_view(kick: dict[str, Json]) -> None:
    """A single view gives no motion, and the answer says why."""
    one_view = dict(kick, views=kick["views"][:1])
    answer = run_motion(one_view, load_fixture("motion")["body"])
    assert answer["verdict"] == "refused"
    assert answer["motion"]["why"] == ["only 1 view with a camera; at least 2 are needed"]
    assert answer["motion"]["joints"] is None
    assert answer["further"] == {}


@pytest.fixture(scope="module")
def ball_stored() -> dict[str, Json]:
    """The ball of the same kick: what the finders saw, and Roboflow's answers."""
    return load_fixture("ball")


@pytest.fixture(scope="module")
def ball_inputs(kick: dict[str, Json], ball_stored: dict[str, Json]) -> dict[str, Json]:
    """The inputs of kick3d-ball, but for the streaks."""
    stored = load_fixture("motion")
    return dict(kick, motion=stored["motion"], body=stored["body"], finds=ball_stored["finds"])


def test_ball_and_its_speed_before_the_streaks(ball_inputs: dict[str, Json],
                                               ball_stored: dict[str, Json]) -> None:
    """The first of the two calls: the speed, the flight, and where to look for streaks."""
    answer = run_step("kick3d-ball", **ball_inputs, streaks=[])
    assert_none_left_out(answer["ball"])
    assert_same(dict(answer, ball=without_left_out(answer["ball"])),
                dict(ball=ball_stored["ball_without_streaks"], flight=ball_stored["flight"],
                     streak_looks=ball_stored["streak_looks"]))


def test_ball_and_its_speed_with_the_streaks(ball_inputs: dict[str, Json],
                                             ball_stored: dict[str, Json]) -> None:
    """The second call: the streaks along the flight are used for the speed."""
    ball = run_step("kick3d-ball", **ball_inputs, streaks=ball_stored["streaks"])["ball"]
    assert_none_left_out(ball)
    assert_same(without_left_out(ball), ball_stored["ball"])
    assert ball["launch"]["speed_ms"] == 32.8


def test_ball_refuses_without_finds(ball_inputs: dict[str, Json]) -> None:
    """Nobody saw the ball: refused, and nowhere to look for streaks."""
    answer = run_step("kick3d-ball", **dict(ball_inputs, finds=[]), streaks=[])
    assert answer["ball"]["verdict"] == "refused"
    assert answer["flight"] == {}
    assert answer["streak_looks"] == []


# ---- a joint of the contact body that cannot be his: it must not make the box he is looked for in
# where the right wrist was in the page run 20261228-120005-ebd9dc: two shots from one camera place
FAR_POSITION = [15.33, -42.43, 10.01]


def with_joint(body: Body, name: str, position: list[float] | None) -> Body:
    """The body with one joint somewhere else, or not known."""
    changed = copy.deepcopy(body)
    changed["joints"][changed["names"].index(name)] = position
    return changed


def joints_of(body: Body) -> Joints:
    """The joints as an array."""
    unknown = [np.nan] * 3
    return np.array([unknown if joint is None else joint for joint in body["joints"]], float)


@pytest.fixture(scope="module")
def motion_block() -> Namespace:
    """The functions inside the definition's motion block."""
    namespace = {"__name__": "block", "np": np, "cv2": cv2, "itertools": itertools}
    blocks = load_definition("kick3d-motion-further")["dynamic_blocks_definitions"]
    block = next(block for block in blocks if block["manifest"]["block_type"] == "Motion3D")
    exec(compile(block["code"]["run_function_code"], "motion block", "exec"), namespace)
    return namespace


def hosted_boxes(motion_block: Namespace, kick: dict[str, Json], body: Body) -> Boxes:
    """For each view, the first box in which the hosted block looks for the kicker."""
    pose, body3d, _, sequence, _ = motion_block["_live"]()
    # without a person in any picture: only the box is wanted
    shots = [motion_block["_Shot"](dict(view, people={})) for view in kick["views"]]
    boxes, make_box = [], sequence.around

    def make_and_note(*arguments: Any) -> NDArray[np.float64]:
        """In place of `around`: the same box, noted. Its arguments are handed on as they are."""
        boxes.append(make_box(*arguments))
        return boxes[-1]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sequence, "around", make_and_note)
        motion_block["_follow"](sequence, pose, body3d, shots, joints_of(body), {})
    return [box.tolist() for box in boxes]


def laptop_boxes(motion_block: Namespace, kick: dict[str, Json], body: Body) -> Boxes:
    """For each view, the first box in which pipeline/live/sequence.py looks for the kicker."""
    kit.paths()
    import sequence
    boxes = []
    for view in kick["views"]:
        contact_view = dict(shot=view["shot"], frame=view["contact"], range=[0, 10 ** 6],
                            camera=motion_block["_camera"](view["camera"]), score=view["score"])
        shot = sequence.Shot(None, contact_view, joints_of(body), 25.0, None)
        boxes.append(shot.box.tolist())
    return boxes


def box_of_all_joints(motion_block: Namespace, view: dict[str, Json], body: Body) -> list[float]:
    """The box round all known joints of a body as one view sees them."""
    _, body3d, _, sequence, _ = motion_block["_live"]()
    joints = joints_of(body)
    known = joints[~np.isnan(joints[:, 0])]
    camera = motion_block["_camera"](view["camera"])
    pixels = body3d.View(dict(shot=0, people=[], camera=camera, score=1.0)).px(known)
    return sequence.around(pixels, np.ones(len(pixels)), 0.2).tolist()


@pytest.mark.parametrize("boxes", [hosted_boxes, laptop_boxes])
def test_a_far_joint_does_not_make_the_box(motion_block: Namespace, kick: dict[str, Json],
                                           boxes: BoxFinder) -> None:
    """A joint far from the body changes the box no more than a joint that is not known. The box of
    a normal body is that of all its joints."""
    body = load_fixture("motion")["body"]
    with_far_joint = boxes(motion_block, kick, with_joint(body, "right_wrist", FAR_POSITION))
    without_joint = boxes(motion_block, kick, with_joint(body, "right_wrist", None))
    assert len(with_far_joint) == 4
    assert with_far_joint == without_joint
    for view, box in zip(kick["views"], boxes(motion_block, kick, body)):
        assert box == box_of_all_joints(motion_block, view, body)


def test_motion_with_a_far_joint_names_it(kick: dict[str, Json]) -> None:
    """The motion comes out, says what was left out, and gives the body back as it was given."""
    body = with_joint(load_fixture("motion")["body"], "right_wrist", FAR_POSITION)
    answer = run_motion(kick, body)
    motion = answer["motion"]
    assert answer["verdict"] == "rough"
    assert motion["joints_left_out"] == 1
    assert motion["joints_left_out_names"] == ["right_wrist"]
    assert all(view["pictures"]["accepted"] > 0 for view in motion["views"] if view["used"])
    assert_same(answer["body"], body)


def body_of_three(far_joints: tuple[str, ...]) -> Body:
    """A body with only the hips and a knee together, and these joints far away, 1 m apart."""
    body = copy.deepcopy(load_fixture("motion")["body"])
    near_joints = ("left_hip", "right_hip", "left_knee")
    for index, name in enumerate(body["names"]):
        if name in far_joints:
            body["joints"][index] = [FAR_POSITION[0], FAR_POSITION[1] - index, FAR_POSITION[2]]
        elif name not in near_joints:
            body["joints"][index] = None
    return body


def test_motion_refuses_a_body_with_too_few_joints_of_his_own(kick: dict[str, Json]) -> None:
    """Three joints together and four far away: refused, and it says why. Three joints and none far
    away: tried."""
    four_far = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow")
    motion = run_motion(kick, body_of_three(four_far))["motion"]
    assert motion["verdict"] == "refused"
    assert motion["joints"] is None
    assert motion["joints_left_out"] == 4
    assert motion["why"] == [
        "only 3 joints of the 3D body at contact are within 1.5 m of its middle, 4 are too far "
        "off: at least 4 are needed to find him in the pictures"]
    assert [view["pictures"]["accepted"] for view in motion["views"]] == [None] * 4

    none_far = run_motion(kick, body_of_three(()))["motion"]
    assert "too far off" not in str(none_far["why"])


def test_his_own_joints_are_those_within_1_5_m_of_the_hips(motion_block: Namespace) -> None:
    """Measured from the middle of the hips; with one hip only, from the middle of all joints; with
    no joint at all, none is his."""
    body3d = motion_block["_live"]()[1]

    def own(joints: Joints) -> list[str]:
        """The names of the joints taken for his."""
        return [JOINT_NAMES[index] for index in np.flatnonzero(body3d.own(joints))]

    joints = np.full((len(JOINT_NAMES), 3), np.nan)
    joints[JOINT["left_shoulder"]] = [0, 0, 1.4]
    joints[JOINT["right_shoulder"]] = [0, 0.4, 1.4]
    joints[JOINT["left_hip"]] = [0, 0.1, 0.9]
    joints[JOINT["right_hip"]] = [0, 0.3, 0.9]
    without_ankle = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]

    joints[JOINT["left_ankle"]] = [0, 0.2, 0.9 - 1.49]
    assert own(joints) == [*without_ankle, "left_ankle"]
    joints[JOINT["left_ankle"]] = [0, 0.2, 0.9 - 1.51]
    assert own(joints) == without_ankle

    joints[JOINT["right_hip"]] = np.nan
    joints[JOINT["left_ankle"]] = [0, 0.4, 0.1]
    joints[JOINT["nose"]] = [0, 0.4, 30]
    assert own(joints) == ["left_shoulder", "right_shoulder", "left_hip", "left_ankle"]
    assert body3d.nobody_left(joints) is None
    assert own(np.full((len(JOINT_NAMES), 3), np.nan)) == []


def test_ball_is_not_looked_for_round_a_far_ankle(motion_block: Namespace) -> None:
    """An ankle far off is left out and named; if it is the motion's kicking ankle, both ankles of
    the body at contact are used instead."""
    ball, stored = motion_block["_live"]()[4], load_fixture("motion")
    body, motion = stored["body"], stored["motion"]
    far_ankle = with_joint(body, "right_ankle", FAR_POSITION)
    left_ankle = body["joints"][body["names"].index("left_ankle")]
    _, feet = ball.feet_of(far_ankle, None)
    assert [foot.tolist() for foot in feet] == [left_ankle]
    _, feet = ball.feet_of(body, None)
    assert len(feet) == 2
    assert ball.ankles_left_out(far_ankle, None) == dict(
        joints_left_out=1, joints_left_out_names=["right_ankle of the body at contact"])

    kicking_foot, _ = ball.feet_of(body, motion)
    assert kicking_foot == motion["kicking_foot"]
    at_contact = int(np.argmin(np.abs(motion["times"])))
    motion["joints"][at_contact][motion["names"].index(motion["kicking_foot"])] = FAR_POSITION
    kicking_foot, feet = ball.feet_of(body, motion)
    assert kicking_foot is None
    assert len(feet) == 2


def test_one_body_at_contact_is_the_stored_one() -> None:
    """Four views of the contact picture give the recorded body, its joints and its verdict."""
    stored = load_fixture("body")
    body = stored["body"]
    assert_same(run_step("kick3d-body", views=stored["views"]),
                dict(body=body, joints=body["joints"], verdict=body["verdict"]))


# ---- the scene and the cuts
@pytest.mark.parametrize("clip", ["debruyne", "ronaldo", "vinicius"])
def test_combine_gives_the_stored_scene(clip: str) -> None:
    """A motion; a refused motion, so the one body stands in; nothing at all."""
    stored = load_fixture("combine")["clips"][clip]
    assert_same(run_step("kick3d-combine", **stored["inputs"])["scene"], stored["scene"])


def test_join_cuts_of_a_video_gives_its_shots() -> None:
    """11 candidates, two of them 2 pictures apart: 11 shots, not 12."""
    film = load_fixture("debruyne_film")
    answer = run_step("kick3d-join-cuts", candidates=film["candidates"], fps=film["fps"],
                      frames=film["frames"])
    assert_same(answer["shots"], film["shots"])


def test_join_cuts_drops_repeated_and_too_near_cuts() -> None:
    """A shot has at least 0.2 s, 10 pictures here. The candidates are out of order, one is there
    twice, two are too near to another and one is just far enough."""
    candidates = [[50, "dissolve"], [20, "cut"], [29, "cut"], [20, "cut"], [30, "cut"], [9, "cut"]]
    answer = run_step("kick3d-join-cuts", candidates=candidates, fps=50.0, frames=80)
    assert answer["shots"] == [
        [0, 19, "start"], [20, 29, "cut"], [30, 49, "cut"], [50, 79, "dissolve"]]
    answer = run_step("kick3d-join-cuts", candidates=[], fps=25.0, frames=80)
    assert answer["shots"] == [[0, 79, "start"]]


# ---- small blocks of definitions that also hold model steps, by themselves
def test_further_pictures_are_asked_only_of_slow_views() -> None:
    """0.5 s back and 0.25 s ahead at the speed the view plays, moved by its shift. Only for a view
    slower than 0.85."""
    views = [dict(shot=0, speed=1.0, shift=0.0), dict(shot=3, speed=0.5, shift=1.0),
             dict(shot=4, speed=None), dict(shot=5, speed=0.86, shift=0)]
    answer = run_one_row(block_alone("kick3d-motion-further", "further"),
                         motion=dict(views=views), fps=60.0)
    assert answer == {"further": {"3": [-59, 31]}}


def test_view_is_made_only_from_an_accepted_camera() -> None:
    """The kicker's box goes from thousandths of the picture to pixels; without a camera there is no
    view."""
    block = block_alone("contact-to-camera", "view")
    camera = dict(focal=1000.5)
    answer = run_one_row(block, n=4, shot=[100, 200, "cut"], kicker_box=[100, 200, 300, 400],
                         found=dict(accepted=True, frame=112, camera=camera, score=0.7))
    assert_same(answer, {"view": dict(shot=4, contact=112, range=[100, 200], camera=camera,
                                      score=0.7, box=[384.0, 108.0, 768.0, 324.0])})
    answer = run_one_row(block, n=4, shot=[100, 200, "cut"], kicker_box=[1, 2, 3, 4],
                         found=dict(accepted=False))
    assert answer == {"view": {}}


def test_find_moves_outlines_to_the_whole_picture() -> None:
    """An outline in a crop is moved by the crop's corner; it is said whether SAM 3 was asked."""
    block = block_alone("kick3d-ball-looks", "find", dict(place="dictionary"))
    answer = run_all_rows(block, by_detector=[dict(ring=[[1.0, 2.0], [3.25, 4.0]], conf=0.5)],
                          by_sam3=None, corner=[100, 200], place=[dict(shot=1, frame=7)])
    moved = dict(ring=[[101.0, 202.0], [103.25, 204.0]], conf=0.5, by="detector")
    assert_same(answer, [dict(found=dict(shot=1, frame=7, finds=[moved]), asked_sam3=False)])
    answer = run_all_rows(block, by_detector=[], by_sam3=[], corner=[0, 0],
                          place=[dict(shot=1, frame=8)])
    assert_same(answer, [dict(found=dict(shot=1, frame=8, finds=[]), asked_sam3=True)])


# ---- answers of a language model, as text
SHOT_LABEL = dict(description="A player shoots", kind="live_play", framing="wide",
                  pitch_lines_visible="many", kick_visible=True, contact_tile=5, slow_motion=False,
                  confidence=0.9)
UNUSABLE_LABELS = (
    "no JSON",
    json.dumps(dict(SHOT_LABEL, kind="something else")),
    json.dumps(dict(SHOT_LABEL, contact_tile=7)),
    json.dumps(dict(SHOT_LABEL, slow_motion="no")))


def test_a_label_is_read_or_left_empty() -> None:
    """A label is read also out of a code block; an answer that breaks the rules gives none."""
    block = block_alone("kick3d-pick", "label")
    label = {key: value for key, value in SHOT_LABEL.items() if key != "pitch_lines_visible"}
    in_code_block = "```json\n%s\n```" % json.dumps(SHOT_LABEL)
    assert_same(run_one_row(block, answer=in_code_block), dict(label=label, kick_seen=True))
    without_kick = json.dumps(dict(SHOT_LABEL, kick_visible=False, contact_tile=None))
    assert run_one_row(block, answer=without_kick)["kick_seen"] is False
    for unusable in UNUSABLE_LABELS:
        assert run_one_row(block, answer=unusable) == dict(label={}, kick_seen=False)


def shot_judged_no(shot: int, confidence: float) -> dict[str, Json]:
    """The language model's row about a shot in which it sees no kick."""
    return dict(shot=shot, kind="celebration", shows_main_action=False, confidence=confidence,
                reason="no kick")


def test_picks_leave_out_shots_surely_without_the_kick() -> None:
    """Picked: a kick is seen; no confident no; a confident no against a replay full of grass. Left
    out: a confident no; no label."""
    much_grass, little_grass = dict(green=0.6, line_length=1.0), dict(green=0.1, line_length=0.0)
    shots = [dict(n=0, green=0.6, line_length=1.2, seconds=6.0),
             dict(n=1, **little_grass, seconds=2.0),
             dict(n=2, **little_grass, seconds=2.0),
             dict(n=3, **much_grass, seconds=3.0),
             dict(n=4, **much_grass, seconds=3.0)]
    kinds = ("live_play", "celebration", "crowd_bench", "replay")
    labels = [dict(kind=kind, description="shot %d" % shot) for shot, kind in enumerate(kinds)]
    judged = [shot_judged_no(1, 0.9), shot_judged_no(2, 0.6), shot_judged_no(3, 0.9)]
    answer = json.dumps(dict(clusters=[dict(id=1, shots=[0])], main_cluster=1, shots=judged))
    block = block_alone("kick3d-pick", "picks", dict(labels="dictionary", kick_seen="boolean"))
    picks = run_one_row(block, labels=labels + [{}], kick_seen=[True, False, False, False, False],
                        answer=answer, shots=shots)["picks"]
    assert [(pick["shot"], pick["picked"]) for pick in picks] == [
        (0, True), (1, False), (2, True), (3, True), (4, False)]
    assert picks[0]["why"] == "a kick is seen in the shot"
    assert picks[0]["kind"] == "live_play"
    assert picks[1]["why"] == "no kick"
    assert picks[4]["why"] == "no usable answer about the shot"


def test_coarse_contact_is_the_picture_of_the_tile() -> None:
    """Tile 26 of the sheet is picture 113 (Gemini's and Roboflow's own answers of 2026-12-24). No
    tile, or one that is not on the sheet of 36, gives no picture."""
    block = block_alone("kick3d-contact", "coarse")
    frames = load_fixture("debruyne_film")["sheet"]["row"]["frames"]
    answer = run_one_row(block, tile_answer='{"contact_tile": 26, "confidence": 0.92}',
                         frames=frames)
    assert answer == dict(frame=113, confidence=0.92)
    for tile in ("null", "0", "37"):
        tile_answer = '{"contact_tile": %s, "confidence": 0.5}' % tile
        answer = run_one_row(block, tile_answer=tile_answer, frames=frames)
        assert answer == dict(frame=None, confidence=0.5)


def tile_named(tile: int | None) -> str:
    """The language model's answer that contact is in this tile of a sheet; None: in none."""
    return json.dumps(dict(contact_tile=tile, confidence=0.8))


def test_exact_contact_goes_from_tiles_to_a_picture_and_a_box() -> None:
    """47 pictures. The six for the boxes are 0, 9, 18, 28, 37, 46 (3 rows of 2 tiles); the 24 of
    the search are every second one. Without one of the answers there is no picture."""
    block = block_alone("kick3d-contact-exact", "contact")
    # he goes from 0.2..0.4 to 0.4..0.6 of the width of his tile
    boxes = [None, None, [400, 100, 600, 200], [400, 700, 600, 800], None, None]
    # tile 12 of the search is picture 22; the last sheet then starts 13 before it, at 9; its tile
    # 15 is picture 23, half-way from 18 to 28
    given = dict(numbers=list(range(100, 147)), boxes_answer=json.dumps(dict(boxes=boxes)),
                 search_answer=tile_named(12), last_answer=tile_named(15),
                 # the large picture is the upper 4/5 of what was asked about, and shows the right
                 # half of the frame from a quarter down to three quarters
                 kicker_answer=json.dumps(dict(ball="gone", box=[400, 200, 600, 400])),
                 window=[500, 250, 500, 500])
    six_frames = [[100, None], [109, None], [118, [200, 200, 800, 400]],
                  [128, [200, 400, 800, 600]], [137, None], [146, None]]
    kicker_box = [500, 600, 625, 700]
    assert_same(run_one_row(block, **given),
                dict(frame=123, confidence=0.8, kicker_box=kicker_box, why=None, ball="gone",
                     boxes_seen=dict(six_frames=six_frames, contact_frame=[123, kicker_box])))
    # Gemini's other ways to say it; and nobody found in the six frames, which costs nothing
    for change in (dict(kicker_answer='{"box_2d": [400, 200, 600, 400]}'),
                   dict(kicker_answer='[{"box_2d": [400, 200, 600, 400]}, {"box_2d": [1, 1, 9, 9]}]'),
                   dict(kicker_answer='{"box": [null, [400, 200, 600, 400], [1, 1, 9, 9]]}'),
                   dict(boxes_answer="{}")):
        answer = run_one_row(block, **dict(given, **change))
        assert (answer["frame"], answer["kicker_box"]) == (123, kicker_box)

    failures = (
        (dict(search_answer=tile_named(None)), "no contact seen in the stretch"),
        (dict(last_answer=tile_named(None)), "no contact seen in the consecutive frames"),
        # the boxes of the frames on both sides are there, and still none is made up from them
        (dict(kicker_answer='{"box": null}'), "the kicker was not found on the contact frame"),
        # in the row of small pictures
        (dict(kicker_answer='{"box": [850, 200, 950, 400]}'),
         "the kicker was not found on the contact frame"))
    for change, why in failures:
        answer = run_one_row(block, **dict(given, **change))
        assert (answer["frame"], answer["kicker_box"], answer["why"]) == (None, None, why)
    assert answer["boxes_seen"] == dict(six_frames=six_frames, contact_frame=[123, None])


@pytest.mark.parametrize("place", [0, 23, 46])
def test_the_kicker_is_asked_about_on_the_contact_frame_itself(place: int) -> None:
    """Every picture has its own shade: the large one is the contact frame, the small ones are from
    before and after it, as far as there are any. The window stays inside the picture."""
    block = next(block for block in load_definition("kick3d-contact-exact")["dynamic_blocks_definitions"]
                 if block["manifest"]["block_type"] == "KickerPicture")
    picture_made = SimpleNamespace(copy_and_replace=lambda origin_image_data, numpy_image: numpy_image)
    namespace: Namespace = dict(np=np, cv2=cv2, json=json, re=re, WorkflowImageData=picture_made)
    exec(compile(block["code"]["run_function_code"], "kicker picture", "exec"), namespace)
    # the last sheet names a tile whose frame is this one
    namespace["_named_place"] = lambda *_: (place, 0.8, None)
    frames = [SimpleNamespace(numpy_image=np.full((1080, 1920, 3), 5 * shade, np.uint8))
              for shade in range(47)]
    boxes = json.dumps(dict(boxes=[[900, 900, 1000, 1000]] * 6))
    answer = namespace["run_kicker"](None, frames, boxes, "", "", "")
    assert answer["picture"].shape == (900, 1280, 3)
    assert answer["picture"][300, 600, 0] == 5 * place
    around = [min(max(place + away, 0), 46) for away in (-2, -1, 1, 2)]
    assert [answer["picture"][850, 160 + 320 * tile, 0] for tile in range(4)] == [
        5 * shade for shade in around]
    namespace["_named_place"] = lambda *_: (None, 0.8, "no contact")
    assert namespace["run_kicker"](None, frames, boxes, "", "", "")["picture"] is None
    left, top, width, height = answer["window"]
    assert left >= 0 and top >= 0 and left + width <= 1000 and top + height <= 1000


# ---- areas to cut out of a picture
WHOLE_PICTURE = [0, 0, 2e6, 2e6]        # what the blocks give for it: larger than any picture


def areas_of(predictions: Predictions) -> Boxes:
    """Each area as [centre x, centre y, width, height] in pixels."""
    return [[round(area[key], 3) for key in ("x", "y", "width", "height")]
            for area in predictions["predictions"]]


@pytest.mark.parametrize("name", ["kick3d-picture", "kick3d-motion-joints"])
def test_kicker_window_is_a_square_round_his_box(name: str) -> None:
    """2.2 times the longer side, at least 80 pixels; without a box the whole picture."""
    block = block_alone(name, "window", dict(kicker_box="list_of_values"))
    answers = run_all_rows(block, kicker_box=[[100, 100, 200, 300], [500, 500, 510, 520], []])
    assert [areas_of(answer["area"]) for answer in answers] == [
        [[150, 200, 440, 440]], [[505, 510, 80, 80]], [WHOLE_PICTURE]]


def test_given_crop_becomes_an_area() -> None:
    """[left, top, right, bottom] becomes a centre, a width and a height."""
    block = block_alone("kick3d-ball-looks", "area", dict(crop="list_of_values"))
    answer = run_all_rows(block, crop=[[10, 20, 30, 60]])[0]
    assert areas_of(answer["area"]) == [[20, 40, 20, 40]]


# ---- the pose model's answers: made up here from a known place, and found again
KICKER_BOX = [770, 420, 870, 620]
WINDOW_LEFT, WINDOW_TOP, WINDOW_SIDE = 600, 300, 440        # what is cut out round that box
POSE_SIDE = 780                         # pixels of the picture that the pose model is given
KICKER_PIXELS = [                       # in the whole picture, in the order of JOINT_NAMES
    [820, 430], [824, 426], [816, 426], [828, 428], [812, 428],
    [840, 450], [800, 450], [846, 480], [794, 480],
    [850, 505], [790, 505], [834, 510], [806, 510],
    [836, 553], [804, 553], [838, 596], [802, 596]]
TURNS = ("upright", "turned_90", "turned_180", "turned_270")
FULL_HD = dict(offset_x=0, offset_y=0, width=1920, height=1080)


def turned(x: float, y: float, degrees: int) -> tuple[float, float]:
    """Where a point of the pose model's picture is after a turn against the clock."""
    return {0: (x, y),
            90: (y, POSE_SIDE - x),
            180: (POSE_SIDE - x, POSE_SIDE - y),
            270: (POSE_SIDE - y, x)}[degrees]


def pose_answer(degrees: int, moved: float = 0, score: float = 0.8) -> Predictions:
    """What the pose model would say of the kicker, in a picture turned by so much.

    moved: pixels to the right of his place. The joints come in another order than ours.
    """
    points = []
    for index, (name, (x, y)) in enumerate(zip(JOINT_NAMES, KICKER_PIXELS)):
        in_window_x = (x + moved - WINDOW_LEFT) * POSE_SIDE / WINDOW_SIDE
        in_window_y = (y - WINDOW_TOP) * POSE_SIDE / WINDOW_SIDE
        point_x, point_y = turned(in_window_x, in_window_y, degrees)
        points.append({"x": point_x, "y": point_y, "confidence": 0.9, "class_id": index,
                       "class": name})
    man = {"x": 390, "y": 390, "width": 200, "height": 400, "confidence": score, "class_id": 0,
           "class": "player", "detection_id": "a", "keypoints": points[::-1],
           "parent_id": "p", "root_parent_id": "p",
           "parent_origin": FULL_HD, "root_parent_origin": FULL_HD}
    return dict(image=dict(width=POSE_SIDE, height=POSE_SIDE), predictions=[man])


def nothing_seen() -> Predictions:
    """What a model says that finds nothing."""
    return dict(image=dict(width=POSE_SIDE, height=POSE_SIDE), predictions=[])


def run_with_poses(name: str, step: str, **answers: Predictions) -> dict[str, Json]:
    """A block that is given the pose model's four answers about the kicker's window.

    answers: {turn: answer}; for a turn that is not named the model saw nobody.
    """
    models = {turn: answers.get(turn) or nothing_seen() for turn in TURNS}
    block = block_alone(name, step, dict(kicker_box="list_of_values"), TURNS)
    return run_one_row(block, kicker_box=[KICKER_BOX], models=[models])


def furthest_off(pixels: list[list[float]]) -> float:
    """By how many pixels, across or down, any joint is off its known place."""
    return float(np.abs(np.subtract(pixels, KICKER_PIXELS)).max())


@pytest.mark.parametrize("degrees, turn", [(0, "upright"), (90, "turned_90"), (180, "turned_180"),
                                           (270, "turned_270")])
def test_everybody_seen_is_put_back_in_the_picture(degrees: int, turn: str) -> None:
    """The joints are back in the whole picture and in our order, whichever way it was turned."""
    people = run_with_poses("kick3d-motion-joints", "people",
                            **{turn: pose_answer(degrees)})["people"]
    assert len(people) == 1
    assert people[0]["turn"] == degrees
    assert people[0]["score"] == 0.8
    assert furthest_off(people[0]["xy"]) <= 0.011


def test_pick_kicker_takes_the_man_in_the_box() -> None:
    """The same man seen twice counts once, upright first; a man 100 pixels off comes after him; a
    poor score is dropped."""
    answer = run_with_poses(
        "kick3d-picture", "pick", upright=pose_answer(0), turned_90=pose_answer(90),
        turned_180=pose_answer(180, moved=100, score=0.9),
        turned_270=pose_answer(270, moved=50, score=0.04))
    assert [(man["turn"], man["score"]) for man in answer["people"]] == [(0, 0.8), (180, 0.9)]
    assert furthest_off(answer["kicker"]["xy"]) <= 0.11
    # his shins and thighs: 43 pixels down and 2 across, for 0.43 m
    assert answer["pixels_per_metre"] == 100.1
    # 2 m round either ankle, which are 36 pixels apart
    assert areas_of(answer["foot_area"])[0] == pytest.approx([820, 596, 436.4, 436.4], abs=0.1)

    answer = run_with_poses("kick3d-picture", "pick")
    assert answer["people"] == []
    assert answer["kicker"] == {}


# ---- the ball finders' answers
CROP_CORNER = (700, 500)                # left and top, in the whole picture
CROP_SIDE = 300                         # pixels
BALL_BY_THE_FOOT = (850, 606, 22, 24)   # centre and size in pixels of the whole picture


def ball_answer(*boxes: tuple[float, float, float, float], confidence: float = 0.6) -> Predictions:
    """What a detector would say of the crop. boxes: as BALL_BY_THE_FOOT."""
    left, top = CROP_CORNER
    crop = dict(offset_x=left, offset_y=top, width=1920, height=1080)
    found = [{"x": x - left, "y": y - top, "width": width, "height": height,
              "confidence": confidence, "class_id": 0, "class": "ball",
              "detection_id": "b%d" % index, "parent_id": "p", "root_parent_id": "p",
              "parent_origin": crop, "root_parent_origin": crop}
             for index, (x, y, width, height) in enumerate(boxes)]
    return dict(image=dict(width=CROP_SIDE, height=CROP_SIDE), predictions=found)


def pick_ball(detector: Predictions, sam3: Predictions) -> dict[str, Json]:
    """The answer of the block that picks the ball, at 100 pixels a metre: a ball is 22 wide."""
    block = block_alone("kick3d-picture", "ball",
                        dict(kicker="dictionary", pixels_per_metre="float"), ("detector", "sam3"))
    return run_one_row(block, kicker=[dict(xy=KICKER_PIXELS)], pixels_per_metre=[100.0],
                       models=[dict(detector=detector, sam3=sam3)])


def test_pick_ball_takes_the_one_of_a_balls_size_by_the_foot() -> None:
    """One of that size by the foot; one too large; one 3 m away. SAM 3 counts where the detector
    found nothing."""
    too_large, too_far = (830, 600, 80, 80), (1138, 596, 22, 22)
    answer = pick_ball(ball_answer(BALL_BY_THE_FOOT, too_large, too_far), nothing_seen())
    assert [candidate["fits"] for candidate in answer["candidates"]] == [True, False, False]
    assert_same(answer["ball"], dict(centre=[850.0, 606.0], radius=11.0, confidence=0.6,
                                     from_ankle_m=0.16, fits=True, found_by="detector"))

    answer = pick_ball(nothing_seen(), ball_answer(BALL_BY_THE_FOOT, confidence=0.2))
    assert answer["ball"]["found_by"] == "sam3"
    assert answer["ball"]["confidence"] == 0.2
    assert answer["asked_sam3"] is True
    assert pick_ball(nothing_seen(), nothing_seen())["ball"] == {}


def test_sam3_is_asked_by_the_rule() -> None:
    """The crop goes on to SAM 3 never, always, or only if the detector found nothing."""
    block = block_alone("kick3d-ball-looks", "ask",
                        dict(sam3_rule="string", crop="list_of_values"), ("detector",))
    found = ball_answer(BALL_BY_THE_FOOT)
    cases = (("never", nothing_seen(), False),
             ("if nothing", nothing_seen(), True),
             ("if nothing", found, False),
             ("always", found, True))
    for rule, by_detector, is_asked in cases:
        answer = run_one_row(block, models=[dict(detector=by_detector)], sam3_rule=[rule],
                             crop=[[10, 20, 30, 60]])
        assert areas_of(answer["area"]) == ([[20, 40, 20, 40]] if is_asked else [])


def test_a_detectors_box_becomes_an_outline() -> None:
    """Its four corners in the whole picture. Nothing found gives an empty list, not asked gives
    None."""
    block = block_alone("kick3d-ball-looks", "by_detector", dict(crop="list_of_values"), ("found",))

    def outlines(found: Predictions | None) -> list[dict[str, Json]] | None:
        """What the block makes of the detector's answer; None: it was not asked."""
        answer = run_one_row(block, models=[dict(found=found)], crop=[[0, 0, 300, 300]])
        assert set(answer) == {"outlines"}
        return answer["outlines"]

    ring = [[839.0, 594.0], [861.0, 594.0], [861.0, 618.0], [839.0, 618.0]]
    assert_same(outlines(ball_answer(BALL_BY_THE_FOOT)), [dict(ring=ring, conf=0.6)])
    assert outlines(nothing_seen()) == []
    assert outlines(None) is None


# ---- the fixtures themselves
LARGEST_FIXTURE = 200_000               # bytes
LONGEST_TEXT = 400                      # characters
# folders of a machine, names of keys, a Roboflow key, and 60 characters in a row that are no words:
# a key or a picture
PRIVATE_TEXT = (r"/Users/|/home/|/private/|api_key|rf_[A-Za-z0-9]{8}"
           r"|[A-Za-z0-9+/=_-]{60}")


def texts_in(value: Json) -> list[str]:
    """Every text inside a value read from JSON, but for the keys."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return texts_in(list(value.values()))
    if isinstance(value, list):
        return [text for item in value for text in texts_in(item)]
    return []


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.json")), ids=lambda path: path.stem)
def test_fixture_is_small_and_holds_only_numbers_and_words(path: Path) -> None:
    """No picture, no key and no path of somebody's machine gets into git with a fixture."""
    assert path.stat().st_size < LARGEST_FIXTURE
    for text in texts_in(json.loads(path.read_text())):
        assert not re.search(PRIVATE_TEXT, text), text[:80]
        assert len(text) < LONGEST_TEXT, text[:80]
