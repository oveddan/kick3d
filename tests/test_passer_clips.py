"""The clip settings of pipeline/passer/, the clock of a view with repeated pictures, and traded limbs.

clip.py reads the environment once, when it is imported, so each case runs in a Python of its own.
Nothing here reads a video or an output folder: the clocks are given by hand.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT = Path(__file__).resolve().parent.parent
PASSER = PROJECT / "pipeline/passer"


def run_in_passer(
        code: str, clip: str | None = None, corrected: str | None = None,
        script: str = "-c") -> subprocess.CompletedProcess[str]:
    """Runs a few lines with pipeline/passer/ on the path. script: the name the code sees itself run by."""
    environment = {
        name: value for name, value in os.environ.items()
        if name not in ("KICK3D_CLIP", "KICK3D_CORRECTED")}
    if clip:
        environment["KICK3D_CLIP"] = clip
    if corrected:
        environment["KICK3D_CORRECTED"] = corrected
    start = f"import sys; sys.path.insert(0, {str(PASSER)!r}); sys.argv = [{script!r}]\n"
    return subprocess.run(
        [sys.executable, "-B", "-c", start + code], env=environment, capture_output=True,
        text=True)


def answer_of(code: str, **settings: str) -> Any:
    """What a few lines print as JSON on their last line."""
    done = run_in_passer("import json\n" + code, **settings)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


# ---- Which clip

SAY_CLIP = (
    "import clip\n"
    "print(json.dumps([clip.CLIP_NAME, clip.CLIP.out.name, str(clip.CLIP.video)]))")


def test_serie_a_is_the_clip_without_a_setting() -> None:
    name, folder, _ = answer_of(SAY_CLIP)
    assert (name, folder) == ("seriea", "out")


@pytest.mark.parametrize("clip", ["yamal", "pulisic", "modric", "ronaldo"])
def test_setting_picks_the_clip_and_its_folder(clip: str) -> None:
    name, folder, video = answer_of(SAY_CLIP, clip=clip)
    assert (name, folder) == (clip, f"out_{clip}")
    assert video != answer_of(SAY_CLIP)[2]


def test_corrected_folder_takes_the_place_of_the_clips_own() -> None:
    folders = answer_of(
        "import clip\n"
        "print(json.dumps([clip.CLIP.out.name, clip.STORED_CLIP.out.name,"
        " clip.CLIP is clip.SERIE_A]))", corrected="out_seriea_shot6")
    assert folders == ["out_seriea_shot6", "out", True]


def test_corrected_folder_of_another_clip_is_refused() -> None:
    done = run_in_passer("import clip", clip="yamal", corrected="out_seriea_shot6")
    assert done.returncode != 0
    assert "KICK3D_CORRECTED=out_seriea_shot6 is set, but the clip is yamal" in done.stderr


# ---- The clocks

# The clip's folder is an empty one, so there is no clocks.json in it.
LATE_WITHOUT_CLOCKS = """
import dataclasses, tempfile, pathlib
import clip
clip.CLIP = dataclasses.replace(clip.CLIP, out=pathlib.Path(tempfile.mkdtemp()))
import clocks
print(json.dumps(clocks.late(clip.CLIP.shots[0])))
"""


def test_missing_clocks_stop_a_step() -> None:
    done = run_in_passer(
        "import json\n" + LATE_WITHOUT_CLOCKS, clip="yamal", script="pipeline/passer/long.py")
    assert done.returncode != 0
    assert "clocks.json is not there. Run window_clocks.py first." in done.stderr


def test_steps_before_the_clocks_run_without_them() -> None:
    late = answer_of(LATE_WITHOUT_CLOCKS, clip="yamal", script="pipeline/passer/long_cameras.py")
    assert late == 0.0


# ---- Repeated pictures

# Shot 7 shows two pictures twice: 98, before the moment the clock counts from (frame 100), and 103.
# Shot 8 has no repeats and is half a picture late.
REPEATED_PICTURES = """
import dataclasses
import clip
clip.CLIP = dataclasses.replace(
    clip.CLIP, shots=(7, 8), clock_zero_frame={7: 100, 8: 200}, clock_zero_time=0.0,
    frames_per_second=50.0, repeated_frames={7: (98, 103)})
import views
views.frames_late = {7: 0.0, 8: 0.5}.get
"""


def test_exact_frame_steps_over_repeated_pictures() -> None:
    frames = answer_of(REPEATED_PICTURES + (
        "print(json.dumps([views.exact_frame(7, pictures / 50) for pictures in range(-3, 6)]))"))
    # One picture for each moment. 98 shows the same as 97, and 103 the same as 102.
    assert frames == pytest.approx([96, 98, 99, 100, 101, 102, 104, 105, 106])


def test_every_new_picture_has_its_own_time_and_comes_back() -> None:
    times, back = answer_of(REPEATED_PICTURES + (
        "frames = [96, 98, 99, 100, 101, 102, 104, 105]\n"
        "times = [views.seconds_from_shot(7, frame) for frame in frames]\n"
        "print(json.dumps([times, [views.nearest_frame(7, time) for time in times]]))"))
    assert times == pytest.approx([picture / 50 for picture in range(-3, 5)])
    assert back == [96, 98, 99, 100, 101, 102, 104, 105]


def test_repeated_picture_has_the_time_of_the_one_before_it() -> None:
    times = answer_of(REPEATED_PICTURES + (
        "frames = [97, 98, 102, 103]\n"
        "print(json.dumps([views.seconds_from_shot(7, frame) for frame in frames]))"))
    assert times == pytest.approx([-0.04, -0.04, 0.04, 0.04])


def test_view_without_repeats_only_follows_its_clock() -> None:
    frames = answer_of(REPEATED_PICTURES + (
        "print(json.dumps([views.exact_frame(8, time) for time in (-0.1, 0, 0.1)]))"))
    assert frames == pytest.approx([194.5, 199.5, 204.5])


def test_view_in_slow_motion_takes_more_pictures_for_the_same_time() -> None:
    # Shot 8 now runs at a quarter of the real speed and is half a picture of the clock late, which
    # is two of its own pictures.
    slow = REPEATED_PICTURES.replace("repeated_frames=", "shot_speed={8: 0.25}, repeated_frames=")
    frames, times = answer_of(slow + (
        "frames = [views.exact_frame(8, time) for time in (-0.1, 0, 0.1)]\n"
        "print(json.dumps([frames, [views.seconds_from_shot(8, frame) for frame in frames]]))"))
    assert frames == pytest.approx([178, 198, 218])
    assert times == pytest.approx([-0.1, 0, 0.1])


def test_camera_fit_takes_a_player_from_the_pictures_round_a_moment() -> None:
    # At a third of the real speed the other men have a pose in every third picture only.
    found = answer_of(
        "import fit_views\n"
        "every, some = set(range(20)), set(range(0, 40, 3))\n"
        "print(json.dumps([\n"
        "    fit_views.pictures_round(10.4, every, 1),\n"
        "    fit_views.pictures_round(10.4, every - {12}, 1),\n"
        "    fit_views.pictures_round(10.4, some, 1 / 3),\n"
        "    fit_views.pictures_round(37.0, some, 1 / 3)]))")
    assert found == [[9, 10, 11, 12], None, [6, 9, 12, 15], None]


def test_line_of_sight_of_another_view_is_not_a_picture_off() -> None:
    # Frame 203.5 of shot 8 is four pictures after the zero of the clock. Shot 7 shows that moment in
    # frame 105, not 104, since 103 is a repeat.
    moment = answer_of(REPEATED_PICTURES + (
        "asked = []\n"
        "views.hips_line = lambda cameras, poses, moment: asked.append(moment)\n"
        "views.hips_lines_of_others({7: {}, 8: {}}, {7: {}, 8: {}}, 8, 203.5)\n"
        "print(json.dumps(asked))"))
    assert moment == pytest.approx([105])


# ---- Limbs that trade places

# A man who runs along x for a second. In the middle third his legs have each other's names, and
# joint_views (here the joint's own number) goes with the joints.
TRADED_LEGS = """
import limb_sides
import numpy as np
RIGHT_SIDE, LEFT_SIDE = -0.15, 0.15  # metres along y
HEIGHTS = [1.6] * 5 + [1.4, 1.4, 1.1, 1.1, 0.9, 0.9, 0.9, 0.9, 0.5, 0.5, 0.1, 0.1]  # metres
def body_at(time):
    body = [[4 * time, 0.0, height] for height in HEIGHTS]
    for joint in range(5, 17):
        is_left = joint % 2 == 1
        body[joint][1] = LEFT_SIDE if is_left else RIGHT_SIDE
        if joint >= 13:  # knees and ankles swing, one leg forward and the other back
            body[joint][0] += (1 if is_left else -1) * 0.3 * np.sin(8 * time)
    return body
times = [step / 50 for step in range(51)]
right = dict(times=times, joints=[body_at(time) for time in times],
             joint_views=[list(range(17)) for _ in times])
legs_exchanged = limb_sides.LEGS_EXCHANGED
traded = dict(right, **{
    name: [[row[joint] for joint in legs_exchanged] if 17 <= instant < 34 else row
           for instant, row in enumerate(right[name])]
    for name in ("joints", "joint_views")})
"""


def test_exchanged_legs_are_put_back_with_their_views() -> None:
    is_same = answer_of(TRADED_LEGS + (
        "made = limb_sides.undo_trades(traded)\n"
        "print(json.dumps([traded == right, made['joints'] == right['joints'],"
        " made['joint_views'] == right['joint_views']]))"))
    assert is_same == [False, True, True]


def test_right_body_and_empty_motion_stay_as_they_are() -> None:
    is_same = answer_of(TRADED_LEGS + (
        "empty = dict(times=[], joints=[], joint_views=[])\n"
        "print(json.dumps([limb_sides.undo_trades(right) == right,"
        " limb_sides.undo_trades(empty) == empty]))"))
    assert is_same == [True, True]


def test_exchanged_shins_follow_the_other_motion() -> None:
    is_same = answer_of(TRADED_LEGS + (
        "made = limb_sides.take_sides_of_legs(traded, right)\n"
        "print(json.dumps([made['joints'] == right['joints'],"
        " made['joint_views'] == right['joint_views']]))"))
    assert is_same == [True, True]
