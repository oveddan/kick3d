"""python -m pytest training/ball_detector/missed_balls/test_guard.py   (no data and no network needed)"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guard import KNOWN_TRAINING_VIDEOS, PULISIC_VIDEO, Rules, reason_to_leave_out  # noqa: E402

RONALDO_VIDEO = "Nt8198a0acA/source.f616.mp4"
SERIE_A_VIDEO = "4ow3pfN9g88/source.mp4"
RULES = Rules(ronaldo_test={RONALDO_VIDEO: {1176}}, hand_marked={PULISIC_VIDEO: {243}},
              label_test={PULISIC_VIDEO: {3300}, RONALDO_VIDEO: {500}}, pulisic_front=(1890, 2796))


@pytest.mark.parametrize("video", [
    "7fq5-PfVlCg/source.f299.mp4", "/some/folder/video/7fq5-PfVlCg/source.f299.mp4",
    "video/_screen/7fq5-PfVlCg.mp4"])
def test_yamal_is_never_used(video: str) -> None:
    assert reason_to_leave_out(video, 1, RULES) == "yamal"


@pytest.mark.parametrize("video, frame, reason", [
    (RONALDO_VIDEO, 1174, "ronaldo test"), (RONALDO_VIDEO, 1178, "ronaldo test"),
    (RONALDO_VIDEO, 1173, None), (RONALDO_VIDEO, 1179, None),
    (RONALDO_VIDEO, 501, "label test picture"),
    (PULISIC_VIDEO, 1890, "pulisic front"), (PULISIC_VIDEO, 2796, "pulisic front"),
    (PULISIC_VIDEO, 1889, None), (PULISIC_VIDEO, 2797, None),
    (PULISIC_VIDEO, 241, "hand-marked"), (PULISIC_VIDEO, 246, None),
    (PULISIC_VIDEO, 3302, "label test picture"),
    (SERIE_A_VIDEO, 1176, None), (SERIE_A_VIDEO, 243, None)])
def test_frames_of_each_rule(video: str, frame: int, reason: str | None) -> None:
    assert reason_to_leave_out(video, frame, RULES) == reason


def test_folder_in_front_of_the_video_changes_nothing() -> None:
    assert reason_to_leave_out("/a/video/" + PULISIC_VIDEO, 243, RULES) == "hand-marked"


def test_copy_under_another_name_is_refused() -> None:
    assert reason_to_leave_out("_dropped/seriea-55089056.mp4", 10, RULES) == "unknown video"


def test_the_vinicius_clip_is_a_known_training_clip_and_still_under_the_rules() -> None:
    vinicius = "PfofPAS4M2I/source.mp4"
    assert KNOWN_TRAINING_VIDEOS == (vinicius,)
    assert reason_to_leave_out("video/" + vinicius, 2578, RULES) is None
    assert reason_to_leave_out(vinicius, 2578, RULES._replace(label_test={vinicius: {2577}})) == "label test picture"
    assert reason_to_leave_out("copy/" + vinicius, 2578, RULES) == "unknown video"
