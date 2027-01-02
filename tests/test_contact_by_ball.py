"""The contact frame from made-up tracks of a ball and two boots."""
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "pipeline/workflows_run"))
import contact_by_ball  # noqa: E402
import contact_by_ball_looks  # noqa: E402
from contact_by_ball import Contact, contact_from_looks  # noqa: E402

FRAMES_PER_SECOND = 50.0
FIRST, LAST, KICK = 1000, 1100, 1060
BALL = 20.0  # pixels wide
GROUND = 500.0  # pixels from the top

Track = Callable[[float], tuple[float, float]]  # a frame -> x, y in pixels


def find(place: tuple[float, float], confidence: float = 0.9) -> dict[str, Any]:
    """One ball as the detector gives it."""
    return dict(xy=list(place), short=BALL, long=BALL, conf=confidence, by="detector")


def make_looks(ball: Track, kicking_ankle: Track, hidden: range = range(0),
               spare: Track | None = None) -> list[dict[str, Any]]:
    """What is seen in every picture. hidden: frames in which no ball is found."""
    random = np.random.default_rng(1)
    looks = []
    for frame in range(FIRST, LAST + 1):
        ankle = np.array(kicking_ankle(frame))
        balls = [] if frame in hidden else [find(tuple(ball(frame) + random.normal(0, 0.6, 2)))]
        if spare:
            balls.append(find(spare(frame)))
        looks.append(dict(
            frame=frame, box=[400, 340, 560, 520], search_box=[400, 340, 560, 520], sam3=False,
            ankles=[ankle.tolist(), [430.0, 480.0]], toes=[(ankle + [14, 12]).tolist(), [450.0, 495.0]],
            balls=balls))
    return looks


def struck(speed_before: float, speed_after: float, kick: int = KICK, start: float = 500.0) -> Track:
    """A ball that rolls along, and is struck at a frame. Speeds in pixels a picture."""
    def ball(frame: float) -> tuple[float, float]:
        since = frame - kick
        return start + since * (speed_before if since < 0 else speed_after), GROUND
    return ball


def swing(ball: Track, kick: int = KICK, speed: float = 9.0) -> Track:
    """An ankle that comes down on the ball at a frame and then stays behind."""
    def ankle(frame: float) -> tuple[float, float]:
        at_ball, _ = ball(kick)
        since = frame - kick
        return at_ball - 22 - abs(since) * speed * (1 if since < 0 else 0.3), GROUND - 12
    return ankle


def contact_of(looks: list[dict[str, Any]], rough: int = KICK) -> Contact:
    """The contact frame of a made-up shot."""
    return contact_from_looks(looks, FRAMES_PER_SECOND, rough)


def assert_found_at(contact: Contact, frame: int, within: int = 1) -> None:
    """The verdict is "found", and the frame and the interval are right."""
    assert contact.verdict == "found", contact.why
    assert abs(contact.frame - frame) <= within
    assert contact.first <= frame <= contact.last


def test_clean_kick() -> None:
    ball = struck(0.5, 30)
    contact = contact_of(make_looks(ball, swing(ball)))
    assert_found_at(contact, KICK)
    assert contact.foot == "left"


def test_rough_frame_half_a_second_off_gives_the_same_frame() -> None:
    ball = struck(0.5, 30)
    looks = make_looks(ball, swing(ball))
    assert {contact_of(looks, KICK + late).frame for late in (-25, 0, 25)} == {
        contact_of(looks).frame}


def test_slow_motion_kick() -> None:
    ball = struck(0.1, 4)
    assert_found_at(contact_of(make_looks(ball, swing(ball, speed=1.5))), KICK, within=2)


def test_dribble_touch_before_the_kick() -> None:
    touch = KICK - 40

    def ball(frame: float) -> tuple[float, float]:
        rolled = struck(1, 5, touch, start=300)
        return rolled(frame) if frame <= KICK else struck(5, 32, KICK, rolled(KICK)[0])(frame)

    def ankle(frame: float) -> tuple[float, float]:
        middle = (touch + KICK) / 2
        return swing(ball, touch)(frame) if frame < middle else swing(ball, KICK)(frame)

    contact = contact_of(make_looks(ball, ankle))
    assert_found_at(contact, KICK)
    assert any(abs(change.moment - touch) <= 2 for change in contact.changes)


def test_two_equal_touches_are_uncertain() -> None:
    touch = KICK - 30

    def ball(frame: float) -> tuple[float, float]:
        rolled = struck(0, 12, touch, start=300)
        return rolled(frame) if frame <= KICK else struck(12, 24, KICK, rolled(KICK)[0])(frame)

    def ankle(frame: float) -> tuple[float, float]:
        middle = (touch + KICK) / 2
        return swing(ball, touch)(frame) if frame < middle else swing(ball, KICK)(frame)

    contact = contact_of(make_looks(ball, ankle), rough=KICK - 15)
    assert contact.verdict == "uncertain"
    assert "two candidates" in contact.why


@pytest.mark.parametrize("hidden", [range(KICK - 1, KICK + 2), range(KICK, KICK + 4)])
def test_ball_hidden_for_some_frames(hidden: range) -> None:
    ball = struck(0.5, 25)
    assert_found_at(contact_of(make_looks(ball, swing(ball), hidden)), KICK, within=2)


def test_ball_hidden_for_long_at_the_kick_is_not_sure() -> None:
    ball = struck(0.5, 10)
    contact = contact_of(make_looks(ball, swing(ball), range(KICK - 7, KICK + 5)))
    assert contact.verdict != "found"


def test_spare_ball_lying_still() -> None:
    ball = struck(0.5, 30)
    looks = make_looks(ball, swing(ball), spare=lambda frame: (640.0, 420.0))
    contact = contact_of(looks)
    assert_found_at(contact, KICK)
    before = contact.evidence.frames < KICK
    assert (contact.evidence.ball[before, 1] > 480).all()


def test_first_time_volley() -> None:
    def ball(frame: float) -> tuple[float, float]:
        since = frame - KICK
        return (500 - 22 * since, GROUND + 10 * since) if since < 0 else (
            500 + 30 * since, GROUND - 8 * since)

    assert_found_at(contact_of(make_looks(ball, swing(ball))), KICK)


def test_steady_turn_of_the_camera_changes_nothing() -> None:
    ball = struck(0.5, 30)
    looks = make_looks(ball, swing(ball))
    still = contact_of(looks)
    for look in looks:
        moved = np.array([7.0 * (look["frame"] - FIRST), 0.0])
        for name in ("ankles", "toes"):
            look[name] = [(np.array(foot) + moved).tolist() for foot in look[name]]
        for each in look["balls"]:
            each["xy"] = (np.array(each["xy"]) + moved).tolist()
    assert contact_of(looks).frame == still.frame


def test_ball_that_bounces_far_from_the_boot_is_no_contact() -> None:
    def ball(frame: float) -> tuple[float, float]:
        return 700 + 2 * (frame - KICK), GROUND - 6 * abs(frame - KICK)

    contact = contact_of(make_looks(ball, lambda frame: (460.0, 480.0)))
    assert contact.verdict == "not found"
    assert contact.frame is None
    assert "no boot" in contact.why


def test_boot_passing_over_a_lying_ball_is_no_contact() -> None:
    contact = contact_of(make_looks(struck(0, 0), swing(struck(0, 0))))
    assert contact.verdict == "not found"
    assert "does not change" in contact.why


def test_no_ball_and_no_kicker() -> None:
    ball = struck(0.5, 30)
    assert "not detected" in contact_of(make_looks(ball, swing(ball), range(FIRST, LAST + 1))).why
    looks = [dict(look, box=None) for look in make_looks(ball, swing(ball))]
    assert "kicker" in contact_of(looks).why


def test_left_and_right_mixed_up_in_some_pictures() -> None:
    ball = struck(0.5, 30)
    looks = make_looks(ball, swing(ball))
    for look in looks[5::4]:
        look["ankles"].reverse()
        look["toes"].reverse()
    assert_found_at(contact_of(looks), KICK)


def test_distance_is_to_the_line_from_ankle_to_toe() -> None:
    measure = contact_by_ball.distance_to_boot
    assert measure(np.array([5.0, 3.0]), [0, 0], [10, 0]) == pytest.approx(3)
    assert measure(np.array([14.0, 3.0]), [0, 0], [10, 0]) == pytest.approx(5)
    assert measure(np.array([3.0, 4.0]), [0, 0], None) == pytest.approx(5)


def test_change_of_speed_within_reach_but_not_at_a_boot_is_uncertain() -> None:
    ball = struck(0.5, 30)
    contact = contact_of(make_looks(ball, lambda frame: (440.0, 480.0)))
    assert contact.verdict == "uncertain"
    assert abs(contact.frame - KICK) <= 1


def test_touch_after_which_the_ball_stays_at_the_boot_is_uncertain() -> None:
    ball = struck(-3, 3)
    contact = contact_of(make_looks(ball, lambda frame: (ball(frame)[0] - 22, GROUND - 12)))
    assert contact.verdict == "uncertain"
    assert "stays" in contact.why


def test_touch_far_from_the_rough_frame_is_uncertain() -> None:
    ball = struck(0.5, 30)
    contact = contact_of(make_looks(ball, swing(ball)), rough=KICK - 40)
    assert contact.verdict == "uncertain"
    assert "rough frame" in contact.why


def test_boot_only_guessed_across_a_hole_is_not_enough() -> None:
    """The line across the hole passes over the ball, but nobody saw the boot there."""
    ball = struck(0.5, 30)

    def through(frame: float) -> tuple[float, float]:
        return ball(KICK)[0] + 9 * (frame - KICK), GROUND

    looks = make_looks(ball, through)
    assert_found_at(contact_of(looks), KICK)
    for look in looks:
        if abs(look["frame"] - KICK) <= 2:
            look["ankles"], look["toes"] = [None, look["ankles"][1]], [None, look["toes"][1]]
    contact = contact_of(looks)
    assert contact.verdict == "uncertain"
    assert "boot is not seen" in contact.why


def test_switch_to_a_spare_ball_is_never_a_sure_contact() -> None:
    """The boot passes over a lying ball and hides it, and another ball is seen in the meantime."""
    lying = struck(0, 0)
    for balls_away in (2, 3, 4, 6):
        looks = make_looks(lying, swing(lying), range(KICK - 5, KICK + 6),
                           spare=lambda frame: (500 + balls_away * BALL, GROUND))
        assert contact_of(looks).verdict != "found"


def test_kick_close_to_either_end_of_what_was_looked_at() -> None:
    for kick in (FIRST + 3, FIRST + 5, LAST - 5, LAST - 3):
        ball = struck(0.5, 30, kick)
        assert_found_at(contact_of(make_looks(ball, swing(ball, kick)), rough=kick), kick)
    for kick in (FIRST, LAST):
        ball = struck(0.5, 30, kick)
        assert contact_of(make_looks(ball, swing(ball, kick)), rough=kick).verdict != "found"


@pytest.mark.parametrize("frames_per_second", [23.976, 25, 30, 50, 60])
def test_every_frame_rate_gives_the_frame(frames_per_second: float) -> None:
    ball = struck(0.5, 30)
    contact = contact_from_looks(make_looks(ball, swing(ball)), frames_per_second, KICK)
    assert_found_at(contact, KICK)


def test_finds_and_boxes_without_a_size() -> None:
    ball = struck(0.5, 30)
    looks = make_looks(ball, swing(ball))
    no_box = [dict(look, box=[5, 5, 5, 5]) for look in looks]
    no_ball = [dict(look, balls=[dict(each, short=0.0, long=0.0) for each in look["balls"]])
               for look in looks]
    for broken in (no_box, no_ball, []):
        assert contact_of(broken).verdict == "not found"


# ---- what is seen in the pictures

def person_at(middle_x: float) -> dict[str, Any]:
    """A person as the pose model gives one, 200 pixels tall."""
    down = np.linspace(400, 600, 17)
    return dict(xy=np.column_stack([np.full(17, middle_x), down]), conf=np.full(17, 0.9), turn=0)


def test_kicker_is_followed_both_ways_and_balls_come_back_in_place(
        monkeypatch: pytest.MonkeyPatch) -> None:
    class Film:
        def grab(self, frames: list[int]) -> dict[int, Any]:
            return {frame: np.full((1080, 1920, 3), frame, np.uint8) for frame in frames}

    def people(picture: Any, box: Any) -> dict[str, Any]:
        frame = int(picture[0, 0, 0])
        another = person_at(1500.0)
        return dict(people=[another, person_at(800.0 + 5 * frame)])

    def ask(name: str, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        ring = [[100, 100], [120, 100], [120, 120], [100, 120]]
        return [dict(found=dict(finds=[dict(ring=ring, conf=0.9, by="detector")]),
                     asked_sam3=False) for _ in inputs["image"]]

    monkeypatch.setattr(contact_by_ball_looks.joints, "look_vitpose", people)
    monkeypatch.setattr(contact_by_ball_looks, "add_toes", lambda looks, pictures: None)
    looks = contact_by_ball_looks.look_at_stretch(Film(), 10, 40, 25, [850, 380, 1000, 620], ask)
    assert [look["frame"] for look in looks] == list(range(10, 41))
    for look in looks:
        assert look["ankles"][0][0] == pytest.approx(800 + 5 * look["frame"])
        # The cut is a square of three of his heights round him, made smaller to be sent.
        box = look["box"]
        half = 1.5 * max(box[2] - box[0], box[3] - box[1])
        left = (box[0] + box[2]) / 2 - half
        scale = max(1.0, 2 * half / 720)
        assert look["balls"][0]["xy"][0] == pytest.approx(left + 110 * scale, abs=3)


# ---- the committed results

EXPERIMENT = Path(__file__).parents[1] / "experiments/contact_by_ball"


def test_tables_follow_from_the_committed_results() -> None:
    sys.path.insert(0, str(EXPERIMENT))
    import score
    clips = json.loads((EXPERIMENT / "clips.json").read_text())
    rows = json.loads((EXPERIMENT / "results.json").read_text())
    text = (EXPERIMENT / "results.md").read_text()
    assert score.clip_table(clips, rows) in text
    assert score.steadiness(rows) in text
    assert score.shot_table(rows) in text
    for clip in clips:
        kept = json.loads((EXPERIMENT / "reference" / (clip["truth"] + ".json")).read_text())
        mine = [row for row in rows if row["clip"] == clip["name"]]
        assert kept == score.reference(clip, kept["video"], mine)
