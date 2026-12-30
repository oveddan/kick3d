"""The shots of the seven clips as this experiment needs them: where the foot meets the ball, how
fast the film plays, and which stretch of the shot is looked at.

Reads the stored run and the hand-checked contact frames; writes nothing. Frame numbers count from 0
at the start of the clip's video.
"""
import json
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "out"

# These are scripts in other folders, not an installed package.
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent / "failures"), str(HERE.parent / "pose")]
import embed_shots  # noqa: E402  (it also makes clips, hosted and film_shots importable)

clips = embed_shots.clips
film_shots = embed_shots.film_shots
RUN = embed_shots.RUN

# A stretch of a shot is never centred on the contact frame: the right offset between two shots
# would then always be 0, and a method that likes full overlap would find it for nothing.
WIDE_BEFORE = 1.5               # seconds of film before contact
WIDE_AFTER = 1.0                # seconds of film after contact
WIDE_SHIFT = 0.4                # seconds; the stretch is moved by up to this, either way
# The run looks for the kicker from 0.5 s before contact to 0.25 s after (0.24 at 25 a second).
NARROW_BEFORE = 0.5
NARROW_AFTER = 0.25
NARROW_TRIM = 0.15              # seconds cut off in all, divided at random between the two ends

CLOSE_VIEW = 0.35               # share of the picture's height the kicker fills; chosen by hand
SLOW_FILM = 0.85                # the run's own limit (SLOW_VIEW in pipeline/live/sequence.py)
BEHIND_GOAL_WORDS = ["behind the goal", "behind-goal", "behind-the-goal", "behind the net",
                     "inside the net", "inside the goal net", "in-goal"]
BOX_UNITS = 1000                # the run's boxes count thousandths of the picture

FrameNumber = int
FrameRange = tuple[FrameNumber, FrameNumber]    # first and last frame, both included


@dataclass(frozen=True)
class Shot:
    """One shot of a clip."""
    clip: str
    number: int                     # counts from 0 within the clip
    first_frame: FrameNumber
    last_frame: FrameNumber
    frames_per_second: float
    is_kick: bool                   # as the run's picking step says
    run_contact: FrameNumber | None         # the run's own contact frame
    checked_contact: FrameNumber | None     # one of the 35 checked by hand
    kicker_box: list[float] | None  # left, top, right, bottom at run_contact; shares of the picture
    speed: float | None             # real seconds in one second of film; None: not known
    description: str

    @property
    def name(self) -> str:
        """Unique over all clips, for file names and dictionary keys."""
        return f"{self.clip}_{self.number}"

    @property
    def contact(self) -> FrameNumber | None:
        """The most trusted contact frame there is."""
        return self.run_contact if self.checked_contact is None else self.checked_contact

    @property
    def known_speed(self) -> float:
        """The stored speed, or real time where none is stored."""
        return self.speed or 1.0


@cache
def all_shots() -> list[Shot]:
    """Every shot of every clip."""
    return [shot for clip in clips.NAME for shot in shots_of_clip(clip)]


def kick_shots() -> list[Shot]:
    """The kick shots with a contact frame."""
    return [shot for shot in all_shots() if shot.is_kick and shot.contact is not None]


def shots_of_clip(clip: str) -> list[Shot]:
    """The shots of one clip, in the order of the video."""
    lines = (RUN / clip / "events.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    cuts = [event for event in events if event["step"] == "cuts"][-1]
    picks = embed_shots.events_by_shot(events, "pick")
    contacts = embed_shots.events_by_shot(events, "contact")
    speeds = stored_speeds(clip)
    return [
        Shot(
            clip=clip,
            number=number,
            first_frame=first_frame,
            last_frame=last_frame,
            frames_per_second=cuts["fps"],
            is_kick=picks[number]["picked"],
            run_contact=contacts.get(number, {}).get("frame"),
            checked_contact=checked_contact(clip, first_frame, last_frame),
            kicker_box=stored_box(clip, number),
            speed=speeds.get(number),
            description=picks[number].get("description") or "",
        )
        for number, (first_frame, last_frame, *_) in enumerate(cuts["shots"])
    ]


def stored_motion(clip: str) -> dict[str, Any]:
    """The run's motion.json, decoded: "motion" is its answer, "given" the joints it was given."""
    return json.loads((RUN / clip / "motion.json").read_text())


def stored_speeds(clip: str) -> dict[int, float]:
    """{shot number: speed} for the views that the run's 3D motion used."""
    views = stored_motion(clip)["motion"].get("views") or []
    return {view["shot"]: view["speed"] for view in views if view["used"]}


def checked_contact(clip: str, first_frame: int, last_frame: int) -> FrameNumber | None:
    """The hand-checked contact frame inside a shot. The weak labels of two clips do not count."""
    if clip in film_shots.WEAK:
        return None
    inside = [frame for frame in film_shots.known(clip) if first_frame <= frame <= last_frame]
    return inside[0] if inside else None


def stored_box(clip: str, number: int) -> list[float] | None:
    """The kicker's box at the run's contact frame, as shares of the picture's width and height."""
    path = RUN / clip / f"trace_{number}.json"
    if not path.is_file():
        return None
    # The middle one of three boxes is the one at the contact frame.
    top, left, bottom, right = json.loads(path.read_text())["box"][1]
    return [side / BOX_UNITS for side in (left, top, right, bottom)]


# ---- which stretch of a shot is looked at
def wide_range(shot: Shot) -> FrameRange:
    """About 2.5 s round the contact frame; round the middle of a shot that has none."""
    middle = (shot.first_frame + shot.last_frame) // 2
    centre = middle if shot.contact is None else shot.contact
    shift = random_numbers(shot, "wide").uniform(-WIDE_SHIFT, WIDE_SHIFT)
    return range_round(shot, centre, WIDE_BEFORE - shift, WIDE_AFTER + shift)


def narrow_range(shot: Shot) -> FrameRange:
    """About 0.6 s round the run's contact frame, where the kicker can be followed."""
    cut_off_before = random_numbers(shot, "narrow").uniform(0, NARROW_TRIM)
    cut_off_after = NARROW_TRIM - cut_off_before
    return range_round(shot, shot.run_contact, NARROW_BEFORE - cut_off_before,
                       NARROW_AFTER - cut_off_after)


def range_round(shot: Shot, centre: FrameNumber, before: float, after: float) -> FrameRange:
    """From `before` seconds ahead of a frame to `after` seconds past it, inside the shot."""
    first = centre - round(before * shot.frames_per_second)
    last = centre + round(after * shot.frames_per_second)
    return max(first, shot.first_frame), min(last, shot.last_frame)


def random_numbers(shot: Shot, purpose: str) -> np.random.Generator:
    """The same numbers in every run, others for each shot and purpose."""
    seed = list(f"{shot.name} {purpose}".encode())
    return np.random.default_rng(seed)


# ---- what kind of view it is
def view_words(shot: Shot) -> str:
    """The view in words: how large the kicker is, whether from behind the goal, slow motion."""
    words = []
    if shot.kicker_box is not None:
        height = shot.kicker_box[3] - shot.kicker_box[1]
        words.append("close" if height > CLOSE_VIEW else "wide")
    if any(phrase in shot.description.lower() for phrase in BEHIND_GOAL_WORDS):
        words.append("behind the goal")
    if shot.known_speed < SLOW_FILM:
        words.append("slow motion")
    return ", ".join(words) or "unknown"
