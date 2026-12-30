"""Reads a stored run of the live chain (one kicker) into the format's parts.

The events are described in app/explorer/README.md; app/explorer/stored_runs.py knows where the runs are.
"""
import json
import sys
from pathlib import Path
from typing import Any

from fields import Ball, BallPoint, BallSpeed, Event, Player, Toes, VideoFile, View
from sources import PROJECT, Source

sys.path.append(str(PROJECT / "app/explorer"))
from stored_runs import file_of_run  # noqa: E402

JsonDict = dict[str, Any]  # Any: decoded JSON
KICKER = "kicker"
KICKING_FOOT_BY_ANKLE = {"left_ankle": "left", "right_ankle": "right"}

# What the run says about its own results, kept as notes.
MOTION_NOTES = ["verdict", "why", "checks", "peak_foot_speed"]
BODY_NOTES = ["verdict", "why", "checks", "doubtful", "n_views"]
BALL_NOTES = ["verdict", "why", "checks", "contact", "launch"]

NOT_STORED = (
    "support is the run's own count of views. A run does not store the pose model's scores or the "
    "miss for each instant, so score and miss_cm are null; and it stores the joints in the "
    "pictures at contact only, so fit_px is known only there.")


class Run:
    """The events of one run."""

    def __init__(self, file: Path) -> None:
        self.events = [json.loads(line) for line in file.read_text().splitlines()]

    def last(self, step: str) -> JsonDict:
        """The last event of a step, or an empty one."""
        found = [event for event in self.events if event["step"] == step]
        return found[-1] if found else {}

    def by_shot(self, step: str) -> dict[int, JsonDict]:
        """The last event of a step for each shot, in the order of the video."""
        found = {event["shot"]: event for event in self.events if event["step"] == step}
        return dict(sorted(found.items()))


def scene_file(source: Source) -> Path:
    """The run's events."""
    file = file_of_run(source.source)
    if file is None:
        raise SystemExit(f"there is no stored run named {source.source}")
    return file


def read_parts(source: Source) -> JsonDict:
    """The parts of the format that depend on the source: video, players, ball, events, ..."""
    run = Run(scene_file(source))
    return dict(
        video=describe_video(run, source.video),
        players=[describe_kicker(run)],
        ball=describe_ball(run.last("ball")),
        events=[Event(name="shot", t=0.0, player=KICKER)],
        views=describe_views(run),
        quality=dict(
            motion=pick(run.last("body3d_seq"), MOTION_NOTES),
            body_at_contact=pick(run.last("body3d"), BODY_NOTES),
            ball=pick(run.last("ball"), BALL_NOTES),
            how_well_seen=NOT_STORED,
        ),
    )


def pick(values: JsonDict, wanted: list[str]) -> JsonDict:
    """Only the wanted entries, where they are there."""
    return {key: values[key] for key in wanted if key in values}


def describe_video(run: Run, path: str) -> VideoFile:
    """The video; its picture size is the one the cameras were solved for."""
    cuts = run.last("cuts")
    camera = next(event["camera"] for event in run.events if event.get("camera"))
    width, height = camera["size"]
    return VideoFile(
        path=path, fps=cuts["fps"], width=width, height=height, frames=cuts["frames_read"])


# ---- The kicker

def describe_kicker(run: Run) -> Player:
    """The one player. Without a 3D motion he has no instants, and the reasons are given."""
    motion, body = run.last("body3d_seq"), run.last("body3d")
    found = bool(motion.get("joints"))
    return Player(
        id=KICKER,
        role=KICKER,
        name=None,
        team=None,
        shirt_number=None,
        kicking_foot=KICKING_FOOT_BY_ANKLE.get(motion.get("kicking_foot")),
        times=motion["times"] if found else [],
        joints=motion["joints"] if found else [],
        toes=describe_toes(motion) if found else None,
        support=motion["joint_views"] if found else None,
        score=None,
        miss_cm=None,
        verdict=motion["verdict"] if found else "refused",
        why=motion["why"] if found else motion.get("why", []) + body.get("why", []),
        doubtful=body.get("doubtful", []),
    )


def describe_toes(motion: JsonDict) -> Toes | None:
    """The toes, or None for a run from before they were looked for."""
    if "left_toe" not in motion:
        return None
    return Toes(left=motion["left_toe"], right=motion["right_toe"])


# ---- The ball

def describe_ball(ball: JsonDict) -> Ball:
    """The ball at contact and in flight. ball: the run's event, or an empty one."""
    points = []
    if ball.get("contact"):
        points.append(BallPoint(t=0.0, xyz=ball["contact"]["position"], kind="measured"))
    for point in ball.get("track") or []:
        points.append(BallPoint(t=point["t"], xyz=point["position"], kind="measured"))
    return Ball(points=points, speed_off_foot=describe_speed(ball))


def describe_speed(ball: JsonDict) -> BallSpeed:
    """The run's speed. It may be shown where the run says so and calls the whole ball good.

    Both are asked for since older runs can say `use` with a rough ball.
    """
    if not ball:
        return BallSpeed(
            metres_per_second=None, verdict=None, show=False,
            why=["this run did not look for the ball"])
    launch = ball.get("launch") or {}
    reasons = [launch.get("why_not"), *ball["why"]]
    return BallSpeed(
        metres_per_second=launch.get("speed_ms"),
        verdict=ball["verdict"],
        show=bool(launch.get("use")) and ball["verdict"] == "good",
        why=[reason for reason in reasons if reason],
    )


# ---- The views

def describe_views(run: Run) -> list[View]:
    """Every shot that shows the kick: those in which the run found a moment of contact."""
    contacts = [
        event for event in run.by_shot("contact").values() if event["frame"] is not None]
    return [describe_view(run, contact, number) for number, contact in enumerate(contacts, 1)]


def describe_view(run: Run, contact: JsonDict, number: int) -> View:
    """One shot, with the cameras the run has for it."""
    shot = contact["shot"]
    motion = run.last("body3d_seq")
    in_motion = next((view for view in motion.get("views", []) if view["shot"] == shot), {})
    solved = run.by_shot("camera").get(shot, {})
    used = bool(motion.get("joints") and in_motion.get("used"))
    pictures = (
        pictures_in_motion(motion["times"], in_motion) if used else picture_at_contact(solved))
    first_frame, last_frame = run.last("cuts")["shots"][shot][:2]
    return View(
        shot=shot,
        title=f"Angle {number}",
        first_frame=first_frame,
        last_frame=last_frame,
        contact_frame=frame_nearest_contact(pictures) if used else contact["frame"],
        speed=(in_motion.get("speed") or 1.0) if used else 1.0,
        used=used,
        why=[] if used else reasons_not_used(in_motion, solved),
        **pictures,
    )


def pictures_in_motion(times: list[float], view: JsonDict) -> JsonDict:
    """The picture and camera shown at each instant of the motion."""
    return dict(times=times, frames=view["frames"], cameras=view["cameras"])


def picture_at_contact(solved: JsonDict) -> JsonDict:
    """The one picture of a shot that has a camera but no part in the motion; or none."""
    if not solved.get("accepted"):
        return dict(times=[], frames=[], cameras=[])
    return dict(times=[0.0], frames=[solved["frame"]], cameras=[pack(solved["camera"])])


def pack(camera: JsonDict) -> list[float]:
    """A camera of a `camera` event as the format's 14 numbers."""
    rotation = camera.get("rotation") or camera["R"]
    rows = [number for row in rotation for number in row]
    return [*camera["position"], *rows, camera["focal"], camera.get("k1", 0.0)]


def frame_nearest_contact(pictures: JsonDict) -> int:
    """The frame shown at the instant nearest to time 0."""
    shown = [
        (abs(time), frame) for time, frame in zip(pictures["times"], pictures["frames"])
        if frame is not None]
    return min(shown)[1]


def reasons_not_used(in_motion: JsonDict, solved: JsonDict) -> list[str]:
    """Why a shot has no part in the motion: the motion's own word first, then the camera's."""
    if in_motion.get("why"):
        return [in_motion["why"]]
    return solved.get("why") or ["there is no 3D motion"]


# ---- What the run saw in the pictures

def read_sightings(source: Source) -> JsonDict:
    """{"joints": {player id: {shot: {frame: 17 pixels}}}, "ball": {shot: {frame: pixels}}}.

    Shots and frames are text, as in JSON. A run keeps the kicker's joints for contact only.
    """
    run = Run(scene_file(source))
    joints = {
        str(view["shot"]): {str(view["frame"]): view["xy"]}
        for view in run.last("body3d").get("views", []) if view.get("xy")
    }
    ball = {
        str(view["shot"]): ball_in_view(view) for view in run.last("ball").get("views") or []}
    return dict(joints={KICKER: joints}, ball=ball)


def ball_in_view(view: JsonDict) -> dict[str, list[list[float]]]:
    """{frame: [the ball's pixel]} at contact and in flight."""
    at_contact = [view] if view.get("at_contact") and view.get("xy") else []
    return {
        str(sighting["frame"]): [sighting["xy"]]
        for sighting in [*at_contact, *(view.get("flight") or [])]
    }
