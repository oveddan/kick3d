"""Step 1: which views to use, from the live run alone. Writes FOLDER/state.json.

A view is used if the live run gave it a camera and found the kicker in it where the other views
have him. If that leaves fewer than ENOUGH_VIEWS camera places, views in which the live run's 3D did not agree
on him are taken as well: its test has no clocks, and clocks_agree.py leaves out those that do not fit. Of two views from one camera place, the one that begins earlier before the shot is used.
"""
import json
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

import quick
from live_run import final_event

SECONDS_BEFORE = 5.0  # of the move that is looked at before the shot
SECONDS_AFTER = 2.5  # and after it, at most: ball_track.py ends the move where the ball ends
SAME_CAMERA_METRES = 3.0  # two camera places this near are one
ENOUGH_VIEWS = 3  # camera places; with fewer, views the live run did not use get a second chance
MOST_VIEWS = 3  # with the cut "views"
EDGE_FRAMES = 1  # left out at a cut
FEWEST_FRAMES_BEFORE = 10  # a view that begins later than this before the shot does not help
# The live run's own estimate of a view's speed is rough (0.93 for a view at full speed): only a
# view well off full speed is taken to be in slow motion.
FULL_SPEED = (0.8, 1.25)
NOT_FOUND = "the live run did not find the kicker in it"


def state_of_view(event: dict, cuts: list, frames_read: int, frames_per_second: float,
                  run_file: Path, video: Path) -> dict[str, Any]:
    """The state for the steps that need one view alone, from its camera event."""
    shot = event["shot"]
    return dict(
        video=str(video), run=str(run_file), frames_per_second=frames_per_second, shots=[shot],
        left_out={}, window=[-SECONDS_BEFORE, SECONDS_AFTER], kick_frame={shot: event["frame"]},
        shot_range={shot: range_of(event, cuts, frames_per_second, 1.0)}, shot_speed={}, cuts=cuts,
        frames_read=frames_read, launch_place=[0.0, 0.0, 0.0], launch_velocity=[0.0, 0.0, 0.0],
        followed=[], scorer_wears_white=False)


def range_of(event: dict, cuts: list, frames_per_second: float, speed: float) -> list[int]:
    """The first and last picture of a view that are looked at."""
    start, end = cuts[event["shot"]][:2]
    return [max(start + EDGE_FRAMES, int(event["frame"] - SECONDS_BEFORE * frames_per_second / speed)),
            min(end - EDGE_FRAMES, int(event["frame"] + SECONDS_AFTER * frames_per_second / speed))]


def make_state(run_file: Path, video: Path) -> dict[str, Any]:
    """The state the other steps start from.

    The live run need not be finished, nor its motion of the kicker have come out: its 3D body at the
    shot is enough. Without the motion all views are taken to be at full speed, and without its ball the
    ball to be between the scorer's feet, until it is looked for.
    """
    events = [json.loads(line) for line in run_file.read_text().splitlines()]
    motion, body, ball, cut_list = (final_event(events, step)
                                    for step in ("body3d_seq", "body3d", "ball", "cuts"))
    is_over = final_event(events, "done") is not None
    if (body or {}).get("verdict") in (None, "refused"):
        raise SystemExit("the live run has no 3D body of the kicker to start from")
    has_no_motion = (motion or {}).get("verdict") == "refused" or (is_over and not motion)
    frames_per_second = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
    cuts = cut_list["shots"]
    cameras = {event["shot"]: event for event in events
               if event["step"] == "camera" and event["accepted"]}
    at_contact = {view["shot"]: view for view in body["views"]}
    in_motion = {view["shot"]: view for view in (motion or dict(views=[]))["views"]}

    def speed_of(shot: int) -> float:
        speed = in_motion.get(shot, {}).get("speed") or 1.0
        return 1.0 if FULL_SPEED[0] <= speed <= FULL_SPEED[1] else speed

    left_out = {}
    ranges = {}
    for shot, event in cameras.items():
        contact = event["frame"]
        ranges[shot] = range_of(event, cuts, frames_per_second, speed_of(shot))
        first = ranges[shot][0]
        if not at_contact.get(shot, {}).get("used"):
            left_out[shot] = NOT_FOUND
        elif contact - first < FEWEST_FRAMES_BEFORE:
            left_out[shot] = "it begins too shortly before the shot"
    chosen: list[int] = []
    candidates = [shot for shot in cameras if shot not in left_out]
    # without `xy` the live run has seen that the kicker is not where it looked
    has_joints = {event["shot"] for event in events if event["step"] == "joints" and event.get("xy")}
    second_chance = [shot for shot, why in left_out.items() if why == NOT_FOUND and shot in has_joints]

    def in_order(shots: list[int]) -> list[int]:
        return sorted(shots, key=lambda each: lead_order(each, cameras, ranges, speed_of))

    for shot in [*in_order(candidates), *in_order(second_chance)]:
        if shot in second_chance and len(set(chosen) - set(second_chance)) >= ENOUGH_VIEWS:
            break
        place = np.array(cameras[shot]["camera"]["position"])
        same = [other for other in chosen if np.linalg.norm(
            place - cameras[other]["camera"]["position"]) < SAME_CAMERA_METRES]
        if same:
            left_out[shot] = "the same camera place as shot %d" % same[0]
        else:
            chosen.append(shot)
            left_out.pop(shot, None)
    if quick.has("views"):
        for shot in chosen[MOST_VIEWS:]:
            left_out[shot] = "three views begin earlier before the shot"
        chosen = chosen[:MOST_VIEWS]
    chosen.sort()
    launch = (ball or {}).get("launch") or {}
    contact_place = ((ball or {}).get("contact") or {}).get("position")
    if contact_place is None:
        contact_place = between_feet(body["joints"])
    return dict(
        video=str(video), run=str(run_file), frames_per_second=frames_per_second,
        shots=chosen, left_out=left_out, window=[-SECONDS_BEFORE, SECONDS_AFTER],
        kick_frame={shot: cameras[shot]["frame"] for shot in chosen},
        shot_range={shot: ranges[shot] for shot in chosen},
        shot_speed={shot: speed_of(shot) for shot in chosen if speed_of(shot) != 1.0},
        cuts=cuts, frames_read=cut_list["frames_read"],
        launch_place=contact_place, launch_velocity=launch.get("velocity") or [0.0, 0.0, 0.0],
        kicking_ankle=(motion or {}).get("kicking_foot"),
        live_has_no_motion=has_no_motion, followed=["scorer"], scorer_wears_white=False,
    )


def between_feet(joints: list) -> list[float]:
    """The middle of the two ankles, or the one that is known, which may be in the air."""
    ankles = [joint for joint in joints[15:17] if joint]
    if not ankles:
        raise SystemExit("the live run's body has no feet, so there is no place to look for the ball")
    return np.mean(ankles, axis=0).tolist()


def path_in_scene(video: Path, project: Path) -> str:
    """How a scene names its video: from the project folder if it is in there, else only by its file name.

    A scene is served and passed on, so it must not tell where else on this machine the video is.
    """
    return str(video.relative_to(project)) if video.is_relative_to(project) else video.name


def packet_times(video: Path) -> list[int]:
    """The time stamp of every picture, in the order they are shown, without decoding any."""
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        return sorted(packet.pts for packet in container.demux(stream) if packet.pts is not None)


def lead_order(shot: int, cameras: dict, ranges: dict, speed_of: Any) -> float:
    """Sorts the view that shows most time before the shot first."""
    return -(cameras[shot]["frame"] - ranges[shot][0]) * speed_of(shot)
