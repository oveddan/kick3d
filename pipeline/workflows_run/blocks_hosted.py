"""The Python blocks of the new hosted definitions (hosted/*.json).

build.py writes each into its definition, with the functions and constants it uses. The file must
import by itself too: pipeline/workflows_hosted/video/cuts_stream.py takes `run_join_cuts` from here.
Pictures and numbers in, nothing kept. `grid`, `tile`, `green_mask`, `pitch_lines` and
`run_cut_chunk` come from the files build.py puts before this one: without them `run_sheets` and
`run_piece_cuts` work only in their definitions.
"""
import base64
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

Picture = NDArray[np.uint8]  # shape (height, width, 3), BGR
# What the definitions take and give: nested JSON of mixed values, listed in build.py.
Answer = dict[str, Any]
Event = dict[str, Any]  # as the page reads it: `verdict`, `why`, and the numbers of that step
Point = list[float]  # metres on the pitch


# ---- kick3d-sheets: the two sheets of a shot
SHEET_TILE_WIDTH, SHEET_COLUMNS = 480, 2  # pixels; the sheet the picker sees
COARSE_COLUMNS = 6  # the sheet the rough contact frame is picked from
SHEET_QUALITY, COARSE_QUALITY = 85, 88  # of the JPEG, out of 100
TILE_BORDER = 2  # pixels
BLACK, WHITE, YELLOW = (0, 0, 0), (255, 255, 255), (0, 255, 255)  # BGR


def run_sheets(self, pictures: list[str], row: Answer) -> Answer:
    """The two sheets of a shot, and what the picker's rule measures.

    Drawn as live/ and workflows_hosted/clips.py draw them. pictures: JPEGs as text, because a
    picture input is made a JPEG once more on its way in; first those of the coarse sheet, then the
    six of the picker's sheet, then those to measure. row: numbers of the shot, with `frames` and
    `six`, the frame numbers of the first two groups.
    """
    decoded = [cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_COLOR)
               for text in pictures]
    six_start = len(row["frames"])
    measured_start = six_start + len(row["six"])
    tiles = [tile(picture, SHEET_TILE_WIDTH, "tile %d  frame %d" % (number, frame))
             for number, (picture, frame)
             in enumerate(zip(decoded[six_start:measured_start], row["six"]), start=1)]
    numbered = [_draw_number(picture, number)
                for number, picture in enumerate(decoded[:six_start], start=1)]
    coarse_rows = [np.hstack(numbered[first:first + COARSE_COLUMNS])
                   for first in range(0, len(numbered), COARSE_COLUMNS)]
    facts = {name: row[name] for name in ("n", "start", "end", "seconds")}
    return {"sheet": _jpeg_text(grid(tiles, SHEET_COLUMNS), SHEET_QUALITY),
            "coarse": _jpeg_text(np.vstack(coarse_rows), COARSE_QUALITY),
            "shot": {**facts, **_measure_pitch(decoded[measured_start:])}}


def _draw_number(picture: Picture, number: int) -> Picture:
    """A copy with its number in the top left corner and a white border."""
    drawn = picture.copy()
    cv2.rectangle(drawn, (0, 0), (44, 24), BLACK, -1)
    cv2.putText(drawn, str(number), (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, YELLOW, 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(drawn, TILE_BORDER, TILE_BORDER, TILE_BORDER, TILE_BORDER,
                              cv2.BORDER_CONSTANT, value=WHITE)


def _jpeg_text(picture: Picture, quality: int) -> str:
    """The picture as a JPEG in base64."""
    _, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(jpeg.tobytes()).decode()


def _measure_pitch(pictures: list[Picture]) -> dict[str, float]:
    """green: the mean part of a picture that is grass. line_length: of its paint, the middle one.

    Of an even number of pictures the middle one is the upper of the two.
    """
    green = [float((green_mask(picture) > 0).mean()) for picture in pictures]
    line_lengths = sorted(pitch_lines(picture)[1] for picture in pictures)
    return {"green": sum(green) / len(green),
            "line_length": float(line_lengths[len(line_lengths) // 2])}


# ---- kick3d-ball-looks: what two models saw in one picture
def run_find(self, by_detector: list[Answer] | None, by_sam3: list[Answer] | None,
             corner: list[float], place: Answer) -> Answer:
    """What both models saw in one picture, moved to pixels of the whole picture.

    corner: where the crop starts in the picture. by_sam3: None if SAM 3 was not asked.
    """
    finds = []
    for model, seen in (("detector", by_detector), ("sam3", by_sam3)):
        for find in seen or []:
            ring = (np.array(find["ring"]) + corner).round(2).tolist()
            finds.append(dict(find, by=model, ring=ring))
    return {"found": dict(place, finds=finds), "asked_sam3": by_sam3 is not None}


# ---- kick3d-motion-further: the replays that need more pictures
SECONDS_BEFORE, SECONDS_AFTER = 0.5, 0.25  # BEFORE and AFTER in pipeline/live/sequence.py
SLOWER_THAN_OTHERS = 0.85  # speed of a view, 1 is that of the others: pipeline/live/sequence.py


def run_further(self, motion: Event, fps: float) -> Answer:
    """How far out to look at the views that play slower, so that they cover the same time.

    As live/sequence.py. Returns {"further": {shot: [offset back, offset ahead]}}, slow views only.
    """
    back, ahead = -round(SECONDS_BEFORE * fps), round(SECONDS_AFTER * fps)
    further = {}
    for view in motion.get("views") or []:
        speed = view.get("speed")
        if speed and speed < SLOWER_THAN_OTHERS:
            further[str(view["shot"])] = [round(offset / speed + view["shift"])
                                          for offset in (back, ahead)]
    return {"further": further}


# ---- kick3d-piece-cuts: the cuts in a piece of a video. build.py names every function and constant
# of this step, and gives it no imports: hence those inside the functions.
READING_WIDTH = 320  # pixels: a picture is made this small first, then
CUT_FINDER_SIZE = (64, 36)  # pixels: what the cut finder looks at


def run_piece_cuts(self, piece: dict[str, str | int | float]) -> dict[str, list | int | float]:
    """A piece of a video file, as text: decoded here, its own core judged by the cut finder.

    Raises RuntimeError if not every picture could be decoded: never a shot list from half a video.
    """
    import base64
    import os
    import tempfile
    import time
    from types import SimpleNamespace
    started = time.time()
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as file:
        file.write(base64.b64decode(piece["video"]))
    small = [SimpleNamespace(numpy_image=_shrink_for_cut_finder(picture))
             for picture in _read_pictures(file.name)]
    os.unlink(file.name)
    if len(small) != piece["frames"]:
        raise RuntimeError("the piece holds %d pictures and %d could be decoded here"
                           % (piece["frames"], len(small)))
    found = run_cut_chunk(None, [small], piece["first_frame"], piece["core_start"],
                          piece["core_end"], piece["fps"])
    return {"candidates": found["candidates"], "decoded": len(small),
            "seconds": round(time.time() - started, 1)}


def _read_pictures(path: str) -> "Iterator[Picture]":
    """All pictures of a video file, in order."""
    video, count = cv2.VideoCapture(path), 0
    while True:
        is_read, picture = video.read()
        if not is_read:
            break
        count += 1
        yield picture
    video.release()
    if count == 0:  # OpenCV at Roboflow opens AV1 and gives no picture; PyAV there reads it
        import av
        with av.open(path) as container:
            for frame in container.decode(video=0):
                yield frame.to_ndarray(format="bgr24")


def _shrink_for_cut_finder(picture: "Picture") -> "Picture":
    """The picture as the cut finder takes it, made small in the same two steps as elsewhere."""
    height = round(picture.shape[0] * READING_WIDTH / picture.shape[1])
    smaller = cv2.resize(picture, (READING_WIDTH, height), interpolation=cv2.INTER_AREA)
    return cv2.resize(smaller, CUT_FINDER_SIZE, interpolation=cv2.INTER_AREA)


# ---- kick3d-join-cuts: the shots of the whole video
SHORTEST_SHOT = 0.2  # seconds
FEWEST_PICTURES_IN_SHOT = 3


def run_join_cuts(self, candidates: list[list[Any]], fps: float, frames: int) -> Answer:
    """The cuts of all pieces -> shots, each [first frame, last frame, how it begins].

    A cut too soon after the one before is left out (cuts_cloud/run_cloud.py `merge`).
    candidates: [frame, kind], in any order. frames: in the whole video.
    """
    shortest = max(FEWEST_PICTURES_IN_SHOT, int(round(SHORTEST_SHOT * fps)))
    starts = [[0, "start"]]
    for frame, kind in sorted([int(frame), kind] for frame, kind in candidates):
        if frame - starts[-1][0] >= shortest:
            starts.append([frame, kind])
    ends = [frame - 1 for frame, _ in starts[1:]] + [frames - 1]
    return {"shots": [[first, last, kind] for (first, kind), last in zip(starts, ends)]}


# ---- kick3d-combine: the scene for the page
LEFT_HIP, RIGHT_HIP = 11, 12  # numbers of joints
ANKLES = {"left": 15, "right": 16}
TOES = ("left_toe", "right_toe")
AT_CONTACT = 1e-6  # seconds: a ball point this near to contact is the one at contact
NEAR_CONTACT = 0.03  # seconds: a body this near to contact counts as the one at contact
LONGEST_STEP = 0.1  # seconds between two ball points: more is reported as a gap
FROM_MOTION, FROM_ONE_BODY = "the motion", "the one body at contact"


def run_combine(self, motion: Event, body: Event, ball: Event, views: list[Answer],
                fps: float) -> Answer:
    """One kick on one clock, in the shape of passer/README.md.

    It puts parts side by side and measures between them; it works out no new 3D. The kicker has the
    role `scorer`, the name the page already knows. Ball points are only those measured; where a
    speed is not to be shown, `quality` says so.
    """
    kicker, source = _kicker_over_time(motion, body)
    points = _ball_points(ball)
    cameras = [dict(shot=view["shot"], frame=view["contact"], camera=view["camera"])
               for view in views]
    checks = _measure_scene(kicker, source, points, _ball_at_contact(ball), len(views))
    return {"scene": dict(
        units="metres, seconds",
        axes="origin mid goal line, x into the pitch, y along the goal line, z up",
        time_zero="foot meets ball",
        joint_names=motion.get("names") or body.get("names"),
        players=[kicker] if kicker else [],
        ball=points,
        events=[dict(name="shot", t=0.0)],
        cameras=dict(at_shot=cameras),
        quality=_describe_quality(motion, body, ball, source, checks),
        fps=fps)}


def _kicker_over_time(motion: Event, body: Event) -> tuple[Answer | None, str | None]:
    """The kicker as a player of the scene, and where he is from; (None, None) without a body.

    From the motion, else from the one body at contact, at time 0.
    """
    if motion.get("joints"):
        source, times, joints = FROM_MOTION, motion["times"], motion["joints"]
        toes = {toe: motion.get(toe) or [None] * len(times) for toe in TOES}
    elif body.get("joints"):
        source, times, joints = FROM_ONE_BODY, [0.0], [body["joints"]]
        toes = {toe: [body.get(toe)] for toe in TOES}
    else:
        return None, None
    track = [None if points is None else _middle_on_ground(points[LEFT_HIP], points[RIGHT_HIP])
             for points in joints]
    return dict(role="scorer", times=times, joints=joints, **toes, track=track), source


def _middle_on_ground(one: Point | None, other: Point | None) -> list[float] | None:
    """x and y of the middle of two points; None if one is not known."""
    if one is None or other is None:
        return None
    return [round((a + b) / 2, 3) for a, b in zip(one[:2], other[:2])]


def _ball_at_contact(ball: Event) -> Point | None:
    """Where the ball is at contact; None if it was not found there."""
    return (ball.get("contact") or {}).get("position")


def _ball_points(ball: Event) -> list[Answer]:
    """The measured places of the ball, in order of time. The one at contact is time 0."""
    at_contact = _ball_at_contact(ball)
    points = [dict(t=0.0, xyz=at_contact, kind="measured")] if at_contact else []
    for point in ball.get("track") or []:
        if point.get("position") and abs(point["t"]) > AT_CONTACT:
            points.append(dict(t=point["t"], xyz=point["position"], kind="measured"))
    return sorted(points, key=lambda point: point["t"])


def _measure_scene(kicker: Answer | None, source: str | None, points: list[Answer],
                   ball_at_contact: Point | None, view_count: int) -> Answer:
    """What can be said of the parts together: the time they cover, gaps, and foot to ball."""
    times = kicker["times"] if kicker else []
    gaps = [[before["t"], after["t"]] for before, after in zip(points, points[1:])
            if after["t"] - before["t"] > LONGEST_STEP]
    ankle_to_ball = None
    if kicker and ball_at_contact:
        ankle_to_ball = _ankle_nearest_to_ball(kicker, ball_at_contact)
    return dict(kicker_from=source, views_with_camera=view_count,
                starts_at=times[0] if times else None, ends_at=times[-1] if times else None,
                ball_gaps_s=gaps, ankle_to_ball_at_contact=ankle_to_ball)


def _ankle_nearest_to_ball(kicker: Answer, ball_at_contact: Point) -> Answer | None:
    """Which ankle is nearer to the ball at contact, and how far; None if no ankle is known then."""
    nearest = int(np.argmin(np.abs(np.array(kicker["times"]))))
    joints = kicker["joints"][nearest]
    metres = {side: float(np.linalg.norm(np.array(joints[ankle]) - np.array(ball_at_contact)))
              for side, ankle in ANKLES.items() if joints[ankle] is not None}
    if not metres or abs(kicker["times"][nearest]) >= NEAR_CONTACT:
        return None
    side = min(metres, key=metres.get)
    return dict(ankle=side, metres=round(metres[side], 3))


def _describe_quality(motion: Event, body: Event, ball: Event, source: str | None,
                      checks: Answer) -> Answer:
    """Verdicts and reasons of every part, for the page to show beside the scene."""
    launch = ball.get("launch") or {}
    miss_by_shot = {str(view["shot"]): view.get("miss_cm") for view in motion.get("views") or []
                    if view.get("used")}
    return dict(
        note="No reference 3D exists: every number says how well the views agree, "
             "not how right they are.",
        scorer=dict(_verdict_of(body if source == FROM_ONE_BODY else motion),
                    peak_foot_speed=motion.get("peak_foot_speed"), miss_cm_middle=miss_by_shot),
        motion=_verdict_of(motion),
        body_at_contact=_verdict_of(body),
        ball_at_shot=dict(_verdict_of(ball), speed_ms=launch.get("speed_ms"),
                          show_speed=bool(launch.get("use"))),
        scene=checks)


def _verdict_of(event: Event) -> Answer:
    """The verdict of a step and the reasons for it."""
    return dict(verdict=event.get("verdict"), why=event.get("why") or [])
