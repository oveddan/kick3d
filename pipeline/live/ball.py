#!/usr/bin/env python3
"""Step 8: the ball round the kick, in 3D. One `ball` event out.

    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python pipeline/live/ball.py RUN_DIR
        [--finder sam3|detector|both] [--centre centroid|circle] [--video FILE] [--out FILE]
        [--cache DIR]

1. look      In every view with a camera, pictures from 4 before to 12 after contact: a crop round
             the kicking foot goes to SAM 3 ("soccer ball"), or to our own small ball detector, or
             to the detector first and to SAM 3 where that is not good enough (`back_up`).
2. sort out  Masks of the wrong size for a ball there are dropped, and so is whatever stays in one
             place after the kick (a spare ball, the spot).
3. contact   The point near the kicking foot that most views agree on (`at_contact`).
4. flight    One launch speed and direction that the most masks after contact agree with (gravity,
             no drag; `flight`). SAM 3 misses most blurred balls, so streaks along that rough flight
             are then looked for in the pictures themselves (what moved, no model; `streaks`), and
             the flight is worked out again. Then each shared instant on its own.
5. checks    Miss per view, how much the answer moves without each view, and a verdict: good, rough
             or refused (`report`).
See ball.md. Never raises from `place`: it refuses.

This file is also embedded in the hosted Workflow blocks (pipeline/workflows_hosted/motion/build.py), where
only its functions, classes and plain assignments are kept, with numpy, cv2, itertools and body3d.
So nothing outside `TYPE_CHECKING` that the 3D step needs may use another import, and the type hints
are in quotes. The block also replaces `flight`, `streaks` and Python's `range` to run `solve` with
the pictures it has: only `solve` may use `range` in this file.
"""
import argparse
import base64
import hashlib
import itertools
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools" / "keyhelper")]
import client  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ball_centre  # noqa: E402
import body3d  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from typing import Any, TypedDict

    from numpy.typing import NDArray

    Seconds = float
    Metres = float
    ShotNumber = int
    FrameNumber = int                   # in the film
    Instant = int                       # pictures of real time from contact
    FrameRate = float                   # pictures a second
    ColourImage = NDArray[np.uint8]     # shape (height, width, 3), blue-green-red, as OpenCV
    GreyImage = NDArray[np.uint8]       # shape (1080, 1920)
    Change = NDArray[np.float32]        # shape (height, width), how much each pixel changed
    Pixel = NDArray[np.float64]         # shape (2,), x then y, in a 1920x1080 picture
    Outline = NDArray[np.float64]       # shape (points, 2), pixels
    Point3D = NDArray[np.float64]       # shape (3,), metres in the pitch frame
    Velocity = NDArray[np.float64]      # shape (3,), metres a second in the pitch frame
    Ring = list[list[float]]            # an outline as a finder gives it: [[x, y], ...]
    Answer = list[tuple[Ring, float]]   # what a finder saw in a crop: outlines, confidences
    Finder = "Sam | Detector"
    Grab = Callable[[list[FrameNumber]], dict[FrameNumber, ColourImage]]
    ContactView = dict[str, Any]        # shot, frame, camera, score
    BodyEvent = dict[str, Any]          # the body3d event, a JSON tree
    MotionEvent = dict[str, Any]        # the body3d_seq event, a JSON tree
    BallEvent = dict[str, Any]          # the event of this file, a JSON tree
    Row = dict[str, Any]                # what the event says of one view, a JSON tree
    Checks = dict[str, body3d.Check]

    class Look(TypedDict, total=False):
        """One picture to look at, and what was found in it."""
        shot: ShotNumber
        frame: FrameNumber
        t: Seconds                      # real time from contact
        n: Instant
        view: body3d.View
        grey: GreyImage
        crop: list[int] | None          # left, top, right, bottom: pixels at 1920x1080
        scale: tuple[float, float]      # pixels of the film per pixel at 1920x1080
        part: ColourImage | None        # the crop itself, at the film's size
        found: "list[Candidate]"
        seen: int                       # masks that came back, of any size
        by: str                         # who was asked
        unanswered: bool                # the call failed
        sam3: "tuple[list[Candidate], int]"     # the backup's answer

    class Candidate(TypedDict, total=False):
        """One thing in a picture that could be the ball."""
        xy: Pixel                       # its middle
        ray: Point3D                    # the line of sight through it, a unit vector
        conf: float                     # 0 to 1
        short: float                    # its sides, in balls
        long: float
        still: bool                     # not the ball: it stays in one place, or is a boot
        streak: bool                    # found by `streaks`
        look: Look
        ring: Outline | None            # None for a box
        miss: Metres                    # from the last flight it was compared with
        centre: str                     # "circle", or why the middle of the mask is kept
        circle: dict[str, Any]          # what ball_centre.circle said: centre, r, why
        expected: float                 # radius it should have, pixels
        centroid: Pixel                 # the middle of the mask

# Who looks for the ball ---------------------------------------------------------------------------

SAM_URL, SAM_PROMPT = "https://serverless.roboflow.com/sam3/concept_segment", "soccer ball"
SAM_LEAST_CONFIDENCE = 0.1      # confidence from which SAM 3 is to answer
# Our RF-DETR Small and its cut-off, from training/ball_detector/README.md. pipeline/workflows_hosted/build.py looks
# for this line and for SMALL, LARGE as they stand.
DETECTOR, SURE_ENOUGH = "3d-sports/kick-pose-v9-ball-2-rfdetr-small-t1", 0.3  # confidence
FINDERS = ("sam3", "detector", "both")
CENTRES = ("centroid", "circle")
SAM_JPEG_QUALITY, DETECTOR_JPEG_QUALITY = 93, 92    # the cached answers are named by the JPEG
SAM_TIMEOUT = 30                # seconds for a call
DETECTOR_TIMEOUT, LENIENT_TIMEOUT = 30, 10          # the second when there is a backup
RETRY_WAIT = 1                  # seconds
AT_ONCE = 32                    # calls under way at the same time
READERS = 6                     # shots read from the film at the same time

# The pictures looked at ---------------------------------------------------------------------------

BEFORE, AFTER = 4, 12           # pictures of real time looked at round contact
JUST_AFTER = 2                  # the backup looks at contact and this many pictures after it
FULL_SIZE = (1920, 1080)        # pixels, width and height, in which cameras count
CROP_REACH, CROP_GROWTH = 2, 30     # metres round the foot; metres a second, as a hard shot
SMALLEST_HALF_CROP = 100.0      # pixels
SMALLEST_CROP = 32              # pixels: less is outside the picture

# What a ball looks like ---------------------------------------------------------------------------

BALL = 0.22                     # metres across
SMALL, LARGE = 0.45, 1.8        # a mask's narrow side, in balls
BLUR_IN_FLIGHT, BLUR_AT_REST = 0.7, 0.15    # metres it may move while the shutter is open
STILL_PICTURES = 3              # pictures after the kick with something in the same place: no ball
STILL_FROM = 3                  # the first instant after the kick that counts for that
STILL_WITHIN = 0.4              # balls, plus a pixel, for the same place
BOOT_REACH = 0.32               # metres: a mask this close to an ankle is taken for his boot
BOOT_FROM = 2                   # from this instant on
ANKLES = ("left_ankle", "right_ankle")
RAY_LENGTH = 50                 # metres: any length does, only the direction is used

# The ball at contact ------------------------------------------------------------------------------

MOST_FROM_FOOT = 0.60           # metres from the ankle to the ball centre at contact, at most
AGREE_AT_CONTACT = 0.15         # metres: a view further off than this disagrees at contact
LOWEST_AT_CONTACT = -0.1        # metres
LEAST_VIEWS = 2

# The flight ---------------------------------------------------------------------------------------

GRAVITY = np.array([0, 0, -9.81])   # metres a second squared
FASTEST, SLOWEST = 45.0, 4.0    # m/s after the kick
# Metres, as AGREE_AT_CONTACT but in flight: a third of a picture of clock error is already 0.15 m
# at 25 m/s.
AGREE_FLIGHT = 0.25
ROUGH_AGREE_FLIGHT = 2 * AGREE_FLIGHT
LOWEST_IN_FLIGHT = -0.2         # metres
# The flight is fitted again with each of these limits in turn, metres.
FITTING_LIMITS = (ROUGH_AGREE_FLIGHT, 1.5 * AGREE_FLIGHT, AGREE_FLIGHT, AGREE_FLIGHT, AGREE_FLIGHT)
CLOSE_SUPPORT = 0.5             # what a mask right on a flight adds to its confidence
LEAST_IN_FLIGHT = 4             # masks
START_SURE = 0.15               # metres: how well the start is known
START_WEIGHT = 0.1              # metres: a start known this well counts as one sure mask
SOFT_MISS = 0.08                # metres: from about here a mask counts less the further off it is
NOT_ZERO = 1e-9                 # keeps the equations solvable
STREAK_ROUNDS = 2               # of looking for streaks and fitting the flight again

# Streaks: blurred balls found without a model (all chosen by hand) --------------------------------

STREAK_FROM = 2                 # the first instant: nearer to contact the ball is at the boot
STREAK_NEIGHBOUR = 3            # a streak is what differs from the pictures this many away
STREAK_CONFIDENCE = 0.4         # ours, not a model's
STREAK_GATE = (0.5, 5)          # metres round the rough flight at contact, and more a second
SMALLEST_AREA = 20              # pixels: narrower places are not searched
LITTLE_WAY = 0.01               # seconds, before and after, to see which way it flies
LEAST_SIDEWAYS = 0.15           # of its speed that must be across the picture
CHANGE_LEVELS = (40, 24, 15, 9)     # grey levels, the clearest first
STREAK_WIDTH = (0.4, 1.7)       # balls
LEAST_LENGTH = 1.6              # times its width
MOST_MOVEMENT = 2.2             # times what the ball moves in 1/60 s, plus a ball
HALF_MOVEMENT_RATE = 120        # half of that movement takes 1/120 s
LEAST_FILLED = 0.42             # of the box round it
MOST_TURNED = 25                # degrees from the way the ball flies
LEAST_OUTLINE = 5               # points

# The checks and the verdict -----------------------------------------------------------------------

GOOD_VIEWS = 3
GOOD_MISS = 8                   # cm at contact
ANKLE_TO_BALL = (0.12, 0.42)    # metres
LOWEST_CENTRE = 0.03            # metres
GOOD_INSTANTS = 3               # seen by 2 views
START_GAP = 0.25                # metres from the ball at contact to the flight
START_TIMES = np.linspace(-0.01, 0.03, 81)      # seconds round contact in which it may start
SPEED_TOLERANCE = 0.15          # of the speed: the most another way of working it out may differ
LINE_NEEDS = 3                  # points
NOT_GOOD = {
    "miss at contact, cm": "the views disagree on where the ball is at contact",
    "ankle to ball centre, m": "the ball is not where a foot would meet it",
    "ball not in the grass, m": "the ball comes out under the grass",
    "instants in flight": "too few moments of flight seen",
    "ball faster than the ankle, m/s": "the ball comes out slower than the foot",
    "flight starts at the ball, m": "the flight does not start at the ball"}
SAME_PICTURE = 6                # grey levels: two frames that differ by less are the same


# Who looks for the ball: SAM 3 or our detector ----------------------------------------------------

def folder_for_answers(cache: "Path | str | None") -> "Path | None":
    """The folder where a finder keeps its answers, made if it is not there, or None."""
    if not cache:
        return None
    folder = Path(cache)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def file_for_answer(folder: "Path | None", kind: str, jpeg: bytes) -> "Path | None":
    """Where the answer for a picture is kept, or None. kind: the start of the name."""
    if folder is None:
        return None
    return folder / ("%s%s.json" % (kind, hashlib.sha1(jpeg).hexdigest()[:20]))


def as_jpeg(picture: "ColourImage", quality: int) -> bytes:
    """A picture as a JPEG file."""
    return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


class Sam:
    """SAM 3, called through the key helper.

    name, side   what to call it, and the size its crop is brought to, in pixels
    cache        a folder for the answers, so a second run makes no calls; or None
    calls        how many were made
    """
    name, side = "SAM 3", 1008

    def __init__(self, cache: "Path | str | None" = None) -> None:
        self.cache, self.calls, self.lock = folder_for_answers(cache), 0, threading.Lock()

    def masks(self, picture: "ColourImage") -> "Answer":
        """Every soccer ball in a picture: (outline in its pixels, confidence)."""
        jpeg = as_jpeg(picture, SAM_JPEG_QUALITY)
        kept = file_for_answer(self.cache, "", jpeg)
        if kept and kept.is_file():
            return json.loads(kept.read_text())
        found = outlines_in(json.loads(self.request(jpeg)))
        if kept:
            kept.write_text(json.dumps(found))
        return found

    def request(self, jpeg: bytes) -> bytes:
        """SAM 3's answer as it comes, asked twice at most. Raises RuntimeError without one."""
        image = {"type": "base64", "value": base64.b64encode(jpeg).decode()}
        body = json.dumps({"image": image, "model_id": "sam3/sam3_final",
                           "prompts": [{"type": "text", "text": SAM_PROMPT}],
                           "output_prob_thresh": SAM_LEAST_CONFIDENCE,
                           "format": "polygon"}).encode()
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        for is_last in (False, True):
            with self.lock:
                self.calls += 1
            try:
                status, _, raw = client.request("POST", SAM_URL, headers, body, SAM_TIMEOUT)
            except client.KeyHelperError as error:
                if error.refused or is_last:
                    raise RuntimeError("POST /sam3/concept_segment: %s" % error) from error
                continue
            if status == 200:
                return raw
            if is_last or not is_worth_another_try(status):
                raise RuntimeError("POST /sam3/concept_segment: HTTP %d" % status)
            time.sleep(RETRY_WAIT)


def is_worth_another_try(status: int) -> bool:
    """Whether an HTTP status may be better next time: too many calls, or the server's fault."""
    return status == 429 or not 400 <= status < 500


def area_of_ring(ring: "list[list[float]]") -> float:
    """The area inside an outline, in square pixels."""
    return cv2.contourArea(np.array(ring, np.float32))


def outlines_in(answer: "dict[str, Any]") -> "Answer":
    """The largest outline of each thing in SAM 3's answer (its JSON), with the confidence."""
    found = []
    for result in answer["prompt_results"]:
        for prediction in result["predictions"]:
            rings = [ring for ring in prediction.get("masks") or [] if len(ring) >= 3]
            if rings:
                largest = max(rings, key=area_of_ring)
                found.append((largest, float(prediction["confidence"])))
    return found


class Detector:
    """Our fine-tuned RF-DETR in SAM 3's place.

    It gives the same kind of answer, with the four corners of each box as the outline, and gets
    the crop at its own size (`side` is None).

    lenient   when there is a backup: a call that fails or takes too long gives None and is counted
              in `failed`, instead of ending the step
    cache, calls   as for Sam
    """
    name, side = "the detector", None

    def __init__(self, cache: "Path | str | None" = None, lenient: bool = False) -> None:
        self.cache, self.calls, self.lock = folder_for_answers(cache), 0, threading.Lock()
        self.failed, self.lenient = 0, lenient

    def masks(self, picture: "ColourImage") -> "Answer | None":
        """Every ball in a picture: (corners in its pixels, confidence). None if a lenient call
        failed."""
        jpeg = as_jpeg(picture, DETECTOR_JPEG_QUALITY)
        kept = file_for_answer(self.cache, "detector_", jpeg)
        if kept and kept.is_file():
            return json.loads(kept.read_text())
        try:
            predictions = self.ask(base64.b64encode(jpeg))
        except RuntimeError:
            if not self.lenient:
                raise
            with self.lock:
                self.failed += 1
            return None
        found = [(corners_of(one), float(one["confidence"])) for one in predictions]
        if kept:
            kept.write_text(json.dumps(found))
        return found

    def ask(self, body: bytes) -> "list[dict[str, Any]]":
        """The model's predictions (Roboflow's JSON) for a picture in base64.

        By the helper's route for our own projects' models, as in joints.ask. Raises RuntimeError
        without an answer.
        """
        base = client._base()
        if base is None:
            raise RuntimeError("no key helper: set KICK3D_KEYHELPER")
        url = "%s/sdk/serverless.roboflow.com/%s?confidence=%d&overlap=50" % (
            base, DETECTOR, round(100 * SURE_ENOUGH))
        headers = {"X-Keyhelper": "1", "Content-Type": "application/x-www-form-urlencoded"}
        timeout = LENIENT_TIMEOUT if self.lenient else DETECTOR_TIMEOUT
        for is_last in (True,) if self.lenient else (False, True):
            with self.lock:
                self.calls += 1
            try:
                request = urllib.request.Request(url, body, headers)
                with client._OPENER.open(request, timeout=timeout) as response:
                    return json.loads(response.read())["predictions"]
            except urllib.error.HTTPError as error:
                if is_last or (error.code < 500 and error.code != 429):
                    reason = error.read()[:120].decode("utf-8", "replace")
                    raise RuntimeError("the ball detector: HTTP %d %s"
                                       % (error.code, reason)) from error
            except (OSError, ValueError, KeyError) as error:
                if is_last:
                    raise RuntimeError("the ball detector: %s" % str(error)[:150]) from error
            time.sleep(RETRY_WAIT)


def corners_of(prediction: "dict[str, Any]") -> "Ring":
    """The corners of a predicted box, which is given by its middle and size, in pixels."""
    x, y = prediction["x"], prediction["y"]
    half_width, half_height = prediction["width"] / 2, prediction["height"] / 2
    left, right = x - half_width, x + half_width
    top, bottom = y - half_height, y + half_height
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


# Views and pictures -------------------------------------------------------------------------------

def camera_view(shot: "ShotNumber", camera: "dict[str, Any] | list[float]", score: float,
                ) -> "body3d.View":
    """A body3d.View without people, from a camera as JSON.

    camera: by name, or packed as the body3d_seq event has it: position 3, rotation 9, focal, k1.
    """
    if not isinstance(camera, dict):
        camera = dict(position=camera[:3], rotation=np.reshape(camera[3:12], (3, 3)),
                      focal=camera[12], k1=camera[13])
    return body3d.View(dict(shot=shot, camera=camera, people=[], score=score))


def looks(contact_views: "list[ContactView]", seq: "MotionEvent | None", fps: "FrameRate",
          ) -> "list[Look]":
    """Which pictures to look at: {shot, frame, t, n, view} for each.

    A view the sequence did not use has a camera for its contact picture only.
    """
    rows = {row["shot"]: row for row in (seq or {}).get("views", [])
            if row.get("used") and row.get("cameras")}
    found = []
    for view in contact_views:
        row = rows.get(view["shot"])
        if row is None:
            camera = camera_view(view["shot"], view["camera"], view["score"])
            found.append(dict(shot=view["shot"], frame=view["frame"], t=0.0, n=0, view=camera))
        else:
            found += looks_of_view(view, row, seq.get("times") or [], fps)
    return found


def looks_of_view(view: "ContactView", row: "Row", times: "list[Seconds]", fps: "FrameRate",
                  ) -> "list[Look]":
    """The pictures of one view that the sequence used, each once: for the instant it fits best.

    row: what the sequence says of this view. times: of its instants.
    """
    best = {}
    for instant_time, frame, camera in zip(times, row["frames"], row["cameras"]):
        instant = round(instant_time * fps)
        if frame is None or not -BEFORE <= instant <= AFTER:
            continue
        if row.get("repeated"):         # pictures are shown twice: frame numbers are no clock
            seconds = instant_time
        else:
            seconds = (frame - row["contact"] - row["shift"]) * row["speed"] / fps
        distance = abs(seconds - instant_time)
        if frame not in best or distance < best[frame][0]:
            best[frame] = distance, dict(shot=view["shot"], frame=frame, t=float(seconds),
                                         n=instant,
                                         view=camera_view(view["shot"], camera, view["score"]))
    return [look for _, look in best.values()]


def window(look: "Look", foot: "Point3D", size: tuple[int, int]) -> list[int] | None:
    """The crop to search: 2 m round the foot, growing as fast as a hard shot.

    foot: metres. size: width and height of the picture. Returns left, top, right, bottom in pixels
    of a 1920x1080 picture, or None if it is outside the picture. Sets the view's `ppm`.
    """
    look["view"].scale(foot)
    reach = look["view"].ppm * (CROP_REACH + CROP_GROWTH * max(0.0, look["t"]))
    half = max(SMALLEST_HALF_CROP, reach)
    x, y = look["view"].px(foot)
    left, top = max(0, x - half), max(0, y - half)
    right, bottom = min(size[0], x + half), min(size[1], y + half)
    # "not >", so that a place that is not-a-number has no crop
    if not (right - left > SMALLEST_CROP and bottom - top > SMALLEST_CROP):
        return None
    return [int(round(edge)) for edge in (left, top, right, bottom)]


def find(look: "Look", picture: "ColourImage", foot: "Point3D", sam: "Finder") -> None:
    """Look for the ball in one picture, and fill in the look: grey, crop, scale, part, found,
    seen, by. picture: at the film's size. foot: metres."""
    height, width = picture.shape[:2]
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    look["grey"] = grey if (width, height) == FULL_SIZE else cv2.resize(grey, FULL_SIZE)
    look["crop"] = window(look, foot, FULL_SIZE)
    look["scale"] = (width / FULL_SIZE[0], height / FULL_SIZE[1])
    look["part"] = None
    if look["crop"]:
        (left, top, right, bottom), (scale_x, scale_y) = look["crop"], look["scale"]
        look["part"] = picture[int(top * scale_y):int(bottom * scale_y),
                               int(left * scale_x):int(right * scale_x)].copy()
    look["found"], look["seen"] = ask(look, sam)
    look["by"] = sam.name


def ask(look: "Look", sam: "Finder") -> "tuple[list[Candidate], int]":
    """What a finder sees in the crop of a look.

    Returns the masks that could be a ball by size, and how many masks came back. Also notes in the
    look whether the call failed (`unanswered`).
    """
    part = look["part"]
    if part is None:
        return [], 0
    enlarged = 1
    if sam.side:
        enlarged = sam.side / max(part.shape[:2])
        method = cv2.INTER_CUBIC if enlarged > 1 else cv2.INTER_AREA
        part = cv2.resize(part, None, fx=enlarged, fy=enlarged, interpolation=method)
    answer = sam.masks(part)
    look["unanswered"] = answer is None
    masks = answer or []
    (left, top, _, _), (scale_x, scale_y) = look["crop"], look["scale"]
    corner = [int(left * scale_x), int(top * scale_y)]
    candidates = []
    for ring, confidence in masks:
        outline = (np.array(ring, float) / enlarged + corner) / [scale_x, scale_y]
        candidate = candidate_from(outline, confidence, look)
        if candidate is not None:
            # the corners of a box say nothing of the ball's edge
            candidates.append(dict(candidate, ring=outline if sam.side else None))
    return candidates, len(masks)


def candidate_from(outline: "Outline", confidence: float, look: "Look") -> "Candidate | None":
    """A mask as a candidate, or None if it is not of a ball's size. outline: 1920x1080 pixels."""
    moments = cv2.moments(outline.astype(np.float32))
    if moments["m00"] <= 0:
        return None
    middle = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
    short, long = sorted(cv2.minAreaRect(outline.astype(np.float32))[1])
    view = look["view"]
    blur = BLUR_IN_FLIGHT if look["t"] > 0 else BLUR_AT_REST
    # a pixel more, for the edge
    longest = (LARGE * BALL + blur) * view.ppm + 1
    is_ball_wide = SMALL * BALL * view.ppm <= short <= LARGE * BALL * view.ppm + 1
    if not (is_ball_wide and long <= longest):
        return None
    return dict(xy=middle, ray=view.ray(middle), conf=confidence, short=short / (BALL * view.ppm),
                long=long / (BALL * view.ppm), still=False, look=look)


# Sorting out what is not the ball -----------------------------------------------------------------

def mark_still(all_looks: "list[Look]") -> None:
    """Mark whatever is in the same direction from a camera in several pictures well after the
    kick: it is not the ball. The cameras turn, but do not move."""
    for look in all_looks:
        others = [other for other in all_looks if other["shot"] == look["shot"]
                  and other["n"] >= STILL_FROM and other is not look and other["found"]]
        for candidate in look["found"]:
            seen_there = sum(is_seen_in(candidate, other) for other in others)
            candidate["still"] = seen_there >= STILL_PICTURES


def is_seen_in(candidate: "Candidate", other: "Look") -> bool:
    """Whether another picture from the same camera has something in the same direction."""
    view = other["view"]
    pixel = view.px(view.pos + RAY_LENGTH * candidate["ray"])
    nearest = min(np.linalg.norm(pixel - found["xy"]) for found in other["found"])
    return nearest < STILL_WITHIN * BALL * view.ppm + 1


def mark_boots(all_looks: "list[Look]", seq: "MotionEvent | None") -> None:
    """Mark what is at an ankle after the kick: SAM 3 often calls the kicking boot a ball, and a
    boot flies well too. Needs the ankles through the kick, from the sequence."""
    if not seq or not seq.get("joints"):
        return
    ankle_numbers = [seq["names"].index(name) for name in ANKLES]
    for look in all_looks:
        if look["n"] < BOOT_FROM:
            continue
        joints, view = seq["joints"][instant_near(seq, look["t"])], look["view"]
        ankles = [view.px(joints[number]) for number in ankle_numbers if joints[number]]
        for ankle, candidate in itertools.product(ankles, look["found"]):
            at_boot = np.linalg.norm(ankle - candidate["xy"]) < BOOT_REACH * view.ppm
            candidate["still"] = candidate["still"] or bool(at_boot)


def instant_near(seq: "MotionEvent", seconds: "Seconds") -> int:
    """The place of the sequence's instant nearest to a time from contact."""
    return int(np.argmin(np.abs(np.array(seq["times"]) - seconds)))


def moving_candidates(look: "Look") -> "list[Candidate]":
    """What was found in a picture and may be the ball."""
    return [candidate for candidate in look["found"] if not candidate["still"]]


# Streaks: blurred balls along a rough flight ------------------------------------------------------

def streaks(look: "Look", others: "list[Look]", X0: "Point3D", v: "Velocity",
            ) -> "list[Candidate]":
    """Blurred balls near a rough flight, found without a model.

    What is in this picture and not in those 3 before and after (`others`, turned to match), narrow
    as a ball, as long as the ball moves in one picture at most, and pointing along the flight.
    X0, v: the flight's start (metres) and velocity (metres a second).
    """
    search = StreakSearch(look, X0, v)
    if search.is_hopeless:
        return []
    change = change_against(look, others, search)
    if change is None:
        return []
    found = []
    # the clearest first: at a low level a streak runs into the players it passes
    for level in CHANGE_LEVELS:
        for outline in outlines_above(change, level):
            shape = Shape(outline + np.float32([search.left, search.top]))
            if is_like_flying_ball(shape, search):
                found = with_longest(found, shape, look, search.ball_width)
    return found


class StreakSearch:
    """Where and how a blurred ball should be in one picture, all in pixels.

    expected    where the flight puts it         ahead   which way it flies there, a unit vector
    gate        how far from there it may be     left, top, right, bottom   the area searched
    ball_width  of the ball there                movement    how far it moves in 1/60 s
    is_hopeless     nothing can be found: the area is too small, or the ball flies straight at the
                    camera or away from it and leaves no streak
    """

    def __init__(self, look: "Look", start: "Point3D", velocity: "Velocity") -> None:
        """start, velocity: the rough flight. Sets the view's `ppm` for the ball's place."""
        view, seconds = look["view"], look["t"]
        point = path(start, velocity, seconds)
        view.scale(point)
        self.expected = view.px(point)
        ahead = (view.px(point + LITTLE_WAY * velocity) - view.px(point - LITTLE_WAY * velocity))
        length = np.linalg.norm(ahead)
        flies_along_view = length < (LEAST_SIDEWAYS * view.ppm * (2 * LITTLE_WAY)
                                     * np.linalg.norm(velocity))
        gate_at_contact, gate_growth = STREAK_GATE
        self.gate = (gate_at_contact + gate_growth * seconds) * view.ppm
        self.left, self.top = np.maximum(0, self.expected - self.gate - view.ppm).astype(int)
        self.right, self.bottom = np.minimum(
            FULL_SIZE, self.expected + self.gate + view.ppm).astype(int)
        is_too_small = (self.right - self.left < SMALLEST_AREA
                        or self.bottom - self.top < SMALLEST_AREA)
        self.is_hopeless = bool(flies_along_view or is_too_small)
        self.ahead = None if self.is_hopeless else ahead / length
        self.ball_width = BALL * view.ppm
        half_movement = velocity / HALF_MOVEMENT_RATE
        self.movement = np.linalg.norm(view.px(point + half_movement)
                                       - view.px(point - half_movement))


def change_against(look: "Look", others: "list[Look]", search: StreakSearch) -> "Change | None":
    """How much each pixel of the area differs from all other pictures, or None without any.

    The other pictures are turned to match, as the camera turns.
    """
    corner = [search.left, search.top]
    corners = np.array([[search.left, search.top], [search.right, search.top],
                        [search.right, search.bottom], [search.left, search.bottom]], float)
    corners_in_area = (corners - corner).astype(np.float32)
    size = (int(search.right - search.left), int(search.bottom - search.top))
    area = look["grey"][search.top:search.bottom, search.left:search.right]
    here = blurred(area).astype(np.float32)
    far_points = RAY_LENGTH * look["view"].ray(corners)
    change = None
    for other in others:
        view = other["view"]
        corners_there = view.px(view.pos + far_points).astype(np.float32)
        turn = cv2.getPerspectiveTransform(corners_there, corners_in_area)
        there = blurred(cv2.warpPerspective(other["grey"], turn, size))
        difference = np.abs(here - there)
        change = difference if change is None else np.minimum(change, difference)
    return change


def blurred(grey: "GreyImage") -> "GreyImage":
    """A picture with the noise of single pixels taken out."""
    return cv2.GaussianBlur(grey, (3, 3), 0)


def outlines_above(change: "Change", level: int) -> "list[NDArray[np.float32]]":
    """The outlines, in pixels of the area, of everything that changed by more than a level."""
    changed = (change > level).astype(np.uint8)
    closed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    outlines = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return [outline[:, 0].astype(np.float32) for outline in outlines
            if len(outline) >= LEAST_OUTLINE]


class Shape:
    """Something that changed in a picture, in pixels at 1920x1080.

    outline   (points, 2)     middle, width, length   of the narrowest box round it
    """

    def __init__(self, outline: "NDArray[np.float32]") -> None:
        middle, sides, _ = cv2.minAreaRect(outline)
        self.outline = outline
        self.middle = np.array(middle, float)
        self.width, self.length = min(sides) + 1, max(sides) + 1    # with the pixels at the edge


def is_like_flying_ball(shape: Shape, search: StreakSearch) -> bool:
    """Whether a shape has the size, the direction and the place of a blurred ball."""
    ball, (narrowest, widest) = search.ball_width, STREAK_WIDTH
    longest = ball + MOST_MOVEMENT * search.movement
    if not narrowest * ball <= shape.width <= widest * ball:
        return False
    if not LEAST_LENGTH * shape.width <= shape.length <= longest:
        return False
    if cv2.contourArea(shape.outline) < LEAST_FILLED * shape.width * shape.length:
        return False
    centred = shape.outline - shape.outline.mean(0)
    along = np.linalg.svd(centred, full_matrices=False)[2][0]
    if abs(along @ search.ahead) < np.cos(np.radians(MOST_TURNED)):
        return False
    # "not >" and "<=" differ for not-a-number: left as it always was
    return not np.linalg.norm(shape.middle - search.expected) > search.gate


def with_longest(found: "list[Candidate]", shape: Shape, look: "Look", ball_width: float,
                 ) -> "list[Candidate]":
    """The streaks found so far in a look, with a new shape. Of those in one place the longest is
    kept. ball_width: pixels; nearer than that is one place."""
    in_same_place = [np.linalg.norm(streak["xy"] - shape.middle) < ball_width for streak in found]
    same = [streak for streak, is_same in zip(found, in_same_place) if is_same]
    if same and same[0]["long"] * ball_width >= shape.length:
        return found
    elsewhere = [streak for streak, is_same in zip(found, in_same_place) if not is_same]
    new = dict(xy=shape.middle, ray=look["view"].ray(shape.middle), conf=STREAK_CONFIDENCE,
               short=shape.width / ball_width, long=shape.length / ball_width, still=False,
               streak=True, look=look)
    return [*elsewhere, new]


# The ball in 3D at contact ------------------------------------------------------------------------

def off(candidate: "Candidate", point: "Point3D") -> "Metres":
    """How far a candidate is from where a point would be in its picture, in metres there."""
    view = candidate["look"]["view"]
    return float(np.linalg.norm(view.px(point) - candidate["xy"]) / view.ppm)


def shots_of(candidates: "Iterable[Candidate]") -> "set[ShotNumber]":
    """The shots that candidates are from."""
    return {candidate["look"]["shot"] for candidate in candidates}


def meeting_point(one: "Candidate", other: "Candidate") -> "Point3D":
    """Where the lines of sight of two candidates come nearest, in metres."""
    return body3d.meet(one["look"]["view"].pos, one["ray"],
                       other["look"]["view"].pos, other["ray"])


def together(found: "list[Candidate]") -> "tuple[Point3D | None, list[Candidate]]":
    """One point from one mask per view, with body3d's weighing of the lines of sight.

    Returns it with the masks that count for it, or (None, []).
    """
    sightings = [(candidate["look"]["view"], candidate["xy"], candidate["ray"],
                  candidate["conf"] * candidate["look"]["view"].score) for candidate in found]
    point, used = body3d.joint(sightings)
    if point is None:
        return None, []
    used_views = {id(sighting[0]) for sighting in used}
    return point, [candidate for candidate in found
                   if id(candidate["look"]["view"]) in used_views]


def at_contact(all_looks: "list[Look]", feet: "list[Point3D]",
               ) -> "tuple[Point3D | None, list[Candidate]]":
    """The ball at contact: the point by a foot that most views agree on.

    feet: where the ankles are, metres. Returns the point with the masks that count for it, or
    (None, []).
    """
    by_shot = candidates_at_contact(all_looks)
    best_score, best_agreeing = 0.0, []
    for point, foot_distance in points_by_foot(by_shot, feet):
        agreeing = agreeing_candidates(by_shot, point)
        if len(agreeing) < LEAST_VIEWS:
            continue
        score = sum(score_of_view(candidate, miss) for candidate, miss in agreeing) - foot_distance
        if score > best_score:
            best_score, best_agreeing = score, [candidate for candidate, _ in agreeing]
    return together(best_agreeing) if best_agreeing else (None, [])


def candidates_at_contact(all_looks: "list[Look]") -> "dict[ShotNumber, list[Candidate]]":
    """The moving candidates of each shot in its picture of the contact instant."""
    by_shot = {}
    for look in all_looks:
        is_contact = look["n"] == 0
        if is_contact:
            by_shot.setdefault(look["shot"], []).extend(moving_candidates(look))
    return by_shot


def nearest_candidate(candidates: "list[Candidate]", point: "Point3D",
                      ) -> "tuple[Candidate, Metres]":
    """The candidate of one picture that is nearest to a point, and how far off it is."""
    misses = [off(candidate, point) for candidate in candidates]
    smallest_miss = min(misses)
    return candidates[misses.index(smallest_miss)], smallest_miss


def agreeing_candidates(by_shot: "dict[ShotNumber, list[Candidate]]", point: "Point3D",
                        ) -> "list[tuple[Candidate, Metres]]":
    """The nearest candidate of each shot, with its miss: those that miss by less than
    AGREE_AT_CONTACT."""
    nearest = [nearest_candidate(candidates, point)
               for candidates in by_shot.values() if candidates]
    return [(candidate, miss) for candidate, miss in nearest if miss < AGREE_AT_CONTACT]


def score_of_view(candidate: "Candidate", miss: "Metres") -> float:
    """What one agreeing view adds to the score of a point. miss: how far its candidate is off."""
    for_agreeing = 1
    for_confidence = candidate["conf"]
    # squared: a miss of a few cm costs next to nothing, one near the limit all that agreeing gives
    miss_penalty = (miss / AGREE_AT_CONTACT) ** 2
    return for_agreeing + for_confidence - miss_penalty


def points_by_foot(by_shot: "dict[ShotNumber, list[Candidate]]", feet: "list[Point3D]",
                   ) -> "Iterator[tuple[Point3D, Metres]]":
    """Every point near a foot where a candidate of one shot meets one of another, with its
    distance from the nearest foot in metres."""
    for shot, other_shot in itertools.combinations(sorted(by_shot), 2):
        for one, other in itertools.product(by_shot[shot], by_shot[other_shot]):
            point = meeting_point(one, other)
            distance = min(np.linalg.norm(point - foot) for foot in feet)
            # "not >" and "<=" differ for not-a-number: left as it always was
            if not (distance > MOST_FROM_FOOT or point[2] < LOWEST_AT_CONTACT):
                yield point, distance


# The flight ---------------------------------------------------------------------------------------

def path(start: "Point3D", velocity: "Velocity", seconds: "Seconds") -> "Point3D":
    """Where a ball is after a time: gravity, no drag. Metres, and metres a second."""
    return start + velocity * seconds + fall_by_gravity(seconds)


def fall_by_gravity(seconds: "Seconds") -> "Point3D":
    """How far gravity moves a ball in a time, in metres."""
    return GRAVITY * seconds * seconds / 2


def fit(chosen: "list[Candidate]", start: "tuple[Point3D, Metres] | None" = None,
        ) -> "tuple[Point3D, Velocity]":
    """The start and velocity that fit lines of sight at their own times best.

    Each line says two things, so this is linear. chosen: masks; those with a `miss` count less.
    start: a point it starts near, and how well that is known.
    """
    matrix, target = np.zeros((6, 6)), np.zeros(6)
    for candidate in chosen:
        seconds = candidate["look"]["t"]
        weight = candidate["conf"] / (1 + (candidate.get("miss", 0.0) / SOFT_MISS) ** 2)
        # takes away the part of a vector that runs along the line of sight
        across = np.eye(3) - np.outer(candidate["ray"], candidate["ray"])
        design = np.hstack([across, across * seconds])
        camera_place = candidate["look"]["view"].pos
        matrix += weight * design.T @ design
        target += weight * design.T @ (across @ (camera_place - fall_by_gravity(seconds)))
    if start is not None:
        start_point, uncertainty = start
        weight = (START_WEIGHT / uncertainty) ** 2
        matrix[:3, :3] += weight * np.eye(3)
        target[:3] += weight * start_point
    solution = np.linalg.solve(matrix + NOT_ZERO * np.eye(6), target)
    return solution[:3], solution[3:]


def flight(all_looks: "list[Look]", start: "Point3D",
           ) -> "tuple[Point3D | None, Velocity | None, list[Candidate]]":
    """The launch that most masks after contact agree with.

    start: about where the ball is at contact, metres. Returns the start, the velocity and the
    masks used, or (None, None, []). Leaves each mask's `miss` from the flight.
    """
    seen = [(look, moving_candidates(look)) for look in all_looks if look["n"] >= 1]
    rough = rough_velocity(seen, start)
    if rough is None:
        return None, None, []
    point, velocity = start, rough
    for limit in FITTING_LIMITS:
        chosen, _ = masks_on_flight(seen, point, velocity, limit)
        if len(shots_of(chosen)) < LEAST_VIEWS or len(chosen) < LEAST_IN_FLIGHT:
            return None, None, []
        point, velocity = fit(chosen, (start, START_SURE))
    chosen, _ = masks_on_flight(seen, point, velocity, AGREE_FLIGHT)
    return point, velocity, chosen


def masks_on_flight(seen: "list[tuple[Look, list[Candidate]]]", start: "Point3D",
                    velocity: "Velocity", limit: "Metres") -> "tuple[list[Candidate], float]":
    """The nearest mask of each picture that is within a limit of a flight, and their support.

    Notes in the nearest masks how far off they are (`miss`): `fit` weighs them by it.
    """
    chosen, support_of_each = [], []
    for look, candidates in seen:
        if not candidates:
            continue
        nearest, miss = nearest_candidate(candidates, path(start, velocity, look["t"]))
        nearest["miss"] = miss
        if miss < limit:
            chosen.append(nearest)
            # what a mask gets for being close shrinks to nothing at the limit
            miss_penalty = CLOSE_SUPPORT * (miss / limit) ** 2
            support_of_each.append(nearest["conf"] + CLOSE_SUPPORT - miss_penalty)
    return chosen, sum(support_of_each)


def rough_velocity(seen: "list[tuple[Look, list[Candidate]]]", start: "Point3D",
                   ) -> "Velocity | None":
    """Of all launches through two masks of one instant, the one with the most support, or None."""
    best_support, best = 0.0, None
    for velocity in possible_velocities(seen, start):
        chosen, support = masks_on_flight(seen, start, velocity, ROUGH_AGREE_FLIGHT)
        if support > best_support and len(shots_of(chosen)) >= LEAST_VIEWS:
            best_support, best = support, velocity
    return best


def possible_velocities(seen: "list[tuple[Look, list[Candidate]]]", start: "Point3D",
                        ) -> "Iterator[Velocity]":
    """The launch velocities from `start` to where two masks of one instant meet, if a ball can fly
    like that."""
    by_instant = {}
    for look, candidates in seen:
        by_instant.setdefault(look["n"], []).append(candidates)
    for instant, candidates_of_looks in by_instant.items():
        if instant < 2:                 # too near to contact to tell a speed
            continue
        for of_one, of_other in itertools.combinations(candidates_of_looks, 2):
            for one, other in itertools.product(of_one, of_other):
                point = meeting_point(one, other)
                seconds = (one["look"]["t"] + other["look"]["t"]) / 2
                velocity = (point - start - fall_by_gravity(seconds)) / seconds
                # "not <" and ">=" differ for not-a-number: left as it always was
                if (SLOWEST < np.linalg.norm(velocity) < FASTEST
                        and not point[2] < LOWEST_IN_FLIGHT):
                    yield velocity


# SAM 3 as a backup for the detector ---------------------------------------------------------------

def back_up(todo: "list[Look]", feet: "list[Point3D]", seq: "MotionEvent | None", sam: "Sam",
            pool: "ThreadPoolExecutor") -> "dict[str, Any]":
    """Ask SAM 3 where the detector was not good enough, and add its masks to the detector's.

    It is asked for the pictures the detector gave no answer for (a failed call), and then, round
    contact, in each view that has no ball there or one that the other views do not agree with. If
    then fewer than two views agree, SAM 3 does it all, as if there were no detector.
    Returns fired; views: those asked about because of their ball; everything; and failed: why SAM
    3 gave nothing, or None.
    """
    lost = [look for look in todo if look.get("unanswered")]
    about = dict(fired=bool(lost), views=[], everything=False, failed=None)
    try:
        add_answers(lost, sam, pool)
        at_foot = {look["shot"] for look in todo if look["n"] == 0 and look["crop"]}
        about["views"] = sorted(at_foot - agreeing_shots(todo, feet, seq))
        if about["views"]:
            about["fired"] = True
            add_answers([look for look in todo if look["shot"] in about["views"]
                         and 0 <= look["n"] <= JUST_AFTER], sam, pool)
            if len(agreeing_shots(todo, feet, seq)) < LEAST_VIEWS:
                add_answers(todo, sam, pool)
                for look in todo:
                    look["found"], look["seen"] = look["sam3"]
                    look["by"] = sam.name
                about["everything"] = True
    except RuntimeError as error:           # what the detector found still stands
        about["failed"] = str(error)[:200]
    return about


def agreeing_shots(todo: "list[Look]", feet: "list[Point3D]", seq: "MotionEvent | None",
                   ) -> "set[ShotNumber]":
    """The shots that agree on a ball at contact, after sorting out what is not the ball."""
    mark_still(todo)
    mark_boots(todo, seq)
    _, used = at_contact(todo, feet)
    return shots_of(used)


def add_answers(some_looks: "list[Look]", sam: "Sam", pool: "ThreadPoolExecutor") -> None:
    """Ask SAM 3 for pictures it has not seen, and add what it finds to them."""
    new = [look for look in some_looks if "sam3" not in look]
    # all answers first: if one call fails, none is added
    answers = list(pool.map(ask, new, itertools.repeat(sam)))
    for look, (found, seen) in zip(new, answers):
        look["sam3"] = found, seen
        look.update(found=look["found"] + found, seen=look["seen"] + seen,
                    by="the detector and SAM 3")


# The centre of the whole ball ---------------------------------------------------------------------

def feet_at(look: "Look", seq: "MotionEvent | None") -> "list[tuple[Pixel, Pixel]]":
    """The (ankle, toe) of the feet the sequence has at a picture's time, in its pixels; the ankle
    twice where there is no toe."""
    if not seq:
        return []
    instant, view = instant_near(seq, look["t"]), look["view"]
    feet = []
    for side in ("left", "right"):
        ankle = seq["joints"][instant][seq["names"].index(side + "_ankle")]
        toes = seq.get(side + "_toe") or [None] * len(seq["times"])
        if ankle:
            ankle_pixel = view.px(ankle)
            toe = toes[instant]
            feet.append((ankle_pixel, view.px(toe) if toe else ankle_pixel))
    return feet


def recentre(todo: "list[Look]", feet: "list[Point3D]", seq: "MotionEvent | None") -> None:
    """Move the masks from contact on to the centre of the whole ball, where that can be told.

    A first pass with the centroids says how far off the ball is, so how large it must look. The
    centre is that of the circle that fits the edge of the mask (ball_centre.py). A box of the
    detector has no edge: its middle stays. Leaves in each mask `centre`: circle, or why not.
    """
    mark_still(todo)
    mark_boots(todo, seq)
    contact, _ = at_contact(todo, feet)
    start = np.mean(feet, 0) if contact is None else contact
    flight_start, velocity, _ = flight(todo, start)
    for look in todo:
        if look["n"] < 0:
            continue
        is_flying = velocity is not None and look["n"] >= 1
        point = path(flight_start, velocity, look["t"]) if is_flying else start
        view, legs = look["view"], feet_at(look, seq)
        depth = max(1.0, float(view.R[2] @ (point - view.pos)))
        radius = BALL / 2 * view.f / depth
        for candidate in look["found"]:
            use_circle(candidate, radius, legs)


def use_circle(candidate: "Candidate", radius: float, legs: "list[tuple[Pixel, Pixel]]") -> None:
    """Fit a circle to the edge of a mask, and take its centre if it fits.

    radius: what the ball should have there, pixels. legs: see `feet_at`.
    """
    if candidate["ring"] is None:
        circle = dict(why="a box has no edge")
    else:
        circle = ball_centre.circle(candidate["ring"], radius, legs)
    candidate.update(centre=circle["why"] or "circle", circle=circle, expected=radius,
                     centroid=candidate["xy"])
    if not circle["why"]:
        view = candidate["look"]["view"]
        candidate.update(xy=circle["centre"], ray=view.ray(circle["centre"]))


def centres_of(event: "BallEvent", used: "list[Candidate]", chosen: "list[Candidate]",
               ) -> "BallEvent":
    """Add to each view which centre the ball at contact has, and how many of the positions used
    there and in flight are circles, or why not. used, chosen: the masks at contact, in flight."""
    for row in event["views"]:
        hit = candidate_of(used, row["shot"])
        mine = [candidate for candidate in used + chosen
                if candidate["look"]["shot"] == row["shot"] and not candidate.get("streak")]
        whys = [candidate["centre"] for candidate in mine if candidate["centre"] != "circle"]
        row["centre"] = dict(at_contact=hit and hit["centre"], circles=len(mine) - len(whys),
                             centroids={why: whys.count(why) for why in sorted(set(whys))},
                             **about_circle(hit))
    return event


def about_circle(hit: "Candidate | None") -> dict[str, float | None]:
    """What the event says of the circle on the ball at contact, in pixels. hit: its mask."""
    if hit is None:
        return dict(moved_px=None, expected_radius_px=None, fitted_radius_px=None)
    fitted = hit["circle"].get("r")
    return dict(moved_px=round(float(np.linalg.norm(hit["xy"] - hit["centroid"])), 1),
                expected_radius_px=round(hit["expected"], 1),
                fitted_radius_px=round(fitted, 1) if fitted else None)


def candidate_of(candidates: "list[Candidate]", shot: "ShotNumber") -> "Candidate | None":
    """The first candidate from a shot, or None."""
    return next((candidate for candidate in candidates if candidate["look"]["shot"] == shot), None)


# The whole of step 8 ------------------------------------------------------------------------------

def rounded(numbers: "Iterable[float] | None", digits: int = 3) -> list[float] | None:
    """Numbers for the event, or None for None."""
    return None if numbers is None else body3d.rounded_numbers(numbers, digits)


def refused(why: str, **more: "Any") -> "BallEvent":
    """The event when there is no ball. more: any further keys for the event."""
    return dict(verdict="refused", why=[why], contact=None, launch=None, track=[], views=[],
                checks={}, **more)


def place(grab: "Grab", contact_views: "list[ContactView]", body: "BodyEvent | None",
          seq: "MotionEvent | None", fps: "FrameRate", cache: "Path | str | None" = None,
          finder: str = "sam3", centre: str = "centroid") -> "BallEvent":
    """The `ball` event (a plain dictionary). Never raises.

    grab: frame numbers -> {frame: picture}. contact_views: [{shot, frame, camera, score}], the
    views with an accepted camera at their contact frame. body, seq: the body3d and body3d_seq
    events; without seq only the ball at contact is placed. cache: a folder for the finders'
    answers. finder: "sam3", "detector", or "both" (the detector, then SAM 3 where that is not good
    enough). centre: "centroid" of the mask, or "circle": the middle of the whole ball, from the
    edge of the mask (ball_centre.md).
    """
    started = time.time()
    sam, detector = Sam(cache), Detector(cache, lenient=finder == "both")
    first_asked = sam if finder == "sam3" else detector
    backup = sam if finder == "both" else None
    try:
        event = work(grab, contact_views, body, seq, fps, first_asked, backup, centre)
    except Exception as error:  # noqa: BLE001
        event = refused("failed: %s" % str(error)[:200])
    # numpy's numbers to Python's own
    event = json.loads(json.dumps(event, default=lambda number: number.item()))
    if finder == "both":
        not_fired = dict(fired=False, views=[], everything=False, failed=None)
        event["backup"] = dict(event.get("backup") or not_fired, detector_failed=detector.failed)
    return dict(event, **ankles_left_out(body, seq), finder=finder,
                calls=sam.calls + detector.calls, detector_calls=detector.calls,
                sam3_calls=sam.calls, seconds=round(time.time() - started, 2))


def ankles_left_out(body: "BodyEvent | None", seq: "MotionEvent | None",
                    ) -> "dict[str, int | list[str]]":
    """For the event: the ankles of the motion at contact and of the body there that `feet_of`
    would not use because they cannot be his."""
    left_out = []
    if seq and seq.get("joints"):
        at_contact_time = seq["joints"][instant_near(seq, 0.0)]
        # an instant may have no joints at all
        if at_contact_time:
            left_out += ["%s of the motion" % ankle
                         for ankle in ankles_not_his(at_contact_time, seq["names"])]
    if body and body.get("joints"):
        left_out += ["%s of the body at contact" % ankle
                     for ankle in ankles_not_his(body["joints"], body["names"])]
    return dict(joints_left_out=len(left_out), joints_left_out_names=left_out)


def as_array(joints: "list[list[float] | None]") -> "NDArray[np.float64]":
    """The joints of an event as an array (17, 3) in metres, nan for those that are None."""
    return np.array([[np.nan] * 3 if point is None else point for point in joints], float)


def ankles_not_his(joints: "list[list[float] | None]", names: list[str]) -> list[str]:
    """The names of the ankles that are there but cannot be his. names: of all joints."""
    points = as_array(joints)
    is_his = body3d.own(points)
    numbers = {ankle: names.index(ankle) for ankle in ANKLES}
    return [ankle for ankle, number in numbers.items()
            if not np.isnan(points[number, 0]) and not is_his[number]]


def feet_of(body: "BodyEvent | None", seq: "MotionEvent | None",
            ) -> "tuple[str | None, list[Point3D]]":
    """The kicking ankle's name or None, and where it may be at contact (metres).

    An ankle that cannot be his (body3d.own) is left out: the crops are cut round it. Without a
    kicking foot from the motion these are both ankles of the body at contact.
    """
    ankle = kicking_ankle(seq)
    if ankle is not None:
        return seq["kicking_foot"], [ankle]
    if not body or not body.get("joints"):
        return None, []
    is_his = body3d.own(as_array(body["joints"]))
    numbers = [body["names"].index(name) for name in ANKLES]
    return None, [np.array(body["joints"][number]) for number in numbers if is_his[number]]


def kicking_ankle(seq: "MotionEvent | None") -> "Point3D | None":
    """Where the motion has the kicking ankle at contact, or None if it has none that is his."""
    if not seq or not seq.get("joints") or not seq.get("kicking_foot"):
        return None
    joints = seq["joints"][instant_near(seq, 0.0)]
    number = seq["names"].index(seq["kicking_foot"])
    if not joints[number] or not body3d.own(as_array(joints))[number]:
        return None
    return np.array(joints[number])


def work(grab: "Grab", contact_views: "list[ContactView]", body: "BodyEvent | None",
         seq: "MotionEvent | None", fps: "FrameRate", sam: "Finder", backup: "Sam | None" = None,
         centre: str = "centroid") -> "BallEvent":
    """The event, without what `place` adds. May raise.

    sam: who is asked for every picture. backup: who is asked where that is not good enough, or
    None. The others are those of `place`.
    """
    name, feet = feet_of(body, seq)
    if not feet:
        return refused("no 3D foot to look round")
    contact_views = views_of_own(contact_views, seq)
    if len(contact_views) < LEAST_VIEWS:
        return refused("fewer than 2 views with a camera")
    seq = seq if seq and seq.get("joints") else None
    todo, started = looks(contact_views, seq, fps), time.time()
    with ThreadPoolExecutor(AT_ONCE) as pool:
        seconds_to_read = look_in_pictures(todo, grab, place_to_search(feet), sam, pool)
        spent = {"pictures read": seconds_to_read,
                 "pictures and %s" % sam.name: round(time.time() - started, 2)}
        about_backup = {}
        if backup:
            started = time.time()
            about_backup = {"backup": back_up(todo, feet, seq, backup, pool)}
            spent["backup"] = round(time.time() - started, 2)
    started = time.time()
    if centre == "circle":
        recentre(todo, feet, seq)
    event = solve(todo, contact_views, name, feet, seq)
    if centre == "circle":
        event["centre"] = centre
    spent["3D"] = round(time.time() - started, 2)
    return dict(event, spent=spent, **about_backup)


def place_to_search(feet: "list[Point3D]") -> "Point3D":
    """The point every crop is cut round, in metres. feet: see `feet_of`."""
    # KNOWN ISSUE (2026-12-28): where the motion has picked a kicking foot, `feet` is that one ankle
    # only. If it picked the wrong foot, the ball may be outside the crops.
    return np.mean(feet, 0)


def views_of_own(contact_views: "list[ContactView]", seq: "MotionEvent | None",
                 ) -> "list[ContactView]":
    """The views in order of their shots, without those the sequence found to be the same camera as
    another: one camera twice places nothing."""
    copies = {row["shot"] for row in (seq or {}).get("views", [])
              if str(row.get("why")).startswith("the same camera")}
    return sorted((view for view in contact_views if view["shot"] not in copies),
                  key=lambda view: view["shot"])


def look_in_pictures(todo: "list[Look]", grab: "Grab", foot: "Point3D", sam: "Finder",
                     pool: "ThreadPoolExecutor") -> "Seconds":
    """Read all pictures, shot by shot, and look for the ball in each (`find`) as it comes.

    Returns the seconds until the last picture was read.
    """
    started, seconds_to_read = time.time(), []

    def read_shot(shot: "ShotNumber") -> "list[Any]":
        """Read the pictures of a shot and start looking in them; returns the jobs, one each."""
        mine = [look for look in todo if look["shot"] == shot]
        pictures = grab([look["frame"] for look in mine])
        seconds_to_read.append(round(time.time() - started, 2))
        return [pool.submit(find, look, pictures[look["frame"]], foot, sam) for look in mine]

    with ThreadPoolExecutor(READERS) as readers:
        jobs_of_shots = list(readers.map(read_shot, {look["shot"] for look in todo}))
    for job in itertools.chain.from_iterable(jobs_of_shots):
        job.result()
    return max(seconds_to_read)


def solve(todo: "list[Look]", contact_views: "list[ContactView]", name: str | None,
          feet: "list[Point3D]", seq: "MotionEvent | None") -> "BallEvent":
    """The ball at contact and its flight, from what was found in the pictures.

    name: of the kicking ankle, or None. feet: where it may be at contact, metres.
    """
    mark_still(todo)
    mark_boots(todo, seq)
    point, used = at_contact(todo, feet)
    foot = nearest_foot(feet, point)
    start = foot if point is None else point
    flight_start, velocity, chosen = flight(todo, start)
    for _ in range(0 if velocity is None else STREAK_ROUNDS):
        add_streaks(todo, flight_start, velocity)
        mark_boots(todo, seq)
        again = flight(todo, start)
        if again[1] is None:
            break
        flight_start, velocity, chosen = again
    contact = None if point is None else about_contact(point, foot, used)
    launch, track = None, []
    if velocity is not None:
        track = track_of(chosen)
        launch = dict(launched(flight_start, velocity, chosen, start, track),
                      ankle_peak_ms=(seq or {}).get("peak_foot_speed"))
    event = report(todo, contact_views, name, foot, point, used, contact, flight_start, velocity,
                   chosen, launch, track)
    was_recentred = any("centre" in candidate for look in todo for candidate in look["found"])
    return centres_of(event, used, chosen) if was_recentred else event


def nearest_foot(feet: "list[Point3D]", point: "Point3D | None") -> "Point3D":
    """The foot nearest to the ball at contact, or the first one without a ball."""
    if point is None:
        return feet[0]
    distances = [np.linalg.norm(foot - point) for foot in feet]
    return feet[distances.index(min(distances))]


def add_streaks(todo: "list[Look]", start: "Point3D", velocity: "Velocity") -> None:
    """Look for streaks along a flight in every picture after the kick, in place of those there."""
    for look in todo:
        if look["n"] < STREAK_FROM:
            continue
        neighbours = [other for other in todo if other["shot"] == look["shot"]
                      and abs(other["frame"] - look["frame"]) == STREAK_NEIGHBOUR]
        masks = [candidate for candidate in look["found"] if not candidate.get("streak")]
        look["found"] = masks + streaks(look, neighbours, start, velocity)


def about_contact(point: "Point3D", foot: "Point3D", used: "list[Candidate]") -> "dict[str, Any]":
    """What the event says of the ball at contact. used: the masks that count for it."""
    middle_miss = float(np.median([off(candidate, point) for candidate in used]))
    return dict(position=rounded(point),
                from_ankle_m=round(float(np.linalg.norm(point - foot)), 3),
                from_ankle=rounded(point - foot), n_views=len(used),
                miss_cm=round(100 * middle_miss, 1))


def track_of(chosen: "list[Candidate]") -> "list[dict[str, Any]]":
    """The ball at each instant that two views see, placed without the flight: n, t, position and
    shots of each. chosen: the masks on the flight."""
    track = []
    for instant in sorted({candidate["look"]["n"] for candidate in chosen}):
        here = [candidate for candidate in chosen if candidate["look"]["n"] == instant]
        if len(shots_of(here)) < LEAST_VIEWS:
            continue
        point, seen = together(here)
        if point is not None:
            seconds = float(np.mean([candidate["look"]["t"] for candidate in seen]))
            track.append(dict(n=int(instant), t=round(seconds, 4), position=rounded(point),
                              shots=[candidate["look"]["shot"] for candidate in seen]))
    return track


# The launch speed, and how sure it is -------------------------------------------------------------

def launched(start_of_flight: "Point3D", velocity: "Velocity", chosen: "list[Candidate]",
             start: "Point3D", track: "list[dict[str, Any]]") -> "dict[str, Any]":
    """What the event says of the launch: the speed, and three ways to doubt it.

    chosen: the masks on the flight. start: the ball at contact it was fitted with. track: see
    `track_of`.
    """
    speed = float(np.linalg.norm(velocity))
    others = other_speeds(chosen, start, track)
    # the most that another way differs: how far the speed may give
    give = max([abs(other - speed) for other in others.values()] or [float("inf")])
    along_grass = float(np.hypot(velocity[0], velocity[1]))
    # from straight at the goal line, to say where it was going: no drag, no curl
    heading = np.arctan2(velocity[1], -velocity[0])
    return dict(speed_ms=round(speed, 1), speed_kmh=round(3.6 * speed),
                give_ms=round(give, 1) if np.isfinite(give) else None,
                velocity=rounded(velocity, 2), start=rounded(start_of_flight),
                up_deg=round(float(np.degrees(np.arctan2(velocity[2], along_grass))), 1),
                from_straight_at_goal_deg=round(float(np.degrees(heading)), 1),
                instants=len(track), pictures=len(chosen), shots=sorted(shots_of(chosen)),
                other_ways={way: round(other, 1) for way, other in others.items()})


def other_speeds(chosen: "list[Candidate]", start: "Point3D", track: "list[dict[str, Any]]",
                 ) -> dict[str, float]:
    """The launch speed worked out in other ways, in metres a second: without each view, without
    the later half, and from the separately placed points alone."""
    speeds, shots = {}, sorted(shots_of(chosen))
    if len(shots) > LEAST_VIEWS:
        for shot in shots:
            rest = [candidate for candidate in chosen if candidate["look"]["shot"] != shot]
            speeds["without shot %d" % shot] = fitted_speed(rest, start)
    early = [candidate for candidate in chosen if candidate["look"]["n"] <= AFTER // 2]
    if len(early) >= LEAST_IN_FLIGHT and len(shots_of(early)) >= LEAST_VIEWS:
        speeds["first half only"] = fitted_speed(early, start)
    if len(track) >= LINE_NEEDS:
        speeds["points one by one"] = speed_of_track(track)
    return speeds


def fitted_speed(chosen: "list[Candidate]", start: "Point3D") -> float:
    """The launch speed that fits some of the masks, in metres a second."""
    _, velocity = fit(chosen, (start, START_SURE))
    return float(np.linalg.norm(velocity))


def speed_of_track(track: "list[dict[str, Any]]") -> float:
    """The launch speed from a straight line through the points, with gravity taken out."""
    seconds = np.array([point["t"] for point in track])
    positions = np.array([point["position"] for point in track])
    straight = positions - GRAVITY * seconds[:, None] ** 2 / 2
    slope = np.polyfit(seconds, straight, 1)[0]
    return float(np.linalg.norm(slope))


def speed_use(verdict: str, contact: "dict[str, Any] | None", launch: "dict[str, Any]",
              checks: "Checks") -> tuple[bool, str | None]:
    """Whether the launch speed is safe to show as a number, and why not, or None.

    Reads only what a stored `ball` event holds.
    """
    if not contact:
        return False, "no ball placed at contact"
    if contact["n_views"] < GOOD_VIEWS:
        return False, "only %d views see the ball at contact" % contact["n_views"]
    # not `not is_speed_sure`: that differs for a stored speed that is not-a-number
    if launch["give_ms"] is None or launch["give_ms"] > SPEED_TOLERANCE * launch["speed_ms"]:
        return False, "the speed is too uncertain"
    if verdict != "good":
        doubts = [NOT_GOOD[name] for name, check in checks.items()
                  if check["ok"] is False and name in NOT_GOOD]
        return False, doubts[0] if doubts else "the checks did not all pass"
    return True, None


def is_speed_sure(launch: "dict[str, Any]") -> bool:
    """Whether every other way of working the speed out gives nearly the same."""
    return (launch["give_ms"] is not None
            and launch["give_ms"] <= SPEED_TOLERANCE * launch["speed_ms"])


# The report ---------------------------------------------------------------------------------------

def report(todo: "list[Look]", contact_views: "list[ContactView]", name: str | None,
           foot: "Point3D", X: "Point3D | None", used: "list[Candidate]",
           contact: "dict[str, Any] | None", X0: "Point3D | None", v: "Velocity | None",
           chosen: "list[Candidate]", launch: "dict[str, Any] | None",
           track: "list[dict[str, Any]]") -> "BallEvent":
    """The event: contact, launch, a row for each view, the checks and the verdict.

    X: the ball at contact, used: its masks, contact: what is said of it. X0, v: the start and
    velocity of the flight, chosen: its masks, launch: what is said of it. Adds to `launch` whether
    its speed may be shown (`use`), and `why_not`.
    """
    table = [row_of_view(view["shot"], todo, used, chosen, X) for view in contact_views]
    checks = {}
    if contact:
        checks.update(check_contact(contact, X, table))
    if launch:
        checks.update(check_launch(launch))
        if X is not None:
            checks.update(check_start(X0, v, X))
    why = reasons_against(checks, contact, launch)
    verdict = "refused" if not contact else "rough" if why else "good"
    if launch:
        launch["use"], why_not = speed_use(verdict, contact, launch, checks)
        if why_not:
            launch["why_not"] = why_not
    return dict(verdict=verdict, why=why, kicking_foot=name, ankle=rounded(foot), radius=BALL / 2,
                contact=contact, launch=launch, track=track, views=table, checks=checks)


def reasons_against(checks: "Checks", contact: "dict[str, Any] | None",
                    launch: "dict[str, Any] | None") -> list[str]:
    """What is wrong with the answer, in words; empty if nothing is."""
    why = ["%s: %s (should be %s)" % (name, check["value"], check["limit"])
           for name, check in checks.items() if check["ok"] is False]
    if not contact:
        why.insert(0, "no two views agree on a ball by the foot at contact")
    if not launch:
        why.append("no launch speed: the views do not agree on one flight")
    return why


def row_of_view(shot: "ShotNumber", todo: "list[Look]", used: "list[Candidate]",
                chosen: "list[Candidate]", point: "Point3D | None") -> "Row":
    """What the event says of one view. used, chosen: the masks at contact and in flight. point:
    the ball at contact, metres."""
    mine = [look for look in todo if look["shot"] == shot]
    contact_look = next((look for look in mine if look["n"] == 0), None)
    hit = candidate_of(used, shot)
    flying = [candidate for candidate in chosen if candidate["look"]["shot"] == shot]
    still_count = sum(candidate["still"] for look in mine for candidate in look["found"])
    flight_miss = None
    if flying:
        middle_miss = float(np.median([candidate["miss"] for candidate in flying]))
        flight_miss = round(100 * middle_miss, 1)
    return dict(shot=shot, frame=contact_look["frame"] if contact_look else None,
                at_contact=hit is not None,
                why=why_no_ball(contact_look, point) if hit is None else None,
                **about_hit(hit, point), pictures=len(mine), pictures_in_flight=len(flying),
                streaks=sum(bool(candidate.get("streak")) for candidate in flying),
                flight_miss_cm=flight_miss,
                flight=[dict(frame=candidate["look"]["frame"], xy=rounded(candidate["xy"], 1))
                        for candidate in flying],
                left_out_as_still=still_count)


def about_hit(hit: "Candidate | None", point: "Point3D | None") -> "dict[str, Any]":
    """The mask of the ball at contact in one view: place, confidence, size and miss; None for all
    if it has none. point: the ball, metres."""
    if hit is None:
        return dict(xy=None, conf=None, size_in_balls=None, miss_px=None, miss_cm=None)
    miss_in_pixels = float(np.linalg.norm(hit["look"]["view"].px(point) - hit["xy"]))
    return dict(xy=rounded(hit["xy"], 1), conf=round(hit["conf"], 2),
                size_in_balls=[round(hit["short"], 2), round(hit["long"], 2)],
                miss_px=round(miss_in_pixels, 1), miss_cm=round(100 * off(hit, point), 1))


def why_no_ball(look: "Look | None", point: "Point3D | None") -> str:
    """Why a view does not count for the ball at contact. look: its picture there. point: where the
    other views put the ball, or None."""
    if look is None:
        return "no picture at contact"
    if not look["seen"]:
        return "%s saw no ball" % look["by"]
    if not look["found"]:
        return "nothing of a ball's size"
    candidates = moving_candidates(look)
    if not candidates:
        return "only things that stay put"
    if point is None:
        return "no other view agrees"
    nearest = min(off(candidate, point) for candidate in candidates)
    return "%.0f cm from where the others put it" % (100 * nearest)


def check_contact(contact: "dict[str, Any]", point: "Point3D", table: "list[Row]") -> "Checks":
    """The checks of the ball at contact. point: the ball, metres. table: the rows of the views."""
    misses = [row["miss_cm"] for row in table if row["at_contact"]]
    nearest, furthest = ANKLE_TO_BALL
    return {
        "views at contact": body3d.check_result(contact["n_views"] >= GOOD_VIEWS,
                                                contact["n_views"], "3 or more"),
        "miss at contact, cm": body3d.check_result(max(misses) <= GOOD_MISS, misses, "8 at most"),
        "ankle to ball centre, m": body3d.check_result(
            nearest <= contact["from_ankle_m"] <= furthest, contact["from_ankle_m"],
            "0.12 to 0.42: a ball's radius and up to a boot's length"),
        "ball not in the grass, m": body3d.check_result(
            point[2] >= LOWEST_CENTRE, round(float(point[2]), 2), "centre at 0.03 or higher")}


def check_launch(launch: "dict[str, Any]") -> "Checks":
    """The checks of the flight."""
    checks = {
        "instants in flight": body3d.check_result(
            launch["instants"] >= GOOD_INSTANTS, launch["instants"], "3 or more seen by 2 views"),
        "speed holds up, m/s": body3d.check_result(
            is_speed_sure(launch), launch["give_ms"],
            "every other way of working it out within 15%")}
    ankle_speed = launch["ankle_peak_ms"]
    if ankle_speed:
        checks["ball faster than the ankle, m/s"] = body3d.check_result(
            launch["speed_ms"] >= ankle_speed, [launch["speed_ms"], ankle_speed],
            "a slower one may be the boot, or a soft pass")
    return checks


def check_start(start: "Point3D", velocity: "Velocity", point: "Point3D") -> "Checks":
    """The flight starts at the ball. start, velocity: the flight. point: the ball at contact."""
    gap = float(min(np.linalg.norm(path(start, velocity, seconds) - point)
                    for seconds in START_TIMES))
    return {"flight starts at the ball, m": body3d.check_result(gap <= START_GAP, round(gap, 2),
                                                                "0.25 at most")}


# From a stored run --------------------------------------------------------------------------------

def video_of(folder: "Path", events: "list[dict[str, Any]]") -> "Path":
    """The video a stored run was made from.

    It is named in recorded.jsonl, or it is the one under video/ with as many frames and the same
    contact picture. Ends the program if there is none.
    """
    from finish import stored_video
    root, recorded = HERE.parent, folder / "recorded.jsonl"
    if recorded.is_file():
        return root.parent / json.loads(recorded.open().readline())["video"]
    frame_count = [event["frames_read"] for event in events if event["step"] == "cuts"][-1]
    shot, frame = next((event["shot"], event["frame"]) for event in events
                       if event["step"] == "camera" and event["accepted"])
    kept = folder / ("contact_%d.jpg" % shot)
    kept = cv2.imread(str(kept)) if kept.is_file() else None
    films = root.parent / "video"
    for film in sorted(films.glob("*.mp4")) + sorted(films.glob("*/source*.mp4")):
        video = stored_video(film)
        if len(video.pts) != frame_count:
            continue
        if kept is None or is_same_picture(video.grab([frame])[frame], kept):
            return film
    raise SystemExit("name the video with --video")


def is_same_picture(picture: "ColourImage | None", kept: "ColourImage") -> bool:
    """Whether a frame is the picture that was kept, but for what JPEG changes. A frame that could
    not be read counts as the same."""
    if picture is None:
        return True
    return (picture.shape == kept.shape
            and cv2.absdiff(picture, kept).mean() < SAME_PICTURE)


def stored(folder: "Path | str", video: "Path | None" = None) -> "dict[str, Any]":
    """What `place` needs, from a stored run: grab, contact_views, body, seq and fps."""
    from finish import stored_video
    folder = Path(folder)
    lines = (folder / "events.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    last = {event["step"]: event for event in events}
    contact_frames = {event["shot"]: event["frame"] for event in events
                      if event["step"] == "contact"}
    views = []
    for event in events:
        if (event["step"] == "camera" and event["accepted"]
                and event["frame"] == contact_frames[event["shot"]]):
            views.append({key: event[key] for key in ("shot", "frame", "camera", "score")})
    film = stored_video(video or video_of(folder, events))
    return dict(grab=film.grab, contact_views=views, body=last.get("body3d"),
                seq=last.get("body3d_seq"), fps=film.fps)


def main() -> None:
    """The command line: print the `ball` event of a stored run, and write it if asked."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--finder", default="sam3", choices=FINDERS,
                        help="who looks for the ball: SAM 3, our detector, or the detector with "
                             "SAM 3 as a backup")
    parser.add_argument("--centre", default="centroid", choices=CENTRES,
                        help="the ball's place in a picture: the middle of the mask, or of a "
                             "circle on its edge")
    parser.add_argument("--cache", type=Path,
                        help="keep SAM 3's answers here; a rerun then makes no calls")
    options = parser.parse_args()
    event = place(**stored(options.run, options.video), cache=options.cache,
                  finder=options.finder, centre=options.centre)
    line = json.dumps({"step": "ball", **event})
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(line + "\n")
    print(line)


# Clearer names for functions that other files use, for when those files change with them:
#   off: projection_error_metres, ask: find_ball_sized_masks, find: search_picture,
#   work: build_ball_event, place: estimate_ball_or_refuse, looks: pictures_to_search,
#   together: triangulate_ball, fit: fit_launch, flight: estimate_flight, path: position_at_time,
#   launched: launch_measurements, report: assemble_ball_event


if __name__ == "__main__":
    main()
