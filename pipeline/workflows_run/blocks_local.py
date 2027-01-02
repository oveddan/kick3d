"""The Python blocks of the Workflows that run on this laptop.

build.py copies each `run_...` function, with the helpers and constants it uses, into its Workflow
definition (local/*.json). No program imports this file. Because each block is a copy on its own:
  - every block gets all imports at the top of this file, and from build.py `WorkflowImageData` and
    `ImageParentMetadata`;
  - the project's own modules (`kit`, and those in pipeline/live/) are imported inside the functions, so that
    a block which does not need them does not load them.

The blocks read the video file and use pipeline/live/ as it is. `kit` holds what is kept between requests.

Words used here:
  offset     a picture of one shot, counted from its contact frame: 0 is contact, -3 three before
  held_shot  pipeline/live/sequence.py's `Shot` for a view: its pictures, cameras, joints, toes by offset
  position   of a compressed picture in the file, where pictures are not in the order shown
"""
import base64
import io
from typing import Any, TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray

# ---- types
FrameNumber = int  # a picture of the whole video, counted from 0
Offset = int  # a picture counted from the contact frame of its shot

Picture = NDArray[np.uint8]  # shape (height, width, 3), blue-green-red as OpenCV reads it
# 17 joints, shape (17, 2), x then y in pixels of 1920 x 1080; confidences, shape (17,), 0 to 1
KickerJoints = tuple[NDArray[np.float64], NDArray[np.float64]]
Point = NDArray[np.float64]  # shape (2,), x then y, in pixels; the docstring says of which picture
Box = Any  # left, top, right, bottom in pixels of 1920 x 1080: a list from JSON, or an array

Camera = dict[str, Any]  # {position, rotation, focal, k1}; the values are numbers and lists of them
BlockOutput = dict[str, Any]  # {name of an output of the block: value}, as the engine wants it

# Types of modules that cannot be imported here just to name them.
HeldShot = Any  # pipeline/live/sequence.py `Shot`
Future = Any  # concurrent.futures `Future`, or the like of it from pipeline/live/cam/parallel_run.py


class Person(TypedDict, total=False):
    """Somebody the pose model saw."""

    xy: list[list[float]]  # 17 joints, x then y, in pixels of the picture or crop he was seen in
    conf: list[float]  # 17 confidences
    score: float
    turn: int  # degrees the crop was turned


class Look(TypedDict):
    """What the pose model saw in one crop."""

    offset: Offset
    corner: list[int]  # where the crop's top left lies in the whole picture
    expected: list[float]  # the box the kicker was expected in
    people: list[Person]  # joints in pixels of the crop


class View(TypedDict):
    """One shot with a camera, as `run_view` makes it."""

    shot: int
    contact: FrameNumber
    range: list[FrameNumber]  # first and last frame of the shot
    camera: Camera  # of the contact picture
    score: float  # of that camera
    box: list[float]  # the kicker's, in the contact picture


class CameraAnswer(TypedDict, total=False):
    """What one way of finding a camera came to (live/cam/solve.py, live/cam/elsewhere.py)."""

    accepted: bool
    camera: Camera | None
    score: float | None
    why: list[str]  # reasons against it
    kind: str  # "learned" or "classical"
    seconds: float
    choice: str  # why this camera of those tried
    place: str  # from other pictures only: how their camera places agree
    solved_at: Offset  # from other pictures only: the picture it was solved in
    markings: dict[str, list[list[float]]]  # name in the solver: points on the marking, pixels
    on_paint: bool  # whether those markings were confirmed on real paint
    seen: dict[str, Any] | None  # from other pictures only: what the networks saw in that one
    tried: list[dict[str, Any]]  # from other pictures only: one row a picture, of mixed values


class BallLook(TypedDict, total=False):
    """A place in one picture where the ball is looked for."""

    shot: int
    frame: FrameNumber
    n: int  # pictures of real time from contact
    crop: list[int]  # a box in the whole picture


# ---- constants
FULL_WIDTH, FULL_HEIGHT = 1920, 1080  # pixels: cameras and joints count in a picture of this size

# The pictures of the two sheets of a shot, in the sizes hosted/kick3d-sheets draws them.
ROUGH_TILES = 36  # tiles of the sheet that the rough contact frame is picked from
LARGER_TILES = 6  # tiles of the sheet that describes the shot
MEASURED_PICTURES = 5  # pictures in which only grass and paint are measured
CELL_WIDTH, CELL_HEIGHT, CELL_BORDER = 480, 270, 2  # pixels
ROUGH_TILE_SIZE = (CELL_WIDTH - 2 * CELL_BORDER, CELL_HEIGHT - 2 * CELL_BORDER)
MEASURED_WIDTH = 960  # pixels
MEASURED_QUALITY = 95  # JPEG

# The stretch of video the exact contact is looked for in (pipeline/workflows_hosted/contact_exact).
SECONDS_BEFORE_ROUGH_CONTACT = 2.2
SECONDS_AFTER_ROUGH_CONTACT = 0.6
CONTACT_SIZES = ((1280, 80), (1280, 60), (960, 80), (960, 60))  # (width, JPEG quality), best first
WIDEST_CONTACT_PICTURE = CONTACT_SIZES[0][0]
# of JPEG in one request: 14.7 MB passed and 16.2 MB was refused
MOST_CONTACT_BYTES_IN_REQUEST = 14e6
BYTES_PER_BASE64_LETTER = 0.75

CONTACT_PICTURE_QUALITY = 88  # JPEG: the picture the page shows and kick3d-picture gets
CROP_QUALITY = 95  # JPEG: the crops for the pose model and the ball detector

GEMINI_BOX_UNITS = 1000  # Gemini gives boxes in thousandths of the picture's width and height

# Distances from contact, in pictures, at which one ring of pictures ends and the next begins. The
# joints found in one ring place the crops of the next. Chosen by hand.
RING_EDGES = (-1, 6, 18, 36, 60, 90, 130, 200, 10 ** 6)

# Who of the people seen can be the kicker: the numbers of `look` in live/joints.py.
FIRST_BODY_JOINT = 5  # joints 0 to 4 are the face
LOWEST_PERSON_SCORE = 0.05
FURTHEST_FROM_BOX = 0.6  # longer sides of the box
SMALLEST_BODY, LARGEST_BODY = 0.45, 1.9  # longer sides of the box
DISTANCE_COST = 0.8  # score lost per longer side of the box

# Where the kicker is expected, from the pictures nearer to contact. Chosen by hand.
NEAREST_PACE_OFFSET, FURTHEST_PACE_OFFSET = 4, 12  # pictures between the two that give his pace
SMALLEST_MOVE = 1e-6  # pixels: keeps a division from being by zero

CROP_SIDE_PER_BOX = 2.2  # side of his crop, in longer sides of his box: MARGIN in pipeline/live/joints.py
SMALLEST_HALF_CROP = 40  # pixels, as in pipeline/live/joints.py
CROP_SPARE = 2  # pixels more on each side
ROUNDING_UP = 0.999  # added to right and bottom edges before the fraction is cut off

ANKLES = slice(15, 17)  # joints 15 and 16
LEAST_ANKLE_CONFIDENCE = 0.10  # below this there is no ankle to hang a toe on, as in pipeline/live/joints.py
EITHER_WAY_UP = None  # pipeline/live/joints.py `toes`: try the crop both ways up and take the surer answer

SAM3_FIRST, SAM3_LAST = 0, 2  # pictures from contact in which SAM 3 may look for the ball too

OVERLAP_PICTURES = 40  # pictures that come along after a piece's own part. Chosen by hand

LONGEST_NOTE = 200  # letters of an error that go into an event


# ---- pictures, boxes and numbers
def _as_base64(picture: Picture, extension: str, *options: int) -> str:
    """The picture as a file of this kind (".jpg" or ".png"), as base64 text."""
    encoded = cv2.imencode(extension, picture, list(options))[1]
    return base64.b64encode(encoded.tobytes()).decode()


def _jpeg(picture: Picture, quality: int) -> dict[str, str]:
    """The picture as a JPEG, in the form a Workflow takes as an input."""
    text = _as_base64(picture, ".jpg", cv2.IMWRITE_JPEG_QUALITY, quality)
    return {"type": "base64", "value": text}


def _as_plain_values(value: Any) -> Any:
    """Any value with numpy arrays and numbers made plain, keys made text, and nan made None."""
    if isinstance(value, dict):
        return {str(key): _as_plain_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_as_plain_values(item) for item in value]
    if isinstance(value, np.ndarray):
        return _as_plain_values(value.tolist())
    number = value.item() if isinstance(value, np.generic) else value
    is_nan = isinstance(number, float) and number != number
    return None if is_nan else number


def _shrink_to_width(picture: Picture, width: int) -> Picture:
    """The picture made `width` pixels wide, its height in proportion."""
    old_height, old_width = picture.shape[:2]
    height = round(old_height * width / old_width)
    return cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)


def _middle_of_box(box: Box) -> tuple[float, float]:
    """The middle (x, y) of a box."""
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _longer_side(box: Box) -> float:
    """The width or the height of a box, whichever is more."""
    return max(box[2] - box[0], box[3] - box[1])


def _cut_out_box(picture: Picture, box: Box) -> tuple[dict[str, str], list[int]]:
    """The part of the picture inside the box, as JPEG, and its top left corner [x, y]."""
    height, width = picture.shape[:2]
    rounded_up = [box[0], box[1], box[2] + ROUNDING_UP, box[3] + ROUNDING_UP]
    left, top, right, bottom = (int(edge) for edge in np.clip(rounded_up, 0, [width, height] * 2))
    return _jpeg(picture[top:bottom, left:right], CROP_QUALITY), [left, top]


# ---- sheet-frames: the pictures the two sheets of a shot are made of
def run_sheet_frames(self, path: str, n: int, shot: list[Any]) -> BlockOutput:
    """The pictures for the two sheets of shot number `n`, already in the size they are used in.

    shot: [first frame, last frame, ...]. Returns `pictures`, base64 text: 36 tiles, 6 larger ones
    and 5 to measure; and `row`, as `_choose_sheet_frames` makes it.
    """
    import kit
    film = kit.film(path)
    row = _choose_sheet_frames(n, shot, film.fps)
    frames = film.grab(row["frames"] + row["six"] + row["sample"])
    # What Gemini gets to see goes as PNG, without loss: tiles sent as JPEG moved the rough contact
    # by up to 160 frames (README.md). The pictures that are only measured go as JPEG.
    rough_tiles = [_rough_tile(frames[number]) for number in row["frames"]]
    larger_tiles = [_larger_tile(frames[number]) for number in row["six"]]
    measured = [_jpeg(_shrink_to_width(frames[number], MEASURED_WIDTH), MEASURED_QUALITY)["value"]
                for number in row["sample"]]
    return {"pictures": rough_tiles + larger_tiles + measured, "row": row}


def _choose_sheet_frames(n: int, shot: list[Any], pictures_per_second: float) -> dict[str, Any]:
    """Which frames of the shot go where, and how long it is in seconds.

    frames: tiles for the rough contact frame. six: larger tiles. sample: only measured.
    """
    first, last = shot[0], shot[1]
    return dict(
        n=n,
        start=first,
        end=last,
        frames=_evenly_spread(first, last, ROUGH_TILES),
        six=_evenly_spread(first, last, LARGER_TILES),
        sample=_evenly_spread(first, last, MEASURED_PICTURES),
        seconds=round((last - first + 1) / pictures_per_second, 2),
    )


def _evenly_spread(first: FrameNumber, last: FrameNumber, count: int) -> list[FrameNumber]:
    """`count` frame numbers: the shot is cut into so many equal parts; each gives its middle."""
    length = last - first + 1
    return [first + int(length * (part + 0.5) / count) for part in range(count)]


def _rough_tile(picture: Picture) -> str:
    """A tile of the sheet the rough contact frame is picked from, as PNG."""
    tile = cv2.resize(picture, ROUGH_TILE_SIZE, interpolation=cv2.INTER_AREA)
    return _as_base64(tile, ".png")


def _larger_tile(picture: Picture) -> str:
    """A tile of the sheet that describes the shot, as PNG. Shrunk in two steps, as in live/."""
    tile = _shrink_to_width(_shrink_to_width(picture, MEASURED_WIDTH), CELL_WIDTH)
    return _as_base64(tile, ".png")


# ---- contact-frames: every picture round the rough contact frame
def run_contact_frames(self, path: str, shot: list[Any], coarse: FrameNumber) -> BlockOutput:
    """Every picture from 2.2 s before to 0.6 s after the rough contact frame `coarse`.

    Returns the `pictures`, as large as one request takes, and their frame `numbers`.
    """
    import kit
    film = kit.film(path)
    numbers = _frames_around_contact(coarse, shot, film.fps)
    frames = film.grab(numbers, WIDEST_CONTACT_PICTURE)
    pictures = _encode_as_large_as_fits([frames[number] for number in numbers])
    return {"pictures": pictures, "numbers": numbers}


def _frames_around_contact(coarse: FrameNumber, shot: list[Any],
                           pictures_per_second: float) -> list[FrameNumber]:
    """The frame numbers of the stretch round the rough contact frame, inside the shot."""
    first = _nearest_frame_in_shot(coarse - SECONDS_BEFORE_ROUGH_CONTACT * pictures_per_second,
                                   shot)
    last = _nearest_frame_in_shot(coarse + SECONDS_AFTER_ROUGH_CONTACT * pictures_per_second, shot)
    return list(range(first, last + 1))


def _nearest_frame_in_shot(frame: float, shot: list[Any]) -> FrameNumber:
    """The nearest whole frame number that belongs to the shot."""
    return int(min(max(round(frame), shot[0]), shot[1]))


def _encode_as_large_as_fits(frames: list[Picture]) -> list[dict[str, str]]:
    """The frames as JPEG, in the best size that fits one request; the smallest one if none does."""
    for width, quality in CONTACT_SIZES:
        pictures = []
        for frame in frames:
            is_too_wide = frame.shape[1] > width
            fitting = _shrink_to_width(frame, width) if is_too_wide else frame
            pictures.append(_jpeg(fitting, quality))
        if _fits_one_request(pictures):
            return pictures
    return pictures


def _fits_one_request(pictures: list[dict[str, str]]) -> bool:
    """Whether Roboflow takes these pictures in one request."""
    letters = sum(len(picture["value"]) for picture in pictures)
    return letters * BYTES_PER_BASE64_LETTER <= MOST_CONTACT_BYTES_IN_REQUEST


# ---- judge-sheet: the contacts of all shots on one picture
JUDGE_TILE_SIZE = (400, 225)  # pixels
JUDGE_ROW_NUMBER_WIDTH = 90  # pixels, left of each row
JUDGE_BORDER = 5  # pixels round each tile
JUDGE_GAP = 14  # pixels, between one shot and the next
JUDGE_QUALITY = 90  # JPEG
YELLOW, WHITE, BLACK = (0, 255, 255), (255, 255, 255), (0, 0, 0)  # blue-green-red


def run_judge_sheet(self, path: str, rows: list[dict[str, Any]]) -> BlockOutput:
    """One row of pictures a shot, as contact_judge.py `plan_row` plans it, each with its number:
    0 is the contact, with a yellow border and the kicker's box in white. Black: no such frame.
    Below it the whole shot in small pictures without numbers, the contact with a yellow border."""
    import kit
    wanted = sorted({frame for row in rows for frame in row["frames"] + row["overview"]
                     if frame is not None})
    frames = kit.film(path).grab(wanted)
    drawn = []
    for row_number, row in enumerate(rows, start=1):
        middle = len(row["frames"]) // 2
        tiles = [_judge_tile(None if frame is None else frames[frame], row, place - middle)
                 for place, frame in enumerate(row["frames"])]
        margin = np.zeros((tiles[0].shape[0], JUDGE_ROW_NUMBER_WIDTH, 3), np.uint8)
        for line, words in enumerate(("row %d" % row_number, "view %d" % row["view"])):
            cv2.putText(margin, words, (8, tiles[0].shape[0] // 2 + 28 * line),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
        strip = np.hstack([margin, *tiles])
        overview = _judge_overview([frames[frame] for frame in row["overview"]],
                                   row["overview"].index(row["frames"][middle]), strip.shape[1])
        drawn += [strip, overview, np.zeros((JUDGE_GAP, strip.shape[1], 3), np.uint8)]
    return {"sheet": _jpeg(np.vstack(drawn), JUDGE_QUALITY)}


def _judge_tile(frame: Picture | None, row: dict[str, Any], number: int) -> Picture:
    """One picture of a row with its number and its border. number: 0 is the contact."""
    tile = np.zeros((JUDGE_TILE_SIZE[1], JUDGE_TILE_SIZE[0], 3), np.uint8)
    if frame is not None:
        height, width = frame.shape[:2]
        left, top, across, down = row["window"]
        part = frame[round(top * height):round((top + down) * height),
                     round(left * width):round((left + across) * width)]
        tile = cv2.resize(part, JUDGE_TILE_SIZE, interpolation=cv2.INTER_AREA)
        if number == 0:
            corners = [tuple(round((edge - start) / size * pixels) for edge, start, size, pixels in
                             zip(corner, (left, top), (across, down), JUDGE_TILE_SIZE))
                       for corner in (row["box"][:2], row["box"][2:])]
            cv2.rectangle(tile, *corners, WHITE, 1)
        cv2.rectangle(tile, (0, 0), (44, 28), BLACK, -1)
        cv2.putText(tile, "%+d" % number if number else "0", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    YELLOW, 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(tile, *[JUDGE_BORDER] * 4, cv2.BORDER_CONSTANT,
                              value=BLACK if number else YELLOW)


def _judge_overview(pictures: list[Picture], contact: int, width: int) -> Picture:
    """These pictures in one line of this width, the one at place `contact` with a yellow border."""
    across = (width - JUDGE_ROW_NUMBER_WIDTH) // len(pictures) - 2 * JUDGE_BORDER
    size = across, round(across * JUDGE_TILE_SIZE[1] / JUDGE_TILE_SIZE[0])
    tiles = [cv2.copyMakeBorder(cv2.resize(picture, size, interpolation=cv2.INTER_AREA),
                                *[JUDGE_BORDER] * 4, cv2.BORDER_CONSTANT,
                                value=YELLOW if place == contact else BLACK)
             for place, picture in enumerate(pictures)]
    line = np.zeros((tiles[0].shape[0], width, 3), np.uint8)
    drawn = np.hstack(tiles)
    line[:, JUDGE_ROW_NUMBER_WIDTH:JUDGE_ROW_NUMBER_WIDTH + drawn.shape[1]] = drawn
    cv2.putText(line, "whole", (8, line.shape[0] // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1,
                cv2.LINE_AA)
    cv2.putText(line, "shot", (8, line.shape[0] // 2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1,
                cv2.LINE_AA)
    return line


# ---- contact-to-camera: the camera of the contact picture (the steps of `camera` in pipeline/live/run.py)
# What judge.py says when its test has no number to give, and what that means.
PLACEHOLDER_REASON = "left-out marking missed by 999.0 px"
NO_CAMERA_WITHOUT_ONE = "leave one marking out and the others no longer give a possible camera"

# Names for people. Left and right are the goalkeeper's.
MARKING_NAMES = {
    "goal_line": "goal line", "six_front": "goal area, front", "six_left": "goal area, left",
    "six_right": "goal area, right", "box_front": "penalty box, front",
    "box_left": "penalty box, left", "box_right": "penalty box, right", "arc": "penalty arc",
    "corner_arc": "corner arc", "post_left": "goalpost, left", "post_right": "goalpost, right",
    "crossbar": "crossbar", "penalty_spot": "penalty spot", "halfway": "halfway line",
    "centre_circle": "centre circle", "touch_left": "touchline, left",
    "touch_right": "touchline, right"}
# The two networks' own numbers (KP and LN in pipeline/live/cam/learned_solve.py), both ends of the
# pitch under one name. Points: of a line's crossing with another, or on an arc.
LINES_OF_NETWORK = {
    number: MARKING_NAMES[name] for number, name in enumerate((
        "box_right", "box_front", "box_left", "box_left", "box_front", "box_right", "crossbar",
        "post_right", "post_left", "crossbar", "post_right", "post_left", "halfway", "touch_right",
        "goal_line", "goal_line", "touch_left", "six_right", "six_front", "six_left", "six_left",
        "six_front", "six_right"), start=1)}
POINTS_OF_NETWORK = {
    "corner of the pitch": (1, 3, 28, 30), "halfway line at the touchline": (2, 29),
    "penalty box at the goal line": (4, 7, 24, 27), "penalty box, corner": (5, 6, 25, 26),
    "goal area at the goal line": (8, 11, 20, 23), "goal area, corner": (9, 10, 21, 22),
    "goal, top corner": (12, 15, 16, 19), "goalpost, foot": (13, 14, 17, 18),
    "penalty arc at the box": (31, 33, 34, 36), "penalty arc": (37, 40, 41, 44, 47, 55),
    "centre circle at the halfway line": (32, 35),
    "centre circle": (38, 39, 42, 43, 48, 49, 50, 52, 53, 54), "penalty spot": (45, 57),
    "penalty box, middle of the front": (46, 56), "centre spot": (51,)}
# What is shown of a picture without a camera: whatever the solver itself tries.
LEAST_SURE_SHOWN = 0.15
SHORTEST_LINE_SHOWN = 25  # pixels, as in the solver


def run_one_frame(self, path: str, frame: FrameNumber) -> BlockOutput:
    """One picture of the film, 1920 x 1080: everything after this counts in its pixels."""
    import kit
    picture = kit.full(kit.film(path).grab([frame])[frame])
    parent = ImageParentMetadata(parent_id="frame_%d" % frame)
    for_next_steps = WorkflowImageData(parent_metadata=parent, numpy_image=picture)
    return {"picture": for_next_steps, "jpeg": _jpeg(picture, CONTACT_PICTURE_QUALITY)}


def run_markings(self, picture: "WorkflowImageData") -> BlockOutput:
    """PnLCalib's two networks: the pitch markings they name in the picture."""
    import kit
    return {"markings": kit.markings(picture.numpy_image)}


def run_solve(
    self, picture: "WorkflowImageData", markings: dict[str, Any], drawing: str
) -> BlockOutput:
    """Our solver from those markings, its tries spread over the camera workers.

    drawing: path of the picture it draws, with %s where the name of the method goes.
    Returns `answer`, a CameraAnswer.
    """
    return {"answer": _start_solver("learned", picture.numpy_image, markings, drawing).result()}


def _start_solver(
    method: str, picture: Picture, markings: dict[str, Any] | None, drawing: str
) -> Future:
    """Starts a camera search, "learned" or "classical", on the workers. Returns its future."""
    import kit
    import solve
    return kit.cameras().submit(solve.solve, method, picture, markings, drawing % method)


def run_fallbacks(
    self, path: str, shot: list[Any], frame: FrameNumber, picture: "WorkflowImageData",
    first: CameraAnswer, drawing: str, markings: dict[str, Any] | None = None
) -> BlockOutput:
    """The camera of the contact picture: the `first` answer, or what two other ways find.

    markings: what the networks saw in it, to show if there is no camera.

    Only if `first` was refused: the classical search on this picture and, meanwhile, the first way
    on other pictures of the shot, followed here. The classical answer wins.
    """
    tried = [_describe_attempt(frame, first)]
    if first["accepted"]:
        return _accepted_camera(frame, first, tried, method="learned", choice=first["choice"])
    classical_search = _start_solver("classical", picture.numpy_image, None, drawing)
    carried_answer = _search_other_pictures(path, shot, frame, picture.numpy_image, first,
                                            classical_search)
    classical_answer = classical_search.result()
    tried = [*tried, _describe_attempt(frame, classical_answer), *carried_answer["tried"]]
    if classical_answer["accepted"]:
        return _accepted_camera(frame, classical_answer, tried, method="classical",
                                choice=classical_answer["choice"])
    if carried_answer["accepted"]:
        _draw_carried_camera(picture.numpy_image, carried_answer["camera"], drawing)
        how_found = dict(method="carried", choice=carried_answer["place"],
                         solved_at=carried_answer["solved_at"])
        if not carried_answer.get("markings"):  # none confirmed there: what the networks saw
            place = frame + carried_answer["solved_at"]
            how_found.update(_markings_seen(carried_answer.get("seen") or markings, place))
        return _accepted_camera(frame, carried_answer, tried, **how_found)
    better_answer = max((first, classical_answer), key=lambda answer: answer["score"] or 0)
    return _refused_camera(frame, better_answer, carried_answer["why"], tried, markings)


def _search_other_pictures(path: str, shot: list[Any], frame: FrameNumber, picture: Picture,
                           learned_answer: CameraAnswer, classical_search: Future) -> CameraAnswer:
    """The camera from other pictures of the shot (live/cam/elsewhere.py).

    Stops as soon as the classical search has one. A failure here is an answer that is not accepted:
    the classical answer may still come.
    """
    import elsewhere
    import kit
    import solve
    cameras = kit.cameras()

    def start_learned(other_picture: Picture, markings: dict[str, Any]) -> Future:
        """Starts the first way on another picture."""
        return cameras.submit(solve.solve, "learned", other_picture, markings)

    def start_settling(other_picture: Picture, camera: Camera) -> Future:
        """Starts pulling a camera onto the painted lines of a picture."""
        return cameras.submit(elsewhere.settle, other_picture, camera)

    def classical_has_won() -> bool:
        """Whether the search running beside this one has a camera: then this one can stop."""
        return classical_search.done() and classical_search.result()["accepted"]

    def on_a_worker(function: Any, *arguments: Any) -> Any:  # any function elsewhere.py names
        """What the function returns, worked out by a camera worker."""
        return cameras.submit(function, *arguments).result()

    try:
        return elsewhere.find(
            kit.film(path), shot, frame, picture, learned_answer, kit.markings,
            start_learned, start_settling, stop=classical_has_won, ask=on_a_worker)
    except Exception as error:  # noqa: BLE001
        why = "other frames failed: %s" % str(error)[:LONGEST_NOTE]
        return dict(accepted=False, score=None, why=[why], tried=[])


def _draw_carried_camera(picture: Picture, camera: Camera, drawing: str) -> None:
    """Starts the drawing of a camera carried over from other pictures. Nobody waits for it."""
    import kit
    import solve
    kit.cameras().submit(solve.sketch, picture, camera, drawing % "carried")


def _describe_attempt(frame: FrameNumber, answer: CameraAnswer) -> dict[str, Any]:
    """One line of the event's list of what was tried."""
    return {"frame": frame, "kind": answer["kind"], "score": answer["score"],
            "why": _in_true_words(answer["why"]), "seconds": answer["seconds"]}


def _in_true_words(reasons: list[str] | None) -> list[str] | None:
    """The solver's reasons, with words for the number it uses where there is nothing to measure:
    solved again without one marking, the camera is not one that can be."""
    return reasons and [NO_CAMERA_WITHOUT_ONE if reason == PLACEHOLDER_REASON else reason
                        for reason in reasons]


def _markings_to_show(answer: CameraAnswer, frame: FrameNumber) -> dict[str, Any]:
    """Three fields of the event: the markings a camera rests on, the frame they were found in, and
    whether they were confirmed on real paint."""
    if "markings" not in answer:
        return {}
    named = [{"name": MARKING_NAMES.get(name, name.replace("_", " ")), "points": points}
             for name, points in answer["markings"].items()]
    return dict(markings=named, markings_frame=frame, markings_on_paint=answer["on_paint"])


def _markings_seen(seen: dict[str, Any] | None, frame: FrameNumber) -> dict[str, Any]:
    """The same three fields for a picture without a camera: what the networks saw in it."""
    if not isinstance(seen, dict) or "lines" not in seen:
        return {}
    shown = []
    for number, (left, top, sure, right, bottom, sure_too) in seen["lines"].items():
        is_long = np.hypot(left - right, top - bottom) >= SHORTEST_LINE_SHOWN
        if min(sure, sure_too) >= LEAST_SURE_SHOWN and is_long:
            shown.append({"name": LINES_OF_NETWORK[int(number)],
                          "points": [[round(left, 1), round(top, 1)],
                                     [round(right, 1), round(bottom, 1)]]})
    for number, (across, down, sure) in seen["kp"].items():
        if sure >= LEAST_SURE_SHOWN:
            name = next(name for name, numbers in POINTS_OF_NETWORK.items()
                        if int(number) in numbers)
            shown.append({"name": name, "points": [[round(across, 1), round(down, 1)]]})
    return dict(markings=shown, markings_frame=frame, markings_on_paint=False)


def _accepted_camera(frame: FrameNumber, answer: CameraAnswer, tried: list[dict[str, Any]],
                     **how_found: Any) -> BlockOutput:
    """An accepted camera as the event tells it. how_found: the method, and why this one."""
    found_in = frame + how_found.get("solved_at", 0)
    found = dict(_markings_to_show(answer, found_in), frame=frame, accepted=True,
                 camera=answer["camera"], score=answer["score"], from_contact=0, tried=tried)
    found.update(how_found)
    return {"found": _as_plain_values(found)}


def _refused_camera(frame: FrameNumber, better_answer: CameraAnswer, more_reasons: list[str],
                    tried: list[dict[str, Any]], markings: dict[str, Any] | None) -> BlockOutput:
    """No camera, as the event tells it. better: of the two searches on this picture. markings: as
    the networks saw them."""
    why = (_in_true_words(better_answer["why"]) or []) + more_reasons
    found = dict(frame=frame, accepted=False, camera=None, score=better_answer["score"], why=why,
                 tried=tried, **_markings_seen(markings, frame))
    return {"found": _as_plain_values(found)}


def run_view(
    self, n: int, shot: list[Any], found: dict[str, Any], kicker_box: list[float]
) -> BlockOutput:
    """The View of this shot for the later steps; empty if it has no camera.

    found: the camera as `run_fallbacks` tells it.
    kicker_box: [top, left, bottom, right] in thousandths of the picture, from kick3d-contact-exact.
    """
    if not found["accepted"]:
        return {"view": {}}
    # Multiplied by the pixels per unit, in this order: another order moves the last digits.
    top, left, bottom, right = kicker_box
    across, down = FULL_WIDTH / GEMINI_BOX_UNITS, FULL_HEIGHT / GEMINI_BOX_UNITS
    box = [left * across, top * down, right * across, bottom * down]
    view = dict(shot=n, contact=found["frame"], range=shot[:2], camera=found["camera"],
                score=found["score"], box=box)
    return {"view": view}


# ---- follow-camera: the pictures round contact
def run_follow(
    self, path: str, view: View, reach: list[Offset], asked: list[Offset] | None
) -> BlockOutput:
    """The camera of every picture out to `reach` (`Shot.look` in live/sequence.py).

    Turn and zoom follow the background; the far ends are checked on the painted lines.
    reach: [offset back, offset ahead], or [] for the usual window. asked: offsets the pose model
    has seen already. Returns the offsets it is to see now, in `rings` outwards, and why it
    `failed`, or "".
    """
    import kit
    import sequence
    held_shot = kit.view(path, view)
    first_offset, last_offset = reach or _usual_first_and_last_offset(kit.film(path).fps)
    wanted = sequence.offsets(max(first_offset, held_shot.lo), min(last_offset, held_shot.hi))
    held_shot.look(first_offset, last_offset, set(wanted))
    if held_shot.failed:
        return {"rings": [], "failed": held_shot.failed}
    not_asked = [offset for offset in wanted if offset not in (asked or [])]
    offsets_to_look_at = [
        offset for offset in not_asked if offset in held_shot.cams and offset in held_shot.keep
    ]
    return {"rings": _sort_into_rings(offsets_to_look_at), "failed": ""}


def _usual_first_and_last_offset(pictures_per_second: float) -> tuple[Offset, Offset]:
    """The offsets of the first and last picture of the usual window round contact."""
    import sequence
    first_offset = -round(sequence.BEFORE * pictures_per_second)
    last_offset = round(sequence.AFTER * pictures_per_second)
    return first_offset, last_offset


def _sort_into_rings(offsets: list[Offset]) -> list[list[Offset]]:
    """The offsets sorted into rings by their distance from contact, empty rings left out."""
    rings = []
    for inner, outer in zip(RING_EDGES, RING_EDGES[1:]):
        rings.append([offset for offset in offsets if inner < abs(offset) <= outer])
    return [ring for ring in rings if ring]


# ---- who the kicker is among the people seen
def _people_and_kicker_by_offset(
        seen: list[Look]) -> tuple[dict[Offset, list[Person]], dict[Offset, KickerJoints]]:
    """Everybody the pose model saw, put back in the whole picture, and which of them is the kicker.

    Returns {offset: people} and {offset: the kicker's joints}, the second only where he was found.
    """
    people, joints = {}, {}
    for look in seen:
        offset = look["offset"]
        people[offset] = _people_in_whole_picture(look)
        kicker = _find_kicker(people[offset], look["expected"])
        if kicker is not None:
            joints[offset] = _joints_as_arrays(kicker)
    return people, joints


def _people_in_whole_picture(look: Look) -> list[Person]:
    """The people of one look, their joints in pixels of the whole picture instead of the crop."""
    return [dict(person, xy=(np.array(person["xy"]) + look["corner"]).round(2).tolist())
            for person in look["people"]]


def _joints_as_arrays(person: Person) -> KickerJoints:
    """His 17 joints and their confidences, as arrays."""
    return np.array(person["xy"], float), np.array(person["conf"], float)


def _find_kicker(people: list[Person], expected: Box) -> Person | None:
    """The person who best fits the box he is expected in, or None.

    Only places crops, toes and the patch the clock looks at: kick3d-motion follows him by itself.
    """
    best, best_rank = None, -np.inf
    for person in people:
        distance, size = _distance_and_size_in_box(person, expected)
        could_be_kicker = (person["score"] >= LOWEST_PERSON_SCORE and distance <= FURTHEST_FROM_BOX
                           and SMALLEST_BODY < size < LARGEST_BODY)
        rank = person["score"] - DISTANCE_COST * distance
        if could_be_kicker and rank > best_rank:
            best, best_rank = person, rank
    return best


def _distance_and_size_in_box(person: Person, box: Box) -> tuple[float, float]:
    """How far his joints are from the middle of the box, and his size, in longer sides of it."""
    body = np.array(person["xy"], float)[FIRST_BODY_JOINT:]
    box_size = _longer_side(box)
    distance = np.linalg.norm(np.median(body, 0) - np.array(_middle_of_box(box))) / box_size
    size = np.linalg.norm(np.ptp(body, axis=0)) / box_size
    return distance, size


# ---- where he should be in a picture that has not been looked at
def _expected_box(held_shot: HeldShot, contact_box: Box, known_boxes: dict[Offset, Box],
                  offset: Offset) -> Box:
    """Where the kicker should be in the picture at `offset`.

    His place in the nearest known picture, moved on at his pace, both against the still background.
    contact_box: his box in the contact picture, used while nothing nearer is known.
    """
    boxes = _boxes_on_same_side(known_boxes, offset) or {0: np.array(contact_box, float)}
    nearest = min(boxes, key=lambda known: abs(known - offset))
    box = boxes[nearest]
    size = np.array([box[2] - box[0], box[3] - box[1]])
    middle = _place_in_contact_camera(held_shot, box, nearest)
    middle = middle + _expected_move(held_shot, boxes, nearest, offset, middle, size)
    return _box_seen_in_picture(held_shot, middle, size, nearest, offset)


def _boxes_on_same_side(boxes: dict[Offset, Box], offset: Offset) -> dict[Offset, Box]:
    """The boxes of pictures on the same side of contact as `offset`, contact itself included."""
    side = 1 if offset > 0 else -1
    return {known: box for known, box in boxes.items() if known * side >= 0}


def _place_in_contact_camera(held_shot: HeldShot, box: Box, offset: Offset) -> Point:
    """The middle of his box in the picture at `offset`, in pixels of the contact picture's camera.

    Seen through one camera, places in different pictures can be compared: its turning is gone.
    """
    import ptz_track
    middle = np.array([list(_middle_of_box(box))])
    return ptz_track.transfer(held_shot.cams[offset], held_shot.cams[0], middle)[0]


def _expected_move(held_shot: HeldShot, boxes: dict[Offset, Box], nearest: Offset, offset: Offset,
                   middle: Point, size: Point) -> Point:
    """How far he moves from the picture `nearest` to the one at `offset`, in contact-camera pixels.

    At his pace between `nearest` and a picture 4 to 12 away from it, but at most his own size.
    No move if there is no such picture. middle, size: of his box in `nearest`; the middle in
    contact-camera pixels, the size in its own.
    """
    offsets_to_compare = [known for known in boxes
                          if NEAREST_PACE_OFFSET <= abs(known - nearest) <= FURTHEST_PACE_OFFSET]
    if not offsets_to_compare or nearest == offset:
        return np.zeros(2)
    compared = max(offsets_to_compare, key=lambda known: abs(known - nearest))
    middle_there = _place_in_contact_camera(held_shot, boxes[compared], compared)
    move_per_picture = (middle - middle_there) / (nearest - compared)
    move = move_per_picture * (offset - nearest)
    kicker_size = size.max() * held_shot.cams[0].focal / held_shot.cams[nearest].focal
    return move * min(1, kicker_size / max(np.linalg.norm(move), SMALLEST_MOVE))


def _box_seen_in_picture(held_shot: HeldShot, middle_at_contact: Point, size: Point,
                         nearest: Offset, offset: Offset) -> Box:
    """The box in the picture at `offset` round a place given in contact-camera pixels.

    size: width and height of his box in the picture `nearest`; how far each is zoomed in counts.
    """
    import ptz_track
    middle = ptz_track.transfer(held_shot.cams[0], held_shot.cams[offset],
                                middle_at_contact[None])[0]
    half = size * held_shot.cams[offset].focal / held_shot.cams[nearest].focal / 2
    return np.array([*(middle - half), *(middle + half)])


# ---- kicker-crops: one ring of pictures cut round the kicker
def run_kicker_crops(
    self, path: str, view: View, ring: list[Offset], seen: list[Look]
) -> BlockOutput:
    """The pictures of one ring of offsets, cut round where the kicker should be.

    Returns `rows` as `_make_kicker_crop_row` makes them, none for a picture he should have left.
    """
    import kit
    held_shot = kit.view(path, view)
    known_boxes = _boxes_of_kicker(seen)
    rows = []
    for offset in ring:
        expected = _expected_box(held_shot, view["box"], known_boxes, offset)
        if _middle_is_in_picture(expected):
            rows.append(_make_kicker_crop_row(held_shot.keep[offset], offset, expected))
    return {"rows": _as_plain_values(rows)}


def _boxes_of_kicker(seen: list[Look]) -> dict[Offset, Box]:
    """The box round the kicker's joints in each picture he was found in."""
    import sequence
    _, joints = _people_and_kicker_by_offset(seen)
    return {offset: sequence.around(xy, confidence) for offset, (xy, confidence) in joints.items()}


def _middle_is_in_picture(box: Box) -> bool:
    """Whether the middle of the box lies in the picture."""
    x, y = _middle_of_box(box)
    return 0 < x < FULL_WIDTH - 1 and 0 < y < FULL_HEIGHT - 1


def _make_kicker_crop_row(picture: Picture, offset: Offset, expected: Box) -> dict[str, Any]:
    """One picture cut round the box he is expected in.

    In the row, `expected` is that box in the whole picture, `box` the same in the crop, and
    `corner` where the crop's top left lies.
    """
    x, y = _middle_of_box(expected)
    half = max(CROP_SIDE_PER_BOX * _longer_side(expected) / 2, SMALLEST_HALF_CROP) + CROP_SPARE
    image, corner = _cut_out_box(picture, [x - half, y - half, x + half, y + half])
    left, top = corner
    box_in_crop = [expected[0] - left, expected[1] - top, expected[2] - left, expected[3] - top]
    return dict(offset=offset, corner=corner, expected=expected, image=image, box=box_in_crop)


# ---- view-to-numbers: one view without its pictures
def run_view_numbers(self, path: str, view: View, seen: list[Look], failed: str) -> BlockOutput:
    """One view as kick3d-motion wants it: cameras, clock and people, only numbers.

    failed: why the view could not be followed, or "". If it failed, only contact has a camera.
    Returns the `numbers`, and `him`: {offset: the kicker's joints and confidences}.
    """
    people, joints = _people_and_kicker_by_offset(seen)
    contact_numbers = _contact_numbers(view, seen)
    if failed:
        numbers_at_contact_only = dict(cameras={"0": contact_numbers["camera"]}, clock={"0": 0},
                                       people=people)
        return {
            "numbers": _as_plain_values(dict(contact_numbers, **numbers_at_contact_only)),
            "him": {}
        }
    followed = _followed_numbers(path, view, people, joints)
    kicker_joints = {
        offset: found
        for offset, found in joints.items()
        if offset in followed["cameras"]
    }
    return {
        "numbers": _as_plain_values(dict(contact_numbers, **followed)),
        "him": _as_plain_values(kicker_joints)
    }


def _contact_numbers(view: View, seen: list[Look]) -> dict[str, Any]:
    """What is known of a view from its contact picture, and how many pictures were looked at."""
    look_counts = dict(asked=len(seen), had_people=sum(bool(look["people"]) for look in seen))
    return dict(shot=view["shot"], contact=view["contact"], score=view["score"],
                camera=_packed_camera(view["camera"]), box=view["box"], looked=look_counts)


def _packed_camera(camera: Camera) -> list[float]:
    """Position 3, rotation by rows 9, focal length, lens bend: 14 numbers."""
    numbers = (*camera["position"], *np.ravel(camera["rotation"]), camera["focal"], camera["k1"])
    return [float(number) for number in numbers]


def _followed_numbers(
    path: str, view: View, people: dict[Offset, list[Person]], joints: dict[Offset, KickerJoints]
) -> dict[str, Any]:
    """Cameras pulled onto the painted lines, the clock, and the people in pictures with a camera.

    The clock counts new pictures since contact; pictures the film shows twice are in `repeated`.
    """
    import kit
    import ptz_track
    held_shot = kit.view(path, view)
    # the clock looks at the patch round these
    held_shot.joints = joints or _box_as_joints(view["box"])
    clock, repeated = held_shot.clock()
    settled = held_shot.settled()[0]
    cameras = {
        offset: _packed_camera(ptz_track.to_json(settled[offset]))
        for offset in sorted(settled)
    }
    people_with_camera = {offset: found for offset, found in people.items() if offset in cameras}
    return dict(cameras=cameras, clock=clock, repeated=sorted(repeated), people=people_with_camera)


def _box_as_joints(box: Box) -> dict[Offset, tuple[NDArray[np.float64], None]]:
    """Where he was never found: two corners of his box at contact stand in for his joints."""
    corners = np.array(box, float).reshape(2, 2)
    return {0: (corners, None)}


def run_view_toes(
    self, path: str, view: View, numbers: dict[str, Any], him: dict[str, list[list[Any]]]
) -> BlockOutput:
    """The tips of his boots in the same pictures, from ViTPose on this machine (port 8782).

    Never at the cost of the body: without the service there are none, and `note` says so.
    numbers, him: from `run_view_numbers`. Returns the `numbers` with `toes` added.
    """
    import kit
    try:
        held_shot = kit.view(path, view)
        joints = {int(offset): (np.array(xy, float), np.array(confidence, float))
                  for offset, (xy, confidence) in him.items()}
        _find_missing_toes(held_shot, joints)
        toes = {offset: held_shot.toes[offset] for offset in joints if offset in held_shot.toes}
        return {"numbers": dict(numbers, toes=_as_plain_values(toes)), "note": ""}
    except Exception as error:  # noqa: BLE001
        return {"numbers": numbers, "note": str(error)[:LONGEST_NOTE]}


def _find_missing_toes(held_shot: HeldShot, joints: dict[Offset, KickerJoints]) -> None:
    """Asks for the toes of all pictures with an ankle and no toes yet, and keeps them in the shot.

    All or none: if one answer cannot be used, nothing is kept.
    """
    import joints as joints_module
    import kit
    import sequence
    offsets_without_toes = [offset for offset in joints if offset not in held_shot.toes]
    offsets_to_ask = [
        offset for offset in offsets_without_toes
        if joints[offset][1][ANKLES].max() >= LEAST_ANKLE_CONFIDENCE
    ]
    if not offsets_to_ask:
        return
    with kit.toes_one_at_a_time:
        feet_by_picture = joints_module.toes([
            (held_shot.keep[offset], sequence.around(*joints[offset]), EITHER_WAY_UP)
            for offset in offsets_to_ask
        ])
    held_shot.toes.update({
        offset: joints_module.own_toes(*joints[offset], feet)
        for offset, feet in zip(offsets_to_ask, feet_by_picture)
    })


# ---- contact-toes: toes in the contact picture
def run_contact_toes(self, path: str, view: View, people: list[Person]) -> BlockOutput:
    """Toes for everybody kick3d-picture saw in the contact picture, as live/finish.py does it.

    One look at the feet in the kicker's box; each toe goes to the ankle it hangs on. Without the
    ViTPose service the people come back as they were, and `note` says why.
    """
    import joints as joints_module
    import kit
    if not people:
        return {"people": [], "note": "nobody to give toes to"}
    try:
        picture = kit.pictures(path, [view["contact"]])[view["contact"]]
        with kit.toes_one_at_a_time:
            feet = joints_module.toes([(picture, view["box"], EITHER_WAY_UP)])[0]
        return {
            "people": _as_plain_values([_add_toes(person, feet) for person in people]),
            "note": ""
        }
    except Exception as error:  # noqa: BLE001
        return {"people": people, "note": str(error)[:LONGEST_NOTE]}


def _add_toes(person: Person, feet: dict[str, Any]) -> dict[str, Any]:
    """The person with the toes that hang on his own ankles. feet: ViTPose's answer."""
    import joints as joints_module
    toes, confidence = joints_module.own_toes(*_joints_as_arrays(person), feet)
    return dict(person, toes=toes, toe_conf=confidence)


# ---- contact-joints and kicker-joints: joints and toes in one look, from this run's own ViTPose
def run_contact_joints(self, path: str, view: View) -> BlockOutput:
    """The kicker in the contact picture: his joints and toes, as `run_contact_toes` gives them."""
    import kit
    picture = kit.pictures(path, [view["contact"]])[view["contact"]]
    people = kit.look_at_person(picture, view["box"])
    return {"people": _as_plain_values([_add_toes(person, _own_feet(person)) for person in people])}


def _own_feet(person: Person) -> dict[str, Any]:
    """His toes and ankles in the form of live/joints.py `toes`."""
    return dict(toes=person["toes"], conf=person["toe_conf"], ankles=person["xy"][ANKLES])


def run_kicker_joints(
    self, path: str, view: View, offsets: list[Offset], seen: list[Look]
) -> BlockOutput:
    """The kicker followed from picture to picture, both ways from contact (live/sequence.py).

    ViTPose draws whoever is in the box it is given, so each box comes from the picture before.
    offsets: the pictures to look at. seen: earlier looks, which are not asked for again.
    Returns the new `looks`, none for a picture in which nobody could be him. His toes stay in the
    held shot, where `run_view_toes` finds them.
    """
    from concurrent.futures import ThreadPoolExecutor
    import joints as joints_module
    import kit
    import sequence
    held_shot = kit.view(path, view)
    people = {look["offset"]: [dict(person, xy=np.array(person["xy"], float),
                                    conf=np.array(person["conf"], float))
                               for person in look["people"]] for look in seen}
    boxes = {}  # of the pictures asked about now

    def look(offset: Offset, box: list[float]) -> dict[str, list[Person]]:
        """Who is in the box, asked once a picture."""
        if offset not in people:
            people[offset], boxes[offset] = kit.look_at_person(held_shot.keep[offset], box), box
        return {"people": people[offset]}

    def follow(way: list[Offset], box: Box, joints: Any) -> dict[Offset, KickerJoints]:
        """His joints in these pictures, outwards. `look` gets the offset in place of a picture."""
        return sequence.follow({offset: offset for offset in way}, way, box, joints, look)[0]

    outwards = sorted({*offsets, *people}, key=abs)
    found = follow([offset for offset in outwards if offset == 0], view["box"], None)
    start_box, start_joints = view["box"], None
    if 0 in found:
        start_box, start_joints = sequence.around(*found[0]), found[0][0]
    both_ways = [[offset for offset in outwards if offset * side > 0] for side in (-1, 1)]
    with ThreadPoolExecutor(len(both_ways)) as pool:
        for found_one_way in pool.map(lambda way: follow(way, start_box, start_joints), both_ways):
            found.update(found_one_way)
    looks = []
    for offset in sorted(set(found) & set(boxes)):
        kicker = next(person for person in people[offset] if person["xy"] is found[offset][0])
        held_shot.toes[offset] = joints_module.own_toes(*found[offset], _own_feet(kicker))
        looks.append(dict(offset=offset, corner=[0, 0], expected=boxes[offset], people=[kicker]))
    return {"looks": _as_plain_values(looks)}


# ---- ball-crops: the places in which the ball is looked for
def run_ball_crops(self, path: str, looks: list[BallLook]) -> BlockOutput:
    """The parts of the pictures in which the ball is looked for, one row a look."""
    import kit
    pictures = kit.pictures(path, [look["frame"] for look in looks])
    return {
        "rows": _as_plain_values(
            [_make_ball_crop_row(pictures[look["frame"]], look) for look in looks])
    }


def _make_ball_crop_row(picture: Picture, look: BallLook) -> dict[str, Any]:
    """One look at the ball: its crop, where that lies, and whether SAM 3 may look too."""
    left, top, right, bottom = look["crop"]
    image, corner = _cut_out_box(picture, look["crop"])
    return dict(
        image=image,
        corner=corner,
        crop=[0, 0, right - left, bottom - top],
        rule="if nothing" if SAM3_FIRST <= look["n"] <= SAM3_LAST else "never",
        place=dict(shot=look["shot"], frame=look["frame"]),
        look=dict(look, corner=corner),
    )


# ---- video-to-pieces: a video in pieces, for the hosted cut finder
class _VideoPackets:
    """The compressed pictures of a video, in the order of the file. Nothing is decoded.

    times: when each is shown. sizes: bytes. key_frames: positions at which decoding can begin.
    """

    def __init__(self, path: str) -> None:
        """path: of the video file."""
        import av
        with av.open(path) as video:
            stream = video.streams.video[0]
            self.pictures_per_second = float(stream.average_rate)
            picture_facts = [(packet.pts, packet.size, packet.is_keyframe)
                             for packet in video.demux(stream)
                             if _holds_picture(packet)]
        self.times = [time for time, _, _ in picture_facts]
        self.sizes = [size for _, size, _ in picture_facts]
        self.key_frames = [
            position for position, (_, _, is_key_frame) in enumerate(picture_facts) if is_key_frame
        ]
        self.number_by_time = {time: number for number, time in enumerate(sorted(self.times))}

    def __len__(self) -> int:
        """How many pictures the video has."""
        return len(self.times)

    def frame_number(self, position: int) -> FrameNumber:
        """Which picture of the video is at this position; past the end, the number of pictures."""
        return self.number_by_time[self.times[position]] if position < len(self) else len(self)

    def end_of_key_stretch(self, key_number: int) -> int:
        """The position after the last picture that needs key frame number `key`."""
        following = key_number + 1
        return self.key_frames[following] if following < len(self.key_frames) else len(self)

    def end_with_overlap(self, key_number: int) -> int:
        """The same, with the pictures that come along after it."""
        return min(self.end_of_key_stretch(key_number) + OVERLAP_PICTURES, len(self))

    def start_of_piece(self, first_key: int) -> int:
        """The position at which a piece begins: one key frame before its core."""
        return self.key_frames[max(first_key - 1, 0)]


def _holds_picture(packet: Any) -> bool:
    """Whether a packet of the av library holds a picture: the last one of a file is empty."""
    return packet.dts is not None


def run_pieces(self, path: str, most: int) -> BlockOutput:
    """The file cut at key frames into pieces of at most `most` bytes, without decoding it.

    Pieces overlap: each judges only its own core of frames, `core_start` up to `core_end`.
    """
    packets = _VideoPackets(path)
    pieces = [
        _make_piece(path, packets, first_key, last_key)
        for first_key, last_key in _split_into_cores(packets, most)
    ]
    return {"pieces": pieces, "fps": packets.pictures_per_second, "frames": len(packets)}


def _split_into_cores(packets: _VideoPackets, most: int) -> list[tuple[int, int]]:
    """The cores, one after another, each as long as a piece of `most` bytes can judge.

    Each by the numbers of its first and its last key frame.
    """
    cores, first_key = [], 0
    while first_key < len(packets.key_frames):
        last_key = _last_key_that_fits(packets, first_key, most)
        cores.append((first_key, last_key))
        first_key = last_key + 1
    return cores


def _last_key_that_fits(packets: _VideoPackets, first_key: int, most: int) -> int:
    """The last key frame a piece of `most` bytes can judge: always one, however large that is."""
    start = packets.start_of_piece(first_key)
    for key_number in range(first_key + 1, len(packets.key_frames)):
        if sum(packets.sizes[start:packets.end_with_overlap(key_number)]) > most:
            return key_number - 1
    return len(packets.key_frames) - 1


def _make_piece(path: str, packets: _VideoPackets, first_key: int, last_key: int) -> dict[str, Any]:
    """One piece of the video as text, and which frames it holds and judges."""
    start, stop = packets.start_of_piece(first_key), packets.end_with_overlap(last_key)
    core_start = packets.frame_number(packets.key_frames[first_key]) if first_key else 0
    data = _copy_packets(path, start, stop)
    return dict(
        video=base64.b64encode(data).decode(),
        first_frame=packets.frame_number(start),
        core_start=core_start,
        core_end=packets.frame_number(packets.end_of_key_stretch(last_key)),
        fps=packets.pictures_per_second,
        bytes=len(data),
        frames=stop - start,
    )


def _copy_packets(path: str, start: int, stop: int) -> bytes:
    """An MP4 file of the pictures at positions `start` up to `stop` of the video."""
    import av
    file = io.BytesIO()
    with av.open(path) as video, av.open(file, "w", format="mp4") as piece:
        source = video.streams.video[0]
        target = piece.add_stream_from_template(source, opaque=True)
        pictures = (packet for packet in video.demux(source) if _holds_picture(packet))
        first_time = None
        for position, packet in enumerate(pictures):
            if not start <= position < stop:
                continue
            if first_time is None:
                first_time = packet.pts
            packet.pts -= first_time  # the piece's own clock begins at its first picture
            packet.dts -= first_time
            packet.stream = target
            piece.mux(packet)
    return file.getvalue()
