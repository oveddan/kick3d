"""The one description of the `kick3d-scene` format: every field, its kind and its meaning.

The converters write these records and check.py checks a file against them, so a field that is
changed here changes for both. What a field means is said for readers in README.md.
"""
from typing import Any, Literal, NotRequired, TypedDict

FORMAT_NAME = "kick3d-scene"
FORMAT_VERSION = 1

UNITS = "metres, seconds"
AXES = "origin mid goal line, x into the pitch, y along the goal line, z up"
TIME_ZERO = "foot meets ball at the shot"
# The order of the joints in every body (COCO's).
JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
# A camera is [place x, y, z (metres); rotation by rows: right, down, forward (3 numbers each);
# focal length (pixels); lens term k1]: pipeline/live/sequence.py `pack`, app/explorer/geometry.js `project`.
CAMERA_LENGTH = 14

Point = list[float]  # x, y, z in metres
Body = list[Point | None]  # one entry a joint name; None where the joint is not known
Verdict = Literal["good", "rough", "refused"]


class Made(TypedDict):
    """Where the file comes from."""

    how: Literal["live run", "built offline"]
    date: str  # of the source, year-month-day
    source: str  # the run or the scene
    by_hand: list[str]  # plain sentences on what a person chose


class VideoFile(TypedDict):
    """The video that all frame numbers count in, from 0."""

    path: str  # from the project folder; of a video outside it only the file name
    fps: float
    width: int
    height: int
    frames: int


class Toes(TypedDict):
    """The tips of the feet, one entry an instant of the player's times."""

    left: list[Point | None]
    right: list[Point | None]


class ToeSupport(TypedDict):
    """How many views measured each toe, one entry an instant of the player's times; 0: no toe."""

    left: list[int]
    right: list[int]


PlacedFromBall = TypedDict("PlacedFromBall", {"joint": int, "from": float, "to": float})
"""A joint, by its number, that was not measured from `from` to `to`: it is where it is because the ball he
played was there. Its support is 0 then."""


class Player(TypedDict):
    """One player; times and joints run side by side."""

    id: str
    role: str
    name: str | None
    team: str | None
    shirt_number: int | None
    kicking_foot: Literal["left", "right"] | None
    kicking_foot_from: NotRequired[Literal["swing and sight lines to the ball"]]  # left out: from the kick itself
    times: list[float]
    joints: list[Body]
    toes: Toes | None
    # How well each instant was seen. A whole list is None if the source does not say.
    support: list[list[int]] | None  # views that measured each joint; 0: smoothed over, or missing
    score: list[list[float | None]] | None  # the pose model's, 0 to 1: the middle of the views
    miss_cm: list[float | None] | None  # the views' joints from the body: the middle of the views
    toe_support: NotRequired[ToeSupport | None]  # may be left out: live runs do
    placed_from_ball: NotRequired[list[PlacedFromBall]]  # left out if there are none
    verdict: Verdict
    why: list[str]
    doubtful: list[str]


class BallPoint(TypedDict):
    """The ball's centre at one time."""

    t: float
    xyz: Point
    kind: Literal["measured", "fitted"]


class FilledPoint(TypedDict):
    """Where the ball is drawn at a time in a short hole between two points."""

    t: float
    xyz: Point


class BallSpeed(TypedDict):
    """The ball's speed as it leaves the foot, and whether a page may show it."""

    metres_per_second: float | None
    verdict: Verdict | None
    show: bool
    why: list[str]


class Ball(TypedDict):
    """The ball's path and speed."""

    points: list[BallPoint]
    filled: NotRequired[list[FilledPoint]]  # to be drawn, never to be counted or measured with; may be left out
    speed_off_foot: BallSpeed


class Event(TypedDict):
    """A named moment."""

    name: str
    t: float
    player: str | None  # a player's id


class View(TypedDict):
    """One shot of the video that shows the kick; its lists run side by side."""

    shot: int
    title: str
    first_frame: int
    last_frame: int
    contact_frame: int | None
    speed: float
    used: bool
    why: list[str]
    times: list[float]
    frames: list[int | None]
    cameras: list[list[float] | None]
    # {player's id: the middle distance of his drawn joints from those found in each picture}
    fit_px: dict[str, list[float | None]]


class CaptionFigure(TypedDict):
    """A number to be shown large, ready to read, and what it is."""

    value: str
    label: str


class Captions(TypedDict):
    """What a comparison says on the screen."""

    figures: list[CaptionFigure]
    lines: list[str]


class PictureJoints(TypedDict):
    """Joints drawn on one picture, and whose they are."""

    name: str  # for the screen
    joints: dict[str, list[float]]  # {name of the joint: its x and y in the video's pixels}


class Example(TypedDict):
    """One picture of the video, with the joints of a single model and of several cameras on it."""

    title: str
    shot: int
    frame: int
    one_picture: PictureJoints  # by a model that was given this picture alone
    several_views: PictureJoints  # the 3D body, through this picture's camera
    hand_marks: dict[str, list[float]]  # as `joints`, marked by a person
    wrong_joints: list[str]  # of `one_picture`: to be ringed; each has a hand mark
    figures: list[CaptionFigure]  # two: of `one_picture`, then of `several_views`
    lines: list[str]


class Scene(TypedDict):
    """A whole file."""

    format: str
    version: int
    name: str
    title: str
    # A comparison shows several bodies of one man: drawn as stored, with captions in place of speeds.
    kind: NotRequired[Literal["comparison"]]  # left out: a kick or a move
    captions: NotRequired[Captions]  # of a comparison, and only there
    examples: NotRequired[list[Example]]  # of a comparison: the page then shows these, and no 3D
    made: Made
    units: str
    axes: str
    time_zero: str
    video: VideoFile
    joint_names: list[str]
    players: list[Player]
    ball: Ball
    events: list[Event]
    views: list[View]
    sound_shot: int
    quality: dict[str, Any]  # Any: notes in whatever shape the source has them


RECORDS = [
    Scene, CaptionFigure, Captions, PictureJoints, Example, Made, VideoFile, Player, Toes, ToeSupport, Ball, BallPoint,
    FilledPoint, BallSpeed, Event, View]
