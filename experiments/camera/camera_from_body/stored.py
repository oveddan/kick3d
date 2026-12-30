"""Read what earlier runs stored about each kick, and rebuild the 3D body from any choice of views.

Two stored sources are joined, both made with ViTPose, the project's most accurate 2D model:
    pipeline/workflows_hosted/motion/out/given/<clip>.json
        for each view whose camera the pitch lines gave: joints, toes, clock, a camera per picture
    pipeline/live/cam_from_body/work/looks/<clip>_<shot>.pkl
        for every kick shot, solved or not: joints, clock, how the background moved

The 3D body is made by the project's own motion step, taken from a fixed commit because the files
are being rewritten. Nothing here calls a model or writes outside out/.

World axes: origin on the middle of the goal line, x into the pitch, y along the goal line, z up,
metres. Pixels are those of a 1920 x 1080 picture. A picture is named by its offset: the number of
pictures after the contact picture of its own shot (negative before it).
"""
import hashlib
import json
import pickle
import subprocess
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "out"
BODIES = OUT / "bodies"
GIVEN = ROOT / "pipeline/workflows_hosted/motion/out/given"
BALLS = ROOT / "pipeline/workflows_hosted/motion/out/laptop"
LOOKS = ROOT / "pipeline/live/cam_from_body/work/looks"

CLIPS = ["yamal", "pulisic", "ronaldo", "seriea", "bellingham", "debruyne", "vinicius"]

# The commit whose motion step rebuilds the bodies, so that a file being edited cannot change them.
MOTION_COMMIT = "03aa6d2"
MOTION_DEFINITION = "workflows_hosted/motion/kick3d-motion.json"

JOINT_COUNT = 17            # the COCO joints, in COCO order
POINT_COUNT = 20            # the joints, then the left toe, the right toe and the ball
LEFT_TOE = 17
BALL = 19
PLAYER_HEIGHT = 1.8         # metres; the project's usual height when a miss is given in % of it
PICTURE_SIZE = (1920, 1080)
PICTURE_CENTRE = np.array([960.0, 540.0])
FEWEST_PICTURES = 4         # a held-out view with fewer cameras than this has nothing to test on
GRAVITY = np.array([0.0, 0.0, -9.81])   # metres per second squared
BALL_SURENESS = 0.9         # weight of a found ball, like that of a clearly seen joint

Matrix3 = NDArray[np.float64]           # (3, 3)
Homographies = NDArray[np.float64]      # (pictures, 3, 3): contact picture -> that picture, pixels
PointsInPictures = NDArray[np.float64]  # (pictures, POINT_COUNT, 2), pixels; nan where not found
Sureness = NDArray[np.float64]          # (pictures, POINT_COUNT), 0 to 1; 0 where not found
PointsInTime = NDArray[np.float64]      # (instants, POINT_COUNT, 3), world metres; nan if unknown
Points3D = NDArray[np.float64]          # (..., 3), world metres
Pixels = NDArray[np.float64]            # (..., 2)
GivenView = dict[str, Any]              # one view as the motion step takes it


@dataclass
class Camera:
    """A camera: where it stands, how it is turned (rows: right, down, forward) and its zoom."""
    position: Points3D
    rotation: Matrix3
    focal: float                        # pixels
    bend: float = 0.0                   # the lens's first bending term, k1

    def project(self, points: Points3D) -> Pixels:
        """Where world points land in the picture; nan for a point behind the camera."""
        in_camera = (points - self.position) @ self.rotation.T
        depth = in_camera[..., 2:]
        flat = in_camera[..., :2] / np.where(depth > 0.1, depth, np.nan)
        bent = flat * (1 + self.bend * (flat ** 2).sum(-1, keepdims=True))
        return self.focal * bent + PICTURE_CENTRE

    def rays(self, pixels: Pixels) -> Points3D:
        """The unit directions, in world axes, in which pixels are seen (lens bend ignored)."""
        flat = (pixels - PICTURE_CENTRE) / self.focal
        in_camera = np.concatenate([flat, np.ones(flat.shape[:-1] + (1,))], axis=-1)
        in_world = in_camera @ self.rotation
        return in_world / np.linalg.norm(in_world, axis=-1, keepdims=True)

    def pixels_per_metre(self, point: Points3D) -> float:
        """How large a metre is drawn at a world point."""
        return self.focal / float(self.rotation[2] @ (point - self.position))

    def packed(self) -> list[float]:
        """The 14 numbers in which the motion step takes a camera."""
        numbers = [*self.position, *self.rotation.ravel(), self.focal, self.bend]
        return [float(number) for number in numbers]


@dataclass
class Look:
    """What one shot shows of the kicker, without any camera."""
    clip: str
    shot: int
    contact_frame: int
    frame_rate: float                   # pictures per second of the video
    offsets: list[int]
    clock: NDArray[np.float64]          # for each picture, new pictures shown since contact
    pixels: PointsInPictures
    sureness: Sureness
    background: Homographies
    true_cameras: list[Camera] = field(default_factory=list)    # from the pitch lines; may be empty

    @property
    def contact_index(self) -> int:
        """The place of the contact picture (or the nearest one) in the lists."""
        return int(np.argmin(np.abs(self.offsets)))

    def only(self, chosen: list[int]) -> "Look":
        """The same shot with some of its pictures, given by their places in the lists."""
        cameras = [self.true_cameras[index] for index in chosen] if self.true_cameras else []
        return replace(self, offsets=[self.offsets[index] for index in chosen],
                       clock=self.clock[chosen], pixels=self.pixels[chosen],
                       sureness=self.sureness[chosen], background=self.background[chosen],
                       true_cameras=cameras)


@dataclass
class Motion:
    """The kicker's 3D points, and the ball's, over time."""
    times: NDArray[np.float64]          # seconds from contact, evenly spaced
    points: PointsInTime
    timings: dict[int, tuple[float, float]]     # {shot used: (speed, shift in pictures)}

    def at(self, times: NDArray[np.float64]) -> PointsInTime:
        """The points at any times, in proportion between instants; nan outside the window."""
        inside = (times >= self.times[0] - 1e-6) & (times <= self.times[-1] + 1e-6)
        later = np.clip(np.searchsorted(self.times, times), 1, len(self.times) - 1)
        step = self.times[later] - self.times[later - 1]
        share = np.clip((times - self.times[later - 1]) / step, 0, 1)[:, None, None]
        # at an instant itself the neighbour does not count, so its gaps must not either
        before = np.where(share >= 1, 0, self.points[later - 1])
        after = np.where(share <= 0, 0, self.points[later])
        found = before * (1 - share) + after * share
        return np.where(inside[:, None, None], found, np.nan)

    def middle(self) -> Points3D:
        """The middle of the body at contact."""
        at_contact = self.at(np.zeros(1))[0, 5:JOINT_COUNT]
        return np.nanmean(at_contact, axis=0)


def packed_camera(camera: dict[str, Any]) -> list[float]:
    """The 14 numbers in which the motion step takes a camera, from its stored dictionary."""
    rotation = np.ravel(camera["rotation"]).tolist()
    return [*camera["position"], *rotation, camera["focal"], camera.get("k1") or 0.0]


@cache
def given_views(clip: str) -> list[GivenView]:
    """The stored views of a clip whose cameras the pitch lines gave, one for each camera place."""
    views = json.loads((GIVEN / f"{clip}.json").read_text())["views"]
    for view in views:
        view["camera"] = packed_camera(view["camera"])
        view["cameras"] = {offset: packed_camera(camera)
                           for offset, camera in view["cameras"].items()}
    return views


@cache
def frame_rate_of(clip: str) -> float:
    """Pictures per second of a clip's video."""
    return json.loads((GIVEN / f"{clip}.json").read_text())["fps"]


def unpack_camera(numbers: list[float]) -> Camera:
    """A camera from its 14 stored numbers."""
    rotation = np.array(numbers[3:12], float).reshape(3, 3)
    return Camera(np.array(numbers[:3], float), rotation, numbers[12], numbers[13])


def background_of(clip: str, shot: int) -> dict[int, Matrix3]:
    """How the background moved: {offset: contact picture -> that picture}, as far as followed."""
    moved: dict[int, Matrix3] = {}
    for name in (f"{clip}_{shot}_long.pkl", f"{clip}_{shot}.pkl"):
        path = LOOKS / name
        stored = pickle.loads(path.read_bytes()) if path.exists() else {"failed": "not there"}
        if not stored.get("failed"):
            moved.update(stored["H"])
    return moved


def join_points(joints: list[Any], toes: list[Any] | None) -> tuple[Pixels, NDArray[np.float64]]:
    """Joints and toes of one picture as POINT_COUNT rows of pixels and sureness."""
    pixels = np.full((POINT_COUNT, 2), np.nan)
    sureness = np.zeros(POINT_COUNT)
    pixels[:JOINT_COUNT] = joints[0]
    sureness[:JOINT_COUNT] = joints[1]
    if toes:
        toe_pixels = np.array([[np.nan if value is None else value for value in toe]
                               for toe in toes[0]], float)
        pixels[LEFT_TOE:BALL] = toe_pixels
        sureness[LEFT_TOE:BALL] = np.where(np.isnan(toe_pixels[:, 0]), 0, toes[1])
    return pixels, sureness


def solved_look(clip: str, view: GivenView) -> Look:
    """One solved view as a `Look`, with its true cameras beside it."""
    background = background_of(clip, view["shot"])
    ball = balls_seen(clip).get(view["shot"], {})
    offsets = sorted(int(key) for key in view["cameras"]
                     if int(key) in background and (key in view["joints"] or int(key) in ball))
    pixels = np.full((len(offsets), POINT_COUNT, 2), np.nan)
    sureness = np.zeros((len(offsets), POINT_COUNT))
    for index, offset in enumerate(offsets):
        if str(offset) in view["joints"]:
            toes = view["toes"].get(str(offset))
            pixels[index], sureness[index] = join_points(view["joints"][str(offset)], toes)
        if offset in ball:
            pixels[index, BALL] = ball[offset]
            sureness[index, BALL] = BALL_SURENESS
    return Look(clip, view["shot"], view["contact"], frame_rate_of(clip), offsets,
                np.array([view["clock"][str(offset)] for offset in offsets], float),
                pixels, sureness, np.array([background[offset] for offset in offsets]),
                [unpack_camera(view["cameras"][str(offset)]) for offset in offsets])


def solved_looks(clip: str) -> list[Look]:
    """Every solved view of a clip with enough pictures to be held out."""
    if len(given_views(clip)) < 2:
        return []
    looks = [solved_look(clip, view) for view in given_views(clip)]
    return [look for look in looks if len(look.offsets) >= FEWEST_PICTURES]


# ---------------------------------------------------------------- the ball

@cache
def balls_seen(clip: str) -> dict[int, dict[int, Pixels]]:
    """Where the stored ball step saw the ball: {shot: {offset: pixels}}."""
    event = json.loads((BALLS / f"{clip}-c-ball.json").read_text())
    contact = {view["shot"]: view["contact"] for view in given_views(clip)}
    seen: dict[int, dict[int, Pixels]] = {}
    for view in event.get("views") or []:
        found = {place["frame"]: place["xy"] for place in view.get("flight") or []}
        if view["xy"]:
            found[view["frame"]] = view["xy"]
        if view["shot"] in contact:
            seen[view["shot"]] = {frame - contact[view["shot"]]: np.array(place, float)
                                  for frame, place in found.items()}
    return seen


def ball_flight(looks: list[Look], motion: Motion) -> Points3D:
    """The ball at each time of `motion`, from contact on, as the one free flight that best meets
    the lines of sight of the given views, each on the clock the motion step found for it.
    nan before contact, and everywhere if two views do not see it."""
    rows: list[NDArray[np.float64]] = []
    wanted: list[NDArray[np.float64]] = []
    seeing = 0
    for look in looks:
        speed, shift = motion.timings[look.shot]
        with_ball = np.flatnonzero(look.sureness[:, BALL] > 0)
        seeing += len(with_ball) > 0
        for index in with_ball:
            camera = look.true_cameras[index]
            seconds = max(0.0, (look.clock[index] - shift) * speed / look.frame_rate)
            ray = camera.rays(look.pixels[index, BALL])
            across = np.eye(3) - np.outer(ray, ray)     # what is left of a vector beside the ray
            rows.append(np.hstack([across, across * seconds]))
            wanted.append(across @ (camera.position - GRAVITY * seconds ** 2 / 2))
    path = np.full((len(motion.times), 3), np.nan)
    if seeing < 2:
        return path
    start_and_speed = np.linalg.lstsq(np.vstack(rows), np.concatenate(wanted), rcond=None)[0]
    after = motion.times >= 0
    seconds_after = motion.times[after][:, None]
    path[after] = (start_and_speed[:3] + start_and_speed[3:] * seconds_after
                   + GRAVITY * seconds_after ** 2 / 2)
    return path


# ---------------------------------------------------------------- the body

@cache
def motion_step() -> dict[str, Any]:
    """The names defined by the project's motion step, as it was in MOTION_COMMIT."""
    stored_file = f"{MOTION_COMMIT}:{MOTION_DEFINITION}"
    text = subprocess.check_output(["git", "show", stored_file], cwd=ROOT)
    block = json.loads(text)["dynamic_blocks_definitions"][0]
    names: dict[str, Any] = {"np": np, "cv2": cv2}
    exec(compile(block["code"]["run_function_code"], "motion_step", "exec"), names)  # noqa: S102
    return names


def contact_body(views: list[GivenView], body3d: Any, unpack: Any) -> dict[str, Any]:
    """The 3D body at contact from these views alone, by the project's own step."""
    seen = []
    for view in views:
        joints = view["joints"].get("0")
        if joints is None:
            continue
        person = {"xy": np.array(joints[0], float), "conf": np.array(joints[1], float),
                  "score": float(np.mean(joints[1])), "turn": 0}
        seen.append({"shot": view["shot"], "camera": unpack(view["camera"]),
                     "score": view["score"], "people": [person]})
    return body3d.solve(seen)


def solve_motion(views: list[GivenView], frame_rate: float) -> dict[str, Any]:
    """The motion event of these views, by the project's own step; its verdict may be refused."""
    names = motion_step()
    pose, body3d, window, sequence, _ = names["_live"]()
    body = contact_body(views, body3d, names["_camera"])
    event = names["_make"](sequence, pose, body3d, window, views, body, frame_rate, "view")
    return names["_plain"](event)


def points_of(event: dict[str, Any]) -> Motion | None:
    """The joints and toes of a motion event as a `Motion`; None if it was refused."""
    if not event.get("joints"):
        return None
    points = np.full((len(event["times"]), POINT_COUNT, 3), np.nan)
    unknown = [np.nan] * 3
    for instant, joints in enumerate(event["joints"]):
        toes = [event["left_toe"][instant], event["right_toe"][instant]]
        rows = [unknown if point is None else point for point in [*joints, *toes]]
        points[instant, :BALL] = rows
    timings = {view["shot"]: (view["speed"], view["shift"])
               for view in event["views"] if view["used"]}
    return Motion(np.array(event["times"], float), points, timings)


def rebuild_body(views: list[GivenView], frame_rate: float) -> Motion | None:
    """The kicker's motion from these views alone, kept in out/bodies; None if it is refused."""
    BODIES.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(json.dumps([views, frame_rate], sort_keys=True).encode()).hexdigest()
    path = BODIES / f"{name[:24]}.json"
    if not path.exists():
        try:
            event = solve_motion(views, frame_rate)
        except (ValueError, IndexError, np.linalg.LinAlgError) as error:
            event = {"joints": None, "why": [f"the motion step stopped: {error}"]}
        path.write_text(json.dumps(event))
    return points_of(json.loads(path.read_text()))


def body_without(clip: str, held_out: int, kept: list[int] | None = None) -> Motion | None:
    """The motion that has not seen shot `held_out`, with the ball from the same views.

    kept: use these shots only; None for every other solved view."""
    others = [view for view in given_views(clip) if view["shot"] != held_out
              and (kept is None or view["shot"] in kept)]
    motion = rebuild_body(others, frame_rate_of(clip))
    if motion is not None:
        looks = [look for look in solved_looks(clip) if look.shot in motion.timings]
        motion.points[:, BALL] = ball_flight(looks, motion)
    return motion
