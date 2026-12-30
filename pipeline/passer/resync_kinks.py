"""The kink that a touch puts in each view's own track of the ball: stage `kinks` of resync.py.

Each view alone, in its own pictures, with the camera's turn and zoom taken out.
"""
from typing import NamedTuple

from numpy.typing import NDArray

from shared import ROOT, np
from file_io import read_json
from ptz_track import Camera
from resync_reconstruction import BallPlaces, place_at, places_by_time
from resync_sightings import BallSighting, Recorded, load_recorded, own_frame, shared_time
from scene_types import ExactFrame, JsonDict, PixelPoint, PixelPoints, Point3D, Shot
from views import FRAMES_PER_SECOND, PASS_TIME, SHOTS

# Numbers without another source were chosen by hand on this clip.
EVENTS = {"pass": PASS_TIME, "trap": -0.6094, "shot": 0.0, "keeper": 0.22, "bounce": 1.165}
# Seconds of track used before and after each event.
SPAN = {
    "pass": (0.25, 0.17),
    "trap": (0.25, 0.25),
    "shot": (0.17, 0.17),
    "keeper": (0.17, 0.21),
    "bounce": (0.21, 0.17),
}
NEAR_SCENE_BALL = 0.6  # metres: a sighting further from the scene's ball is something else
# Metres along the line of sight to the point that is projected again to take out turn and zoom.
FAR_AWAY = 50
KINK_REACH = 3.0  # frames to each side of where the scene has the event
FEWEST_ON_A_SIDE = 3  # frames of track needed before and after a kink
COARSE_STEP = 0.1  # frames
FINE_STEP, FINE_REACH = 0.02, 0.12
ROBUST_ROUNDS = 8
ROBUST_MISFIT = 1.0  # pixels: larger misfits count less and less
LARGEST_REDRAWN_MISFIT = 4  # pixels
REDRAWS = 200
NUMBERS_FITTED = 5  # a place, and two speeds and two bends, for each picture axis
KINK_NEARBY = 4  # frames: the frames listed as near a kink
SMALLEST_ERROR = 0.1  # frames: no kink is taken to be surer than this


class Track(NamedTuple):
    """One view's own track of the ball round one event."""

    frames: NDArray[np.float64]  # as floats, in order
    pixels: PixelPoints  # with the camera's turn and zoom taken out


class BrokenCurve(NamedTuple):
    """Two second-order curves that meet at a kink, fitted to a track."""

    misfits: PixelPoints  # track minus curve
    curve: PixelPoints  # at the track's frames
    cost: float
    turn: float  # the change of speed at the kink, pixels a frame


def print_kinks() -> None:
    """The kinks, and how late each view's are against the mean of the four."""
    kinks = find_kinks()
    for event, by_shot in kinks.items():
        for shot, kink in by_shot.items():
            print(event, shot, kink)
    print("late against the mean of the four, pictures "
          "(positive: this view's kink comes late on the scene's clock)")
    for event, by_shot in kinks.items():
        times = np.array([by_shot[shot]["at_s"] for shot in SHOTS]) * FRAMES_PER_SECOND
        weights = np.array([1 / error_of(by_shot[shot]) ** 2 for shot in SHOTS])
        mean = (times * weights).sum() / weights.sum()
        print("%-7s" % event, "mean at %.4f s" % (mean / FRAMES_PER_SECOND), {
            shot: "%+.2f +- %.2f" % (time - mean, by_shot[shot]["error_pictures"])
            for shot, time in zip(SHOTS, times)
        })


def error_of(kink: JsonDict) -> float:
    """A kink's error in frames, but never less than SMALLEST_ERROR."""
    return max(kink["error_pictures"], SMALLEST_ERROR)


def find_kinks() -> dict[str, dict[Shot, JsonDict]]:
    """Every kink: {event: {shot: when it is, how sure that is, and how sharp it is}}."""
    recorded = load_recorded()
    scene = read_json(ROOT / "live/out/scenes/seriea-pass-long.json")
    scene_ball = places_by_time(scene["ball"])
    return {
        event: {
            shot: describe_kink(track_of_ball(recorded, scene_ball, event, shot), event, shot)
            for shot in SHOTS
        }
        for event in EVENTS
    }


def track_of_ball(
        recorded: Recorded, scene_ball: BallPlaces, event: str, shot: Shot) -> Track:
    """One view's track of the ball round an event, as if the camera had not moved.

    In each frame the sighting nearest the scene's ball is used, if it is near enough. The 3D ball
    only chooses between sightings; the track itself is in pictures.
    """
    event_time = EVENTS[event]
    before, after = SPAN[event]
    cameras = recorded.cameras[shot]
    still_camera = cameras[int(round(own_frame(shot, event_time)))]
    pixels = {}
    for frame, found in recorded.sightings[shot].items():
        seconds = shared_time(shot, frame)
        is_in_span = event_time - before <= seconds <= event_time + after
        if not is_in_span or frame not in cameras or not found:
            continue
        xy = sighting_near(found, cameras[frame], place_at(scene_ball, seconds))
        if xy is not None:
            pixels[frame] = move_to_camera(xy, cameras[frame], still_camera)
    frames = sorted(pixels)
    return Track(np.array(frames, float), np.array([pixels[frame] for frame in frames]))


def sighting_near(
        found: list[BallSighting], camera: Camera, place: Point3D) -> PixelPoint | None:
    """The sighting nearest where a place is in the picture, or None if none is near enough."""
    expected = camera.project(place[None])[0]
    metres_per_pixel = camera.depth(place[None])[0] / camera.focal
    nearest = min(found, key=lambda sighting: np.linalg.norm(sighting["xy"] - expected))
    is_near = np.linalg.norm(nearest["xy"] - expected) * metres_per_pixel < NEAR_SCENE_BALL
    return nearest["xy"] if is_near else None


def move_to_camera(xy: PixelPoint, camera: Camera, still_camera: Camera) -> PixelPoint:
    """Where a pixel of one picture would be in the picture of the camera at another moment."""
    direction = camera.rays(xy[None])[0]
    return still_camera.project((camera.position + FAR_AWAY * direction)[None])[0]


def describe_kink(track: Track, event: str, shot: Shot) -> JsonDict:
    """The kink in one track: when, how sure, and how sharp."""
    kink = find_kink(track, own_frame(shot, EVENTS[event]))
    fit = fit_broken_curve(track, kink)
    return dict(
        picture=round(kink, 2),
        error_pictures=round(kink_error(track, fit, own_frame(shot, EVENTS[event])), 2),
        at_s=round(shared_time(shot, kink), 4),
        misfit_px=round(float(np.sqrt(np.median((fit.misfits ** 2).sum(1)))), 2),
        turn_px_per_picture=round(fit.turn, 1),
        pictures=len(track.frames),
        near=[int(frame) for frame in track.frames if abs(frame - kink) < KINK_NEARBY],
    )


def fit_broken_curve(track: Track, kink: ExactFrame) -> BrokenCurve:
    """Second-order curves before and after a kink, with one value there.

    Large misfits count less.
    """
    since = track.frames - kink
    is_before = since < 0
    basis = np.stack([
        np.ones_like(since),
        np.where(is_before, since, 0),
        np.where(is_before, since * since, 0),
        np.where(~is_before, since, 0),
        np.where(~is_before, since * since, 0),
    ], 1)
    weights = np.ones(len(since))
    for _ in range(ROBUST_ROUNDS):
        coefficients = np.linalg.lstsq(
            basis * weights[:, None], track.pixels * weights[:, None], rcond=None)[0]
        misfits = track.pixels - basis @ coefficients
        weights = 1 / np.sqrt(1 + (np.linalg.norm(misfits, axis=1) / ROBUST_MISFIT) ** 2)
    _, speed_before, _, speed_after, _ = coefficients
    return BrokenCurve(
        misfits=misfits,
        curve=basis @ coefficients,
        cost=float(np.sum(np.sqrt(1 + (misfits ** 2).sum(1)) - 1)),
        turn=float(np.linalg.norm(speed_after - speed_before)),
    )


def best_kink(track: Track, kinks: NDArray[np.float64]) -> ExactFrame:
    """Of some moments, the one at which a kink fits the track best."""
    def cost(kink: ExactFrame) -> float:
        frames_before = (track.frames < kink).sum()
        frames_after = (track.frames >= kink).sum()
        if min(frames_before, frames_after) < FEWEST_ON_A_SIDE:
            return np.inf
        return fit_broken_curve(track, kink).cost

    return float(kinks[int(np.argmin([cost(kink) for kink in kinks]))])


def coarse_kinks(middle: ExactFrame) -> NDArray[np.float64]:
    """The moments tried first: within KINK_REACH frames of where the scene has the event."""
    return np.arange(middle - KINK_REACH, middle + KINK_REACH + 0.01, COARSE_STEP)


def find_kink(track: Track, middle: ExactFrame) -> ExactFrame:
    """The kink nearest an event, first roughly, then finely. middle: where the scene has it."""
    rough = best_kink(track, coarse_kinks(middle))
    fine = np.arange(rough - FINE_REACH, rough + FINE_REACH + 0.001, FINE_STEP)
    return best_kink(track, fine)


def kink_error(track: Track, fit: BrokenCurve, middle: ExactFrame) -> float:
    """How sure a kink is, in frames: found again REDRAWS times with the misfits drawn anew."""
    random = np.random.default_rng(0)
    count = len(track.frames)
    # The fit follows the points a little, so their real misfits are larger than what is left.
    scale = np.sqrt(count / max(count - NUMBERS_FITTED, 1))
    usual_misfits = fit.misfits[np.linalg.norm(fit.misfits, axis=1) < LARGEST_REDRAWN_MISFIT]
    kinks = []
    for _ in range(REDRAWS):
        drawn = usual_misfits[random.integers(len(usual_misfits), size=count)]
        redrawn = Track(track.frames, fit.curve + scale * drawn)
        kinks.append(best_kink(redrawn, coarse_kinks(middle)))
    # The middle 68 of 100: one standard deviation to each side.
    low, high = np.percentile(kinks, [16, 84])
    return (high - low) / 2
