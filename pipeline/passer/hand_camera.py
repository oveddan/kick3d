"""The camera of a shot that the chain refused, from places marked by eye in a few of its pictures.

The marks are in clip.py (`marked_pictures`): corners of the goal and of painted lines, and pixels
along painted lines. One place and one lens for the shot, and turn and zoom in each picture, are
fitted to them. It only has to be good enough to start from: window_cameras.py then finds the
painted lines by itself and fits again.

Writes out/hand_cameras.json {shot: {"frame", "camera", "score", "more"}}, which shared.py adds to
the stored run's cameras. "more" has the cameras of the other marked pictures, {frame: camera}.

    KICK3D_CLIP=modric pipeline/workflow/.venv/bin/python -B pipeline/passer/hand_camera.py
"""
from shared import OUT, np
from refine import least_squares, miss as line_misses, track
from pitchcam.ptz import ptz_camera
from clip import CLIP, MarkedPictures
from file_io import write_json
from picture_geometry import PICTURE_HEIGHT, PICTURE_WIDTH
from ptz_track import Camera
from scene_types import FrameIndex, Point3D, Points3D

SHARED = 4  # numbers for the whole shot: place x, y, z and lens
OWN = 4  # numbers for each picture: zoom, and turn about three axes
LENS_UNIT = 0.1  # of the lens term: a change this large counts as 1
FIRST_ZOOM = 9000.0  # pixels
SOFT_PIXELS = 3.0  # an error well over this counts for little
LARGEST_ERROR = 2000.0  # pixels: what a mark behind the camera counts as
UP = np.array([0.0, 0.0, 1.0])


def main() -> None:
    """Fits every shot with marks and writes the file."""
    cameras = {}
    for shot, (place, marks) in CLIP.marked_pictures.items():
        fitted = fit_marks(np.array(place, float), marks)
        as_json = {frame: track.to_json(camera) for frame, camera in fitted.items()}
        first = next(iter(as_json))
        # The chain's score is about its own solver; it only weighs the views (pipeline/live/sequence.py).
        cameras[str(shot)] = dict(
            frame=first, camera=as_json.pop(first), score=1.0, more=as_json)
    write_json(OUT / "hand_cameras.json", cameras, indent=1)


def fit_marks(place: Point3D, marks: MarkedPictures) -> dict[FrameIndex, Camera]:
    """The cameras of the marked pictures of a shot.

    place: about where the camera stands, metres.
    """
    turns = [look_at(place, middle_of_corners(corners)) for corners, _ in marks.values()]

    def cameras_from(numbers: np.ndarray) -> list[Camera]:
        own = numbers[SHARED:].reshape(-1, OWN)
        return [
            ptz_camera(
                place + numbers[:3], track.cv2.Rodrigues(each[1:])[0] @ turn,
                FIRST_ZOOM * np.exp(each[0]), (PICTURE_WIDTH, PICTURE_HEIGHT),
                numbers[3] * LENS_UNIT)
            for each, turn in zip(own, turns)]

    def errors(numbers: np.ndarray) -> np.ndarray:
        rows = [numbers[3:4]]  # a light pull towards a lens that bends nothing
        for camera, (corners, lines) in zip(cameras_from(numbers), marks.values()):
            rows += [camera.project(np.array([corner], float))[0] - pixel
                     for corner, pixel in corners]
            rows += [line_misses(camera, name, np.array(pixels, float)) for name, pixels in lines]
        return np.clip(np.nan_to_num(np.concatenate(rows), nan=LARGEST_ERROR),
                       -LARGEST_ERROR, LARGEST_ERROR)

    steps = np.r_[5, 5, 2, 1, np.tile([0.1, 0.01, 0.01, 0.01], len(marks))]
    # First with every error in full, to get near; then without letting a bad mark decide.
    near = least_squares(errors, np.zeros(SHARED + OWN * len(marks)), x_scale=steps)
    fitted = least_squares(errors, near.x, x_scale=steps, loss="soft_l1", f_scale=SOFT_PIXELS)
    cameras = dict(zip(marks, cameras_from(fitted.x)))
    print("place", np.round(place + fitted.x[:3], 1), "errors in pixels, middle %.1f worst %.1f" % (
        np.median(np.abs(fitted.fun)), np.abs(fitted.fun).max()))
    return cameras


def middle_of_corners(corners: list[tuple[tuple, tuple]]) -> Point3D:
    """The middle of the marked places of a picture: about where it looks."""
    return np.mean([corner for corner, _ in corners], axis=0)


def look_at(place: Point3D, target: Point3D) -> Points3D:
    """The turn of a level camera at `place` that looks at `target`: right, down, forward."""
    forward = (target - place) / np.linalg.norm(target - place)
    right = np.cross(forward, UP)
    right = right / np.linalg.norm(right)
    return np.array([right, np.cross(forward, right), forward])


if __name__ == "__main__":
    main()
