"""Points between pictures and the pitch, for cameras as the stored runs write them.

A camera is 14 numbers: position 3 (meters), rotation by rows 9, focal length (pixels of a frame
1920 wide), lens bend. The same formula as View.px in pipeline/live/body3d.py.
"""
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

MIDDLE = np.array([960.0, 540.0])
STEPS_TO_UNBEND = 20            # the bend is small, so this converges far below a pixel
NEAREST, FARTHEST = 5.0, 250.0  # meters from a camera at which a player can be

Camera = NDArray[np.float64]        # shape (14,)
Places = NDArray[np.float64]        # shape (points, 2), pixels of the 1920 x 1080 frame
Points = NDArray[np.float64]        # shape (points, 3), meters


def project(camera: Camera, points: Points) -> Places:
    """Where the camera sees the points."""
    in_camera = (points - camera[:3]) @ camera[3:12].reshape(3, 3).T
    flat = in_camera[:, :2] / in_camera[:, 2:]
    bend = 1 + camera[13] * (flat ** 2).sum(axis=1, keepdims=True)
    return camera[12] * flat * bend + MIDDLE


def line_of_sight(camera: Camera, place: NDArray[np.float64]) -> NDArray[np.float64]:
    """The direction, length 1, in which the camera sees this place of the picture."""
    bent = (place - MIDDLE) / camera[12]
    flat = bent.copy()
    for _ in range(STEPS_TO_UNBEND):
        flat = bent / (1 + camera[13] * (flat ** 2).sum())
    direction = np.array([*flat, 1.0]) @ camera[3:12].reshape(3, 3)
    return direction / np.linalg.norm(direction)


def triangulate(cameras: list[Camera], places: Places, weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """The point whose pictures lie nearest the places. At least two cameras."""
    left, right = np.zeros((3, 3)), np.zeros(3)     # first the point nearest all lines of sight
    for camera, place, weight in zip(cameras, places, weights, strict=True):
        direction = line_of_sight(camera, place)
        across = weight * (np.eye(3) - np.outer(direction, direction))
        left, right = left + across, right + across @ camera[:3]
    start = np.linalg.solve(left, right)
    # In pixels per meter at the player, so that a close-up does not outweigh a wide view.
    scales = np.array([camera[12] / np.linalg.norm(start - camera[:3]) for camera in cameras])

    def misses(point: NDArray[np.float64]) -> NDArray[np.float64]:
        seen = np.array([project(camera, point[None])[0] for camera in cameras])
        return ((seen - places) * (np.sqrt(weights) / scales)[:, None]).ravel()
    return np.asarray(least_squares(misses, start).x)


def distance_to_sight_line(camera: Camera, place: NDArray[np.float64], other: Camera,
                           place_in_other: NDArray[np.float64]) -> float:
    """Pixels between a place and the line on which another camera's place must lie in this picture.

    All that two cameras can say: an error along the line stays unseen.
    """
    direction = line_of_sight(other, place_in_other)
    along = other[:3] + np.geomspace(NEAREST, FARTHEST, 400)[:, None] * direction
    is_ahead = (along - camera[:3]) @ camera[3:12].reshape(3, 3)[2] > 1
    line = project(camera, along[is_ahead])
    if len(line) < 2:
        return float("nan")
    starts, steps = line[:-1], np.diff(line, axis=0)
    shares = np.clip(((place - starts) * steps).sum(axis=1) / (steps ** 2).sum(axis=1), 0, 1)
    return float(np.linalg.norm(starts + shares[:, None] * steps - place, axis=1).min())
