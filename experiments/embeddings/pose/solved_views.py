"""From which side the camera sees the kicker, where the stored run has a camera and a 3D body.

Read by build_pictures.py. Pictures are in pixels of the 1920 x 1080 video frame; bodies and
cameras are in metres on the pitch.
"""
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from descriptors import JOINT_NUMBER, Direction

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "pipeline/workflows_run/out/run5"
PICTURE_CENTRE = np.array([960.0, 540.0])

BodyMetres = NDArray[np.float64]    # shape (17, 3) in the pitch frame; NaN where a joint is missing
# A camera as the run stores it: position 3, rotation by rows 9, focal length in pixels, lens bend.
PackedCamera = NDArray[np.float64]  # shape (14,)


class Sighting(NamedTuple):
    """The kicker in one video frame, with the camera that saw him."""
    body: BodyMetres
    camera: PackedCamera


def sightings_of_clip(clip: str) -> dict[tuple[int, int], Sighting]:
    """{(shot, video frame): sighting} for every view the run's 3D motion used."""
    motion = json.loads((RUN / clip / "motion.json").read_text())["motion"]
    sightings = {}
    # "views" also lists those that were refused, without frames; a refused motion has none at all
    for view in motion.get("views") or []:
        for frame, body, camera in zip(view.get("frames") or [], motion["joints"],
                                       view.get("cameras") or []):
            if camera is not None:      # null at an instant the camera was not followed to
                sightings[view["shot"], frame] = Sighting(body_array(body), np.array(camera))
    return sightings


def body_array(stored_joints: list[Any]) -> BodyMetres:
    """The stored joints, null for a missing one, as an array."""
    missing = [np.nan] * 3
    return np.array([place or missing for place in stored_joints], float)


def solved_view(sighting: Sighting) -> Direction:
    """The direction from the middle of the hips to the camera, in the body's own axes."""
    body = sighting.body
    left_hip, right_hip = body[JOINT_NUMBER["left_hip"]], body[JOINT_NUMBER["right_hip"]]
    left_shoulder = body[JOINT_NUMBER["left_shoulder"]]
    right_shoulder = body[JOINT_NUMBER["right_shoulder"]]
    hips = (left_hip + right_hip) / 2
    up = unit((left_shoulder + right_shoulder) / 2 - hips)
    across = (left_shoulder - right_shoulder) + (left_hip - right_hip)
    left = unit(across - (across @ up) * up)        # square to the torso, also when he twists
    forward = np.cross(left, up)
    to_camera = unit(sighting.camera[:3] - hips)
    return np.array([forward @ to_camera, left @ to_camera, up @ to_camera])


def unit(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    """The vector at length 1."""
    return vector / np.linalg.norm(vector)


def solved_pixels_per_metre(sighting: Sighting) -> float:
    """How large one metre at the hips is in the video frame."""
    left_hip = sighting.body[JOINT_NUMBER["left_hip"]]
    focal_length = sighting.camera[12]
    return float(focal_length / np.linalg.norm(sighting.camera[:3] - left_hip))


def body_in_picture(sighting: Sighting) -> NDArray[np.float64]:
    """Where the camera sees the 3D joints, shape (17, 2), pixels of the video frame.

    The formula is that of View.px in pipeline/live/body3d.py, written again because that file is being
    rewritten while this is made.
    """
    position = sighting.camera[:3]
    rotation = sighting.camera[3:12].reshape(3, 3)
    focal_length, lens_bend = sighting.camera[12:]
    in_camera = (sighting.body - position) @ rotation.T
    flat = in_camera[:, :2] / in_camera[:, 2:]
    bend = 1 + lens_bend * (flat ** 2).sum(axis=1, keepdims=True)
    return focal_length * flat * bend + PICTURE_CENTRE
