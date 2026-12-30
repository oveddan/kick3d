"""What the pictures say of one player, read from the numbers a finished motion step was given.

    views = views_from_motion(given_views, motion_event)

`given_views` is the list that `pipeline/workflows_run/run.py` sends to the hosted motion step (`given` in a
run's motion.json): cameras, clock, people and toes of every picture. `motion_event` is its answer.
Nothing is asked, and no video is opened.

The motion step joins the pictures of a view by straight lines to have a value at every instant.
Here every picture is kept as it is, at the time it was taken: a picture whose left and right are
exchanged then never mixes with one that is right.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Numbers = NDArray[np.float64]

JOINT_COUNT = 17                # COCO order, as in live/joints.py
LEFT_TOE, RIGHT_TOE = 17, 18    # added after the 17
POINT_COUNT = 19
FIRST_BODY_JOINT = 5
PICTURE_CENTRE = np.array([960.0, 540.0])       # pixels of a 1920x1080 picture
NEAREST_DEPTH = 0.5             # metres in front of the camera
LEAST_CONFIDENCE = 0.10         # as LEAST_CONF in live/body3d.py
FURTHEST_PERSON = 0.45          # metres, middle joint: a person further from the first body is not him
PLACES_APART = 3.0              # metres: cameras nearer than this are one direction (SAME_PLACE)

MIRRORED_LEGS = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 14, 13, 16, 15, 18, 17])
MIRRORED_ARMS = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 11, 12, 13, 14, 15, 16, 17, 18])


@dataclass
class Cameras:
    """The cameras of several pictures. All arrays have one row a picture."""

    position: Numbers           # (pictures, 3), metres
    rotation: Numbers           # (pictures, 3, 3), rows: right, down, forward
    focal: Numbers              # (pictures,), pixels
    bend: Numbers               # (pictures,), lens term k1

    def project(self, points: Numbers, with_slope: bool = False) -> Any:
        """Pixels (pictures, points, 2) of points (pictures, points, 3) in metres.

        with_slope: also how the pixels move with the point, (pictures, points, 2, 3).
        """
        in_camera = np.einsum("pab,pjb->pja", self.rotation, points - self.position[:, None])
        depth = np.maximum(in_camera[..., 2:], NEAREST_DEPTH)
        flat = in_camera[..., :2] / depth
        squared = (flat ** 2).sum(-1, keepdims=True)
        bend = self.bend[:, None, None]
        stretch = 1 + bend * squared
        focal = self.focal[:, None, None]
        pixels = focal * flat * stretch + PICTURE_CENTRE
        if not with_slope:
            return pixels
        # d pixel / d flat, then d flat / d point in the camera, then the turn of the camera
        by_flat = (stretch[..., None] * np.eye(2)
                   + 2 * bend[..., None] * flat[..., :, None] * flat[..., None, :])
        by_camera = np.concatenate([np.broadcast_to(np.eye(2), (*flat.shape[:2], 2, 2)),
                                    -flat[..., None]], -1) / depth[..., None]
        slope = focal[..., None] * by_flat @ by_camera
        return pixels, np.einsum("pjab,pbc->pjac", slope, self.rotation)

    def pixels_per_metre(self, points: Numbers) -> Numbers:
        """Pixels a metre at one point a picture, (pictures, 3) in metres."""
        depth = np.einsum("pb,pb->p", self.rotation[:, 2], points - self.position)
        return self.focal / np.maximum(depth, 1.0)


@dataclass
class ViewEvidence:
    """The player in the pictures of one view, left and right as the pose model named them."""

    shot: int
    score: float                # of its camera, 0 to 1
    offsets: NDArray[np.int64]  # (pictures,), pictures from the contact frame
    times: Numbers              # (pictures,), seconds from contact on the common clock
    cameras: Cameras
    pixels: Numbers             # (pictures, 19, 2)
    confidence: Numbers         # (pictures, 19); 0 where a point is not known

    @property
    def place(self) -> Numbers:
        """Where the camera stands, metres."""
        return np.median(self.cameras.position, 0)


def unpack_cameras(packed: list[list[float]]) -> Cameras:
    """Cameras from rows of 14 numbers: position 3, rotation by rows 9, focal, k1."""
    numbers = np.array(packed, float).reshape(-1, 14)
    return Cameras(numbers[:, :3], numbers[:, 3:12].reshape(-1, 3, 3), numbers[:, 12],
                   numbers[:, 13])


def points_from_json(points: list[Any]) -> Numbers:
    """Points from JSON, nan where one is None."""
    return np.array([[np.nan] * 3 if point is None else point for point in points], float)


def body_from_event(event: dict[str, Any]) -> tuple[Numbers, Numbers]:
    """(times, points (instants, 19, 3)) of a motion event: 17 joints, then the two toes."""
    times = np.array(event["times"], float)
    joints = np.array([points_from_json(body) for body in event["joints"]])
    toes = np.stack([points_from_json(event[name]) for name in ("left_toe", "right_toe")], 1)
    return times, np.concatenate([joints, toes], 1)


def fill_over_time(times: Numbers, points: Numbers) -> Numbers:
    """The points with holes filled along straight lines in time; nan only where a point is never
    known."""
    filled = points.copy()
    for number in range(points.shape[1]):
        known = ~np.isnan(points[:, number, 0])
        if known.any():
            for axis in range(3):
                filled[:, number, axis] = np.interp(times, times[known], points[known, number, axis])
    return filled


def body_at(times: Numbers, points: Numbers, wanted: Numbers) -> Numbers:
    """The points at other times, on straight lines between instants (held at the ends)."""
    flat = points.reshape(len(times), -1)
    return np.stack([np.interp(wanted, times, column) for column in flat.T],
                    1).reshape(len(wanted), *points.shape[1:])


def choose_person(people: list[dict[str, Any]], expected: Numbers, scale: float) -> int | None:
    """Which of the people in a picture is the player, or None.

    expected: where his joints should be, (19, 2) pixels. scale: pixels a metre. Left and right are
    not asked about: the arms and the legs count with the names that fit better.
    """
    distances = []
    for person in people:
        pixels = np.array(person["xy"], float)
        namings = []
        for group, mirrored in ((slice(5, 11), MIRRORED_ARMS), (slice(11, 17), MIRRORED_LEGS)):
            ways = [np.linalg.norm(pixels[order[:JOINT_COUNT]][group] - expected[group], axis=1)
                    for order in (np.arange(POINT_COUNT), mirrored)]
            namings.append(min(ways, key=np.nansum))
        distances.append(np.nanmedian(np.concatenate(namings)) / scale)
    if not distances or not min(distances) < FURTHEST_PERSON:
        return None
    return int(np.argmin(distances))


def view_evidence(given: dict[str, Any], timing: dict[str, Any], frames_a_second: float,
                  times: Numbers, points: Numbers) -> ViewEvidence | None:
    """One view's pictures of the player inside the window, or None if there are none.

    timing: the view's row of the motion event (`speed`, `shift`). times, points: the first body.
    """
    step = 1 / frames_a_second
    repeated, rows = set(given.get("repeated") or []), []
    for text, people in given["people"].items():
        offset = int(text)
        if text not in given["cameras"] or offset in repeated:
            continue
        taken = (given["clock"][text] - timing["shift"]) * timing["speed"] / frames_a_second
        if times[0] - step / 2 <= taken <= times[-1] + step / 2:
            rows.append((offset, taken, people))
    rows.sort(key=lambda row: row[0])
    if not rows:
        return None
    cameras = unpack_cameras([given["cameras"][str(offset)] for offset, _, _ in rows])
    expected = body_at(times, points, np.array([taken for _, taken, _ in rows]))
    middle = np.nanmean(expected[:, FIRST_BODY_JOINT:JOINT_COUNT], 1)
    scales, in_picture = cameras.pixels_per_metre(middle), cameras.project(expected)
    kept, pixels, confidence = [], [], []
    for row, (offset, _, people) in enumerate(rows):
        chosen = choose_person(people, in_picture[row], scales[row])
        if chosen is None:
            continue
        toes, sure = ((given.get("toes") or {}).get(str(offset))
                      or ([[None, None]] * 2, [0.0, 0.0]))
        toes = np.array([[np.nan if number is None else number for number in tip] for tip in toes],
                        float)
        kept.append(row)
        pixels.append(np.concatenate([np.array(people[chosen]["xy"], float), toes]))
        confidence.append([*people[chosen]["conf"], *(value or 0.0 for value in sure)])
    if not kept:
        return None
    pixels, confidence = np.array(pixels), np.array(confidence, float)
    unknown = np.isnan(pixels[..., 0]) | (confidence < LEAST_CONFIDENCE)
    confidence[unknown] = 0
    pixels[np.isnan(pixels)] = 0
    chosen_cameras = Cameras(cameras.position[kept], cameras.rotation[kept], cameras.focal[kept],
                             cameras.bend[kept])
    return ViewEvidence(given["shot"], float(given.get("score") or 0.5),
                        np.array([rows[row][0] for row in kept]),
                        np.array([rows[row][1] for row in kept]), chosen_cameras, pixels, confidence)


def views_from_motion(given_views: list[dict[str, Any]],
                      motion: dict[str, Any]) -> list[ViewEvidence]:
    """The evidence of every view that the motion step used, on the clock it found for each."""
    times, points = body_from_event(motion)
    points = fill_over_time(times, points)
    timing_by_shot = {row["shot"]: row for row in motion["views"] if row.get("used")}
    found = [view_evidence(given, timing_by_shot[given["shot"]], motion["fps"], times, points)
             for given in given_views if given["shot"] in timing_by_shot]
    return [view for view in found if view is not None]
