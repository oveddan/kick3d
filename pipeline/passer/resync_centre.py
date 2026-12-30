"""Is the ball's centre wrong where the keeper half covers it?

The centre used is the middle of the detector's box. It is held against SAM 3's mask of the ball:
the mask's middle, the middle of the mask's box, and the circle on its edge (pipeline/live/ball_centre.py).
Looked at: shots 0 and 8 from 0.04 to 0.22 s, and the last pictures of shots 6 and 9 before they
lose the ball. Then the points of the views 0 and 8 are made again with each centre, and held
against the free flight as in resync.py.

At most MOST_CALLS paid calls, kept in out/resync_cache. Writes out/resync_centre.json; changes no
scene.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/passer/resync_centre.py
"""
from typing import NamedTuple

from shared import OUT, cv2, np, video
import ball
import ball_centre
from file_io import rounded, write_json
from goal_look import ball_width_in_pixels, crop_corner, cut_crop
from ptz_track import Camera
from resync_checks import EARLY_INSTANTS, HOLD_STRETCH, KEEPER_TOUCH, SEE_KEEPER_TOUCH
from resync_reconstruction import (
    BallPlaces, flight_check, load_goal_ball, meet_with_fixed_views, place_at, places_by_time)
from resync_sightings import Recorded, load_recorded, own_frame, shared_time
from scene_types import (
    ColourImage, FrameIndex, JsonDict, PixelPoint, PixelPoints, Pixels, Point3D, Shot)
from views import CamerasByShot, SightLine, nearest_point_to_lines

# {shot: the frames looked at}
FRAMES = {0: range(284, 294), 8: range(3604, 3614), 6: (2801, 2802), 9: (4319, 4320, 4321)}
MOST_CALLS = 29
# In radii of the ball: a mask whose middle is further than this from the centre used is not it.
FURTHEST_MASK = 1.5
WAYS = ("used", "mask", "mask_box", "circle")
# Seconds from the shot: where the ball is furthest off its flight, and the instants written.
WORST_INSTANT = 0.2
WRITTEN_INSTANTS = (0.16, 0.18, 0.2, 0.22)

Centres = dict[tuple[Shot, FrameIndex], dict[str, PixelPoint]]  # {(shot, frame): {way: centre}}


class MaskCentres(NamedTuple):
    """The ball's centre by SAM 3's mask, in three ways."""

    outline: PixelPoints
    middle: PixelPoint
    box_middle: PixelPoint
    circle: PixelPoint | None  # None if no circle could be fitted
    circle_problem: str | None  # why the circle is not to be used, None if it is good


def main() -> None:
    """Compares the centres, and what each does to the ball's path."""
    recorded = load_recorded()
    places = places_by_time(load_goal_ball())
    rows, centres = compare_centres(recorded, places)
    tried = {way: try_centres(way, recorded, centres, places) for way in WAYS}
    print_pixel_worth(recorded.cameras, places[WORST_INSTANT])
    write_json(OUT / "resync_centre.json", dict(rows=rows, tried=tried), indent=1)


# ---- The centres

def compare_centres(recorded: Recorded, places: BallPlaces) -> tuple[list[JsonDict], Centres]:
    """One row for each picture, and the new centres where SAM 3 found the ball.

    Ends the script when MOST_CALLS paid calls have been made.
    """
    source = video()
    sam = ball.Sam(OUT / "resync_cache")
    rows = []
    centres = {}
    for shot, frames in FRAMES.items():
        pictures = source.grab(list(frames))
        for frame in frames:
            camera = recorded.cameras[shot][frame]
            seconds = shared_time(shot, frame)
            place = place_at(places, seconds)
            radius = ball_width_in_pixels(camera, place) / 2
            used = centre_used(recorded, shot, frame, place)
            if sam.calls >= MOST_CALLS:
                raise SystemExit("call limit")
            found = find_mask(sam, pictures[frame], used, radius)
            row = dict(shot=shot, picture=frame, t=round(seconds, 3), radius=round(radius, 1))
            if found is not None:
                row.update(describe_centres(found, used))
                centres[shot, frame] = dict(
                    mask=found.middle,
                    mask_box=found.box_middle,
                    circle=found.circle if found.circle_problem is None else found.middle,
                )
            rows.append(row)
            print(row, flush=True)
    print("paid calls", sam.calls)
    return rows, centres


def centre_used(recorded: Recorded, shot: Shot, frame: FrameIndex, place: Point3D) -> PixelPoint:
    """The stored sighting nearest where the ball's place is in the picture."""
    expected = recorded.cameras[shot][frame].project(place[None])[0]
    centres = [sighting["xy"] for sighting in recorded.sightings[shot][frame]]
    return min(centres, key=lambda centre: np.linalg.norm(centre - expected))


def find_mask(
        sam: ball.Sam, picture: ColourImage, used: PixelPoint,
        radius: Pixels) -> MaskCentres | None:
    """SAM 3's surest mask of the ball round the centre used, or None if it has none."""
    corner = crop_corner(used)
    candidates = []
    for ring, confidence in sam.masks(cut_crop(picture, corner)):
        outline = np.array(ring, float) + list(corner)
        is_near = np.linalg.norm(outline.mean(0) - used) < FURTHEST_MASK * radius
        is_large_enough = np.ptp(outline, 0).max() > radius
        if is_near and is_large_enough:
            candidates.append((outline, confidence))
    if not candidates:
        return None
    outline, _ = max(candidates, key=lambda candidate: candidate[1])
    circle = ball_centre.circle(outline, radius)
    return MaskCentres(
        outline=outline,
        middle=middle_of_area(outline),
        box_middle=(outline.min(0) + outline.max(0)) / 2,
        circle=circle["centre"],
        circle_problem=circle["why"],
    )


def middle_of_area(outline: PixelPoints) -> PixelPoint:
    """The middle of the area inside an outline."""
    moments = cv2.moments(outline.astype(np.float32))
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


def describe_centres(found: MaskCentres, used: PixelPoint) -> JsonDict:
    """How far each centre is from the one used, in pixels, for the JSON file."""
    return dict(
        mask_minus_used=rounded(found.middle - used, 1),
        mask_box_minus_used=rounded(found.box_middle - used, 1),
        circle_minus_used=None if found.circle is None else rounded(found.circle - used, 1),
        circle=found.circle_problem or "good",
        mask_wh=rounded(np.ptp(found.outline, 0), 1),
    )


# ---- What the centres do to the path

def try_centres(
        way: str, recorded: Recorded, centres: Centres, places: BallPlaces) -> JsonDict:
    """How far the ball is off its free flight with one kind of centre: {time: [off, sure to]}, cm.

    way: one of WAYS; "used" leaves the sightings as they are.
    """
    if way != "used":
        recorded = with_centres(recorded, {key: ways[way] for key, ways in centres.items()})
    agreed = meet_with_fixed_views(
        recorded, places, SEE_KEEPER_TOUCH, EARLY_INSTANTS, KEEPER_TOUCH, HOLD_STRETCH)
    flight = flight_check({time: met.place for time, met in agreed.items()})
    off_and_sure = {
        time: [
            round(100 * float(np.linalg.norm(flight.off[time])), 1),
            round(100 * flight.sure[time], 1),
        ]
        for time in WRITTEN_INSTANTS if time in flight.off
    }
    worst = flight.off.get(WORST_INSTANT)
    print(way, "off the flight, cm [off, sure to]", off_and_sure,
          "scatter %.1f" % (100 * flight.scatter),
          "" if worst is None else np.round(100 * worst, 1))
    return off_and_sure


def with_centres(
        recorded: Recorded, centres: dict[tuple[Shot, FrameIndex], PixelPoint]) -> Recorded:
    """The recorded sightings with these centres in place of what was seen in their frames."""
    sightings = {shot: dict(by_frame) for shot, by_frame in recorded.sightings.items()}
    for (shot, frame), centre in centres.items():
        sightings[shot][frame] = [dict(xy=centre, wide=None, by="SAM 3", src="sam")]
    return recorded._replace(sightings=sightings)


def print_pixel_worth(cameras: CamerasByShot, place: Point3D) -> None:
    """How far one pixel sideways or down in one view moves the point that shots 0 and 8 give."""
    frame_cameras = {
        shot: cameras[shot][int(round(own_frame(shot, WORST_INSTANT)))]
        for shot in SEE_KEEPER_TOUCH
    }
    not_moved = two_view_point(frame_cameras, place, {})
    for shot in SEE_KEEPER_TOUCH:
        for pixel in ((1, 0), (0, 1)):
            moved = two_view_point(frame_cameras, place, {shot: pixel})
            step = 100 * (moved - not_moved)
            print("one pixel in shot", shot, pixel,
                  "moves the two-view point by %.1f cm" % (100 * np.linalg.norm(moved - not_moved)),
                  np.round(step, 1))


def two_view_point(
        cameras: dict[Shot, Camera], place: Point3D, moved: dict[Shot, tuple[int, int]]) -> Point3D:
    """The point the views give for a ball at `place`, seen some pixels off in those of `moved`."""
    lines = []
    for shot, camera in cameras.items():
        pixel = camera.project(place[None])[0] + np.array(moved.get(shot, (0, 0)))
        lines.append(SightLine(np.array(camera.position), camera.rays(pixel[None])[0]))
    return nearest_point_to_lines(lines)


if __name__ == "__main__":
    main()
