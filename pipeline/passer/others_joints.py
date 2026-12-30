"""One man's joints in every picture, from the spots where he was met. Used by others_follow.py."""
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from shared import np
from clip import CLIP
from following import EDGE
from long_fill import SMALLEST_MAN, box_of_standing_man
from others_who import Person, Spot, look_at_person
from picture_geometry import PICTURE_HEIGHT, PICTURE_WIDTH
from ptz_track import Camera
from scene_types import (
    FIRST_BODY_JOINT, ColourImage, FrameIndex, Pixels, Point3D, PosesByShot, Seconds, Shot,
    place_between)
from views import (
    FRAMES_PER_SECOND, PASS_TIME, SHOTS, CamerasByShot, SightLine, distance_to_line, nearest_frame,
    nearest_point_to_lines)

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

# Every number below was chosen by hand on this clip.

# ---- His joints between the spots.
# The box looked in, half its width in heights of a standing man: upright, or with low hips.
UPRIGHT_HALF_WIDTH = 0.34
LOW_HALF_WIDTH = 0.6
UPRIGHT_HIPS = 0.6  # metres: hips higher than this belong to a man on his feet
LOWEST_SCORE_AT_PLACE = 0.4
NEAR_PLACE = 0.45  # metres from the place looked at to the line of sight to the hips
# The joints' own height as a share of a standing man's.
SMALLEST_SHARE_OF_HEIGHT = 0.3
LARGEST_SHARE_OF_HEIGHT = 1.4
AGREE_LIMIT = 0.2  # metres from the lines of sight to one point

# ---- Beyond the first and last spot.
FEWEST_PLACES = 6  # measured places needed to carry him on
PLACES_FOR_GUESS = 8  # the last ones used
FASTEST = 0.18  # metres in one frame: 9 m/s
LARGEST_STEP_OFF = 0.4  # metres from the guess
LONGEST_LOST = 8  # frames in a row without two views before he is given up
EARLIEST, LATEST = CLIP.earliest, CLIP.latest  # seconds from the shot: the ends of what the views cover

# ---- Reading pictures ahead.
PICTURES_AT_ONCE = 26
KEEP_WITHIN = 80  # frames: pictures of the same shot further away are let go

# His measured places: {frames from the pass on the shared clock: hips}.
HipsPath = dict[int, Point3D]


class PictureStore:
    """Pictures of the video, read some at a time in the direction they are asked for."""

    def __init__(self, source: "Video", cameras: CamerasByShot) -> None:
        """cameras: only frames that have one are read."""
        self.source = source
        self.cameras = cameras
        self.pictures: dict[tuple[Shot, FrameIndex], ColourImage] = {}

    def get(self, shot: Shot, frame: FrameIndex) -> ColourImage:
        """One picture; `frame` must have a camera."""
        if (shot, frame) not in self.pictures:
            self.forget_far_away(shot, frame)
            self.read_ahead(shot, frame)
        return self.pictures[shot, frame]

    def forget_far_away(self, shot: Shot, frame: FrameIndex) -> None:
        """Lets go of the pictures of this shot that are not near the frame, to save memory."""
        self.pictures = {
            key: picture for key, picture in self.pictures.items()
            if key[0] != shot or abs(key[1] - frame) <= KEEP_WITHIN
        }

    def read_ahead(self, shot: Shot, frame: FrameIndex) -> None:
        """Reads the pictures from this frame on, or back from it if the next one is there."""
        is_going_back = (shot, frame + 1) in self.pictures
        first = frame - PICTURES_AT_ONCE + 1 if is_going_back else frame
        frames = range(first, first + PICTURES_AT_ONCE)
        wanted = [each for each in frames if each in self.cameras[shot]]
        for each, picture in self.source.grab(wanted).items():
            self.pictures[shot, each] = picture


class Search:
    """The search for one man in all four views; collects his poses."""

    def __init__(
            self, cameras: CamerasByShot, pictures: PictureStore,
            pool: ThreadPoolExecutor) -> None:
        """pool: the threads that the views are looked at in."""
        self.cameras = cameras
        self.pictures = pictures
        self.pool = pool
        self.poses: PosesByShot = {shot: {} for shot in SHOTS}

    def look_at(self, seconds: Seconds, hips: Point3D) -> Point3D | None:
        """Looks where his hips should be, in every view that has not found him yet then.

        Every pose found is kept. Returns where the views put his hips, or None if no two agree.
        """
        frames = {shot: nearest_frame(shot, seconds) for shot in SHOTS}
        wanted = {
            shot: frame for shot, frame in frames.items()
            if frame in self.cameras[shot] and frame not in self.poses[shot]
        }
        pictures = {shot: self.pictures.get(shot, frame) for shot, frame in wanted.items()}

        def look(shot: Shot) -> Person | None:
            return look_at_place(pictures[shot], self.cameras[shot][wanted[shot]], hips)

        lines = []
        for shot, person in zip(wanted, self.pool.map(look, wanted)):
            if person is not None:
                self.poses[shot][wanted[shot]] = (
                    person.joints, person.confidences, person.score, person.colour)
                lines.append(person.hips_line)
        return place_most_agree_on(lines)


def look_at_place(picture: ColourImage, camera: Camera, hips: Point3D) -> Person | None:
    """The man whose hips should be at a place, or None if nobody fitting is there."""
    half_width = UPRIGHT_HALF_WIDTH if hips[2] > UPRIGHT_HIPS else LOW_HALF_WIDTH
    box, height = box_of_standing_man(camera, hips, half_width)
    if not np.isfinite(box).all() or height < SMALLEST_MAN or not is_whole_in_picture(box):
        return None
    person = look_at_person(picture, camera, box)
    if person is None or person.score <= LOWEST_SCORE_AT_PLACE:
        return None
    share_of_height = np.ptp(person.joints[FIRST_BODY_JOINT:, 1]) / height
    is_whole = SMALLEST_SHARE_OF_HEIGHT < share_of_height < LARGEST_SHARE_OF_HEIGHT
    is_near = distance_to_line(hips, person.hips_line) < NEAR_PLACE
    return person if is_whole and is_near else None


def is_whole_in_picture(box: list[Pixels]) -> bool:
    """Whether a box is clear of the picture's edges. Exactly EDGE away is still clear.

    following.py's `is_box_inside` counts that as cut off.
    """
    left, top, right, bottom = box
    is_clear_of_start = left >= EDGE and top >= EDGE
    return is_clear_of_start and right <= PICTURE_WIDTH - EDGE and bottom <= PICTURE_HEIGHT - EDGE


def place_most_agree_on(lines: list[SightLine]) -> Point3D | None:
    """The point the lines agree on, the worst line thrown out until they do; None if no two do."""
    remaining = list(lines)
    while len(remaining) >= 2:
        place = nearest_point_to_lines(remaining)
        misses = [distance_to_line(place, line) for line in remaining]
        if max(misses) < AGREE_LIMIT:
            return place
        remaining.pop(int(np.argmax(misses)))
    return None


# ---- From spot to spot, and beyond both ends

def follow_spots(search: Search, spots: list[Spot]) -> HipsPath:
    """Looks for a man in every picture between his spots, then beyond both ends."""
    path = look_between_spots(search, spots)
    for direction in (-1, 1):
        if len(path) >= FEWEST_PLACES:
            path = look_beyond(search, path, direction)
    return path


def time_of_clock(clock: int) -> Seconds:
    """A moment on the shared clock (frames from the pass), in seconds from the shot on goal."""
    return clock / FRAMES_PER_SECOND + PASS_TIME


def look_between_spots(search: Search, spots: list[Spot]) -> HipsPath:
    """Where he is measured between his first and last spot, looked for on straight lines."""
    times = np.array([spot["t"] for spot in spots])
    hips = np.array([spot["hips"] for spot in spots])
    first = int(np.ceil((times[0] - PASS_TIME) * FRAMES_PER_SECOND))
    last = int((times[-1] - PASS_TIME) * FRAMES_PER_SECOND)
    path = {}
    for clock in range(first, last + 1):
        seconds = time_of_clock(clock)
        found = search.look_at(seconds, place_between(times, hips, seconds))
        if found is not None:
            path[clock] = found
    return path


def look_beyond(search: Search, path: HipsPath, direction: int) -> HipsPath:
    """The path carried on past its first (direction -1) or last (1) place, until he is lost."""
    longer_path = dict(path)
    clock = min(path) if direction < 0 else max(path)
    lost = 0
    while lost < LONGEST_LOST:
        clock += direction
        seconds = time_of_clock(clock)
        if not EARLIEST < seconds < LATEST:
            break
        guess = carry_on(longer_path, clock, direction)
        found = search.look_at(seconds, guess)
        if found is None or np.linalg.norm(found - guess) > LARGEST_STEP_OFF:
            lost += 1
        else:
            longer_path[clock] = found
            lost = 0
    return longer_path


def carry_on(path: HipsPath, clock: int, direction: int) -> Point3D:
    """Where he should be at a clock beyond the path, from a straight line through its last places.

    His hips are taken to stay at their mean height.
    """
    nearest = sorted(path, reverse=direction > 0)[:PLACES_FOR_GUESS]
    places = np.array([path[each] for each in nearest])
    velocity, start = np.polyfit(np.array(nearest) - nearest[0], places, 1)
    guess = start + np.clip(velocity, -FASTEST, FASTEST) * (clock - nearest[0])
    guess[2] = places[:, 2].mean()
    return guess
