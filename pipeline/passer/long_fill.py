"""Both players through the pass, step 3: a second look where a man was lost.

Every picture in which a man was lost is looked at again, at the place where the other views say
he is. With two or more other views that is where their lines of sight to his hips meet; with one,
it is his hips' line of sight at the height of a standing man's hips. The pose found there is kept
if its hips are near that place and the shirt is not white. Two rounds: what the first one finds
helps the second.

Adds to out/long_joints.pkl and writes the result to out/long_joints2.pkl.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, NamedTuple

from shared import OUT, np, video
import joints as pose
from clip import CLIP
from file_io import read_pickle, write_pickle
from following import is_box_inside
from long_follow import is_other_team, shirt_brightness, without_hidden
from ptz_track import Camera
from scene_types import (
    FIRST_BODY_JOINT, HIPS, STANDING_HEIGHT, ColourImage, FrameIndex, Joints2D, JsonDict, Metres,
    Pixels, Point3D, PoseRecord, PosesByShot, PosesInShot, Shot)
from views import (
    FRAMES_PER_SECOND, KICK_FRAME, SHOTS, CamerasByShot, CamerasInShot, SightLine,
    hips_lines_of_others, load_cameras, nearest_point_to_lines, speed_of)

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

# Every number below without another source was chosen by hand on this clip.

ROUNDS = 2
# Metres from the place looked at within which his hips must be, by the number of other views that
# give the place (2 stands for two or more): one view alone cannot tell how far away he is.
NEAR_PLACE = {1: 1.0, 2: 0.5}
# Metres: how high the hips of a standing man are (person.py uses the same).
HIPS_HEIGHT = 0.92
LOWEST_SCORE = 0.4  # the pose model's score, 0 to 1
# The box looked in, in heights of a standing man at that place, measured from its middle.
BOX_HALF_WIDTH = 0.3
BOX_HALF_HEIGHT = 0.55
SMALLEST_MAN = 25  # pixels tall
# The joints' own height as a share of a standing man's; less is not a whole body.
SMALLEST_SHARE_OF_HEIGHT = 0.35
# Pictures read from the video at a time.
PICTURES_AT_ONCE = 60


class PlaceToLook(NamedTuple):
    """A picture in which he was lost, and where the other views put him."""

    frame: FrameIndex
    hips: Point3D
    view_count: int  # how many other views gave the place


def main() -> None:
    """Fills in both players in two rounds; writes out/long_joints2.pkl."""
    cameras = load_cameras()
    poses = read_pickle(OUT / "long_joints.pkl")
    source = video()
    for round_number in range(1, ROUNDS + 1):
        for player in CLIP.followed_players:
            title = "round %d %s" % (round_number, player)
            filled = fill_in(source, cameras, poses[player], title)
            poses[player] = {
                shot: without_hidden(player, shot, found) for shot, found in filled.items()}
    write_pickle(OUT / "long_joints2.pkl", poses)


def fill_in(
        source: "Video", cameras: CamerasByShot, poses: PosesByShot, title: str) -> PosesByShot:
    """One player's poses with those added that a second look finds, in one round.

    All four shots are looked at before anything is added, so every shot is helped by the same
    sightings.
    """
    places = {}
    found = {}
    for shot in SHOTS:
        places[shot] = places_to_look(cameras, poses, shot)
        found[shot] = look_again(source, cameras[shot], places[shot])
    for shot in SHOTS:
        print_found("%s %d" % (title, shot), shot, len(places[shot]), found[shot])
    return {shot: {**poses[shot], **found[shot]} for shot in poses}


def places_to_look(cameras: CamerasByShot, poses: PosesByShot, shot: Shot) -> list[PlaceToLook]:
    """The pictures of one shot in which he was lost and at least one other view saw him."""
    places = []
    for frame in sorted(set(cameras[shot]) - set(poses[shot])):
        lines = hips_lines_of_others(cameras, poses, shot, frame)
        if lines:
            places.append(PlaceToLook(frame, place_of_hips(lines), len(lines)))
    return places


def place_of_hips(lines: list[SightLine]) -> Point3D:
    """Where the lines of sight put his hips. With one line: where it is at hip height."""
    if len(lines) >= 2:
        return nearest_point_to_lines(lines)
    start, direction = lines[0]
    return start + direction * (HIPS_HEIGHT - start[2]) / direction[2]


def look_again(
        source: "Video", cameras: CamerasInShot, places: list[PlaceToLook]) -> PosesInShot:
    """What is found at these places of one shot; pictures with nobody fitting are left out."""
    found = {}
    for start in range(0, len(places), PICTURES_AT_ONCE):
        part = places[start:start + PICTURES_AT_ONCE]
        pictures = source.grab([place.frame for place in part])

        def look(place: PlaceToLook) -> PoseRecord | None:
            return look_at_place(pictures[place.frame], cameras[place.frame], place)

        with ThreadPoolExecutor(4) as pool:
            for place, record in zip(part, pool.map(look, part)):
                if record is not None:
                    found[place.frame] = record
    return found


def look_at_place(picture: ColourImage, camera: Camera, place: PlaceToLook) -> PoseRecord | None:
    """Looks for a man in dark red whose hips should be at a place.

    Returns (joints, confidences, score, shirt brightness, metres off the place, view count), or
    None if nobody fitting is there.
    """
    box, height = box_of_standing_man(camera, place.hips)
    if not np.isfinite(box).all() or not is_box_inside(box) or height < SMALLEST_MAN:
        return None
    try:
        person = pose.look_vitpose(picture, [float(corner) for corner in box])["people"][0]
    except (pose.PoseError, IndexError):
        return None
    hips_off = metres_off(person["xy"], camera, place.hips, height)
    if not fits_place(person, hips_off, height, place.view_count):
        return None
    brightness = shirt_brightness(picture, person["xy"])
    if is_other_team(brightness):
        return None
    return (person["xy"], person["conf"], person["score"], brightness, round(float(hips_off), 2),
            place.view_count)


def box_of_standing_man(
        camera: Camera, place: Point3D,
        half_width: float = BOX_HALF_WIDTH) -> tuple[list[Pixels], Pixels]:
    """The box round a man standing at a place, and his height in the picture.

    half_width: of the box, in heights of the man.
    """
    feet_and_head = np.array([[place[0], place[1], 0.0], [place[0], place[1], STANDING_HEIGHT]])
    pixels = camera.project(feet_and_head)
    middle_x, middle_y = pixels.mean(0)
    height = abs(pixels[0, 1] - pixels[1, 1])
    box = [
        middle_x - half_width * height,
        middle_y - BOX_HALF_HEIGHT * height,
        middle_x + half_width * height,
        middle_y + BOX_HALF_HEIGHT * height,
    ]
    return box, height


def metres_off(joints: Joints2D, camera: Camera, place: Point3D, height: Pixels) -> Metres:
    """How far the hips found are from the place looked at. height: of a standing man there."""
    pixels_off = np.linalg.norm(joints[HIPS].mean(0) - camera.project(place[None])[0])
    return pixels_off / height * STANDING_HEIGHT


def fits_place(person: JsonDict, hips_off: Metres, height: Pixels, view_count: int) -> bool:
    """Whether a pose is sure, near the place looked at, and of a whole body.

    person: the pose service's answer; height: of a standing man there.
    """
    share_of_height = np.ptp(person["xy"][FIRST_BODY_JOINT:, 1]) / height
    is_near = hips_off < NEAR_PLACE[min(view_count, 2)]
    is_whole = share_of_height > SMALLEST_SHARE_OF_HEIGHT
    return bool(person["score"] > LOWEST_SCORE and is_near and is_whole)


def print_found(title: str, shot: Shot, asked: int, found: PosesInShot) -> None:
    """How many of the `asked` pictures of one player in one shot were filled."""
    times = sorted(
        (frame - KICK_FRAME[shot]) * speed_of(shot) / FRAMES_PER_SECOND for frame in found)
    span = ""
    hips_off = ""
    if times:
        span = (times[0], times[-1])
        hips_off = "off, m, middle %.2f" % np.median([record[4] for record in found.values()])
    print(title, "asked", asked, "found", len(times), span, hips_off, flush=True)


if __name__ == "__main__":
    main()
