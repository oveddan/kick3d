"""The goalkeeper, step 1: his joints in every picture of the four shots.

He is not picked by hand: he is the person nearest the ball at the touch back_touch.py found after
the shot (out/back_touch.json), if that is not the scorer. From his boxes there he is followed both
ways (following.py), as the other players are in long_follow.py, with two changes:
- the shirt test asks for his own shirt's colour as it is at the touch;
- in a second run the crop is also shown to the pose service on its side, both ways: a man lying
  down is not upright in either of the two answers it gives by itself.
Pictures in which he was lost are looked at again where two or more other views put his hips.

Writes out/keeper_joints_upright.pkl (crops upright only) and out/keeper_joints.pkl (turned too):
{shot: {frame: (17 x 2 joints in pixels, confidence of each, score, how far the shirt's colour is
off, degrees the crop was turned)}}.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, NamedTuple

from shared import OUT, np, video
import joints as pose
from clip import CLIP, SERIE_A
from file_io import read_json, write_pickle
from following import (
    LOWEST_SCORE, Finding, Followed, fits_guess, follow_man, is_box_inside, shirt_pixels)
from ptz_track import Camera
from scene_types import (
    HIPS, Box, Colour, ColourImage, FrameIndex, Joints2D, JsonDict, Metres, PixelPoint, PixelPoints,
    Point3D, PoseRecord, PosesByShot, PosesInShot, Seconds, Shot)
from sequence import differ
from views import (
    SHOTS, CamerasByShot, CamerasInShot, hips_lines_of_others, load_cameras, nearest_frame,
    nearest_point_to_lines, pixels_per_metre, seconds_from_shot)

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

# Every number below was chosen by hand on this clip.

# Seconds: a touch after this is after the shot.
AFTER_SHOT = 0.02
# Metres between hips: a man this near the scorer is the scorer.
SAME_AS_SCORER = 1.0

# How far down the shirt is looked at: 0 at the shoulders, 1 at the hips.
SHIRT_DOWN = np.linspace(0.1, 0.8, 8)
# How far a shirt may be from the colour of his at the touch: a distance in blue, green and red.
# 60 cut off good pictures of him. The scorer's shirt is 67 to 181 away, so this alone does not
# tell them apart in every picture: the views' agreement does.
SHIRT_COLOUR_LIMIT = CLIP.keeper_shirt_limit
# Of several poses for one box, a full score makes up for this many body sizes from the guess.
SCORE_WEIGHT = 0.5

# ---- Turned crops.
# The square cut out to be turned: half its side in sides of the box, and at least this many pixels.
TURNED_HALF_SIZE = 1.3
SMALLEST_TURNED_HALF = 45
QUARTER_TURNS = (1, 3)  # to the left, as np.rot90 counts: on one side, then on the other

# ---- Boxes round his hips, metres.
# At the touch, in a view in which he was not told apart from others.
HALF_WIDTH_AT_TOUCH = 0.5
# In the second look, wide enough for a man lying down.
HALF_WIDTH_AGAIN = 0.8
HALF_HEIGHT = 0.8

# ---- The second look at pictures in which he was lost.
FEWEST_OTHER_VIEWS = 2
LOWEST_SCORE_AGAIN = 0.4  # the pose model's score, 0 to 1
NEAR_HIPS = 0.5  # metres from where the other views put his hips
PICTURES_AT_ONCE = 60  # read from the video

# Seconds between used pictures below which they are printed as one stretch.
PRINTED_GAP = 0.03


class Start(NamedTuple):
    """Where he is followed from in one view, and what he looks like there."""

    frame: FrameIndex
    box: Box
    colour: Colour  # of his shirt


class PlaceToLook(NamedTuple):
    """A picture in which he was lost, and where the other views put his hips."""

    frame: FrameIndex
    hips: Point3D


def main() -> None:
    """Follows him with the crops upright, then with turned crops as well."""
    cameras = load_cameras()
    source = video()
    touch_time, man = find_keeper_touch()
    print("the touch", touch_time, "hips", man["hips"])
    for title, with_turned, file_name in (
            ("upright crops", False, "keeper_joints_upright.pkl"),
            ("turned crops", True, "keeper_joints.pkl")):
        print(title)
        poses = follow_keeper(source, cameras, touch_time, man, with_turned)
        write_pickle(OUT / file_name, poses)


def find_keeper_touch() -> tuple[Seconds, JsonDict]:
    """The first touch after the shot, and the man nearest the ball then (from back_touch.json).

    Ends the script if that man is the scorer. In a clip in which he does not touch the ball it is
    the shot, and the man window_keeper.py found.
    """
    if CLIP is not SERIE_A:
        start = read_json(OUT / "keeper_start.json")
        return start["t"], start["man"]
    touches = read_json(OUT / "back_touch.json")["touches"]
    touch = next(
        touch for touch in touches
        if touch["kind"] == "touch" and touch["t"] > AFTER_SHOT and touch["who"].get("nearest"))
    man = touch["who"]["nearest"][0]
    if man["hips_from_hand_picked_m"].get("scorer", np.inf) < SAME_AS_SCORER:
        raise SystemExit("the nearest man is the scorer")
    return touch["t"], man


def follow_keeper(
        source: "Video", cameras: CamerasByShot, touch_time: Seconds, man: JsonDict,
        with_turned: bool) -> PosesByShot:
    """His poses in all four shots: followed from the touch, then a second look where lost."""
    starts = find_starts(source, cameras, touch_time, man)

    def follow(shot: Shot) -> tuple[PosesInShot, str]:
        return follow_both_ways(cameras[shot], starts[shot], with_turned)

    poses = {}
    with ThreadPoolExecutor(4) as pool:
        for shot, (found, ends) in zip(SHOTS, pool.map(follow, SHOTS)):
            poses[shot] = found
            shirt = "shirt BGR %s" % np.round(starts[shot].colour)
            print_shot(shot, found, "%s; %s" % (ends, shirt))

    # One shot after the other, so that what is found in one helps the next.
    for shot in SHOTS:
        places = places_to_look(cameras, poses, shot)
        found = look_again(source, cameras[shot], places, starts[shot].colour, with_turned)
        poses[shot].update(found)
        print("  again, shot", shot, "asked", len(places), "found", len(found))
        print_shot(shot, poses[shot], "")
    return poses


# ---- Where he is followed from

def find_starts(
        source: "Video", cameras: CamerasByShot, touch_time: Seconds,
        man: JsonDict) -> dict[Shot, Start]:
    """His box and shirt in every view at the touch.

    In a view in which he was not told apart there, it is a box round his hips, and the mean colour
    of the other views; or with CLIP.keeper_colour_in_each_view what he looks like in that box.
    """
    starts = {}
    for name, box in man["views"].items():
        shot = int(name)
        frame = nearest_frame(shot, touch_time)
        starts[shot] = Start(frame, box, shirt_colour_in_box(source.grab([frame])[frame], box))
    mean_colour = np.mean([start.colour for start in starts.values()], axis=0)
    for shot in SHOTS:
        if shot not in starts:
            frame = nearest_frame(shot, touch_time)
            hips = np.array(man["hips"])
            box = box_round_hips(cameras[shot][frame], hips, HALF_WIDTH_AT_TOUCH)
            colour = mean_colour
            if CLIP.keeper_colour_in_each_view:
                colour = shirt_colour_in_box(source.grab([frame])[frame], box)
            starts[shot] = Start(frame, box, colour)
    return starts


def shirt_colour_in_box(picture: ColourImage, box: Box) -> Colour:
    """The shirt colour of the likeliest person in a box."""
    likeliest = max(poses_in_box(picture, box), key=score_of)
    return shirt_colour(picture, likeliest["xy"])


def shirt_colour(picture: ColourImage, joints: Joints2D) -> Colour:
    """The middle colour of the shirt."""
    return np.median(shirt_pixels(picture, joints, SHIRT_DOWN).astype(float), axis=0)


def box_round_hips(camera: Camera, hips: Point3D, half_width: Metres) -> Box:
    """A box round a man's hips, HALF_HEIGHT metres up and down and `half_width` to the sides."""
    middle_x, middle_y = camera.project(hips[None])[0]
    metre = pixels_per_metre(camera, hips)
    return np.array([
        middle_x - half_width * metre,
        middle_y - HALF_HEIGHT * metre,
        middle_x + half_width * metre,
        middle_y + HALF_HEIGHT * metre,
    ])


# ---- Poses in a box, upright and on its side

def score_of(person: JsonDict) -> float:
    """The pose model's score for a person, 0 to 1."""
    return person["score"]


def find_poses(picture: ColourImage, box: Box, with_turned: bool) -> list[JsonDict]:
    """The poses the service draws in a box; with_turned: also with the picture on its side.

    Each is the service's answer (`xy`, `conf`, `score`) with `side`, the degrees it was turned.
    """
    upright = poses_in_box(picture, box)
    if not with_turned:
        return upright
    turned = [
        person for turns in QUARTER_TURNS for person in poses_in_turned_box(picture, box, turns)]
    return upright + turned


def poses_in_box(picture: ColourImage, box: Box) -> list[JsonDict]:
    """The poses the service draws with the picture as it is: one, or two if it is in doubt."""
    people = pose.look_vitpose(picture, [float(corner) for corner in box])["people"]
    return [dict(person, side=0) for person in people]


def poses_in_turned_box(picture: ColourImage, box: Box, turns: int) -> list[JsonDict]:
    """The first pose drawn with a square round the box turned by quarter turns to the left."""
    left, top = square_corner(box)
    square = cut_square(picture, box)
    height, width = square.shape[:2]
    turned_square = np.ascontiguousarray(np.rot90(square, turns))
    box_in_square = np.array(box, float) - [left, top, left, top]
    turned_box = turn_box(box_in_square, turns, width, height)
    people = pose.look_vitpose(turned_square, [float(corner) for corner in turned_box])["people"]
    return [
        dict(person,
             xy=turn_back(np.array(person["xy"]), turns, width, height) + [left, top],
             side=90 * turns)
        for person in people[:1]
    ]


def box_middle(box: Box) -> PixelPoint:
    """The middle of a box."""
    left, top, right, bottom = box
    return np.array([left + right, top + bottom]) / 2


def square_half_side(box: Box) -> int:
    """Half the side of the square cut out round a box to be turned."""
    left, top, right, bottom = box
    longer_side = max(right - left, bottom - top)
    return int(max(TURNED_HALF_SIZE * longer_side, SMALLEST_TURNED_HALF))


def square_corner(box: Box) -> PixelPoint:
    """The left top corner of that square, moved to stay inside the picture."""
    return np.clip(box_middle(box) - square_half_side(box), 0, None).astype(int)


def cut_square(picture: ColourImage, box: Box) -> ColourImage:
    """The square round a box; less than a square at the picture's edge."""
    left, top = square_corner(box)
    middle_x, middle_y = box_middle(box)
    half = square_half_side(box)
    return picture[top:int(middle_y) + half, left:int(middle_x) + half]


def turn_box(box: Box, turns: int, width: int, height: int) -> list[float]:
    """A box after its picture (width x height) is turned left by 1 or 3 quarter turns."""
    left, top, right, bottom = box
    if turns == 1:
        return [top, width - 1 - right, bottom, width - 1 - left]
    return [height - 1 - bottom, left, height - 1 - top, right]


def turn_back(points: PixelPoints, turns: int, width: int, height: int) -> PixelPoints:
    """Points in a turned picture, back in the picture (width x height) as it was."""
    across, down = points.T
    if turns == 1:
        return np.stack([width - 1 - down, across], 1)
    return np.stack([down, height - 1 - across], 1)


# ---- Following him, and the second look

def follow_both_ways(
        cameras: CamerasInShot, start: Start, with_turned: bool) -> tuple[PosesInShot, str]:
    """His poses in one shot, forwards and backwards from the touch, and why it stopped."""
    source = video()

    def find_keeper(picture: ColourImage, box: Box, followed: Followed) -> Finding:
        people = find_poses(picture, box, with_turned)
        person = most_like_him(people, followed)
        record = describe_pose(picture, person, start.colour)
        shirt_off = record[3]
        is_good = person["score"] >= LOWEST_SCORE and shirt_off <= SHIRT_COLOUR_LIMIT
        return Finding(person["xy"], is_good and fits_guess(person["xy"], followed), record)

    found_ahead, why_ahead = follow_man(source, cameras, start.frame, start.box, 1, find_keeper)
    found_back, why_back = follow_man(source, cameras, start.frame, start.box, -1, find_keeper)
    return {**found_ahead, **found_back}, "back: %s; ahead: %s" % (why_back, why_ahead)


def most_like_him(people: list[JsonDict], followed: Followed) -> JsonDict:
    """The likeliest pose; once he is followed, the one nearest the guess, a good score helping."""
    if followed.guess is None:
        return max(people, key=score_of)

    def distance(person: JsonDict) -> float:
        body_sizes_off = differ(person["xy"], followed.guess, followed.size)
        return body_sizes_off - SCORE_WEIGHT * person["score"]
    return min(people, key=distance)


def describe_pose(picture: ColourImage, person: JsonDict, colour: Colour) -> PoseRecord:
    """What is stored for a pose: (joints, confidences, score, shirt off by, degrees turned)."""
    shirt_off = float(np.linalg.norm(shirt_colour(picture, person["xy"]) - colour))
    return person["xy"], person["conf"], person["score"], shirt_off, person["side"]


def places_to_look(cameras: CamerasByShot, poses: PosesByShot, shot: Shot) -> list[PlaceToLook]:
    """The pictures of one shot in which he was lost and enough other views saw him."""
    places = []
    for frame in sorted(set(cameras[shot]) - set(poses[shot])):
        lines = hips_lines_of_others(cameras, poses, shot, frame)
        if len(lines) >= FEWEST_OTHER_VIEWS:
            places.append(PlaceToLook(frame, nearest_point_to_lines(lines)))
    return places


def look_again(
        source: "Video", cameras: CamerasInShot, places: list[PlaceToLook], colour: Colour,
        with_turned: bool) -> PosesInShot:
    """What is found at these places of one shot; pictures without him are left out."""
    found = {}
    for start in range(0, len(places), PICTURES_AT_ONCE):
        part = places[start:start + PICTURES_AT_ONCE]
        pictures = source.grab([place.frame for place in part])
        for frame, hips in part:
            record = look_at_place(pictures[frame], cameras[frame], hips, colour, with_turned)
            if record is not None:
                found[frame] = record
    return found


def look_at_place(
        picture: ColourImage, camera: Camera, hips: Point3D, colour: Colour,
        with_turned: bool) -> PoseRecord | None:
    """Looks for him where his hips should be. Returns None if he is not there."""
    box = box_round_hips(camera, hips, HALF_WIDTH_AGAIN)
    if not is_box_inside(box):
        return None
    hips_pixel = camera.project(hips[None])[0]
    furthest = NEAR_HIPS * pixels_per_metre(camera, hips)

    def could_be_him(person: JsonDict) -> bool:
        hips_off = np.linalg.norm(person["xy"][HIPS].mean(0) - hips_pixel)
        shirt_off = np.linalg.norm(shirt_colour(picture, person["xy"]) - colour)
        is_sure = person["score"] > LOWEST_SCORE_AGAIN
        return is_sure and hips_off < furthest and shirt_off < SHIRT_COLOUR_LIMIT

    people = [person for person in find_poses(picture, box, with_turned) if could_be_him(person)]
    if not people:
        return None
    return describe_pose(picture, max(people, key=score_of), colour)


# ---- In the terminal

def print_shot(shot: Shot, found: PosesInShot, more: str) -> None:
    """How much of one shot he was found in, and how good the poses are."""
    if not found:
        print(shot, "not found", more, flush=True)
        return
    times = sorted(seconds_from_shot(shot, frame) for frame in found)
    scores = [record[2] for record in found.values()]
    shirts_off = [record[3] for record in found.values()]
    sides = [record[4] for record in found.values()]
    print(shot, len(found), join_stretches(times), "score %.2f" % np.median(scores),
          "colour off, middle %.0f worst %.0f" % (np.median(shirts_off), max(shirts_off)),
          "turned", {side: sides.count(side) for side in (0, 90, 270)}, more, flush=True)


def join_stretches(times: list[Seconds]) -> list[list[Seconds]]:
    """Sorted times joined into [start, end] stretches where they follow each other closely."""
    stretches = []
    for time in times:
        if stretches and time - stretches[-1][1] < PRINTED_GAP:
            stretches[-1][1] = round(time, 2)
        else:
            stretches.append([round(time, 2), round(time, 2)])
    return stretches


if __name__ == "__main__":
    main()
