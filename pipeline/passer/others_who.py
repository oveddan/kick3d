"""The other players near the play: who is there, every TIME_STEP seconds. Used by others_follow.py.

One view at a time first (`find_people`), then across the views (`match_people`).
"""
import itertools
from typing import TYPE_CHECKING, NamedTuple, TypedDict

from numpy.typing import NDArray

from shared import cv2, np
import joints as pose
from clip import CLIP
from keeper_follow import shirt_colour
from long_follow import WHITE_SHIRT, is_other_team
from matching import Group, accept_best_first, possible_groups
from people_finder import PeopleFinder
from picture_geometry import PICTURE_HEIGHT, PICTURE_WIDTH, box_area, overlap_area
from ptz_track import Camera
from scene_types import (
    ANKLES, ANKLE_HEIGHT, HIPS, LEFT_HIP, RIGHT_HIP, BallPoint, Box, Colour, ColourImage, Joints2D,
    JsonDict, Metres, PixelPoints, Pixels, Point3D, Points3D, Scene, Seconds,
    Shot)
from views import (
    SHOTS, CamerasByShot, SightLine, distance_to_line, nearest_frame, pixels_per_metre,
    place_and_miss)

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

# Every number below without another source was chosen by hand on this clip.

# ---- The instants at which people are looked for, seconds from the shot on goal.
FIRST_INSTANT = CLIP.first_instant
LAST_INSTANT = CLIP.last_instant
TIME_STEP = 0.2

# ---- The crop.
CROP_REACH = 6.5  # metres round the ball and the scorer
# In a wide view, the crop is less high than that: a band of the pitch.
BAND_SHARE = 0.7
SMALLEST_METRE = 12  # pixels a metre: a view in which people are smaller is not asked
# Pixels a metre: below this the view is asked in two halves, each this share of the crop's width.
SPLIT_BELOW = 45
HALF_SHARE = 0.55
# Pixels of the longer side: what larger crops are shrunk to, and what the halves are resized to.
LARGEST_CROP = 1300
HALF_CROP_SIZE = 1000
# With CLIP.people_area: how wide a crop is, and how much of it the next one shares, metres.
TILE_WIDTH = 10.0
TILE_OVERLAP = 2.5
TALLEST = 2.2  # metres above the grass that a crop of an area reaches
SEAM_WIDTH = 3  # pixels: a box this near the cut between the halves is taken to be cut by it

# ---- People in one view.
# Two boxes are one person if they share more than this part of the area they cover together.
SAME_PERSON_OVERLAP = 0.6
LOWEST_SCORE = 0.35  # the pose model's score, 0 to 1

# ---- The three men already tracked.
KNOWN_BODY_TIME = 0.06  # seconds: a stored body or ball point must be this near the instant
KNOWN_HIPS_LIMIT = 0.35  # metres from a tracked man's hips to the line of sight
# Metres added for a white shirt, so that it is never taken for one of the two in dark red.
WRONG_SHIRT_PENALTY = 9
# Metres: a ball further than this behind the goal line is in the net, away from the play.
BEHIND_GOAL = -1

# ---- Matching across views, metres.
FEET_LIMIT = 0.9  # between the places where two views put his feet
HIPS_LIMIT = 0.30  # from the lines of sight to one point
LOWEST_HIPS = 0.1
HIGHEST_HIPS = 1.6
NOBODY_ELSE = 99  # written as the distance to the next man where there is none


class Person(NamedTuple):
    """One person in one view."""

    joints: Joints2D
    confidences: NDArray[np.float64]  # one a joint
    score: float  # of the whole pose, 0 to 1
    hips_line: SightLine
    foot: NDArray[np.float64]  # where the lower ankle is over the grass
    colour: Colour  # of the shirt
    box: list[int]


class Match(NamedTuple):
    """A group of sightings, and how well they agree that it is one person."""

    group: Group
    hips: Point3D
    feet_apart: Metres  # the largest distance between two views' places for his feet
    hips_miss: Metres  # from the hips to the line of sight that passes furthest away


class Spot(TypedDict, total=False):
    """A person met in 3D at one instant, as written to out/others_who.json."""

    t: Seconds
    hips: Point3D
    near: Metres  # from the ball or the scorer, whichever is nearer
    apart: Metres  # between the places where the views put his feet
    miss: Metres  # from his hips to the line of sight that passes furthest away
    next: Metres  # to the nearest other man, by their hips
    next_feet: Metres  # to the nearest other man's feet, in views that see both
    views: dict[Shot, JsonDict]  # his box and shirt colour in each
    step_off: Metres  # from where his speed put him; only for linked spots


class PlayInstant(NamedTuple):
    """What is known at one instant before anybody is looked for."""

    known_hips: dict[str, Point3D]  # {role: hips} of the men already tracked
    centres: list[Point3D]  # the scorer's hips and the ball, those that are known


class Seams(NamedTuple):
    """Which sides of a crop are a cut between two halves."""

    left: bool = False
    right: bool = False


# ---- Everybody in one view

def find_people(
        finder: PeopleFinder, picture: ColourImage, camera: Camera,
        centres: list[Point3D]) -> list[Person] | None:
    """Everybody round some places in one view, surest box first.

    Returns None if none of the places is in the picture, or people are too small in it.
    """
    pixels = camera.project(np.array(centres) if CLIP.people_area is None else area_corners())
    metre = pixels_per_metre(camera, centres[0])
    if CLIP.people_area is not None:
        crops = tiles_over(pixels, metre)
    elif not np.isfinite(pixels).all() or metre < SMALLEST_METRE or not is_any_inside(pixels):
        return None
    else:
        crops = crops_round(pixels, metre)
    found = []
    for crop_box, seams in crops:
        size = HALF_CROP_SIZE if metre < SPLIT_BELOW else None
        found += find_boxes(finder, picture, crop_box, seams, size)

    people = []
    boxes = []
    for _, box in sorted(found, key=lambda confidence_and_box: -confidence_and_box[0]):
        if any(is_same_person(box, other) for other in boxes):
            continue
        person = look_at_person(picture, camera, box)
        if person is not None and person.score > LOWEST_SCORE:
            boxes.append(box)
            people.append(person)
    return people


def is_any_inside(pixels: PixelPoints) -> bool:
    """Whether at least one of some pixels is inside the picture."""
    is_inside = (pixels > 0) & (pixels < [PICTURE_WIDTH, PICTURE_HEIGHT])
    return bool(is_inside.all(axis=1).any())


def crops_round(pixels: PixelPoints, metre: Pixels) -> list[tuple[Box, Seams]]:
    """The crops that hold everybody round some pixels: one, or two halves that overlap.

    metre: how many pixels it covers there. In a wide view, where people are small, the crop is
    cut in two so that each half can be enlarged. Crops are in whole pixels.
    """
    reach = CROP_REACH * metre
    last_pixel = [PICTURE_WIDTH - 1, PICTURE_HEIGHT - 1]
    picture_size = [PICTURE_WIDTH, PICTURE_HEIGHT]
    left, top = np.clip(pixels.min(0) - reach, 0, last_pixel).astype(int)
    right, bottom = np.clip(pixels.max(0) + reach, 1, picture_size).astype(int)
    if metre >= SPLIT_BELOW:
        return [(np.array([left, top, right, bottom]), Seams())]

    band = BAND_SHARE * CROP_REACH * metre
    top = int(max(0, pixels[:, 1].min() - band))
    bottom = int(min(PICTURE_HEIGHT, pixels[:, 1].max() + band))
    half_width = int(HALF_SHARE * (right - left))
    return [
        (np.array([left, top, left + half_width, bottom]), Seams(right=left + half_width < right)),
        (np.array([right - half_width, top, right, bottom]), Seams(left=right - half_width > left)),
    ]


def area_corners() -> Points3D:
    """The corners of the box over CLIP.people_area, on the grass and above it."""
    return np.array(list(itertools.product(*CLIP.people_area, (0.0, TALLEST))))


def tiles_over(pixels: PixelPoints, metre: Pixels) -> list[tuple[Box, Seams]]:
    """Crops of even width, side by side with an overlap, over the box round some pixels.

    metre: how many pixels it covers there. None if people are too small, or all of it is outside.
    """
    left, top = np.clip(pixels.min(0), 0, [PICTURE_WIDTH, PICTURE_HEIGHT]).astype(int)
    right, bottom = np.clip(pixels.max(0), 0, [PICTURE_WIDTH, PICTURE_HEIGHT]).astype(int)
    if metre < SMALLEST_METRE or min(right - left, bottom - top) < metre:
        return []
    overlap = TILE_OVERLAP * metre
    step = (TILE_WIDTH - TILE_OVERLAP) * metre
    count = max(1, int(np.ceil((right - left - overlap) / step)))
    starts = np.linspace(left, max(left, right - TILE_WIDTH * metre), count).astype(int)
    width = int(TILE_WIDTH * metre)
    return [
        (np.array([start, top, min(right, start + width), bottom]),
         Seams(left=start > left, right=start + width < right))
        for start in starts]


def find_boxes(
        finder: PeopleFinder, picture: ColourImage, crop_box: Box, seams: Seams,
        size: int | None) -> list[tuple[float, Box]]:
    """The people in one crop, as (confidence, box in the full picture).

    seams: who is cut by one is left out, being whole in the other half.
    size: pixels the crop's longer side is resized to; None: only shrunk if over LARGEST_CROP.
    """
    left, top, right, bottom = crop_box
    crop = picture[top:bottom, left:right]
    longer_side = max(crop.shape[:2])
    scale = min(1.0, LARGEST_CROP / longer_side) if size is None else size / longer_side
    found = []
    for person in finder.find(resized(crop, scale)):
        middle = np.array([person["x"], person["y"]]) / scale
        half_size = np.array([person["width"], person["height"]]) / scale / 2
        cut_on_right = seams.right and middle[0] + half_size[0] > crop.shape[1] - SEAM_WIDTH
        cut_on_left = seams.left and middle[0] - half_size[0] < SEAM_WIDTH
        if not cut_on_right and not cut_on_left:
            middle_in_picture = middle + [left, top]
            box = np.r_[middle_in_picture - half_size, middle_in_picture + half_size]
            found.append((person["confidence"], box))
    return found


def resized(crop: ColourImage, scale: float) -> ColourImage:
    """A crop made larger or smaller; itself if the scale is 1."""
    if scale == 1:
        return crop
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=method)


def is_same_person(box: Box, other: Box) -> bool:
    """Whether two boxes share most of the area they cover together."""
    shared = overlap_area(box, other)
    return shared > SAME_PERSON_OVERLAP * (box_area(box) + box_area(other) - shared)


def look_at_person(picture: ColourImage, camera: Camera, box: Box) -> Person | None:
    """The person in a box, or None if the pose service finds nobody."""
    try:
        answer = pose.look_vitpose(picture, [float(corner) for corner in box])["people"][0]
    except (pose.PoseError, IndexError):
        return None
    joints = np.array(answer["xy"])
    to_hips = camera.rays(joints[HIPS].mean(0)[None])[0]
    lower = int(np.argmax(joints[ANKLES, 1]))
    return Person(
        joints=joints,
        confidences=np.array(answer["conf"]),
        score=float(answer["score"]),
        hips_line=SightLine(np.array(camera.position), to_hips / np.linalg.norm(to_hips)),
        foot=camera.on_ground(joints[ANKLES], ANKLE_HEIGHT)[lower, :2],
        colour=shirt_colour(picture, joints),
        box=[round(float(corner)) for corner in box],
    )


# ---- Who is there, every TIME_STEP

def find_spots(
        source: "Video", cameras: CamerasByShot, finder: PeopleFinder,
        scene: Scene) -> list[Spot]:
    """Everybody met in 3D near the play who is not one of the scene's players, at all instants."""
    spots = []
    for seconds in np.round(np.arange(FIRST_INSTANT, LAST_INSTANT + 0.01, TIME_STEP), 3):
        instant = play_at(scene, seconds)
        if not instant.centres:
            continue
        people = people_in_views(source, cameras, finder, seconds, instant.centres)
        taken = take_out_known(people, instant.known_hips)
        matches = match_people({shot: found for shot, found in people.items() if found})
        spots += [
            describe_spot(float(seconds), match, matches, people, instant) for match in matches]

        matched = sum(len(match.group) for match in matches)
        print("%.2f" % seconds, "seen", {shot: len(found) for shot, found in people.items()},
              "known", taken, "met", len(matches),
              "alone", sum(len(found) for found in people.values()) - matched,
              "calls", finder.paid_calls, flush=True)
    return spots


def play_at(scene: Scene, seconds: Seconds) -> PlayInstant:
    """Where the tracked men, the scorer and the ball are at one instant."""
    known_hips = hips_of_players(scene, seconds)
    centres = [known_hips["scorer"]] if "scorer" in known_hips else []
    ball = ball_in_play(scene["ball"], seconds)
    if ball is not None:
        centres.append(ball)
    return PlayInstant(known_hips, centres)


def hips_of_players(scene: Scene, seconds: Seconds) -> dict[str, Point3D]:
    """{role: the middle of his hips} for the scene's players with a body near this time."""
    hips = {}
    for player in scene["players"]:
        nearest = int(np.argmin(np.abs(np.array(player["times"]) - seconds)))
        body = player["joints"][nearest]
        is_near = abs(player["times"][nearest] - seconds) < KNOWN_BODY_TIME
        if is_near and body[LEFT_HIP] and body[RIGHT_HIP]:
            hips[player["role"]] = (np.array(body[LEFT_HIP]) + body[RIGHT_HIP]) / 2
    return hips


def ball_in_play(ball: list[BallPoint], seconds: Seconds) -> Point3D | None:
    """The ball at one instant, or None if it is not known then or is in the net."""
    nearest = min(ball, key=lambda point: abs(point["t"] - seconds))
    if abs(nearest["t"] - seconds) >= KNOWN_BODY_TIME or nearest["xyz"][0] <= BEHIND_GOAL:
        return None
    return np.array(nearest["xyz"])


def people_in_views(
        source: "Video", cameras: CamerasByShot, finder: PeopleFinder, seconds: Seconds,
        centres: list[Point3D]) -> dict[Shot, list[Person]]:
    """Everybody near the play in each view that shows it at one instant."""
    people = {}
    for shot in SHOTS:
        frame = nearest_frame(shot, seconds)
        if frame in cameras[shot]:
            picture = source.grab([frame])[frame]
            found = find_people(finder, picture, cameras[shot][frame], centres)
            if found is not None:
                people[shot] = found
    return people


def take_out_known(
        people: dict[Shot, list[Person]], known_hips: dict[str, Point3D]) -> dict[str, list[Shot]]:
    """Removes the men already tracked from `people`; returns the views each was seen in."""
    taken = {}
    for shot, found in people.items():
        for role, hips in known_hips.items():
            distances = [distance_to_known(person, role, hips) for person in found]
            if distances and min(distances) < KNOWN_HIPS_LIMIT:
                found.pop(int(np.argmin(distances)))
                taken.setdefault(role, []).append(shot)
    return taken


def distance_to_known(person: Person, role: str, hips: Point3D) -> Metres:
    """How far a person's line of sight passes from a tracked man's hips.

    A shirt of the other team is made to count as far away from the passer and the scorer.
    """
    is_wrong_shirt = role != "keeper" and is_other_team(min(person.colour))
    penalty = WRONG_SHIRT_PENALTY if is_wrong_shirt else 0
    return distance_to_line(hips, person.hips_line) + penalty


def match_people(people: dict[Shot, list[Person]]) -> list[Match]:
    """Decides which sightings in different views are the same person, by feet and hips.

    people: only views with somebody in them.
    """
    possible = []
    for group in possible_groups(people, may_be_one=stand_together):
        members = [people[shot][place] for shot, place in group.items()]
        feet_apart = largest_distance_between_feet(members)
        # `not >`, so that feet that could not be put on the grass (NaN) do not rule a group out.
        if not feet_apart > FEET_LIMIT:
            hips, hips_miss = place_and_miss([member.hips_line for member in members])
            if hips_miss <= HIPS_LIMIT and LOWEST_HIPS < hips[2] < HIGHEST_HIPS:
                possible.append(Match(group, hips, feet_apart, hips_miss))
    return accept_best_first(possible, disagreement=feet_and_hips_miss)


def stand_together(first: Person, second: Person) -> bool:
    """Whether two views put a person's feet near enough. `not >`: unknown feet rule nothing out."""
    return not float(np.linalg.norm(first.foot - second.foot)) > FEET_LIMIT


def largest_distance_between_feet(members: list[Person]) -> Metres:
    """How far apart the views put one person's feet at most. members: him in each view."""
    return max(
        float(np.linalg.norm(first.foot - second.foot))
        for first, second in itertools.combinations(members, 2))


def feet_and_hips_miss(match: Match) -> Metres:
    """What decides between groups of as many views: smaller is better."""
    return match.feet_apart + match.hips_miss


def describe_spot(
        seconds: Seconds, match: Match, matches: list[Match], people: dict[Shot, list[Person]],
        instant: PlayInstant) -> Spot:
    """One person met in 3D, and how far the next man is, by hips and by feet."""
    other_hips = [other.hips for other in matches if other is not match]
    other_hips += instant.known_hips.values()
    return Spot(
        t=seconds,
        hips=match.hips,
        near=min(ground_distance(match.hips, centre) for centre in instant.centres),
        apart=match.feet_apart,
        miss=match.hips_miss,
        next=min([ground_distance(match.hips, hips) for hips in other_hips] or [NOBODY_ELSE]),
        next_feet=min(distances_to_other_feet(match.group, people) or [NOBODY_ELSE]),
        views={
            shot: dict(
                box=people[shot][place].box, bgr=np.round(people[shot][place].colour).tolist())
            for shot, place in match.group.items()
        },
    )


def ground_distance(place: Point3D, other: Point3D) -> Metres:
    """The distance between two places seen from above."""
    return float(np.linalg.norm(place[:2] - other[:2]))


def distances_to_other_feet(group: Group, people: dict[Shot, list[Person]]) -> list[Metres]:
    """From a man's feet as one view puts them to everybody else's as another of his views does."""
    return [
        float(np.linalg.norm(people[shot][place].foot - person.foot))
        for shot, place in group.items()
        for other_shot in group if other_shot != shot
        for other_place, person in enumerate(people[other_shot])
        if other_place != group[other_shot]
    ]
