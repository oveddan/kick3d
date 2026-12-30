"""Working back from the ball, step 2: who touched it, out of everybody the views show near it.

The touch rule of touches.py (same settings) is run on the whole ball track, from before the pass
to the net. At each touch, the person whose ankle is nearest the ball is found like this:

1. In each view, find everybody in a crop round the ball, and their joints (`people_near_ball`).
2. Across the views, decide which sightings are the same person: their lines of sight to the hips
   must pass close to one point (`match_people`).
3. Put each person's ankles in 3D the same way, and measure from there to the ball
   (`ankles_in_3d`, `describe_person`).

The ball is taken as it was before long_scene.py merged it: back_ball.py's points, then those of
seriea-pass.json up to the trap, then out/ball_goal.json. The passer and the scorer of long.py are
read only to say whether the person named is one of them.

People are found by RF-DETR's stock pose model through the key helper (paid; answers are kept in
out/back_people) and their joints by the ViTPose service on this machine.
Writes out/back_touch.json.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/passer/back_touch.py
"""
import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from shared import OUT, ROOT, cv2, np, video
import joints as pose
import touches
from file_io import read_json, rounded, write_json
from matching import Group, accept_best_first, possible_groups
from people_finder import PeopleFinder
from picture_geometry import PICTURE_HEIGHT, PICTURE_WIDTH, box_area, is_in_picture, overlap_area
from scene_types import (
    ANKLES, HIPS, LEFT_HIP, RIGHT_HIP, BallPoint, Box, ColourImage, ExactFrame, FrameIndex,
    JsonDict, Metres, PixelPoint, Pixels, Point3D, Points3D, Scene, Seconds, Shot, Times)
from views import (
    PASS_TIME, SHOTS, CamerasByShot, CamerasInShot, SightLine, exact_frame, frames_either_side,
    load_cameras, pixels_per_metre, place_and_miss)

if TYPE_CHECKING:  # shared.video() imports the reader only when it is called
    from video import Video

SCENES = ROOT / "live/out/scenes"

# Every number below without another source was chosen by hand on this clip.

# ---- Finding people in one view.
# Metres: the crop reaches this far from the ball to each side.
CROP_REACH = 4.0
# The crop is resized so that its longer side is this many pixels, the size pipeline/live/joints.py also
# gives this model (SIDE there).
CROP_SIZE_FOR_MODEL = 780
# Two boxes are the same person if they share more than this part of the smaller one.
SAME_PERSON_OVERLAP = 0.6
# Metres: a box less tall than this is not a whole person.
SHORTEST_PERSON = 0.6
# Paid calls allowed in one run.
MOST_CALLS = 60

# ---- Matching people across views.
# Metres: the lines of sight to one man's hips must pass this near one point. Two men who touch are
# closer than that, so this alone can mix them up (seen at the trap).
HIPS_LIMIT = 0.30
# Metres above the grass between which a person's hips can be, lying or jumping included.
LOWEST_HIPS = 0.2
HIGHEST_HIPS = 1.6
# Metres: the same limit for an ankle. Views that miss by more are left out.
ANKLE_LIMIT = 0.25

# ---- Naming the toucher.
# Metres on the ground from the ball: people further away are not listed.
NEAR_BALL = 5.0
# How many of the nearest people are written to the file.
PEOPLE_LISTED = 4
# Metres between hips: a person this near a player of the long scene is that player.
SAME_AS_SCENE_PLAYER = 0.3
# Seconds: a player's stored body is used only if there is one this near the touch.
NEAREST_BODY = 0.05

# ---- The pass without the ball point at the pass (`where_paths_meet`), seconds.
# Ball points between these distances from the pass are used on each side: the points are 0.04 s
# apart, so this is the three nearest without the one at the pass itself.
PATH_NEAREST_POINT = 0.01
PATH_FURTHEST_POINT = 0.13
# Changes of speed are listed up to this long after the pass.
LISTED_AFTER_PASS = 0.2
# Instants later than one window and this before the pass have the pass itself in their window.
BEFORE_PASS_SLACK = 0.01


class Person(NamedTuple):
    """One person as one view shows him, at a moment between two pictures."""

    box: list[Pixels]  # left, top, right, bottom, in whole pixels
    hips_line: SightLine
    joint_directions: Points3D  # not places: one unit vector a joint, from the same camera

    def line_to(self, joint: int) -> SightLine:
        """joint: its place in the list of 17."""
        return SightLine(self.hips_line.start, self.joint_directions[joint])


class Match(NamedTuple):
    """A group, and the place its hips would be if it is one person."""

    group: Group
    hips: Point3D
    miss: Metres  # from the hips to the line of sight that passes furthest away


class Ankle(NamedTuple):
    """One ankle in 3D."""

    place: Point3D
    miss: Metres  # from the place to the line of sight that passes furthest away
    views: list[Shot]  # the views it was placed from


class BallTrack(NamedTuple):
    """The ball's path."""

    times: Times
    positions: Points3D


FindPeople = Callable[[Seconds, Point3D], JsonDict]


def main() -> None:
    """Finds the touches on the whole ball track and who made them; writes out/back_touch.json."""
    # Not from the long scene: long_scene.py needs this script's result to make that.
    scene = touches.scene_before_merge()
    ball = load_ball_track()
    source = video()
    cameras = load_cameras()
    finder = PeopleFinder(OUT / "back_people", MOST_CALLS)

    def find_people(seconds: Seconds, place: Point3D) -> JsonDict:
        return who_is_at_ball(source, cameras, finder, scene, seconds, place)

    result = find_all_touches(ball, find_people)
    result["calls_this_run"] = finder.paid_calls
    result["answers_kept"] = len(list(finder.answers.glob("*.json")))
    write_json(OUT / "back_touch.json", result, indent=1)
    print_result(result)


def load_ball_track() -> BallTrack:
    """The whole ball track as long_scene.py joins it."""
    before_pass = read_json(OUT / "back_ball.json")["points"]
    after_trap = read_json(OUT / "ball_goal.json")["ball"]
    stored: list[BallPoint] = read_json(SCENES / "seriea-pass.json")["ball"]
    trap_time = after_trap[0]["t"]  # seconds from the shot: where the track after the trap begins
    pass_to_trap = [point for point in stored if point["t"] < trap_time]
    times, positions = touches.ball_arrays(before_pass + pass_to_trap + after_trap)
    assert (np.diff(times) > 0).all()
    return BallTrack(times, positions)


# ---- 1. Everybody near the ball, one view at a time

def people_near_ball(
        source: "Video", cameras: CamerasInShot, finder: PeopleFinder, moment: ExactFrame,
        ball: Point3D) -> list[Person] | None:
    """Everybody near the ball in one view, at a moment that can lie between two pictures.

    Returns None if this view has no picture of the ball then.
    """
    frame_before, frame_after = frames_either_side(moment)
    if frame_before not in cameras or frame_after not in cameras:
        return None
    pictures = source.grab([frame_before, frame_after])
    nearest_frame = int(round(moment))
    camera = cameras[nearest_frame]
    ball_pixel = camera.project(ball[None])[0]
    if not is_in_picture(ball_pixel):
        return None

    metre_in_pixels = pixels_per_metre(camera, ball)
    people = []
    boxes_so_far = []
    for box in find_boxes(finder, pictures[nearest_frame], ball_pixel, metre_in_pixels):
        if is_new_person(box, boxes_so_far, metre_in_pixels):
            person = look_at_person(box, pictures, cameras, moment)
            if person is not None:
                boxes_so_far.append(box)
                people.append(person)
    return people


def find_boxes(
        finder: PeopleFinder, picture: ColourImage, ball_pixel: PixelPoint,
        metre_in_pixels: Pixels) -> list[Box]:
    """The boxes of the people round the ball in one picture, surest first.

    metre_in_pixels: at the ball's distance. The same person can be in the list twice.
    """
    reach = CROP_REACH * metre_in_pixels
    last_pixel = [PICTURE_WIDTH - 1, PICTURE_HEIGHT - 1]
    picture_size = [PICTURE_WIDTH, PICTURE_HEIGHT]
    left, top = np.clip(ball_pixel - reach, 0, last_pixel).astype(int)
    right, bottom = np.clip(ball_pixel + reach, 1, picture_size).astype(int)
    crop = picture[top:bottom, left:right]

    scale = CROP_SIZE_FOR_MODEL / max(crop.shape[:2])
    method = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    answer = finder.find(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=method))
    surest_first = sorted(answer, key=lambda person: -person["confidence"])
    return [box_in_picture(person, scale, [left, top]) for person in surest_first]


def box_in_picture(person: JsonDict, scale: float, crop_corner: list[int]) -> Box:
    """A box of the model's answer, from pixels of the resized crop to pixels of the picture."""
    middle = np.array([person["x"], person["y"]]) / scale + crop_corner
    half_size = np.array([person["width"], person["height"]]) / scale / 2
    return np.r_[middle - half_size, middle + half_size]


def is_new_person(box: Box, boxes_so_far: list[Box], metre_in_pixels: Pixels) -> bool:
    """Whether a box is tall enough for a person and is not somebody already in the list."""
    _, top, _, bottom = box
    if bottom - top < SHORTEST_PERSON * metre_in_pixels:
        return False
    return not any(is_same_person(box, other) for other in boxes_so_far)


def is_same_person(box: Box, other: Box) -> bool:
    """Whether two boxes share most of the smaller one."""
    smaller_area = min(box_area(box), box_area(other))
    return overlap_area(box, other) > SAME_PERSON_OVERLAP * smaller_area


def look_at_person(
        box: Box, pictures: dict[FrameIndex, ColourImage], cameras: CamerasInShot,
        moment: ExactFrame) -> Person | None:
    """The lines of sight to the joints of the person in a box, at a moment between two pictures.

    Returns None if the pose service finds nobody in the box.
    """
    frame_before, frame_after = frames_either_side(moment)
    share_after = moment - frame_before
    corners = [float(corner) for corner in box]
    try:
        joints = {
            frame: pose.look_vitpose(pictures[frame], corners)["people"][0]["xy"]
            for frame in {frame_before, frame_after}
        }
    except (pose.PoseError, IndexError):
        return None

    # The moment lies between the two pictures, so take the directions in proportion.
    directions_before = cameras[frame_before].rays(joints[frame_before])
    directions_after = cameras[frame_after].rays(joints[frame_after])
    directions = (1 - share_after) * directions_before + share_after * directions_after
    directions = directions / np.linalg.norm(directions, axis=1)[:, None]
    to_hips = directions[HIPS].mean(0)
    camera_place = np.array(cameras[frame_before].position)
    hips_line = SightLine(camera_place, to_hips / np.linalg.norm(to_hips))
    return Person(rounded(box, 0), hips_line, directions)


# ---- 2. The same person across views

def match_people(people: dict[Shot, list[Person]]) -> list[Match]:
    """Decides which sightings in different views are the same person.

    people: only views with somebody in them. Every group of sightings that could be one person is
    measured; the best is accepted, then the next best that uses none of the same sightings, and
    so on.
    """
    measured = [measure_group(group, people) for group in possible_groups(people)]
    possible = [match for match in measured if could_be_one_person(match)]
    return accept_best_first(possible, disagreement=hips_miss)


def measure_group(group: Group, people: dict[Shot, list[Person]]) -> Match:
    """Where a group's hips would be, and how badly its views disagree about that.

    The place is the point nearest all the lines of sight to the hips. The score is the distance
    from it to the line furthest away: 0 would be perfect agreement.
    """
    lines = [people[shot][place].hips_line for shot, place in group.items()]
    hips, miss = place_and_miss(lines)
    return Match(group, hips, miss)


def could_be_one_person(match: Match) -> bool:
    """Whether a group's views agree well enough, on hips at a height a person's can be."""
    height = match.hips[2]
    return bool(match.miss <= HIPS_LIMIT and LOWEST_HIPS < height < HIGHEST_HIPS)


def hips_miss(match: Match) -> Metres:
    """What decides between groups of as many views: smaller is better."""
    return match.miss


def unmatched_boxes(
        people: dict[Shot, list[Person]], matches: list[Match]) -> dict[str, list[list[Pixels]]]:
    """The boxes of the people who were matched with nobody in another view, by shot."""
    used_sightings = {sighting for match in matches for sighting in match.group.items()}
    boxes = {}
    for shot, shot_people in people.items():
        alone = [
            person.box for place, person in enumerate(shot_people)
            if (shot, place) not in used_sightings
        ]
        if alone:
            boxes[str(shot)] = alone
    return boxes


# ---- 3. One person's ankles in 3D

def ankles_in_3d(members: dict[Shot, Person]) -> list[Ankle]:
    """One person's ankles in 3D: up to two, each from two or more views that agree.

    members: the same person in each view. The pose model can take the left leg for the right in
    a view, so every way of swapping the two is tried; the first view is kept as it is, because
    only a difference between views matters. The best way has the most views agreeing; among
    equals, the smallest misses.
    """
    def views_then_smaller_misses(ankles: list[Ankle]) -> tuple[int, Metres]:
        view_count = sum(len(ankle.views) for ankle in ankles)
        return view_count, -sum(ankle.miss for ankle in ankles)

    swaps_to_try = itertools.product((False, True), repeat=len(members) - 1)
    attempts = [ankles_with_swaps(members, (False, *swaps)) for swaps in swaps_to_try]
    return max(attempts, key=views_then_smaller_misses)


def ankles_with_swaps(members: dict[Shot, Person], swaps: tuple[bool, ...]) -> list[Ankle]:
    """The ankles that can be placed when left and right are swapped in the views marked True."""
    left, right = ANKLES
    ankles = []
    for ankle, other_ankle in ((left, right), (right, left)):
        lines = {
            shot: person.line_to(other_ankle if is_swapped else ankle)
            for (shot, person), is_swapped in zip(members.items(), swaps)
        }
        placed = place_from_most_views(lines)
        if placed is not None:
            ankles.append(placed)
    return ankles


def place_from_most_views(lines: dict[Shot, SightLine]) -> Ankle | None:
    """The point that the most views agree on to within ANKLE_LIMIT, or None if no two do.

    All views are tried first, then every set with one view fewer, down to two. Of sets of one
    size, the one with the smallest miss is taken.
    """
    for view_count in range(len(lines), 1, -1):
        attempts = [
            place_from_views(views, lines)
            for views in itertools.combinations(lines, view_count)
        ]
        best = min(attempts, key=lambda attempt: attempt.miss)
        if best.miss <= ANKLE_LIMIT:
            return best
    return None


def place_from_views(views: tuple[Shot, ...], lines: dict[Shot, SightLine]) -> Ankle:
    """An ankle from these views only."""
    place, miss = place_and_miss([lines[shot] for shot in views])
    return Ankle(place, miss, list(views))


# ---- Who is nearest the ball

def who_is_at_ball(
        source: "Video", cameras: CamerasByShot, finder: PeopleFinder, scene: Scene,
        seconds: Seconds, ball: Point3D) -> JsonDict:
    """Everybody near the ball at one moment, nearest ankle first, and who touched it.

    scene: with the passer and the scorer, used only to give names.
    """
    people = {}
    for shot in SHOTS:
        moment = exact_frame(shot, seconds)
        shot_people = people_near_ball(source, cameras[shot], finder, moment, ball)
        if shot_people is not None:
            people[shot] = shot_people
    views_with_people = {shot: found for shot, found in people.items() if found}
    matches = match_people(views_with_people)
    near_ball = [
        match for match in matches if np.linalg.norm(match.hips[:2] - ball[:2]) <= NEAR_BALL]
    described = [describe_person(match, people, scene, seconds, ball) for match in near_ball]
    nearest_first = sorted(described, key=ankle_distance)
    return dict(
        people_seen={str(shot): len(found) for shot, found in people.items()},
        met_in_3d=len(nearest_first),
        without_ankles=sum(person["ankle_m"] is None for person in nearest_first),
        not_matched=unmatched_boxes(views_with_people, matches),
        named=name_toucher(nearest_first),
        nearest=nearest_first[:PEOPLE_LISTED],
    )


def ankle_distance(person: JsonDict) -> Metres:
    """The distance to sort people by: those whose ankles were not found come last."""
    return np.inf if person["ankle_m"] is None else person["ankle_m"]


def describe_person(
        match: Match, people: dict[Shot, list[Person]], scene: Scene, seconds: Seconds,
        ball: Point3D) -> JsonDict:
    """One matched person for the JSON file: the nearer ankle's distance to the ball, and hips."""
    def distance_to_ball(ankle: Ankle) -> Metres:
        return float(np.linalg.norm(ankle.place - ball))

    members = {shot: people[shot][place] for shot, place in match.group.items()}
    ankles = ankles_in_3d(members)
    nearer = min(ankles, key=distance_to_ball) if ankles else None
    return dict(
        ankle_m=round(distance_to_ball(nearer), 2) if nearer else None,
        ankle_views=nearer.views if nearer else [],
        ankle_miss_cm=round(100 * nearer.miss, 1) if nearer else None,
        hips=rounded(match.hips, 2),
        hips_miss_cm=round(100 * match.miss, 1),
        views={str(shot): person.box for shot, person in members.items()},
        hips_from_hand_picked_m=distances_to_scene_players(scene, seconds, match.hips),
    )


def distances_to_scene_players(
        scene: Scene, seconds: Seconds, hips: Point3D) -> dict[str, Metres]:
    """{role: how far these hips are from his}, for the scene's players with a body then."""
    distances = {}
    for player in scene["players"]:
        times = np.array(player["times"])
        nearest = int(np.argmin(np.abs(times - seconds)))
        body = player["joints"][nearest]
        is_near_in_time = abs(times[nearest] - seconds) <= NEAREST_BODY
        if is_near_in_time and body[LEFT_HIP] and body[RIGHT_HIP]:
            player_hips = (np.array(body[LEFT_HIP]) + body[RIGHT_HIP]) / 2
            distances[player["role"]] = round(float(np.linalg.norm(player_hips - hips)), 2)
    return distances


def name_toucher(nearest_people: list[JsonDict]) -> str:
    """The role of the person who touched the ball, or words for why there is none.

    nearest_people: from `describe_person`, nearest ankle first.
    """
    if not nearest_people:
        return "nobody within reach"
    nearest_person = nearest_people[0]
    if ankle_distance(nearest_person) > touches.ANKLE_REACH:
        return "nobody within reach"
    distances = nearest_person["hips_from_hand_picked_m"]
    if distances and min(distances.values()) < SAME_AS_SCENE_PLAYER:
        return min(distances, key=distances.get)
    return "somebody not in the scene"


# ---- The result

def find_all_touches(ball: BallTrack, find_people: FindPeople) -> JsonDict:
    """Every touch, and what else can be said of the pass, for the JSON file.

    find_people(seconds, ball): who was at the ball.
    """
    changes = touches.speed_changes(ball.times, ball.positions, touches.WINDOW)
    strong = touches.strongest_changes(changes, touches.WINDOW, touches.SPEED_CHANGE_LIMIT)
    # The rule compares before with after, so it can only be tested between these two times.
    first_testable_time, last_testable_time = changes[0].time, changes[-1].time
    return dict(
        settings=dict(
            window_s=touches.WINDOW,
            change_ms=touches.SPEED_CHANGE_LIMIT,
            reach_m=touches.ANKLE_REACH,
            round_m=CROP_REACH,
            hips_m=HIPS_LIMIT,
            ankle_m=ANKLE_LIMIT,
        ),
        testable=[round(first_testable_time, 3), round(last_testable_time, 3)],
        touches=[describe_touch(change, ball, find_people) for change in strong],
        strongest_before_the_pass=describe_strongest_before_pass(changes, ball, find_people),
        # At the first point the rule has no "before" to compare with.
        first_point=dict(
            t=round(float(ball.times[0]), 3),
            ball=rounded(ball.positions[0], 2),
            who=find_people(float(ball.times[0]), ball.positions[0]),
        ),
        pass_without_the_point_at_the_pass=where_paths_meet(ball, PASS_TIME),
        change_before_the_pass=[
            (round(change.time, 2), round(change.size, 1))
            for change in changes if change.time < PASS_TIME + LISTED_AFTER_PASS
        ],
    )


def describe_touch(
        change: touches.SpeedChange, ball: BallTrack, find_people: FindPeople) -> JsonDict:
    """One touch or bounce for the JSON file."""
    place = ball.positions[change.index]
    facts = dict(describe_change(change), ball=rounded(place, 2))
    if touches.is_bounce(change, place[2]):
        return dict(facts, kind="bounce", who=dict(named="the ground"))
    return dict(facts, kind="touch", who=find_people(change.time, place))


def describe_change(change: touches.SpeedChange) -> JsonDict:
    """For the JSON file."""
    return dict(
        t=round(change.time, 3),
        change_ms=round(change.size, 1),
        before_ms=rounded(change.velocity_before, 1),
        after_ms=rounded(change.velocity_after, 1),
    )


def describe_strongest_before_pass(
        changes: list[touches.SpeedChange], ball: BallTrack, find_people: FindPeople) -> JsonDict:
    """The strongest change of speed before the pass: too weak to be a touch by the rule."""
    latest = PASS_TIME - touches.WINDOW - BEFORE_PASS_SLACK
    early = [change for change in changes if change.time < latest]
    strongest = max(early, key=lambda change: change.size)
    middle = float(np.median([change.size for change in early]))
    return dict(
        note="under the limit: not a touch by the rule",
        **describe_change(strongest),
        others_before_the_pass_ms=dict(middle=round(middle, 1)),
        who=find_people(strongest.time, ball.positions[strongest.index]),
    )


def where_paths_meet(ball: BallTrack, pass_time: Seconds) -> JsonDict:
    """When the ball was passed, worked out without the ball point at the pass itself.

    The roll before (a straight line) and the flight after come nearest, seen from above, at the
    time returned (`t`, seconds from the shot); `apart_cm` is how far apart they still are then.
    """
    since_pass = ball.times - pass_time
    before = (since_pass > -PATH_FURTHEST_POINT) & (since_pass < -PATH_NEAREST_POINT)
    after = (since_pass > PATH_NEAREST_POINT) & (since_pass < PATH_FURTHEST_POINT)
    roll_velocity, roll_place = np.polyfit(since_pass[before], ball.positions[before], 1)
    flight_place, flight_velocity, _ = touches.fit_free_flight(
        ball.times[after], ball.positions[after], pass_time)

    # The gap between the two paths at pass_time, and how it changes per second, on the ground.
    gap = (flight_place - roll_place)[:2]
    gap_velocity = (flight_velocity - roll_velocity)[:2]
    delay = -(gap @ gap_velocity) / (gap_velocity @ gap_velocity)  # when the gap is smallest
    smallest_gap = float(np.linalg.norm(gap + delay * gap_velocity))
    return dict(t=round(float(pass_time + delay), 4), apart_cm=round(100 * smallest_gap, 1))


def print_result(result: JsonDict) -> None:
    """The touches and the people at each, in the terminal."""
    for moment in [
            *result["touches"], result["strongest_before_the_pass"], result["first_point"]]:
        print_moment(moment)
    print(result["pass_without_the_point_at_the_pass"])
    print(result["change_before_the_pass"], result["testable"], result["calls_this_run"],
          result["answers_kept"])


def print_moment(moment: JsonDict) -> None:
    """One moment, and one line for each person near the ball then."""
    who = moment["who"]
    ball_facts = {name: value for name, value in moment.items() if name != "who"}
    unmatched = {shot: len(boxes) for shot, boxes in who.get("not_matched", {}).items()}
    print(ball_facts, "->", who["named"], who.get("people_seen"), "met", who.get("met_in_3d"),
          "no ankles", who.get("without_ankles"), "unmatched", unmatched)
    for person in who.get("nearest", []):
        facts = {name: value for name, value in person.items() if name != "views"}
        print("      ", facts, list(person["views"]))


if __name__ == "__main__":
    main()
