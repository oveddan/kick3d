"""Step 6: one 3D body from the kicker's joints in several views.

    solve([{"shot", "camera", "people", "score"}, ...]) -> the body3d event (a plain dictionary)

There is no body model: every joint is a point where lines of sight meet. Pixels are those of a
1920x1080 picture. The pitch frame is in metres, with z up from the grass.

1. rough_bodies   Every pair of people from two views, arms and legs each as named and with left
                  and right swapped, gives a rough body. The bodies that most joints in most views
                  agree with go on. This picks the kicker in each view and lines up left and right
                  between views.
2. settle_sides   Which side is left in each view: every combination of as named, all swapped, arms
                  swapped and legs swapped over the views is tried (4 to the power of the number of
                  views). The one with the smallest miss wins; near ties go to the more human body.
3. joint          Each joint on its own: the point most views agree on. Views further off than
                  LIMIT are dropped for that joint, not averaged in. The rest are weighed by the
                  model's confidence and by the camera's own score. Of the rough bodies, the one
                  whose joints then have the most agreement and human limbs (length, left like
                  right) is the answer.
4. toes           The tip of each boot, from the views that agree on its ankle: a toe has the side
                  of the ankle it hangs on.
5. report         Everything we can say without knowing the truth, and a verdict: good, rough or
                  refused.

A miss is measured in metres at the player (pixels / pixels per metre there), so a wide view and a
close one are held to the same limit.

This file is also embedded, from its `joints` import on, in the hosted Workflow blocks
(pipeline/workflows_hosted/build.py and pipeline/workflows_hosted/motion/build.py). They have only numpy and
itertools: everything the type hints need therefore stays above that import, and the hints are in
quotes, so that they are never looked up at run time.
"""
import itertools
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Any, TypedDict

    from numpy.typing import NDArray

    Metres = float
    ShotNumber = int
    ViewNumber = int                    # place in the list of views, not the number of the shot
    JointNumber = int                   # 0 to 16, place in joints.NAMES
    Point3D = NDArray[np.float64]       # shape (3,), metres in the pitch frame
    Points3D = NDArray[np.float64]      # shape (..., 3), metres in the pitch frame
    Directions = NDArray[np.float64]    # shape (..., 3), unit vectors in the pitch frame
    Pixels = NDArray[np.float64]        # shape (..., 2), x then y, in a 1920x1080 picture
    Numbers = NDArray[np.float64]       # shape (count,), plain numbers
    Mask = NDArray[np.bool_]            # shape (count,), which of the rows are meant
    JointArray = NDArray[np.float64]    # shape (17, 3), metres; not-a-number where there is none
    Joints = list[Point3D | None]       # 17 joints, None where the views do not agree on one
    Swap = tuple[int, int]              # 1 where left and right change places: (arms, legs)
    Choice = dict[ViewNumber, tuple[int, Swap]]             # which person, and how he is swapped
    Way = tuple[int, ...]               # for one limb group: 1 for each view that is swapped
    Limb = tuple[JointNumber, JointNumber]                  # its upper and lower end
    LimbLengths = dict[Limb, float]     # metres
    # view, pixel, line of sight, weight. More fields may follow; `joint` passes them through.
    Sighting = tuple["View", Pixels, Directions, float]

    class CameraDict(TypedDict, total=False):
        """A solved camera, as the camera step writes it."""
        position: list[float]           # metres in the pitch frame
        rotation: list[list[float]]     # rows: the camera's right, down and forward
        focal: float                    # pixels
        k1: float | None                # radial lens distortion

    class PersonSeen(TypedDict, total=False):
        """One person the pose model found in a picture."""
        xy: Pixels                      # 17 joints
        conf: Numbers                   # the model's confidence in each, 0 to 1
        score: float                    # how likely this is the kicker, 0 to 1
        turn: int                       # degrees the picture was turned for the model
        toes: Pixels | None             # left and right, where a toe model was asked
        toe_conf: Numbers

    class GivenView(TypedDict, total=False):
        """One picture with its camera and the people in it."""
        shot: ShotNumber
        camera: CameraDict
        people: list[PersonSeen]
        score: float | None             # of the camera, 0 to 1

    Check = dict[str, Any]              # ok (True, False or None), value (any JSON), limit (text)
    Checks = dict[str, Check]
    ViewRow = dict[str, Any]            # what the event says of one view: keys vary, plain JSON
    BodyEvent = dict[str, Any]          # the event `report` returns: a JSON tree, keys listed there
    SidesReport = dict[str, Any]        # what `settle_sides` can say about its choice: a JSON tree

from joints import NAMES, TOE_NAMES

# Joint numbers ------------------------------------------------------------------------------------

JOINT_COUNT = 17
NOSE, LEFT_EAR, RIGHT_EAR = 0, 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
TRUNK = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
FIRST_BODY_JOINT = 5        # the five before it are the face
LEFT_ARM_JOINTS = (5, 7, 9)         # shoulder, elbow, wrist; the right one is always one more
LEFT_LEG_JOINTS = (11, 13, 15)      # hip, knee, ankle
LIMBS = {"left arm": (5, 7, 9), "right arm": (6, 8, 10),
         "left leg": (11, 13, 15), "right leg": (12, 14, 16)}
ARM_AND_FACE_JOINTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
ARM_AND_FACE_MIRRORED = [2, 1, 4, 3, 6, 5, 8, 7, 10, 9]
LEG_JOINTS = [11, 12, 13, 14, 15, 16]
LEG_MIRRORED = [12, 11, 14, 13, 16, 15]

# The human body: limb lengths and joints ----------------------------------------------------------

# upper joint, lower joint, shortest and longest it can be, in metres
BONES = [(5, 7, .18, .42), (6, 8, .18, .42), (7, 9, .15, .38), (8, 10, .15, .38),
         (11, 13, .28, .58), (12, 14, .28, .58), (13, 15, .28, .58), (14, 16, .28, .58),
         (5, 6, .15, .55), (11, 12, .08, .45), (5, 11, .3, .7), (6, 12, .3, .7)]
# the left one of each pair of limbs; the right one is one more
PAIRS = {"upper arm": (5, 7), "forearm": (7, 9), "thigh": (11, 13), "shin": (13, 15)}
MOST_UNEVEN = 0.25          # left and right limbs may differ by this much of the longer one
SMALLEST_BEND = 25          # degrees: no knee or elbow closes further than this
LIMBS_TOUCH = 0.10          # metres: limbs closer than this are one limb drawn twice
ANKLE_TO_TOE = (0.12, 0.30)  # metres from ankle to toe; outside this the toe is dropped
LOWEST_TOE = -0.10          # metres: a toe lower than this is dropped
# Metres from the middle of his hips. No joint of a person is more than about 1.3 m from there (a
# wrist at full stretch over the head), so one further off is a joint placed wrongly, not his.
# From anatomy, set before any result was seen: not to be tuned.
REACH = 1.5
LEAST_OWN = 4               # joints: with fewer left there is no telling where he is
HIP_HEIGHT = 0.95           # metres above the grass, standing
EAR_TO_NOSE = (0.05, 0.25)  # metres: outside this the face does not say which way he looks
CLEARLY_BENT = 0.10         # metres of the knee off the line hip to ankle: here it counts fully
ANKLE_HEIGHT = 0.08         # metres from the grass to the ankle
SHOULDERS_TO_TOP = 0.33     # metres from the shoulders to the top of the head
USUAL_HEIGHT = 1.8          # metres: a miss is also given as a part of this height

# How views are compared (all chosen by hand unless a line says otherwise) -------------------------

LIMIT = 0.15                # metres: a view further off than this does not count for a joint
SAME_PERSON_JOINTS = 6      # joints of 12 that must agree for a view to be showing this person
SAME_PERSON_LIMIT = 1.5 * LIMIT     # metres: the wider limit used for that
LEAST_CONF = 0.10           # joints the model itself gives less than this are not used
LEAST_VIEWS = 2             # lines of sight needed to place a point
SOFT_MISS = 0.05            # metres: from about here a view counts less the further off it is
REFINING_ROUNDS = 5         # of moving a point to the lines of sight that agree on it
MOST_PEOPLE = 8             # people per view that are tried
DEFAULT_CAMERA_SCORE = 0.5  # for a view whose camera has no score
ROUGH_BODIES_TRIED = 200    # rough bodies that are worked out in full
PEOPLE_TRIED = 4            # choices of person for which the naming is worked out in full
# Two namings are a near tie if their misses differ by less than this: 1 is one joint lost in one
# view.
NEAR_TIE = 1.0
LEAST_LIMBS_IN_RANGE = 8    # of the 12 BONES, for two lines of sight to be of one person
ROUGH_HEIGHTS = (-0.6, 3.5)         # metres: a rough body lies wholly between these
LEAST_DEPTH = 1             # metres in front of the camera
# What else counts when bodies are compared, in joints agreeing in one view.
UNEVEN_COST, TWIST_COST, SCORE_GAIN, SIDE_GAIN = 2, 5, 3, 2
ROUGH_SCORE_GAIN = 0.5      # the same for the person's score in the rough search

# The camera ---------------------------------------------------------------------------------------

PICTURE_CENTRE = np.array([960.0, 540.0])       # pixels
UNDISTORT_ROUNDS = 20       # fixed-point rounds that undo the lens distortion
LEAST_SLOPE = 0.05          # a line of sight flatter than this does not say where he stands
NOT_ZERO = 1e-9             # keeps a division from failing when a length is nothing
NEAREST_DEPTH = 1e-6        # metres: the same for a point beside or behind the camera

# The checks and the verdict -----------------------------------------------------------------------

GOOD_VIEWS = 3
GOOD_JOINTS = 11            # of the 12 body joints
LEAST_JOINTS_IN_VIEW = 4    # that must agree for a view to count as used
GOOD_MISS_PERCENT = (4, 8)  # of his height: the middle view, the worst view
GOOD_HEIGHT = (1.5, 2.0)    # metres
POSSIBLE_HEIGHT = (1.2, 2.4)        # metres: outside this the body is refused
SURE_SIDES = 0.5            # what the signs for "left is left" must come to
GOOD_SHARE = 0.6            # of the views that see a joint, that must agree on it
SHOULDERS_WITH_HIPS = 0.2   # 1 is the same way, -1 the opposite way
LOWEST_ANKLE = -0.10        # metres
LOWEST_JOINT = -0.5         # metres: a body with a joint lower than this is refused
LEAST_JOINTS = 6            # of the 12 body joints; with fewer the body is refused
PITCH_SIZE = (105.0, 68.0)  # metres, length and width
BEYOND_HALFWAY = 5          # metres past the halfway line that still count as on the pitch
OUTSIDE_LINES = 1           # metres outside the lines that still do


# Left and right -----------------------------------------------------------------------------------

def order(arms: int, legs: int) -> "NDArray[np.int64]":
    """Joint numbers with the names of arms (and face) and/or legs swapped left to right.

    arms, legs: 1 to swap, 0 to leave as named. Returns the joint number to read for each joint.
    """
    numbers = np.arange(JOINT_COUNT)
    if arms:
        numbers[ARM_AND_FACE_JOINTS] = ARM_AND_FACE_MIRRORED
    if legs:
        numbers[LEG_JOINTS] = LEG_MIRRORED
    return numbers


# Every (arms, legs) swap: as named, legs, arms, whole body. The first is as named.
SWAPS = list(itertools.product((0, 1), repeat=2))
SWAP_NAMES = {(0, 0): "as named", (1, 1): "whole body swapped",
              (1, 0): "arms swapped", (0, 1): "legs swapped"}


# Cameras and lines of sight -----------------------------------------------------------------------

class View:
    """One picture with its camera and the people in it. Other files use these attributes:

    shot    number of the shot              pos   the camera's place, metres in the pitch frame
    people  the people tried, as given      R     its rotation: rows are right, down, forward
    score   the camera's score, 0 to 1      f     focal length, pixels
    k       joints, (people, 17, 2) pixels  k1    radial lens distortion
    conf    confidences, (people, 17)       ppm   pixels per metre at the player, set by `scale`
    rays    lines of sight, (people, 17, 3) spot  where each person would stand, or None
    tall    extent of each body, pixels
    """

    def __init__(self, given: "GivenView") -> None:
        """given: one picture as handed to `solve`."""
        camera = given["camera"]
        self.shot = given["shot"]
        self.people = given["people"][:MOST_PEOPLE]
        self.score = given.get("score") or DEFAULT_CAMERA_SCORE
        self.pos = np.array(camera["position"], float)
        self.R = np.array(camera["rotation"], float)
        self.f = camera["focal"]
        self.k1 = camera.get("k1") or 0.0
        self.k = np.array([person["xy"] for person in self.people], float)
        self.k = self.k.reshape(-1, JOINT_COUNT, 2)
        self.conf = np.array([person["conf"] for person in self.people], float)
        self.conf = self.conf.reshape(-1, JOINT_COUNT)
        self.tall = [float(np.linalg.norm(np.ptp(pixels[FIRST_BODY_JOINT:], axis=0)))
                     for pixels in self.k]
        self.rays = np.array([self.ray(pixels) for pixels in self.k])
        self.spot = [self.ground(pixels) for pixels in self.k]
        self.ppm = None

    def px(self, points: "Points3D") -> "Pixels":
        """Where points (metres in the pitch frame) are in the picture, in pixels."""
        in_camera = (np.asarray(points, float) - self.pos) @ self.R.T
        flat = in_camera[..., :2] / np.maximum(in_camera[..., 2:], NEAREST_DEPTH)
        distortion = 1 + self.k1 * (flat ** 2).sum(-1, keepdims=True)
        return self.f * flat * distortion + PICTURE_CENTRE

    def ray(self, pixels: "Pixels") -> "Directions":
        """The lines of sight through pixels: unit vectors in the pitch frame."""
        distorted = (np.asarray(pixels, float) - PICTURE_CENTRE) / self.f
        flat = distorted.copy()
        for _ in range(UNDISTORT_ROUNDS):
            flat = distorted / (1 + self.k1 * (flat ** 2).sum(-1, keepdims=True))
        forward = np.ones(flat.shape[:-1] + (1,))
        directions = np.concatenate([flat, forward], -1) @ self.R
        return directions / np.linalg.norm(directions, axis=-1, keepdims=True)

    def ground(self, pixels: "Pixels", height: "Metres" = HIP_HEIGHT) -> "Point3D | None":
        """Where he is if this view is right on its own.

        pixels: his 17 joints. height: what the middle of his hips is taken to be above the grass.
        Returns the middle of his hips, or None: a camera near the grass cannot tell.
        """
        direction_to_hips = self.ray(pixels[[LEFT_HIP, RIGHT_HIP]].mean(0))
        if not abs(direction_to_hips[2]) > LEAST_SLOPE:
            return None
        return self.pos + direction_to_hips * (height - self.pos[2]) / direction_to_hips[2]

    def scale(self, point: "Point3D") -> None:
        """Set `ppm`, the pixels per metre at a point (metres in the pitch frame)."""
        self.ppm = self.f / max(1.0, float(self.R[2] @ (point - self.pos)))


def meet(start_1: "Points3D", direction_1: "Directions",
         start_2: "Points3D", direction_2: "Directions") -> "Points3D":
    """The points halfway between pairs of lines of sight, in metres.

    start_1, start_2: where the cameras are. direction_1, direction_2: unit vectors, one a row.
    """
    between = start_1 - start_2
    alike = (direction_1 * direction_2).sum(-1)
    along_1, along_2 = (direction_1 * between).sum(-1), (direction_2 * between).sum(-1)
    spread = np.maximum(1 - alike * alike, NOT_ZERO)
    distance_1 = (alike * along_2 - along_1) / spread
    distance_2 = (along_2 - alike * along_1) / spread
    nearest_on_1 = start_1 + distance_1[..., None] * direction_1
    # added up in this order: another one changes the last decimal places
    return (nearest_on_1 + start_2 + distance_2[..., None] * direction_2) / 2


# One joint from the views that see it -------------------------------------------------------------

def joint(sightings: "list[Sighting]",
          allow: "Callable[[Points3D], Mask] | None" = None,
          ) -> "tuple[Point3D | None, list[Sighting]]":
    """The point most views agree on.

    sightings: (view, pixel, line of sight, weight) for each view that sees the joint.
    allow: says which of many points may be the answer; None allows all.
    Returns the point in metres and the sightings that count for it, or (None, []).
    """
    if len(sightings) < LEAST_VIEWS:
        return None, []
    places = np.array([sighting[0].pos for sighting in sightings])
    directions = np.array([sighting[2] for sighting in sightings])
    weights = np.array([sighting[3] for sighting in sightings])
    point = best_meeting_point(sightings, places, directions, weights, allow)
    if point is not None:
        point = refine_point(point, sightings, places, directions, weights)
    if point is None:
        return None, []
    misses = misses_of_points(sightings, point)
    agreeing = [sighting for sighting, miss in zip(sightings, misses) if miss < LIMIT]
    return (point, agreeing) if can_place_a_point(agreeing) else (None, [])


def can_place_a_point(agreeing: "list[Sighting]") -> bool:
    """Whether the sightings that agree on a point are enough to believe it."""
    # KNOWN ISSUE (2026-12-28): two shots from one camera place also count as two views. Their
    # lines of sight are nearly the same line, so the point can land anywhere along it.
    return len(agreeing) >= LEAST_VIEWS


def misses_of_points(sightings: "list[Sighting]", points: "Points3D") -> "NDArray[np.float64]":
    """How far each sighting is from a point, or from each of many, in metres at the player.

    points: shape (3,) or (count, 3). Returns shape (sightings,) or (sightings, count).
    """
    return np.array([np.linalg.norm(sighting[0].px(points) - sighting[1], axis=-1)
                     / sighting[0].ppm for sighting in sightings])


def miss_of_point(sighting: "Sighting", point: "Point3D") -> "Metres":
    """How far one sighting is from one point, in metres at the player.

    Not the same as `misses_of_points` to the last digit: numpy adds up the squares in another way
    when it is given an axis.
    """
    view, pixel = sighting[:2]
    return np.linalg.norm(view.px(point) - pixel) / view.ppm


def best_meeting_point(sightings: "list[Sighting]", places: "Points3D", directions: "Directions",
                       weights: "Numbers", allow: "Callable[[Points3D], Mask] | None",
                       ) -> "Point3D | None":
    """Of the points where two lines of sight meet, the one with the most agreement, or None.

    places, directions, weights: the camera places, lines of sight and weights of the sightings.
    allow: as for `joint`.
    """
    pairs = np.array(list(itertools.combinations(range(len(sightings)), 2)))
    first, second = pairs[:, 0], pairs[:, 1]
    points = meet(places[first], directions[first], places[second], directions[second])
    misses = misses_of_points(sightings, points)
    close = misses < LIMIT
    closeness = np.maximum(0, 1 - (misses / LIMIT) ** 2)
    agreement = (weights[:, None] * closeness + close).sum(0) * (close.sum(0) >= LEAST_VIEWS)
    if allow is not None:
        agreement = agreement * allow(points)
    if not agreement.max() > 0:
        return None
    return points[int(np.argmax(agreement))]


def refine_point(point: "Point3D", sightings: "list[Sighting]", places: "Points3D",
                 directions: "Directions", weights: "Numbers") -> "Point3D | None":
    """Move a point to where it is nearest to the lines of sight that agree on it.

    Lines of sight that are far off count less. The other arguments are as for
    `best_meeting_point`. Returns None if fewer than two views are left on the way.
    """
    # each matrix takes away the part of a vector that runs along that line of sight
    across_lines = np.eye(3)[None] - directions[:, :, None] * directions[:, None, :]
    for _ in range(REFINING_ROUNDS):
        misses = misses_of_points(sightings, point)
        agrees = misses < LIMIT
        if agrees.sum() < LEAST_VIEWS:
            return None
        less_for_miss = (1 + (misses / SOFT_MISS) ** 2) ** 0.5
        counts = weights * agrees / less_for_miss
        weighed = counts[:, None, None] * across_lines
        point = np.linalg.solve(weighed.sum(0) + NOT_ZERO * np.eye(3),
                                (weighed @ places[:, :, None]).sum(0)[:, 0])
    return point


def sighting_of(view: View, person: int, joint_number: "JointNumber") -> "Sighting | None":
    """What `joint` needs to know of one joint of one person, or None if the model is not sure."""
    if not view.conf[person][joint_number] >= LEAST_CONF:
        return None
    return (view, view.k[person][joint_number], view.rays[person][joint_number],
            float(view.conf[person][joint_number] * view.score))


# Rough bodies: who is the kicker in each view -----------------------------------------------------

class PeopleInView:
    """Every person of one view in every allowed naming, side by side for the rough search.

    view     the View                   pixels       their joints, (choices, 17, 2)
    choices  [(person, swap), ...]      directions   their lines of sight, (choices, 17, 3)
    scores   the score of each, times ROUGH_SCORE_GAIN
    """

    def __init__(self, view: View, swaps: "list[Swap]") -> None:
        """swaps: the namings to try."""
        self.view = view
        self.choices = list(itertools.product(range(len(view.people)), swaps))
        self.pixels = np.array([view.k[person][order(*swap)] for person, swap in self.choices])
        self.directions = np.array([view.rays[person][order(*swap)]
                                    for person, swap in self.choices])
        self.scores = ROUGH_SCORE_GAIN * np.array([view.people[person]["score"]
                                                   for person, _ in self.choices])


def rough_bodies(views: "list[View]", swaps: "list[Swap]" = SWAPS) -> "list[Choice]":
    """Who is the same person in which views: the choices most views agree on, best first.

    swaps: the namings to try. Returns [{view number: (person number, swap)}, ...], at
    most ROUGH_BODIES_TRIED.
    """
    people_in_views = [PeopleInView(view, swaps) for view in views]
    best_agreement = {}
    for first, second in itertools.combinations(people_in_views, 2):
        for body in bodies_from_two_views(first, second):
            choice, agreement = views_that_agree(body, people_in_views)
            if len(choice) >= LEAST_VIEWS:
                key = tuple(sorted(choice.items()))
                best_agreement[key] = max(agreement, best_agreement.get(key, 0.0))
    best_first = sorted(best_agreement, key=lambda people: -best_agreement[people])
    return [dict(key) for key in best_first[:ROUGH_BODIES_TRIED]]


def bodies_from_two_views(first: PeopleInView, second: PeopleInView) -> "Iterator[Points3D]":
    """The bodies, 17 joints in metres, that a person of one view and one of another can make."""
    for (_, (arms_swapped, _)), directions in zip(first.choices, first.directions):
        # a mirrored body has the same support; which way round it is is settled later
        if arms_swapped:
            continue
        bodies = meet(first.view.pos, directions[None], second.view.pos, second.directions)
        yield from bodies[could_be_people(bodies, first.view)]


def could_be_people(bodies: "Points3D", view: View) -> "Mask":
    """Which of many rough bodies have limbs of human length, stand near the grass and are in
    front of the camera. bodies: (count, 17, 3), metres."""
    upper, lower = np.array([bone[:2] for bone in BONES]).T
    shortest, longest = np.array([bone[2:] for bone in BONES]).T
    lengths = np.linalg.norm(bodies[:, upper] - bodies[:, lower], axis=2)
    limbs_in_range = ((lengths > shortest) & (lengths < longest)).sum(1)
    depth = (bodies.mean(1) - view.pos) @ view.R[2]
    heights = bodies[:, FIRST_BODY_JOINT:, 2]
    lowest_allowed, highest_allowed = ROUGH_HEIGHTS
    return ((limbs_in_range >= LEAST_LIMBS_IN_RANGE) & (depth > LEAST_DEPTH)
            & (heights.min(1) > lowest_allowed) & (heights.max(1) < highest_allowed))


def views_that_agree(body: "Points3D", people_in_views: "list[PeopleInView]",
                     ) -> "tuple[Choice, float]":
    """The person in each view who fits a rough body best, for the views where one does.

    body: (17, 3), metres. Returns the choice and how much agreement there is in all.
    """
    choice, total = {}, 0.0
    middle = body.mean(0)
    for number, people in enumerate(people_in_views):
        people.view.scale(middle)
        pixel_misses = np.linalg.norm(people.pixels - people.view.px(body), axis=2)
        misses = pixel_misses[:, FIRST_BODY_JOINT:] / people.view.ppm
        agreement = np.maximum(0, 1 - (misses / LIMIT) ** 2).sum(1) + people.scores
        best = int(np.argmax(agreement))
        if (misses[best] < SAME_PERSON_LIMIT).sum() >= SAME_PERSON_JOINTS:
            choice[number] = people.choices[best]
            total += agreement[best]
    return choice, total


# All joints for one choice of people and sides ----------------------------------------------------

class SolvedBody:
    """The joints for one choice.

    choice  who is who: {view number: (person, swap)}   used   the sightings that count, per joint
    joints  17 points in metres or None                 value  how good it is, in joints agreeing
    """

    def __init__(self, choice: "Choice", joints: "Joints", used: "list[list[Sighting]]",
                 value: float) -> None:
        self.choice = choice
        self.joints = joints
        self.used = used
        self.value = value


def solve_joints(views: "list[View]", choice: "Choice") -> SolvedBody:
    """All 17 joints for one choice of people and sides. The views' `ppm` must have been set."""
    points_and_uses = [joint(sightings_of_joint(views, choice, joint_number))
                       for joint_number in range(JOINT_COUNT)]
    joints = [point for point, _ in points_and_uses]
    used = [agreeing for _, agreeing in points_and_uses]
    return SolvedBody(choice, joints, used, value_of_body(views, choice, joints, used))


def sightings_of_joint(views: "list[View]", choice: "Choice", joint_number: "JointNumber",
                       ) -> "list[Sighting]":
    """What each view of a choice says of one joint, the views that are not sure left out."""
    found = [sighting_of(views[number], person, order(*swap)[joint_number])
             for number, (person, swap) in choice.items()]
    return [sighting for sighting in found if sighting is not None]


def value_of_body(views: "list[View]", choice: "Choice", joints: "Joints",
                  used: "list[list[Sighting]]") -> float:
    """How good a body is: agreement between views, human limbs, sure people, sure sides."""
    value = 0.0
    for point, agreeing in zip(joints[FIRST_BODY_JOINT:], used[FIRST_BODY_JOINT:]):
        value += sum(1 - (miss_of_point(sighting, point) / LIMIT) ** 2 for sighting in agreeing)
    lengths = limb_lengths(joints)
    value -= count_wrong_lengths(lengths)
    value -= UNEVEN_COST * count_uneven_limbs(lengths)
    if shoulders_against_hips(joints):
        value -= TWIST_COST
    value += SCORE_GAIN * sum(people_scores(views, choice))
    value += SIDE_GAIN * abs(sum(sides(views, choice, joints).values()))
    return value


def people_scores(views: "list[View]", choice: "Choice") -> "list[float]":
    """How likely the person chosen in each view is the kicker, 0 to 1."""
    return [views[number].people[person]["score"] for number, (person, _) in choice.items()]


# Is this a human body? ----------------------------------------------------------------------------

def limb_lengths(joints: "Joints") -> "LimbLengths":
    """The lengths of the BONES whose two ends are known, in metres."""
    return {(upper, lower): np.linalg.norm(joints[upper] - joints[lower])
            for upper, lower, _, _ in BONES
            if joints[upper] is not None and joints[lower] is not None}


def count_wrong_lengths(lengths: "LimbLengths") -> int:
    """How many limbs are too short or too long for a person."""
    return sum(not shortest < lengths[upper, lower] < longest
               for upper, lower, shortest, longest in BONES if (upper, lower) in lengths)


def count_uneven_limbs(lengths: "LimbLengths") -> int:
    """How many limbs are not as long on the left as on the right."""
    return sum(uneven(lengths.get((upper, lower)), lengths.get((upper + 1, lower + 1)))
               for upper, lower in PAIRS.values())


def uneven(left: "Metres | None", right: "Metres | None") -> bool:
    """Whether two limbs differ by more than people's do. False if either is not known."""
    return bool(left and right and abs(left - right) > MOST_UNEVEN * max(left, right))


def shoulders_and_hips(joints: "Joints") -> "tuple[Point3D, Point3D] | None":
    """The vectors from right to left shoulder and from right to left hip, or None."""
    if any(joints[joint_number] is None for joint_number in TRUNK):
        return None
    return (joints[LEFT_SHOULDER] - joints[RIGHT_SHOULDER], joints[LEFT_HIP] - joints[RIGHT_HIP])


def shoulders_against_hips(joints: "Joints") -> bool:
    """Whether the shoulders face the other way than the hips: arms or legs have the wrong side."""
    lines = shoulders_and_hips(joints)
    if lines is None:
        return False
    shoulders, hips = lines
    return shoulders @ hips < 0


def twist(joints: "Joints") -> float | None:
    """1: the shoulders face the way the hips do; -1: the opposite way; None: not known."""
    lines = shoulders_and_hips(joints)
    if lines is None:
        return None
    shoulders, hips = lines
    both_lengths = np.linalg.norm(shoulders) * np.linalg.norm(hips)
    return float(shoulders @ hips / max(NOT_ZERO, both_lengths))


def faults(joints: "Joints") -> int:
    """How many things about this body no person does: limb lengths, left unlike right, folded
    knees and elbows, and shoulders against hips, which counts twice."""
    lengths = limb_lengths(joints)
    count = count_wrong_lengths(lengths) + count_uneven_limbs(lengths)
    count += count_folded_limbs(joints, lengths)
    turn = twist(joints)
    return int(count) + 2 * (turn is not None and turn < 0)


def count_folded_limbs(joints: "Joints", lengths: "LimbLengths") -> int:
    """How many knees and elbows are closed further than they can be."""
    tightest = np.cos(np.radians(SMALLEST_BEND))
    count = 0
    for upper, middle, lower in LIMBS.values():
        if (upper, middle) in lengths and (middle, lower) in lengths:
            to_upper, to_lower = joints[upper] - joints[middle], joints[lower] - joints[middle]
            both_lengths = lengths[upper, middle] * lengths[middle, lower]
            count += to_upper @ to_lower / max(NOT_ZERO, both_lengths) > tightest
    return count


def doubled(joints: "Joints") -> "dict[JointNumber, str]":
    """Elbows, wrists, knees and ankles that lie on another limb, with the name of that limb.

    The pose model often draws one leg twice. If a joint lies on more limbs, the last is named.
    """
    lies_on = {}
    for limb, (_, *ends) in LIMBS.items():
        others = [other for other in LIMBS if other != limb]
        for joint_number, other in itertools.product(ends, others):
            if is_on_limb(joints[joint_number], [joints[number] for number in LIMBS[other]]):
                lies_on[joint_number] = other
    return lies_on


def is_on_limb(point: "Point3D | None", limb: "Joints") -> bool:
    """Whether a point lies within LIMBS_TOUCH of a limb. limb: its three joints. All in metres."""
    if point is None:
        return False
    for start, end in itertools.pairwise(limb):
        if start is None or end is None:
            continue
        along = end - start
        part = np.clip((point - start) @ along / max(NOT_ZERO, along @ along), 0, 1)
        if np.linalg.norm(point - start - part * along) < LIMBS_TOUCH:
            return True
    return False


# Signs that left is left --------------------------------------------------------------------------

def sides(views: "list[View]", choice: "Choice", joints: "Joints") -> dict[str, float]:
    """What speaks for left being left, each from -1 (it is right) to 1.

    names   the names the model gave
    face    the nose is in front of the ears, and left is up x forward
    knees   they bend forward
    The last two do not use the model's names, and are missing where they cannot be told.
    """
    signs = {"names": sign_of_names(views, choice)}
    if any(joints[joint_number] is None for joint_number in TRUNK):
        return signs
    up = (joints[LEFT_SHOULDER] + joints[RIGHT_SHOULDER]
          - joints[LEFT_HIP] - joints[RIGHT_HIP])
    face, knees = sign_of_face(joints, up), sign_of_knees(joints, up)
    if face is not None:
        signs["face"] = face
    if knees is not None:
        signs["knees"] = knees
    return signs


def sign_of_names(views: "list[View]", choice: "Choice") -> float:
    """1 if every view keeps the model's names, -1 if every view swaps arms and legs."""
    total = sum(people_scores(views, choice))
    kept = sum(views[number].people[person]["score"] * (1 - sum(swap))
               for number, (person, swap) in choice.items())
    return kept / total


def sign_of_face(joints: "Joints", up: "Point3D") -> float | None:
    """Whether the shoulders fit the way the nose points. up: from hips to shoulders."""
    ears = [joints[ear] for ear in (LEFT_EAR, RIGHT_EAR) if joints[ear] is not None]
    if joints[NOSE] is None or not ears:
        return None
    forward = joints[NOSE] - np.mean(ears, 0)
    nearest, furthest = EAR_TO_NOSE
    if not nearest < np.linalg.norm(forward) < furthest:
        return None
    return left_is_left(up, forward, joints[LEFT_SHOULDER] - joints[RIGHT_SHOULDER])


def sign_of_knees(joints: "Joints", up: "Point3D") -> float | None:
    """Whether the hips fit the way the knees bend. up: from hips to shoulders."""
    signs = []
    for hip, knee, ankle in (LIMBS["left leg"], LIMBS["right leg"]):
        if joints[knee] is None or joints[ankle] is None:
            continue
        leg, thigh = joints[ankle] - joints[hip], joints[knee] - joints[hip]
        part_along_leg = thigh @ leg / max(NOT_ZERO, leg @ leg)
        bend = thigh - part_along_leg * leg
        # a straight leg says little
        clearness = min(1.0, float(np.linalg.norm(bend)) / CLEARLY_BENT)
        signs.append(left_is_left(up, bend, joints[LEFT_HIP] - joints[RIGHT_HIP]) * clearness)
    return float(np.mean(signs)) if signs else None


def left_is_left(up: "Point3D", forward: "Point3D", right_to_left: "Point3D") -> float:
    """1 if left is where it must be for this up and forward, -1 if it is on the other side."""
    left = np.cross(up, forward)
    both_lengths = np.linalg.norm(left) * np.linalg.norm(right_to_left)
    return float(left @ right_to_left / max(NOT_ZERO, both_lengths))


# Which side is left in each view ------------------------------------------------------------------

class LimbGroupNamings:
    """Arms or legs worked out for every way to swap them over the views.

    miss    {way: its miss}             points  {way: {joint number: point or None}}
    """

    def __init__(self) -> None:
        self.miss = {}
        self.points = {}


def settle_sides(views: "list[View]", choice: "Choice") -> "tuple[Choice, SidesReport]":
    """Left and right in every view, for one choice of people.

    The miss of a naming, over the 12 body joints and the views, is (miss / LIMIT) squared, at most
    1, times the model's confidence. Arms and legs do not share a joint, so the 2^n ways for the
    arms and the 2^n for the legs are worked out apart and every pair of them is compared.
    Returns the same choice with the best sides, and what we know about how sure that is.
    """
    ways = list(itertools.product((0, 1), repeat=len(choice)))
    arms = try_all_ways(views, choice, LEFT_ARM_JOINTS, ways)
    legs = try_all_ways(views, choice, LEFT_LEG_JOINTS, ways)
    lowest_miss, (miss, arm_way, leg_way) = most_human_near_tie(arms, legs, ways)
    shots = [views[number].shot for number in choice]
    joints = body_of_ways(arms, legs, arm_way, leg_way)
    turn = twist(joints)
    about = dict(tried=len(ways) ** 2, miss=round(miss, 2), lowest_miss=round(lowest_miss, 2),
                 faults=faults(joints),
                 shoulders_with_hips=None if turn is None else round(turn, 2),
                 arms=how_sure(arms, arm_way, ways, shots),
                 legs=how_sure(legs, leg_way, ways, shots))
    settled = {number: (person, (int(arms_swapped), int(legs_swapped)))
               for (number, (person, _)), arms_swapped, legs_swapped
               in zip(choice.items(), arm_way, leg_way)}
    return settled, about


def opposite_way(way: "Way") -> "Way":
    """The way that swaps exactly the views this one does not."""
    return tuple(1 - swapped for swapped in way)


def try_all_ways(views: "list[View]", choice: "Choice", left_joints: "tuple[JointNumber, ...]",
                 ways: "list[Way]") -> LimbGroupNamings:
    """Work out both arms, or both legs, for every way to swap them.

    left_joints: the three joints of the left one. The left joints of one way are the right joints
    of the opposite way, so only left joints have to be worked out.
    """
    left = {(way, joint_number): point_and_miss(views, choice, joint_number, way)
            for way in ways for joint_number in left_joints}
    namings = LimbGroupNamings()
    for way in ways:
        other = opposite_way(way)
        namings.miss[way] = sum(left[way, joint_number][1] + left[other, joint_number][1]
                                for joint_number in left_joints)
        left_points = {number: left[way, number][0] for number in left_joints}
        right_points = {number + 1: left[other, number][0] for number in left_joints}
        namings.points[way] = {**left_points, **right_points}
    return namings


def point_and_miss(views: "list[View]", choice: "Choice", left_joint: "JointNumber", way: "Way",
                   ) -> "tuple[Point3D | None, float]":
    """One left joint when each view is swapped as `way` says, and the miss that leaves.

    A view more than LIMIT off counts as one LIMIT off, and so does every view if there is no point.
    """
    sightings = []
    for (number, (person, _)), swapped in zip(choice.items(), way):
        joint_number = left_joint + swapped
        sighting = sighting_of(views[number], person, joint_number)
        if sighting is not None:
            confidence = float(views[number].conf[person][joint_number])
            sightings.append((*sighting, confidence))
    point, _ = joint(sightings)
    if point is None:
        return None, sum(confidence for *_, confidence in sightings)
    return point, sum(sighting[-1] * min(1.0, (miss_of_point(sighting, point) / LIMIT) ** 2)
                      for sighting in sightings)


def body_of_ways(arms: LimbGroupNamings, legs: LimbGroupNamings, arm_way: "Way", leg_way: "Way",
                 ) -> "Joints":
    """The 17 joints for one way of the arms and one of the legs; the face is left empty."""
    points = {**arms.points[arm_way], **legs.points[leg_way]}
    return [points.get(joint_number) for joint_number in range(JOINT_COUNT)]


def most_human_near_tie(arms: LimbGroupNamings, legs: LimbGroupNamings, ways: "list[Way]",
                        ) -> "tuple[float, tuple[float, Way, Way]]":
    """The lowest miss of all, and the pick: (miss, way of the arms, way of the legs).

    Of the pairs within NEAR_TIE of the lowest, the pick has the fewest faults, then the smallest
    miss, then the fewest swaps.
    """
    # a mirrored body misses by as much, so the first view's arms stay as named: see `solve`
    pairs = [(arms.miss[arm_way] + legs.miss[leg_way], arm_way, leg_way)
             for arm_way, leg_way in itertools.product(ways, ways) if arm_way[0] == 0]
    lowest_miss = min(pairs)[0]

    def least_human(pair: "tuple[float, Way, Way]") -> "tuple[int, float, int]":
        """What the pick has least of."""
        miss, arm_way, leg_way = pair
        fault_count = faults(body_of_ways(arms, legs, arm_way, leg_way))
        return fault_count, round(miss, 6), sum(arm_way) + sum(leg_way)

    near_ties = [pair for pair in pairs if pair[0] <= lowest_miss + NEAR_TIE]
    return lowest_miss, min(near_ties, key=least_human)


def how_sure(namings: LimbGroupNamings, chosen: "Way", ways: "list[Way]",
             shots: "list[ShotNumber]") -> "SidesReport":
    """How sure the sides of the arms, or of the legs, are.

    chosen: the way that was picked. shots: the shot of each view, in the order of a way. Returns
    margin     how much more the runner-up misses, or None if there is only one way
    small      whether any other way is a near tie; near_ties: how many are
    unsure     names of the joints that a near tie would move by more than LIMBS_TOUCH
    runner_up  the shots the runner-up names differently
    by_view    for each shot, how much more is missed when it alone is turned round
    """
    # the opposite of a way is the same body mirrored, so half the ways are enough
    others = sorted((namings.miss[way] - namings.miss[chosen], way)
                    for way in ways if way[0] == chosen[0] and way != chosen)
    near_ties = [way for margin, way in others if margin < NEAR_TIE]
    margin, runner_up = others[0] if others else (None, chosen)
    return dict(margin=round(margin, 2) if others else None, small=bool(near_ties),
                near_ties=len(near_ties),
                unsure=[NAMES[number] for number in joints_moved(namings, chosen, near_ties)],
                runner_up=[shot for shot, other, mine in zip(shots, runner_up, chosen)
                           if other != mine],
                by_view=cost_of_turning_each_view(namings, chosen, shots))


def joints_moved(namings: LimbGroupNamings, chosen: "Way", near_ties: "list[Way]",
                 ) -> "list[JointNumber]":
    """The joints that any of the near ties puts more than LIMBS_TOUCH from where the chosen way
    does."""
    moved = set()
    for way in near_ties:
        distances = distances_to_way(namings, chosen, way)
        moved.update(number for number, distance in distances.items() if distance > LIMBS_TOUCH)
    return sorted(moved)


def distances_to_way(namings: LimbGroupNamings, chosen: "Way", way: "Way",
                     ) -> "dict[JointNumber, Metres]":
    """How far each joint goes from one way to another, or to its mirror image if that is nearer."""
    here = namings.points[chosen]
    as_it_is = distances_between(here, namings.points[way])
    mirrored = distances_between(here, namings.points[opposite_way(way)])
    return min(as_it_is, mirrored, key=total_distance_capped)


def distances_between(here: "dict[JointNumber, Point3D | None]",
                      there: "dict[JointNumber, Point3D | None]") -> "dict[JointNumber, Metres]":
    """How far each joint is moved: infinitely if only one has it, left out if neither has."""
    distances = {}
    for number, point in here.items():
        other = there[number]
        if point is None and other is None:
            continue
        one_is_missing = point is None or other is None
        distances[number] = (float("inf") if one_is_missing
                             else float(np.linalg.norm(other - point)))
    return distances


def total_distance_capped(distances: "dict[JointNumber, Metres]") -> "Metres":
    """All distances together, none counted for more than a metre."""
    return sum(min(distance, 1.0) for distance in distances.values())


def cost_of_turning_each_view(namings: LimbGroupNamings, chosen: "Way", shots: "list[ShotNumber]",
                              ) -> dict[str, float]:
    """For each shot, how much more is missed when only that view is turned round."""
    costs = {}
    for place, shot in enumerate(shots):
        turned = (*chosen[:place], 1 - chosen[place], *chosen[place + 1:])
        costs[str(shot)] = round(namings.miss[turned] - namings.miss[chosen], 2)
    return costs


# Toes ---------------------------------------------------------------------------------------------

def toe(sightings: "list[Sighting]", ankle: "Point3D | None",
        ) -> "tuple[Point3D | None, list[Sighting], str | None]":
    """The tip of a boot from the views that see it.

    sightings: as for `joint`. ankle: metres. Returns the point or None, the sightings that count
    for it, and why there is no point.
    """
    if ankle is None:
        return None, [], "no ankle"
    if len(sightings) < LEAST_VIEWS:
        plural = "" if len(sightings) == 1 else "s"
        return None, [], "seen in %d view%s" % (len(sightings), plural)

    def could_be_toe(points: "Points3D") -> "Mask":
        """Which points are a foot away from the ankle and not under the grass."""
        distances = np.linalg.norm(points - ankle, axis=1)
        nearest, furthest = ANKLE_TO_TOE
        return (distances >= nearest) & (distances <= furthest) & (points[:, 2] >= LOWEST_TOE)

    point, agreeing = joint(sightings, could_be_toe)
    if point is None:
        return None, [], "no point a foot away that two views agree on"
    # the point was moved after `could_be_toe` allowed it
    why_not = fits(point, ankle)
    return (None, [], why_not) if why_not else (point, agreeing, None)


def fits(point: "Point3D", ankle: "Point3D") -> str | None:
    """None if this can be the toe of that ankle, else why not. Both in metres."""
    distance = float(np.linalg.norm(point - ankle))
    nearest, furthest = ANKLE_TO_TOE
    if not nearest <= distance <= furthest:
        return "%.2f m from the ankle" % distance
    if point[2] < LOWEST_TOE:
        return "%.2f m below the grass" % -point[2]
    return None


def direction(ankle: "Point3D", point: "Point3D") -> "dict[str, float | list[float]]":
    """Which way a foot points, from ankle to toe (metres).

    Returns vector (unit vector), heading_deg (0 along x, 90 along y) and up_deg (above level).
    """
    x, y, z = (point - ankle) / np.linalg.norm(point - ankle)
    return dict(vector=rounded_numbers((x, y, z), 3),
                heading_deg=round(float(np.degrees(np.arctan2(y, x))), 1),
                up_deg=round(float(np.degrees(np.arcsin(np.clip(z, -1, 1)))), 1))


def toes(views: "list[View]", choice: "Choice", joints: "Joints",
         used: "list[list[ShotNumber]]") -> "dict[str, Any]":
    """The two toes for the finished body, as the event tells them.

    used: for each joint, the shots that count for it. Returns left_toe and right_toe (metres or
    None), toes (what is known about each) and foot_direction.
    """
    points, about, directions = {}, {}, {}
    ankles = (LEFT_ANKLE, RIGHT_ANKLE)
    for side, name, ankle in zip(("left", "right"), TOE_NAMES, ankles):
        sightings = sightings_of_toe(views, choice, ankle, used[ankle])
        point, agreeing, why = toe(sightings, joints[ankle])
        points[name] = None if point is None else rounded_numbers(point, 3)
        about[side] = about_toe(point, agreeing, why, len(sightings), joints[ankle])
        directions[side] = None if point is None else direction(joints[ankle], point)
    return dict(**points, toes=about, foot_direction=directions)


def sightings_of_toe(views: "list[View]", choice: "Choice", ankle: "JointNumber",
                     ankle_shots: "list[ShotNumber]") -> "list[Sighting]":
    """What the views say of the toe that hangs on an ankle.

    A view counts for a toe only if it counted for that ankle. ankle_shots: the shots that did.
    """
    sightings = []
    for number, (person, swap) in choice.items():
        view, seen = views[number], views[number].people[person]
        side = order(*swap)[ankle] - LEFT_ANKLE
        if seen.get("toes") is None or view.shot not in ankle_shots:
            continue
        if np.isnan(seen["toes"][side][0]):
            continue
        pixel = np.asarray(seen["toes"][side], float)
        weight = float(seen["toe_conf"][side] * view.score)
        sightings.append((view, pixel, view.ray(pixel), weight))
    return sightings


def about_toe(point: "Point3D | None", agreeing: "list[Sighting]", why: str | None, seen_in: int,
              ankle: "Point3D | None") -> "dict[str, Any]":
    """What the event says about one toe. seen_in: how many views saw it at all."""
    misses = [miss_of_point(sighting, point) for sighting in agreeing]
    distance = None if point is None else round(float(np.linalg.norm(point - ankle)), 3)
    return dict(shots=[sighting[0].shot for sighting in agreeing], seen_in=seen_in,
                spread_cm=spread_in_cm(misses), from_ankle_m=distance, why=why)


def seen_toe(person: "PersonSeen", side: int) -> list[float] | None:
    """Where the model saw a toe of a person, in pixels, or None. side: 0 left, 1 right."""
    pixels = person.get("toes")
    if pixels is None or np.isnan(pixels[side][0]):
        return None
    return rounded_numbers(pixels[side], 1)


# Joints that cannot be his ------------------------------------------------------------------------

def joints_present(joints: "JointArray") -> "Mask":
    """Which joints there are: a missing one is not-a-number."""
    return ~np.isnan(joints[:, 0])


def middle_of_body(joints: "JointArray") -> "Point3D":
    """The middle of the hips, or of all joints where a hip is missing. One must be there."""
    # KNOWN ISSUE (2026-12-28): one hip placed wrongly moves this middle itself. Then nearly every
    # joint is "too far" from it and the step refuses a body that is good but for that hip.
    there = joints_present(joints)
    hips = [LEFT_HIP, RIGHT_HIP]
    return joints[hips].mean(0) if there[hips].all() else np.median(joints[there], 0)


def far_off(joints: "JointArray") -> "Mask":
    """Which joints are too far from the middle of the body to belong to it."""
    there = joints_present(joints)
    if not there.any():
        return there
    middle = middle_of_body(joints)
    distances = np.linalg.norm(np.where(there[:, None], joints, middle) - middle, axis=1)
    return there & (distances > REACH)


def own(joints: "JointArray") -> "Mask":
    """Which joints may say where he is in a picture (a box or a crop).

    A joint that only two views from nearly one place see can land 50 m away, and one such joint
    makes his box as wide as the picture. The body itself is left as it is. No joint may, if some
    are too far off and fewer than LEAST_OWN are left.
    """
    far = far_off(joints)
    mine = joints_present(joints) & ~far
    too_few_left = far.any() and mine.sum() < LEAST_OWN
    return np.zeros_like(mine) if too_few_left else mine


def left_out(body: "BodyEvent | None") -> "dict[str, int | list[str]]":
    """For the event of a step that starts from this body: how many joints it did not look at,
    and which."""
    numbers = []
    if body and body.get("joints"):
        missing = [np.nan] * 3
        joints = np.array([missing if point is None else point for point in body["joints"]], float)
        numbers = np.flatnonzero(far_off(joints))
    return dict(joints_left_out=len(numbers),
                joints_left_out_names=[NAMES[number] for number in numbers])


def nobody_left(joints: "JointArray") -> str | None:
    """Why a step refuses to start from this body, or None."""
    if own(joints).any():
        return None
    far_count = far_off(joints).sum()
    return ("only %d joints of the 3D body at contact are within %.1f m of its middle, "
            "%d are too far off: at least %d are needed to find him in the pictures"
            % (joints_present(joints).sum() - far_count, REACH, far_count, LEAST_OWN))


# The whole of step 6 ------------------------------------------------------------------------------

def solve(given: "list[GivenView]", naming: str = "search") -> "BodyEvent":
    """One 3D body from several pictures. Never raises for want of data: it refuses.

    naming: "search" (every combination, see `settle_sides`), "old" (whatever the rough search
    used) or "given" (the model's own names, never swapped).
    """
    with_people = [view for view in given if view["people"]]
    if len(with_people) < LEAST_VIEWS:
        count = "no view" if not with_people else "only 1 view"
        return refuse("%s with a camera gave joints; at least 2 are needed" % count,
                      unused_views(given, "the only view"))
    views = [View(view) for view in with_people]
    choices = rough_bodies(views, SWAPS[:1] if naming == "given" else SWAPS)
    if not choices:
        return refuse("the views do not agree on one body",
                      unused_views(given, "does not agree with another view"))
    solved = [solve_where_he_stands(views, choice) for choice in choices]
    if naming == "search":
        body, about = search_sides(views, solved)
    else:
        body, about = max(solved, key=value_of_solved), {}
    joints, used = solve_at_true_distance(views, body)
    shots = [shots_of_sightings(agreeing) for agreeing in used]
    answer = Answer(views, body.choice, joints, shots, dict(method=naming, **about))
    if naming != "given" and sum(answer.signs.values()) < 0:
        answer = mirrored(answer)
    return report(given, answer)


def shots_of_sightings(sightings: "list[Sighting]") -> "list[ShotNumber]":
    """The shot of each sighting, in their order."""
    return [view.shot for view, *_ in sightings]


def value_of_solved(body: SolvedBody) -> float:
    """How good a body is, to pick the best by."""
    return body.value


def solve_where_he_stands(views: "list[View]", choice: "Choice") -> SolvedBody:
    """The joints for a choice, with distances from where the views themselves put him."""
    spots = [views[number].spot[person] for number, (person, _) in choice.items()]
    spots = [spot for spot in spots if spot is not None]
    scale_views(views, choice, np.median(spots, 0) if spots else np.zeros(3))
    return solve_joints(views, choice)


def scale_views(views: "list[View]", choice: "Choice", point: "Point3D") -> None:
    """Set the pixels per metre at a point (metres) in the views of a choice."""
    for number in choice:
        views[number].scale(point)


def middle_of_joints(joints: "Joints") -> "Point3D | None":
    """The mean of the joints there are, or None if there are none."""
    points = [point for point in joints if point is not None]
    return np.mean(points, 0) if points else None


def search_sides(views: "list[View]", solved: "list[SolvedBody]",
                 ) -> "tuple[SolvedBody, SidesReport]":
    """Settle the sides for the best few choices of people, and take the best body that gives."""
    bodies, abouts = [], []
    for body in best_for_each_choice_of_people(solved)[:PEOPLE_TRIED]:
        middle = middle_of_joints(body.joints)
        scale_views(views, body.choice, np.zeros(3) if middle is None else middle)
        choice, about = settle_sides(views, body.choice)
        bodies.append(solve_joints(views, choice))
        abouts.append(about)
    best = max(bodies, key=value_of_solved)
    return best, abouts[bodies.index(best)]


def best_for_each_choice_of_people(solved: "list[SolvedBody]") -> "list[SolvedBody]":
    """The best body for each choice of people, whatever their sides, best first."""
    best = {}
    for body in sorted(solved, key=lambda body: -body.value):
        people = tuple((number, person) for number, (person, _) in sorted(body.choice.items()))
        best.setdefault(people, body)
    return list(best.values())


def solve_at_true_distance(views: "list[View]", body: SolvedBody,
                           ) -> "tuple[Joints, list[list[Sighting]]]":
    """The joints once more, now that the distance to him is known from the body itself."""
    middle = middle_of_joints(body.joints)
    if middle is None:
        return body.joints, body.used
    scale_views(views, body.choice, middle)
    again = solve_joints(views, body.choice)
    return again.joints, again.used


class Answer:
    """The finished body with everything the report is made from.

    views   the views with people       shots  for each joint, the shots that count for it
    choice  who is who in them          about  what is known of how the sides were settled
    joints  17 points or None           signs  what speaks for left being left: see `sides`
    """

    def __init__(self, views: "list[View]", choice: "Choice", joints: "Joints",
                 shots: "list[list[ShotNumber]]", about: "SidesReport",
                 signs: dict[str, float] | None = None) -> None:
        """signs: worked out here if not given."""
        self.views = views
        self.choice = choice
        self.joints = joints
        self.shots = shots
        self.about = about
        self.signs = sides(views, choice, joints) if signs is None else signs


def mirrored(answer: Answer) -> Answer:
    """The same body with left and right names changing places everywhere."""
    other_side = order(1, 1)
    choice = {number: (person, (1 - arms, 1 - legs))
              for number, (person, (arms, legs)) in answer.choice.items()}
    about = dict(answer.about)
    # what was said about left joints is now about right ones
    for part in limb_groups_searched(about):
        unsure = [NAMES[other_side[NAMES.index(name)]] for name in about[part]["unsure"]]
        about[part] = dict(about[part], unsure=unsure)
    return Answer(answer.views, choice, [answer.joints[number] for number in other_side],
                  [answer.shots[number] for number in other_side], about,
                  {name: -sign for name, sign in answer.signs.items()})


def limb_groups_searched(about: "SidesReport") -> list[str]:
    """"arms" and "legs" if every naming was tried, else nothing."""
    return [part for part in ("arms", "legs") if part in about]


def unused_views(given: "list[GivenView]", why_with_people: str) -> "list[ViewRow]":
    """The rows of the event when no view is used. why_with_people: for views that show anyone."""
    return [{"shot": view["shot"], "used": False,
             "why": why_with_people if view["people"] else "nobody found"} for view in given]


def refuse(why: str, views: "list[ViewRow]", **more: "Any") -> "BodyEvent":
    """The event when there is no body. more: any further keys for the event."""
    return dict(verdict="refused", why=[why], joints=None, left_toe=None, right_toe=None,
                names=NAMES, doubtful=[], n_views=0, views=views, checks={}, **more)


# The report ---------------------------------------------------------------------------------------

def report(given: "list[GivenView]", answer: Answer) -> "BodyEvent":
    """The event: the body, what each view and each joint say of it, the checks and the verdict."""
    joints, about = answer.joints, answer.about
    pixel_misses = pixel_misses_in_views(answer)
    table = table_of_views(given, answer, pixel_misses)
    view_count = sum(row["used"] for row in table)
    limbs, odd_limbs = compare_left_and_right(joints)
    height = standing_height(joints, limbs)
    weak = joints_with_little_agreement(answer)
    unsure = [name for part in limb_groups_searched(about) for name in about[part]["unsure"]]
    on_another = doubled(joints)
    doubtful = doubtful_joints(weak + unsure, on_another, odd_limbs)
    checks = {**check_pictures(table, view_count, joints),
              **check_build(height, limbs, odd_limbs),
              **check_sides(answer.signs, weak, unsure, about),
              **check_limbs_apart(on_another),
              **check_place(answer)}
    refused = is_impossible(joints, view_count, height, checks)
    failed = [name for name, check in checks.items() if check["ok"] is False]
    about["may_be_mirrored"] = "left is left" in failed
    return dict(**describe_toes(answer, doubtful, refused),
                verdict="refused" if refused else "rough" if failed else "good",
                why=reasons_against(checks, failed), names=NAMES,
                joints=None if refused else [rounded_point(point) for point in joints],
                doubtful=[NAMES[number] for number in doubtful],
                joint_views=[len(shots) for shots in answer.shots], joint_shots=answer.shots,
                spread_cm=spreads_of_joints(answer, pixel_misses), naming=about, n_views=view_count,
                views=table, checks=checks, reference_shot=reference_shot(table))


def rounded_numbers(numbers: "Numbers", digits: int) -> list[float]:
    """Plain rounded numbers, for JSON."""
    return [round(float(number), digits) for number in numbers]


def rounded_point(point: "Point3D | None") -> list[float] | None:
    """A point for the event, to the millimetre, or None."""
    return None if point is None else rounded_numbers(point, 3)


def spread_in_cm(misses: "list[Metres]") -> float | None:
    """The root of the mean square of misses (metres), in centimetres, or None without any."""
    return round(100 * float(np.sqrt(np.mean(np.square(misses)))), 1) if misses else None


def body_joints_found(joints: "Joints") -> "list[JointNumber]":
    """The joints there are, without the face."""
    return [number for number in range(FIRST_BODY_JOINT, JOINT_COUNT)
            if joints[number] is not None]


# The report: views and joints

def pixel_misses_in_views(answer: Answer) -> "dict[ViewNumber, dict[JointNumber, float]]":
    """For each view, how many pixels each joint is from where the model saw it.

    Joints the body does not have, or the model is not sure of, are left out.
    """
    misses = {}
    for number, (person, swap) in answer.choice.items():
        view, names = answer.views[number], order(*swap)
        misses[number] = {
            joint_number: float(np.linalg.norm(view.px(point)
                                               - view.k[person][names[joint_number]]))
            for joint_number, point in enumerate(answer.joints)
            if point is not None and view.conf[person][names[joint_number]] >= LEAST_CONF}
    return misses


def table_of_views(given: "list[GivenView]", answer: Answer,
                   pixel_misses: "dict[ViewNumber, dict[JointNumber, float]]",
                   ) -> "list[ViewRow]":
    """One row for each view that was given, used or not."""
    rows = {}
    for number in answer.choice:
        rows[answer.views[number].shot] = row_of_view(answer, number, pixel_misses[number])
    not_used = unused_views(given, "shows no person that agrees with the other views")
    return [rows.get(row["shot"]) or row for row in not_used]


def row_of_view(answer: Answer, number: "ViewNumber",
                pixel_misses: "dict[JointNumber, float]") -> "ViewRow":
    """What the event says of a view that shows him. pixel_misses: of its joints."""
    view, (person, swap) = answer.views[number], answer.choice[number]
    seen, names = view.people[person], order(*swap)
    body_misses = {joint_number: miss for joint_number, miss in pixel_misses.items()
                   if joint_number >= FIRST_BODY_JOINT}
    joints_used = sum(view.shot in answer.shots[joint_number] for joint_number in body_misses)
    used = joints_used >= LEAST_JOINTS_IN_VIEW
    return dict(shot=view.shot, used=used, joints_used=joints_used,
                **middle_miss(list(body_misses.values()), view.ppm),
                turn=seen["turn"], person=person,
                swapped=[part for part, is_swapped in zip(("arms", "legs"), swap) if is_swapped],
                naming=SWAP_NAMES[tuple(swap)],
                why=None if used else "disagrees with the other views",
                **{toe_name: seen_toe(seen, names[ankle] - LEFT_ANKLE)
                   for toe_name, ankle in zip(TOE_NAMES, (LEFT_ANKLE, RIGHT_ANKLE))},
                xy=[rounded_numbers(pixel, 1) for pixel in view.k[person][names]])


def middle_miss(pixel_misses: list[float], pixels_per_metre: float,
                ) -> dict[str, float | None]:
    """The median miss of a view in pixels, in % of his height in this picture, and in cm.

    His height is that of a man of USUAL_HEIGHT at his distance: his own extent in the picture
    changes with the pose.
    """
    if not pixel_misses:
        return dict(miss_px=None, miss_pct=None, miss_cm=None)
    pixels = float(np.median(pixel_misses))
    return dict(miss_px=round(pixels, 1),
                miss_pct=round(100 * pixels / (USUAL_HEIGHT * pixels_per_metre), 1),
                miss_cm=round(100 * pixels / pixels_per_metre, 1))


def spreads_of_joints(answer: Answer, pixel_misses: "dict[ViewNumber, dict[JointNumber, float]]",
                      ) -> list[float | None]:
    """For each joint, how far apart the views that count for it are, in cm."""
    misses = [[] for _ in range(JOINT_COUNT)]
    for number, misses_in_view in pixel_misses.items():
        view = answer.views[number]
        for joint_number, pixels in misses_in_view.items():
            if view.shot in answer.shots[joint_number]:
                misses[joint_number].append(pixels / view.ppm)
    return [spread_in_cm(misses_of_joint) for misses_of_joint in misses]


def reference_shot(table: "list[ViewRow]") -> "ShotNumber | None":
    """The shot in which most joints agree with the body, or None if no view is used."""
    used = [row for row in table if row["used"]]
    return max(used, key=lambda row: row["joints_used"])["shot"] if used else None


def describe_toes(answer: Answer, doubtful: "list[JointNumber]", refused: bool,
                  ) -> "dict[str, Any]":
    """The toes for the event; without a body there are none."""
    if refused:
        return dict.fromkeys(TOE_NAMES)
    described = toes(answer.views, answer.choice, answer.joints, answer.shots)
    # a toe is no surer than its ankle
    described["toes"]["left"]["doubtful"] = LEFT_ANKLE in doubtful
    described["toes"]["right"]["doubtful"] = RIGHT_ANKLE in doubtful
    return described


# The report: what is doubtful

def compare_left_and_right(joints: "Joints",
                           ) -> "tuple[dict[str, list[Metres | None]], list[str]]":
    """The length of each limb, [left, right] to the millimetre, and the names of uneven limbs."""
    limbs, odd_limbs = {}, []
    for name, (upper, lower) in PAIRS.items():
        left = distance_of_joints(joints[upper], joints[lower])
        right = distance_of_joints(joints[upper + 1], joints[lower + 1])
        limbs[name] = [None if length is None else round(length, 3) for length in (left, right)]
        if uneven(left, right):
            odd_limbs.append(name)
    return limbs, odd_limbs


def distance_of_joints(point: "Point3D | None", other: "Point3D | None") -> "Metres | None":
    """How far apart two joints are, or None if either is missing."""
    if point is None or other is None:
        return None
    return float(np.linalg.norm(point - other))


def joints_with_little_agreement(answer: Answer) -> list[str]:
    """Names of the body joints that too few of the views that see them agree on."""
    weak = []
    for joint_number in body_joints_found(answer.joints):
        seen_in = sum(answer.views[number].conf[person][order(*swap)[joint_number]] >= LEAST_CONF
                      for number, (person, swap) in answer.choice.items())
        if len(answer.shots[joint_number]) < max(GOOD_VIEWS, GOOD_SHARE * seen_in):
            weak.append(NAMES[joint_number])
    return weak


def doubtful_joints(doubtful_names: list[str], on_another: "dict[JointNumber, str]",
                    odd_limbs: list[str]) -> "list[JointNumber]":
    """Every joint not to be relied on, in order.

    doubtful_names: joints with little agreement or an unsure side. on_another: see `doubled`.
    odd_limbs: see `compare_left_and_right`.
    """
    doubtful = {NAMES.index(name) for name in doubtful_names}
    for _, *ends in LIMBS.values():
        if any(number in on_another for number in ends):
            doubtful.update(ends)
    for name in odd_limbs:
        _, left_end = PAIRS[name]
        doubtful.update((left_end, left_end + 1))
    # past a doubtful elbow or knee nothing is sure
    elbows_and_knees = {LEFT_ELBOW, RIGHT_ELBOW, LEFT_KNEE, RIGHT_KNEE}
    doubtful.update({number + 2 for number in doubtful & elbows_and_knees})
    return sorted(doubtful)


def standing_height(joints: "Joints", limbs: "dict[str, list[Metres | None]]") -> "Metres | None":
    """How tall he would be standing up straight, from the lengths of his limbs, or None.

    limbs: [left, right] lengths as `compare_left_and_right` gives them.
    """
    shin, thigh = mean_length(limbs["shin"]), mean_length(limbs["thigh"])
    if shin is None or thigh is None:
        return None
    if any(joints[joint_number] is None for joint_number in TRUNK):
        return None
    trunk = (joints[LEFT_SHOULDER] + joints[RIGHT_SHOULDER]
             - joints[LEFT_HIP] - joints[RIGHT_HIP]) / 2
    return ANKLE_HEIGHT + (shin + thigh) + float(np.linalg.norm(trunk)) + SHOULDERS_TO_TOP


def mean_length(left_and_right: "list[Metres | None]") -> "Metres | None":
    """The mean of the lengths that are known, or None."""
    known = [length for length in left_and_right if length]
    return float(np.mean(known)) if known else None


# The report: checks. Each function returns {name of the check: its result}

def check_result(ok: bool | None, value: "Any", limit: str) -> "Check":
    """One check: whether it is met (None if that cannot be told), what was found, what should be.

    value: whatever JSON the check shows.
    """
    return dict(ok=None if ok is None else bool(ok), value=value, limit=limit)


def check_pictures(table: "list[ViewRow]", view_count: int, joints: "Joints") -> "Checks":
    """Enough views, enough joints, and a body that lies on the pictures."""
    joint_count = len(body_joints_found(joints))
    percents = [row["miss_pct"] for row in table if row["used"]]
    most_in_middle, most_in_worst = GOOD_MISS_PERCENT
    small_misses = (bool(percents) and np.median(percents) <= most_in_middle
                    and max(percents) <= most_in_worst)
    return {
        "views": check_result(view_count >= GOOD_VIEWS, view_count, "3 or more"),
        "body joints found": check_result(joint_count >= GOOD_JOINTS, joint_count,
                                          "11 or more of 12"),
        "miss against the pictures, % of his height": check_result(
            small_misses, [round(percent, 1) for percent in percents],
            "middle view at most 4, worst at most 8")}


def check_build(height: "Metres | None", limbs: "dict[str, list[Metres | None]]",
                odd_limbs: list[str]) -> "Checks":
    """A human height, and limbs that are alike on both sides."""
    shortest, tallest = GOOD_HEIGHT
    height_ok = None if height is None else shortest <= height <= tallest
    any_pair_known = any(None not in lengths for lengths in limbs.values())
    return {
        "standing height, m": check_result(height_ok, None if height is None else round(height, 2),
                                           "1.5 to 2.0"),
        "left and right limbs alike": check_result(not odd_limbs if any_pair_known else None,
                                                   limbs, "within 25%")}


def check_sides(signs: dict[str, float], weak: list[str], unsure: list[str],
                about: "SidesReport") -> "Checks":
    """Left is left, on the whole and in every view, and the views agree on each joint.

    The arguments are the signs of `sides`, names of joints with little agreement and with an
    unsure side, and what `settle_sides` said.
    """
    left_is_sure = min(signs.values()) > -SURE_SIDES and sum(signs.values()) > SURE_SIDES
    checks = {
        "left is left": check_result(
            left_is_sure, {name: round(sign, 2) for name, sign in signs.items()},
            "names, face and knees agree: none under -0.5, together over 0.5"),
        "joints without enough agreement": check_result(
            not weak, weak, "none: 3 views, and 6 in 10 of those that see the joint, agree on it")}
    if not limb_groups_searched(about):
        return checks
    checks["left is left in every view"] = check_result(
        not unsure, unsure, "none: no other naming of the views fits nearly as well and moves a "
                            "joint by over 10 cm")
    turn = about["shoulders_with_hips"]
    if turn is not None:
        checks["left is left, shoulders against hips"] = check_result(
            turn > SHOULDERS_WITH_HIPS, turn, "over 0.2 (1 the same way, -1 opposite)")
    return checks


def check_limbs_apart(on_another: "dict[JointNumber, str]") -> "Checks":
    """No limb drawn twice. on_another: see `doubled`."""
    found = ["%s on the %s" % (NAMES[number], limb) for number, limb in on_another.items()]
    return {"no limb on top of another": check_result(not on_another, found, "none within 10 cm")}


def check_place(answer: Answer) -> "Checks":
    """Feet on the grass, a place on the pitch, and where each view alone would put him."""
    joints = answer.joints
    ankle_heights = [joints[ankle][2] for ankle in (LEFT_ANKLE, RIGHT_ANKLE)
                     if joints[ankle] is not None]
    body_points = [joints[number] for number in body_joints_found(joints)]
    middle = np.mean(body_points, 0) if body_points else None
    return {
        "feet not below the grass, m": check_result(
            min(ankle_heights) >= LOWEST_ANKLE if ankle_heights else None,
            rounded_numbers(ankle_heights, 2), "ankles above -0.10"),
        "on the pitch": check_result(
            None if middle is None else is_on_pitch(middle),
            None if middle is None else rounded_numbers(middle[:2], 2),
            "in the half with the goal"),
        "each view's own place for his hips, m from the body's": check_result(
            None, distances_of_own_places(answer),
            "for information: how well the cameras agree, one by one")}


def is_on_pitch(point: "Point3D") -> bool:
    """Whether a point is in the half with the goal, or just outside it. x is 0 on the goal line."""
    length, width = PITCH_SIZE
    return (-OUTSIDE_LINES <= point[0] <= length / 2 + BEYOND_HALFWAY
            and abs(point[1]) <= width / 2 + OUTSIDE_LINES)


def distances_of_own_places(answer: Answer) -> "dict[ShotNumber, Metres]":
    """How far from the body's hips each view on its own would put them, in metres along the
    grass. Views that cannot tell are left out."""
    hips = [answer.joints[hip] for hip in (LEFT_HIP, RIGHT_HIP) if answer.joints[hip] is not None]
    if not hips:
        return {}
    middle = np.mean(hips, 0)
    places = {}
    for number, (person, _) in answer.choice.items():
        view = answer.views[number]
        # should a shot be given twice, its last view counts, also if that one cannot tell
        places[view.shot] = view.ground(view.k[person], float(middle[2]))
    return {shot: round(float(np.linalg.norm(place[:2] - middle[:2])), 2)
            for shot, place in places.items() if place is not None}


def is_impossible(joints: "Joints", view_count: int, height: "Metres | None",
                  checks: "Checks") -> bool:
    """Whether the body is so far from a person on a pitch that it is refused."""
    found = body_joints_found(joints)
    if len(found) < LEAST_JOINTS or view_count < LEAST_VIEWS:
        return True
    if checks["on the pitch"]["ok"] is False:
        return True
    shortest, tallest = POSSIBLE_HEIGHT
    if height is not None and not shortest <= height <= tallest:
        return True
    return bool(min(joints[number][2] for number in found) < LOWEST_JOINT)


def reasons_against(checks: "Checks", failed: list[str]) -> list[str]:
    """What is wrong with the body, in words. failed: names of the checks that are not met."""
    why = ["%s: %s (should be %s)" % (name, checks[name]["value"], checks[name]["limit"])
           for name in failed]
    if "left is left" in failed:
        why.append("left and right may be mirrored")
    return why


# Clearer names for functions that other files use, for when those files change with them:
#   meet: midpoints_between_sight_lines, joint: triangulate_joint, toe: triangulate_toe,
#   own: joints_for_locating_player, fits: toe_rejection_reason, order: source_joint_indices,
#   sides: side_evidence, faults: count_anatomical_faults, twist: shoulder_hip_alignment,
#   doubled: overlapping_joints, far_off: joint_outlier_mask, left_out: excluded_joint_summary,
#   nobody_left: location_refusal_reason
