"""Step 7: a short 3D sequence through the kick, from the views that gave the 3D body at contact.

    build(video, views, body, pool) -> the body3d_seq event (a plain dictionary)
    build(..., motion="ours")       the same with the joints of our hosted RF-DETR Pose (`Hosted`;
                                    motion_pose.md); "ours-c" is a later training of it

It refuses rather than guess.

1. camera   cam/ptz_track.py: a camera for every picture, from the contact camera. Position and
            lens are held; turn and zoom follow the background (`Shot.look`).
2. joints   ViTPose (or our hosted model) on the pictures used, with the box from the joints of the
            picture before it (`follow`).
3. clock    A repeated picture does not move a view's clock on (`clock`). Each view then has one
            speed, constant over the window, and a small shift of its contact instant: those at
            which the lines of sight of all views meet best (`speeds`).
4. body     The two ankles (knees, wrists, ...) are followed together through the window
            (`bodies`). Which is the left one is said once, for the whole window (`name`).
5. toes     The tips of the boots, asked for in one go while 3 and 4 run, then placed on the
            finished ankles (`toes`).
6. checks   Far-off points out, light smoothing, checks, and a verdict: good, rough or refused
            (`report`).

Times are seconds from contact, on the clock of the view taken as real speed. An offset is a number
of pictures from a view's contact frame. A clock reading is a number of new pictures from it.

This file is also embedded in the hosted Workflow blocks (pipeline/workflows_hosted/motion/build.py), where
only its functions, classes and plain assignments are kept, with numpy, cv2, itertools and body3d.
So nothing outside `TYPE_CHECKING` may need another import, and the type hints are in quotes.
"""
import itertools
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent / "cam"))
import body3d  # noqa: E402
import joints as pose  # noqa: E402
import ptz_track as track  # noqa: E402
import sides as window  # noqa: E402
from joints import NAMES  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping
    from concurrent.futures import Executor, Future
    from typing import Any

    from numpy.typing import NDArray

    Seconds = float
    Metres = float
    Offset = int                        # pictures from the contact frame
    ShotNumber = int
    JointNumber = int                   # 0 to 16, place in joints.NAMES
    FrameRate = float                   # pictures a second
    Box = NDArray[np.float64]           # left, top, right, bottom, pixels of a 1920x1080 picture
    ColourImage = NDArray[np.uint8]     # shape (1080, 1920, 3), blue-green-red as OpenCV reads it
    PixelPoints = NDArray[np.float64]   # shape (17, 2), x then y, 1920x1080 pixels
    Confidences = NDArray[np.float64]   # shape (17,), 0 to 1
    Point3D = NDArray[np.float64]       # shape (3,), metres in the pitch frame
    Points3D = NDArray[np.float64]      # shape (count, 3), metres in the pitch frame
    MovingPoint = NDArray[np.float64]   # shape (instants, 3), metres; nan where it is not known
    JointsInTime = NDArray[np.float64]  # shape (instants, 17, 3), metres; nan where not known
    ToesInTime = NDArray[np.float64]    # shape (instants, 2, 3), metres; nan where not known
    ViewCounts = NDArray[np.int64]      # shape (instants, joints): how many views count for each
    Times = NDArray[np.float64]         # shape (instants,), seconds from contact
    ClockReadings = NDArray[np.float64]     # any shape, new pictures from contact
    Numbers = NDArray[np.float64]       # plain numbers, one row
    Costs = NDArray[np.float64]         # one cost for each of the things compared
    PairIndex = NDArray[np.int64]       # shape (pairs,): places in a list of candidate points
    Mask = NDArray[np.bool_]            # which of the rows are meant
    Pairs = tuple[tuple[JointNumber, JointNumber], ...]     # (left, right) joints of a group
    # speed against the reference view, and the shift of its contact, in pictures. Either may also
    # be an array, to try many at once.
    Timing = tuple[float, float]
    # place of the view in the tracks, its camera, joints in pixels, lines of sight, weights
    SeenBy = tuple[int, body3d.View, PixelPoints, NDArray[np.float64], Confidences]
    Person = dict[str, Any]             # as joints.look returns them: xy, conf, score, turn, least
    PeopleSeen = dict[str, Any]         # {"people": [Person]} with facts about the look
    Camera = track.Camera
    CameraDict = dict[str, Any]         # a camera as JSON: position, rotation, focal, k1
    GivenView = dict[str, Any]          # shot, frame (contact), range, camera, score
    Anchor = dict[str, Any]             # what ptz_track.anchor says of one check of a camera
    BodyEvent = dict[str, Any]          # the event of body3d.py, a JSON tree
    MotionEvent = dict[str, Any]        # the event this file makes, a JSON tree
    Row = dict[str, Any]                # what an event says of one view, a JSON tree
    Checks = dict[str, body3d.Check]

# The window and the pictures looked at ------------------------------------------------------------

BEFORE, AFTER = 0.5, 0.25   # seconds aimed for, unless `build` is told otherwise (run.py --before)
DENSE, SPARSE = 6, 3        # every picture within DENSE of contact, further out one in SPARSE
# Seconds. A window longer than BEFORE or AFTER has the camera put back on the painted lines this
# often on the way out.
CHECK_EVERY = 0.25
FULL_SIZE = (1920, 1080)    # pixels, width and height: every picture is brought to this
GAP = 3.01                  # new pictures: joints are not filled in over a longer hole in a view
SAME_PLACE = 3.0            # metres: two cameras nearer than this are one direction
FEWEST_PICTURES = 8         # with a camera and joints, for a view to be used
LEAST_VIEWS = 2
WORST_FIT_PERCENT = 99      # taken for a view the body at contact does not mention
LONGEST_READ = 60           # seconds to wait for a picture to be read
ENOUGH_LINES = 5            # painted lines from which a check may say that a camera is off

# Joints -------------------------------------------------------------------------------------------

GROUPS = {"arms": ((5, 6), (7, 8), (9, 10)), "legs": ((11, 12), (13, 14), (15, 16))}
ALL_PAIRS = (*GROUPS["arms"], *GROUPS["legs"])
JOINT_COUNT = 17
FIRST_BODY_JOINT = 5        # the five before it are the face
BODY_JOINT_COUNT = JOINT_COUNT - FIRST_BODY_JOINT
ANKLES = [15, 16]
ELBOWS_TO_ANKLES = [7, 8, 9, 10, 13, 14, 15, 16]    # the joints that move against the trunk
SIDES = (0, 1)              # left, right: a right joint is one more than the left one
# metres, shortest and longest, by the left joint at the far end of the limb
LIMB = {end: (shortest, longest) for _, end, shortest, longest in body3d.BONES[:8] if end % 2}

# Following him from picture to picture (chosen by hand) -------------------------------------------

SEEN_CONFIDENCE = 0.2       # confidence from which a joint counts for his box
LEAST_SEEN = 6              # joints; with fewer all of them make the box
BOX_MARGIN = 0.12           # of the longer side of the joints, on every side
CONTACT_BOX_MARGIN = 0.2    # the same round the 3D body at contact, which has no head
CARRY_ON = 0.7              # of the last movement is expected again
SCORE_GAIN = 0.3            # body sizes that a sure answer may be further off
LEAST_SCORE = 0.35          # an answer below this is not him, unless the model brings its own limit
FURTHEST_JUMP = 0.35        # body sizes from where he is expected
SIZE_CHANGE = (0.4, 2.2)    # against his size so far
LOST_AFTER = 3              # pictures in a row without him
OLD_SIZE, NEW_SIZE = 0.8, 0.2       # what his size so far and his size now count for
FURTHEST_BOX_STEP = 0.2     # body sizes that the box is moved on at most
HIDDEN_MARGIN = 0.4         # of his box: this much round him is not background

# The hosted pose model ----------------------------------------------------------------------------

HOSTED_WAIT = 20.0          # seconds from the start; then ViTPose draws what the model has not
HOSTED_AT_ONCE = 32         # calls to it under way at the same time, as in ball.py
HOSTED_CALL = (1, 8)        # seconds: the shortest and longest that one call may take
# Characters of an error that go into the event: for a picture, a view or the whole, the toes
LONGEST_REASON, LONGEST_FAILURE, LONGEST_TOE_NOTE = 100, 150, 200
# The Roboflow id and the name to show. Trainings: run C, and training/pose_finetunes/v10/README.md.
HOSTED_MODELS = {"ours": (pose.OURS, pose.LABEL["ours"]),
                 "ours-c": ("3d-sports/kick-pose-v10-2-rfdetr-keypoint-two-stage-t1",
                            "RF-DETR Pose, fine-tuned (training c)")}

# Clocks and speeds --------------------------------------------------------------------------------

REPEATED = 0.3              # of the usual change between pictures: less is the same picture again
CLOCK_NEIGHBOURS = 6        # pictures on either side that say what is usual
SPEEDS = np.geomspace(1 / 6, 6, 125)            # against the reference view, steps of 3%
SHIFTS = np.arange(-3, 3.01, 0.5)               # pictures: how far a contact frame may be off
SPEED_STEPS = np.geomspace(0.85, 1.18, 23)      # tried round the speed so far, as factors
SHIFT_STEPS = np.arange(-1, 1.01, 0.25)         # tried round the shift so far, in pictures
FINE_SHIFTS = np.arange(SHIFTS[0], SHIFTS[-1] + 0.01, 0.25)
SPEED_ROUNDS = 3            # of fitting each view to all others
SPEED_SETTLED = 0.01        # change of the logarithm of a speed that counts as none
SHIFT_SETTLED = 0.2         # pictures
FULL_SPEED = 1.05           # full speed is kept unless another fits this much better
SHIFT_COST = 0.004          # per picture squared: a shift must earn its place
MOST_MISS_COUNTED = 0.20    # metres: a miss further than this counts as this much
NEARLY_PARALLEL = 0.02      # sine of the angle: flatter pairs of lines say little
INSTANTS_COMPARED = 40      # spread over the time that two views share
NEARLY_AS_GOOD = (1.15, 0.002)      # a speed is, if its cost is under factor x best + metres
FASTEST_VIEW = 1.3          # above this the first shot was itself slowed down
SLOW_VIEW = 0.85            # below this a view is read further out, to cover the same time

PART_ALLOWED = (-0.01, 1.01)        # of the way between two pictures, a little to spare

# Left and right within a view
NAME_COST = np.array([0.0, 0.1])    # as the model names them, exchanged
FURTHEST_STEP = 0.4         # body sizes a picture: a joint's jump counts for no more

# The body at every instant ------------------------------------------------------------------------

NAMED = 0.15                # what a view's own left and right count for, against a full miss of 1
MOST_CANDIDATES = 14        # points tried for a pair of joints at one instant
CANDIDATES_APART = 0.05     # metres: nearer ones are the same point
LEAST_PAIR_WEIGHT = 0.02    # joints with less weight do not place an arm or leg joint
LEAST_FACE_WEIGHT = 0.05    # the same for the face
SAME_POINT = 0.06           # metres: left and right this near each other are one joint seen twice
SAME_POINT_COST = 0.6
LIMB_OFF, LIMB_COST = 0.10, 0.5     # metres off its usual length, and what that counts for
MOST_LIMB_COST = 6          # times LIMB_COST
LARGE_JUMP = 0.30           # metres in 1/60 s: such a jump costs about a third of a view
STEP_RATE = 60              # jumps are measured against 1/60 s
JUMP_COST, MOST_JUMP_COST = 0.35, 12  # of one LARGE_JUMP squared, and how many of them at most
LENGTHS_NEEDED = 6          # instants before a limb's own length is believed
REFINING_ROUNDS = 4         # of moving a point to the lines of sight that agree on it
SOFT_MISS = 0.05            # metres: from about here a view counts less the further off it is
NOT_ZERO = 1e-9             # keeps a division from failing
TRUSTED = 0.03              # metres: a view whose middle miss is larger counts for less
LEAST_TRUST = 0.2           # however far off it is
SMALLEST_MISS = 1e-3        # metres: keeps the division for the trust from failing
SMALLEST_DISTANCE = 1e-6    # pixels: the same where the names of a picture are weighed
WORST_VIEW = 0.13           # metres: a view whose middle miss is larger is left out
NO_MISS_KNOWN = 1.0         # metres: taken for a view that nothing was compared with
CUE_WEIGHT = 0.7            # of the face and the knees against the model's own names
SAME_INSTANT = 0.6          # pictures between an instant and the picture that is to show it

# Smoothing ----------------------------------------------------------------------------------------

SMOOTH_REACH = 2            # instants on either side that a smoothed point is fitted to
OUTLIER_REACH = 3           # instants on either side that say where a point should be
OUTLIER_LIMIT = 0.10        # metres from there, plus half of the usual step
OUTLIER_NEIGHBOURS, OUTLIER_SPAN = 4, 4     # how many are needed, and over how many instants
OUTLIER_ROUNDS = 2

# The kicking foot ---------------------------------------------------------------------------------

STRIKE_WINDOW = (-0.10, 0.02)  # seconds from contact in which the kicking foot is at its fastest
STRIKE_STEP = 2             # instants before contact from which its movement is measured
LACES_IN_LINE = 0.25        # of the shin: laces this little off its line cannot be told apart

# The checks and the verdict -----------------------------------------------------------------------

BODY_THERE = 8              # joints of 12 for an instant to have a body
LONGEST_HOLE = 3            # instants looked ahead for the next one with a body
USUAL_HEIGHT = 1.8          # metres: a miss is also given as a part of this height
GOOD_WINDOW = (-0.3, 0.1)   # seconds that must be covered
GOOD_VIEWS, GOOD_VIEW_SHARE = 3, 0.7        # views, at this part of the instants
GOOD_MISS_PERCENT = (4, 8)  # of his height: the middle view, the worst view
MOST_MISSING = 0.08         # part of the joints
GOOD_LIMB_CHANGE = (0.08, 0.2)      # of its length: the middle limb, the worst limb
USUAL_INSTANTS = 80         # percent of the instants in which a limb must keep its length
GOOD_SHAKE = (3, 10)        # cm: the middle one, and 9 in 10
SHAKE_PERCENTILE = 90
SURE_NAMES, SURE_TWIST = 0.3, 0.2
CLEAR_SPEED = 1.6           # speeds this many times apart should not fit nearly as well
GOOD_FOOT_SPEED = (6, 30)   # metres a second
SAME_BODY = 10              # cm from the body at contact
JOINTS_TO_COMPARE = 6
LOWEST_ANKLE = -0.10        # metres
GOOD_HEIGHT = (1.5, 2.0)    # metres
# Metres: ankle to grass and shoulders to top of the head together, 0.08 + 0.33 as in body3d.py.
# Typed in, as the sum of those two differs from it in the last digit.
FEET_AND_HEAD = 0.41
# Beyond these there is no motion to show.
SHORTEST_WINDOW = 0.2       # seconds
HOPELESS_MISS_PERCENT = 8
HOPELESS_LIMB_CHANGE = 0.2
POSSIBLE_HEIGHT = (1.2, 2.4)        # metres
HOPELESS_SHAKE = 30         # cm
# Which picture is shown for an instant
NO_CLOCK = 1e9              # a clock reading no instant is near
SHOWN_WITHIN = 1.01         # new pictures from the instant to the picture shown
JOINTS_WITHIN = 2           # new pictures from the instant to a picture with joints
# The cross-check of the speeds from the limbs of each view
LIMB_SPEED_WINDOW = (0.1, 0.2)      # seconds either side of contact, shortest and longest
LIMB_SPEED_PICTURES = 4     # needed


# Joints: following one person from picture to picture ---------------------------------------------

def around(xy: "PixelPoints", conf: "Confidences", pad: float = BOX_MARGIN) -> "Box":
    """A box round joints; the head and feet reach further than the joints do.

    xy: joints in pixels. conf: their confidences. pad: margin, part of the longer side.
    """
    seen = conf > SEEN_CONFIDENCE
    points = xy[seen] if seen.sum() >= LEAST_SEEN else xy
    top_left, bottom_right = points.min(0), points.max(0)
    margin = pad * max(bottom_right - top_left)
    return np.array([*(top_left - margin), *(bottom_right + margin)])


def body_size(xy: "PixelPoints") -> float:
    """The diagonal of the box round his body joints, in pixels."""
    return np.linalg.norm(np.ptp(xy[FIRST_BODY_JOINT:], 0))


def differ(joints: "PixelPoints", others: "PixelPoints", size: float) -> float:
    """Mean distance of the body joints, in body sizes, with left and right of the arms and of the
    legs free. size: his body size in pixels."""
    total = 0
    for pairs in GROUPS.values():
        total += min(distance_of_group(joints, others, np.array(pairs)),
                     distance_of_group(joints, others, np.array(pairs), exchanged=True))
    return total / BODY_JOINT_COUNT / size


def distance_of_group(joints: "PixelPoints", others: "PixelPoints", pairs: "PairIndex",
                      exchanged: bool = False) -> float:
    """The distances of the arm or leg joints added up, in pixels.

    pairs: their numbers, (3, 2), left then right. exchanged: read `joints` with left as right.
    """
    left, right = (pairs[:, 1], pairs[:, 0]) if exchanged else (pairs[:, 0], pairs[:, 1])
    return (np.linalg.norm(joints[left] - others[pairs[:, 0]], axis=1).sum()
            + np.linalg.norm(joints[right] - others[pairs[:, 1]], axis=1).sum())


class Hosted:
    """The motion's joints from our fine-tuned RF-DETR Pose at Roboflow.

    Four turned crops a picture, as at contact. A picture it cannot do (a call failed twice, nobody
    found, or the time is up) goes to ViTPose instead. Counts everything, for the event.

    motion  a name in HOSTED_MODELS, or the Roboflow id of any model with the same 17 joints
    model, name     its Roboflow id, and what to call it       until   when the time is up
    n       counts: calls, calls_failed, pictures, from_vitpose
    why     {reason: how many pictures ViTPose drew for it}
    chosen  for each picture, (which of the people carried on, was he rejected): see `follow`
    """

    def __init__(self, motion: str = "ours") -> None:
        self.motion = motion
        if motion in HOSTED_MODELS:
            self.model, self.name = HOSTED_MODELS[motion]
        else:
            self.model = motion
            self.name = "RF-DETR Pose, fine-tuned (%s)" % motion.split("/")[-1]
        self.until = time.time() + HOSTED_WAIT
        self.gate, self.lock = threading.Semaphore(HOSTED_AT_ONCE), threading.Lock()
        self.n = dict(calls=0, calls_failed=0, pictures=0, from_vitpose=0)
        self.why, self.chosen = {}, []

    def add(self, what: str, more: int = 1) -> None:
        """Count something, from any thread."""
        with self.lock:
            self.n[what] += more

    def ask(self, crop: "ColourImage") -> "PeopleSeen":
        """The model's answer for one crop, asked twice at most. Raises PoseError without one."""
        try:
            return self.ask_once(crop)
        except pose.PoseError:
            return self.ask_once(crop)

    def ask_once(self, crop: "ColourImage") -> "PeopleSeen":
        """One call, once there is room for it. Raises PoseError if it fails or the time is up."""
        with self.gate:
            left = self.until - time.time()
            if left <= 0:
                raise pose.PoseError("time up")
            self.add("calls")
            shortest, longest = HOSTED_CALL
            try:
                return pose.ask(crop, timeout=min(longest, max(shortest, left)), tries=1,
                                model=self.model, score=pose.SCORE_OURS)
            except pose.PoseError:
                self.add("calls_failed")
                raise

    def look(self, picture: "ColourImage", box: "list[float]") -> "PeopleSeen":
        """The people in a box of a picture, best first: ours, or ViTPose's if we have none."""
        self.add("pictures")
        try:
            answer = pose.look(picture, box, self.ask, pose.SCORE_OURS)
            if answer["people"]:
                people = [dict(person, least=pose.SCORE_OURS) for person in answer["people"]]
                return dict(answer, people=people)
            why = "nobody found"
        except pose.PoseError as error:
            why = str(error)[:LONGEST_REASON]
        with self.lock:
            self.n["from_vitpose"] += 1
            self.why[why] = self.why.get(why, 0) + 1
        return pose.look_vitpose(picture, box)

    def facts(self) -> "dict[str, Any]":
        """What the event says of the model.

        not_first: pictures in which another answer than the best-ranked one carried on from the
        picture before. rejected: pictures in which none did.
        """
        not_first = sum(index > 0 and not rejected for index, rejected in self.chosen)
        return dict(pose=self.motion, pose_name=self.name, **self.n, vitpose_why=self.why,
                    not_first=not_first, rejected=sum(rejected for _, rejected in self.chosen),
                    toes_from="ViTPose whole-body (this model has no toes)")


# `asker` has no type hint: pipeline/workflows_hosted/motion/build.py replaces the text of its default.
def follow(pictures: "Mapping[Offset, ColourImage]", order: "list[Offset]", box: "Box",
           first: "PixelPoints | None" = None, asker=pose.look_vitpose,
           turns: "dict[Offset, int] | None" = None,
           chosen: "list[tuple[int, bool]] | None" = None,
           ) -> "tuple[dict[Offset, tuple[PixelPoints, Confidences]], str | None]":
    """The same player from picture to picture.

    pictures: by offset. order: the offsets to look at, outwards from contact. box: his box at the
    first of them. first: his joints in the picture before that, if known. asker: called with a
    picture and a box, returns the people in it. turns, if given, is filled with how the crop was
    turned for each picture; chosen, with (which of the people, was he rejected).
    Returns his joints and confidences by offset, and why it stopped, or None.
    """
    found, last, before, size, pictures_without = {}, first, None, None, 0
    for offset in order:
        people = asker(pictures[offset], [float(edge) for edge in box])["people"]
        if last is None:
            index, rejected = 0, is_unsure(people[0])
        else:
            size = size or body_size(last)
            index, rejected = best_to_follow(people, expected_joints(last, before), size)
        person = people[index]
        if chosen is not None:
            chosen.append((index, bool(rejected)))
        if turns is not None:
            turns[offset] = person["turn"]
        pictures_without = pictures_without + 1 if rejected else 0
        if pictures_without >= LOST_AFTER:
            return found, "the kicker was lost at picture %+d" % offset
        if rejected:
            continue
        found[offset] = (person["xy"], person["conf"])
        before, last = last, person["xy"]
        size_now = body_size(last)
        size = size_now if size is None else OLD_SIZE * size + NEW_SIZE * size_now
        box = around(last, person["conf"]) + np.tile(step_of_box(last, before, size), 2)
    return found, None


def is_unsure(person: "Person") -> bool:
    """Whether the model is not sure enough of a person. Hosted models bring their own limit."""
    return person["score"] < person.get("least", LEAST_SCORE)


def expected_joints(last: "PixelPoints", before: "PixelPoints | None") -> "PixelPoints":
    """Where his joints should be next, from the last two pictures."""
    return last if before is None else last + CARRY_ON * (last - before)


def best_to_follow(people: "list[Person]", guess: "PixelPoints", size: float) -> tuple[int, bool]:
    """Which of the people carries on best from where he is expected, and whether that cannot be
    him after all. guess: where his joints should be. size: his body size in pixels."""
    costs = [differ(person["xy"], guess, size) - SCORE_GAIN * person["score"]
             for person in people]
    index = costs.index(min(costs))
    person = people[index]
    smallest, largest = SIZE_CHANGE
    rejected = (is_unsure(person) or differ(person["xy"], guess, size) > FURTHEST_JUMP
                or not smallest < body_size(person["xy"]) / size < largest)
    return index, rejected


def step_of_box(last: "PixelPoints", before: "PixelPoints | None", size: float) -> "Numbers":
    """How far to move his box on, in pixels across and down: as far as he moved last."""
    if before is None:
        return np.zeros(2)
    movement = np.median(last[FIRST_BODY_JOINT:] - before[FIRST_BODY_JOINT:], 0)
    return np.clip(movement, -FURTHEST_BOX_STEP * size, FURTHEST_BOX_STEP * size)


# The clock of one view ----------------------------------------------------------------------------

def clock(change: "dict[Offset, float]") -> "tuple[dict[Offset, int], set[Offset]]":
    """The clock of one view, which stands still while a picture is repeated.

    change: for each offset, how much the kicker's surroundings changed from the picture before.
    Returns the number of new pictures since contact by offset, and the offsets of the repeats.
    """
    repeated = repeated_pictures(change)
    readings, reading = {0: 0}, 0
    for offset in range(1, max(change) + 1):
        reading += offset not in repeated
        readings[offset] = reading
    reading = 0
    for offset in range(-1, min(change) - 2, -1):
        reading -= (offset + 1) not in repeated
        readings[offset] = reading
    return readings, repeated


def repeated_pictures(change: "dict[Offset, float]") -> "set[Offset]":
    """The offsets at which much less changed than in the pictures round them."""
    offsets_in_order = sorted(change)
    changes = np.array([change[offset] for offset in offsets_in_order])
    repeated = set()
    for place, offset in enumerate(offsets_in_order):
        neighbours = changes[max(0, place - CLOCK_NEIGHBOURS):place + CLOCK_NEIGHBOURS + 1]
        if changes[place] < REPEATED * np.median(neighbours):
            repeated.add(offset)
    return repeated


# One view against its own clock -------------------------------------------------------------------

class Track:
    """One view: its joints and lines of sight against its own clock. sides.py uses these too.

    shot   number of the shot                    k      offsets of the pictures used, in order
    score  the camera's score, 0 to 1            c      their clock readings
    pos    the camera's place, metres            cam    their cameras, body3d.View
    xy     joints, (pictures, 17, 2) pixels      conf   confidences, (pictures, 17)
    ray    lines of sight, (pictures, 17, 3)
    swapped     {"arms", "legs": in which pictures left and right were exchanged}
    inner       the same for hips and shoulders, only where sides.py exchanged them apart
    owner, same     set by `tracks_of`: the Shot, and its repeated pictures
    toe, toe_conf   set by `take_toes`: toe tips, (pictures, 2, 2) pixels, and confidences
    """

    def __init__(self, view: "dict[str, Any]") -> None:
        """view: shot, score, and by offset: joints (pixels, confidences), cameras, clock."""
        self.shot, self.score = view["shot"], view["score"]
        self.k = pictures_to_use(view)
        self.c = np.array([view["clock"][offset] for offset in self.k], float)
        self.cam = [body3d.View(dict(shot=self.shot, people=[], camera=view["cameras"][offset],
                                     score=self.score)) for offset in self.k]
        self.xy = np.array([view["joints"][offset][0] for offset in self.k], float)
        self.xy = self.xy.reshape(-1, JOINT_COUNT, 2)
        self.conf = np.array([view["joints"][offset][1] for offset in self.k], float)
        self.conf = self.conf.reshape(-1, JOINT_COUNT)
        self.swapped = {group: np.zeros(len(self.k), bool) for group in GROUPS}
        self.pos = self.cam[0].pos if self.k else None
        self.aim()

    def aim(self) -> None:
        """Work out the lines of sight again, after the joints have changed."""
        self.ray = np.array([camera.ray(pixels) for camera, pixels in zip(self.cam, self.xy)])

    def swap(self, group: str, which: "Mask", part: str | None = None) -> None:
        """Exchange left and right of the arms (and face) or legs in the pictures `which` marks.

        Anything kept per joint must be exchanged here. part (sides.py): "inner", only the hips, or
        the shoulders and face; "outer", only the joints further out. Then `inner` tells of the
        first and `swapped` of the second.
        """
        order = body3d.order(group == "arms", group == "legs")
        if part:
            order = np.where(is_inner_joint(group) == (part == "inner"), order,
                             np.arange(JOINT_COUNT))
        self.xy[which] = self.xy[which][:, order]
        self.conf[which] = self.conf[which][:, order]
        if part == "inner":
            already = getattr(self, "inner", {})
            self.inner = {**already, group: self.swapped[group] ^ which}
        else:
            self.swapped[group] = self.swapped[group] ^ which
        self.aim()

    def steady(self) -> None:
        """Take out jumps between left and right, leaning a little to the model's own names."""
        for group, pairs in GROUPS.items():
            size = np.median(np.linalg.norm(np.ptp(self.xy[:, FIRST_BODY_JOINT:], axis=1), axis=1))
            left_then_right = np.array(pairs)
            namings = (self.xy[:, left_then_right], self.xy[:, left_then_right[:, ::-1]])
            self.swap(group, cheapest_namings(namings, self.c, size))

    def at(self, readings: "ClockReadings", field: str = "ray", gap: float = GAP,
           ) -> "NDArray[np.float64]":
        """Values at clock readings: between two pictures in proportion.

        field: "ray", "xy", "conf", "toe" or "toe_conf". gap: the longest hole that is filled in,
        in new pictures. Returns nan where there is no picture near enough.
        """
        values, readings = getattr(self, field), np.asarray(readings, float)
        later = np.clip(np.searchsorted(self.c, readings), 1, len(self.c) - 1)
        earlier = later - 1
        hole = self.c[later] - self.c[earlier]
        part = (readings - self.c[earlier]) / hole
        before_first, after_last = PART_ALLOWED
        known = (part > before_first) & (part < after_last) & (hole <= gap)
        per_value = part.shape + (1,) * (values.ndim - 1)
        part = np.clip(part, 0, 1).reshape(per_value)
        return np.where(known.reshape(per_value),
                        values[earlier] * (1 - part) + values[later] * part, np.nan)


def pictures_to_use(view: "dict[str, Any]") -> "list[Offset]":
    """The offsets with joints, a camera and a clock reading. Of repeated pictures one is enough:
    the one nearest to contact."""
    complete = [offset for offset in sorted(view["joints"])
                if offset in view["cameras"] and offset in view["clock"]]
    by_reading = {}
    for offset in sorted(complete, key=abs):
        by_reading.setdefault(view["clock"][offset], offset)
    return sorted(by_reading.values())


def is_inner_joint(group: str) -> "Mask":
    """Which of the 17 joints are the hips (legs), or the shoulders and face (arms)."""
    inner_pair = GROUPS[group][0]
    face = range(FIRST_BODY_JOINT)
    inner = inner_pair if group == "legs" else (*face, *inner_pair)
    return np.isin(np.arange(JOINT_COUNT), inner)


def cheapest_namings(namings: "tuple[NDArray[np.float64], NDArray[np.float64]]",
                     readings: "ClockReadings", size: float) -> "Mask":
    """In which pictures to exchange left and right so that nothing jumps.

    The cheapest way through all pictures (Viterbi). namings: the joints of the group as named and
    exchanged, each (pictures, 3, 2, 2) pixels. readings: the clock. size: his size in pixels.
    """
    cost, best_before = NAME_COST, []
    for picture in range(1, len(readings)):
        gap = readings[picture] - readings[picture - 1]
        # rows: the naming here; columns: the naming in the picture before
        jumps = np.array([jump_of_group(here[picture], before[picture - 1], size, gap)
                          for here, before in itertools.product(namings, repeat=2)])
        costs = jumps.reshape(2, 2) + cost
        best_before.append(costs.argmin(1))
        cost = costs.min(1) + NAME_COST
    way = [int(cost.argmin())]
    for before in reversed(best_before):
        way.append(int(before[way[-1]]))
    return np.array(way[::-1], bool)


def jump_of_group(here: "NDArray[np.float64]", before: "NDArray[np.float64]", size: float,
                  gap: float) -> float:
    """How far the joints of a group move between two pictures, in body sizes a new picture.

    here, before: (3, 2, 2) pixels. gap: new pictures between them.
    """
    steps = np.linalg.norm(here - before, axis=-1) / size / gap
    return np.minimum(steps, FURTHEST_STEP).sum()


# Speeds: how well two views agree -----------------------------------------------------------------

def shared_instants(track_a: Track, track_b: Track, timing_a: "Timing", timing_b: "Timing",
                    ) -> "tuple[ClockReadings, ClockReadings]":
    """Instants spread over the time both views cover, as clock readings of either.

    Spread over all of the shorter one: a wrong speed then always costs, however short the time it
    leaves. The timings may hold arrays; the instants are then the last axis.
    """
    (speed_a, shift_a), (speed_b, shift_b) = timing_a, timing_b
    first = np.maximum((track_a.c[0] - shift_a) * speed_a, (track_b.c[0] - shift_b) * speed_b)
    last = np.minimum((track_a.c[-1] - shift_a) * speed_a, (track_b.c[-1] - shift_b) * speed_b)
    length = np.maximum(np.asarray(last - first), 0)
    instants = (np.asarray(first)[..., None]
                + length[..., None] * np.linspace(0, 1, INSTANTS_COMPARED))
    return (instants / np.asarray(speed_a)[..., None] + np.asarray(shift_a)[..., None],
            instants / np.asarray(speed_b)[..., None] + np.asarray(shift_b)[..., None])


class LinesOfTwoViews:
    """The lines of sight of two views at the same instants, to see how far they pass each other."""

    def __init__(self, track_a: Track, track_b: Track, timing_a: "Timing", timing_b: "Timing",
                 depth: "Metres") -> None:
        """depth: his distance from the first camera, used when both stand in one place."""
        readings_a, readings_b = shared_instants(track_a, track_b, timing_a, timing_b)
        self.rays_a, self.rays_b = track_a.at(readings_a), track_b.at(readings_b)
        self.confidence_a = track_a.at(readings_a, "conf")
        self.confidence_b = track_b.at(readings_b, "conf")
        self.base = track_b.pos - track_a.pos
        self.depth = depth
        self.one_place = np.linalg.norm(self.base) < SAME_PLACE

    def miss(self, joints_a: "PairIndex", joints_b: "PairIndex") -> "tuple[Costs, Costs]":
        """How far the lines of joints of one view pass those of the other.

        Returns the misses in metres, at most MOST_MISS_COUNTED, times their weight, and the
        weights. Both are 0 where a joint is not seen.
        """
        normal = np.cross(self.rays_a[..., joints_a, :], self.rays_b[..., joints_b, :])
        sine = np.linalg.norm(normal, axis=-1)
        if self.one_place:
            distance = sine * self.depth
        else:
            distance = np.abs((normal * self.base).sum(-1)) / np.maximum(sine, NEARLY_PARALLEL)
        weight = np.minimum(self.confidence_a[..., joints_a], self.confidence_b[..., joints_b])
        unknown = np.isnan(distance) | np.isnan(weight)
        return (np.where(unknown, 0, np.minimum(distance, MOST_MISS_COUNTED) * weight),
                np.where(unknown, 0, weight))

    def miss_of_group(self, group: str) -> "list[Costs]":
        """Mean miss of the arms or legs, in metres: with the names as they are, with left and
        right of one view exchanged, and with whichever is nearer at each instant."""
        pairs = np.array(GROUPS[group])
        left, right = pairs[:, 0], pairs[:, 1]
        as_named = self.miss_of_pairs(left, right, left, right)
        exchanged = self.miss_of_pairs(left, right, right, left)
        nearer = (np.minimum(as_named[0], exchanged[0]), np.minimum(as_named[1], exchanged[1]))
        return [weighted_mean(*sums) for sums in (as_named, exchanged, nearer)]

    def miss_of_pairs(self, left_a: "PairIndex", right_a: "PairIndex", left_b: "PairIndex",
                      right_b: "PairIndex") -> "tuple[Costs, Costs]":
        """`miss` of the left joints and of the right joints added up."""
        left_miss, left_weight = self.miss(left_a, left_b)
        right_miss, right_weight = self.miss(right_a, right_b)
        return left_miss + right_miss, left_weight + right_weight


def weighted_mean(misses: "Costs", weights: "Costs") -> "Costs":
    """The mean over instants and joints; MOST_MISS_COUNTED where nothing was seen."""
    total = weights.sum((-1, -2))
    mean = misses.sum((-1, -2)) / np.maximum(total, NOT_ZERO)
    return np.where(total > 0, mean, MOST_MISS_COUNTED)


def miss_of_views(track_a: Track, track_b: Track, timing_a: "Timing", timing_b: "Timing",
                  depth: "Metres") -> "Costs":
    """How far two views are apart, in metres, whatever each calls left. For arrays of timings, one
    number for each. depth: his distance from the first camera."""
    lines = LinesOfTwoViews(track_a, track_b, timing_a, timing_b, depth)
    return sum(lines.miss_of_group(group)[2] for group in GROUPS) / len(GROUPS)


# Speeds: the speed and shift of every view --------------------------------------------------------

def speeds(tracks: "list[Track]", fps: "FrameRate", where: "Point3D",
           fixed: "list[Timing] | None" = None) -> "tuple[list[Timing], dict[str, Any]]":
    """Speed and shift of every view against the first, and the sides lined up between views.

    where: about where he is. fixed: the timings, if they are known. fps is not used.
    Returns the timings, and what the event says of them. Exchanges left and right in the tracks.
    """
    depths = [float(np.linalg.norm(one.pos - where)) for one in tracks]
    if fixed is None:
        timings, first = timings_against_first(tracks, depths[0])
        refine_timings(tracks, timings, depths)
        prefer_full_speed(tracks, timings, depths)
    else:
        timings, first = list(fixed), []
    sides_between(tracks, timings, depths)
    pair_misses = {}
    for view, other in itertools.combinations(range(len(tracks)), 2):
        miss = miss_of_views(tracks[view], tracks[other], timings[view], timings[other],
                             depths[view])
        pair_misses["%s-%s" % (tracks[view].shot, tracks[other].shot)] = round(100 * float(miss), 1)
    return timings, dict(first=first, pair_miss_cm=pair_misses)


def timings_against_first(tracks: "list[Track]", depth: "Metres",
                          ) -> "tuple[list[Timing], list[dict[str, Any]]]":
    """The best timing of every view against the first one alone, over all SPEEDS and SHIFTS.

    depth: his distance from the first camera. Also returns, for each other view, how clear it is.
    """
    timings, facts = [(1.0, 0.0)], []
    grid = np.meshgrid(SPEEDS, SHIFTS, indexing="ij")
    for other in tracks[1:]:
        cost = (miss_of_views(tracks[0], other, (1.0, 0.0), grid, depth)
                + SHIFT_COST * grid[1] ** 2)
        timings.append(cheapest_timing(grid, cost))
        cost_of_speed = cost.min(1)
        factor, more = NEARLY_AS_GOOD
        nearly_as_good = SPEEDS[cost_of_speed < cost_of_speed.min() * factor + more]
        facts.append(dict(shot=other.shot, speed=round(timings[-1][0], 2),
                          miss_cm=round(100 * float(cost.min()), 1),
                          nearly_as_good=[round(float(nearly_as_good.min()), 2),
                                          round(float(nearly_as_good.max()), 2)]))
    return timings, facts


def cheapest_timing(grid: "tuple[Costs, Costs]", cost: "Costs") -> "Timing":
    """The (speed, shift) of a grid with the lowest cost."""
    best = np.unravel_index(cost.argmin(), cost.shape)
    return float(grid[0][best]), float(grid[1][best])


def cost_against_others(tracks: "list[Track]", timings: "list[Timing]", depths: "list[Metres]",
                        this: int, tried: "tuple[Costs | float, Costs]") -> "Costs":
    """The cost of timings of one view against all others as they are timed now.

    this: which view. tried: the speeds and shifts to try for it.
    """
    cost = SHIFT_COST * tried[1] ** 2
    for other in range(len(tracks)):
        if other != this:
            miss = miss_of_views(tracks[other], tracks[this], timings[other], tried, depths[other])
            cost = cost + miss / (len(tracks) - 1)
    return cost


def refine_timings(tracks: "list[Track]", timings: "list[Timing]", depths: "list[Metres]",
                   ) -> None:
    """Fit each view to all others, a few times over, near the timing it has. Changes `timings`."""
    for _ in range(SPEED_ROUNDS):
        any_moved = False
        for this in range(1, len(tracks)):
            speed, shift = timings[this]
            shifts = np.clip(shift + SHIFT_STEPS, SHIFTS[0], SHIFTS[-1])
            grid = np.meshgrid(speed * SPEED_STEPS, shifts, indexing="ij")
            cost = cost_against_others(tracks, timings, depths, this, grid)
            timings[this] = cheapest_timing(grid, cost)
            any_moved |= has_moved((speed, shift), timings[this])
        if not any_moved:
            break


def has_moved(before: "Timing", now: "Timing") -> bool:
    """Whether a timing changed by more than counts as settled."""
    return (abs(np.log(now[0] / before[0])) > SPEED_SETTLED
            or abs(now[1] - before[1]) > SHIFT_SETTLED)


def prefer_full_speed(tracks: "list[Track]", timings: "list[Timing]", depths: "list[Metres]",
                      ) -> None:
    """Full speed is by far the commonest: take it where it fits nearly as well. Changes
    `timings`."""
    for this in range(1, len(tracks)):
        at_its_speed = cost_against_others(tracks, timings, depths, this,
                                           (timings[this][0], FINE_SHIFTS))
        at_full_speed = cost_against_others(tracks, timings, depths, this, (1.0, FINE_SHIFTS))
        if float(at_full_speed.min()) <= float(at_its_speed.min()) * FULL_SPEED:
            timings[this] = 1.0, float(FINE_SHIFTS[at_full_speed.argmin()])


def sides_between(tracks: "list[Track]", timings: "list[Timing]", depths: "list[Metres]") -> None:
    """Which views call left what the others call right, over the whole window: every combination
    is tried and the tracks are exchanged by the best. depths: his distance from each camera."""
    count = len(tracks)
    view_pairs = list(itertools.combinations(range(count), 2))
    misses = {group: {} for group in GROUPS}
    for view, other in view_pairs:
        lines = LinesOfTwoViews(tracks[view], tracks[other], timings[view], timings[other],
                                depths[view])
        for group in GROUPS:
            as_named, exchanged, _ = lines.miss_of_group(group)
            misses[group][view, other] = as_named, exchanged
    for group, miss_of_pair in misses.items():
        def cost(way: tuple[int, ...]) -> float:
            """The miss of all pairs of views when those marked 1 are exchanged."""
            return sum(miss_of_pair[view, other][way[view] ^ way[other]]
                       for view, other in view_pairs)
        # the first view keeps its names: exchanging all of them changes nothing
        ways = [(0, *others) for others in itertools.product((0, 1), repeat=count - 1)]
        for one, exchange in zip(tracks, min(ways, key=cost)):
            if exchange:
                one.swap(group, np.ones(len(one.k), bool))


# The body at every instant ------------------------------------------------------------------------

def bodies(tracks: "list[Track]", timings: "list[Timing]", times: "Times", fps: "FrameRate",
           near: "Point3D", named: float = NAMED,
           ) -> "tuple[JointsInTime, ViewCounts, list[list[int]], list[list[Metres]], list[float]]":
    """The body at every instant, with every view weighed by how well it agreed with the others.

    near: about where he is, metres. named: what a view's own left and right count for.
    Returns the joints; how many views count for each; the views at each instant; the misses of
    each view in metres; and what each view was weighed by.
    """
    *_, misses = bodies_with_trust(tracks, timings, times, fps, near, [1.0] * len(tracks), named)
    trust = [trust_in_view(misses_of_view) for misses_of_view in misses]
    return *bodies_with_trust(tracks, timings, times, fps, near, trust, named), trust


def trust_in_view(misses: "list[Metres]") -> float:
    """What a view counts for, from LEAST_TRUST to 1: less if its middle miss is large."""
    if not misses:
        return 1.0
    return float(np.clip(TRUSTED / max(SMALLEST_MISS, np.median(misses)), LEAST_TRUST, 1))


def bodies_with_trust(tracks: "list[Track]", timings: "list[Timing]", times: "Times",
                      fps: "FrameRate", near: "Point3D", trust: list[float], named: float,
                      ) -> "tuple[JointsInTime, ViewCounts, list[list[int]], list[list[Metres]]]":
    """The body at every instant, for given weights of the views. Returns the first four of
    `bodies`.

    The two of every pair (ankles, knees, ...) are followed together through the whole window. At
    each instant every two views give points where the pair could be, whatever the views call left.
    The way through these points that fits the pictures best, jumps least and keeps the limbs'
    lengths is taken: a leg drawn on the other leg for a few pictures does not win.
    """
    joints = np.full((len(times), JOINT_COUNT, 3), np.nan)
    used = np.zeros((len(times), JOINT_COUNT), int)
    seen, views = [], []
    for views_now in views_at_instants(tracks, timings, times, fps, near, trust):
        track_numbers = [view[0] for view in views_now]
        views.append(track_numbers)
        # two copies of one camera are one view
        places = [tracks[number].pos for number in track_numbers]
        seen.append(views_now if has_two_places(places) else [])
    lengths = {}
    for pairs in GROUPS.values():
        nearer_pair = None
        for left, right in pairs:
            follow_pair(joints, used, seen, times, left, right, nearer_pair, lengths, named)
            nearer_pair = (left, right)
    place_faces(joints, used, seen)
    return joints, used, views, misses_of_views(joints, seen, len(tracks))


def has_two_places(places: "Iterable[Point3D]") -> bool:
    """Whether any two cameras stand far enough apart to be two directions."""
    return any(np.linalg.norm(one - other) > SAME_PLACE
               for one, other in itertools.combinations(places, 2))


def views_at_instants(tracks: "list[Track]", timings: "list[Timing]", times: "Times",
                      fps: "FrameRate", near: "Point3D", trust: list[float],
                      ) -> "list[list[SeenBy]]":
    """For each instant, what every view that has joints there sees of him.

    near: where the cameras' pixels per metre are taken, metres.
    """
    seen = [[] for _ in times]
    for view, (one, (speed, shift)) in enumerate(zip(tracks, timings)):
        readings = times * fps / speed + shift
        xy, confidence = one.at(readings, "xy", GAP), one.at(readings, "conf", GAP)
        for instant, reading in enumerate(readings):
            if np.isnan(xy[instant, FIRST_BODY_JOINT, 0]):
                continue
            camera = camera_at(one, reading)
            camera.scale(near)
            weights = confidence[instant] * one.score * trust[view]
            seen[instant].append((view, camera, xy[instant], camera.ray(xy[instant]), weights))
    return seen


def place_faces(joints: "JointsInTime", used: "ViewCounts", seen: "list[list[SeenBy]]") -> None:
    """The five joints of the face, each instant on its own. Fills in `joints` and `used`."""
    for instant, face_joint in itertools.product(range(len(seen)), range(FIRST_BODY_JOINT)):
        sightings = [(camera, xy[face_joint], rays[face_joint], float(weights[face_joint]))
                     for _, camera, xy, rays, weights in seen[instant]
                     if weights[face_joint] > LEAST_FACE_WEIGHT]
        point, agreeing = body3d.joint(sightings)
        if point is not None:
            joints[instant, face_joint], used[instant, face_joint] = point, len(agreeing)


def misses_of_views(joints: "JointsInTime", seen: "list[list[SeenBy]]", view_count: int,
                    ) -> "list[list[Metres]]":
    """How far each view is from the body, for every joint at every instant.

    Left and right of a pair are taken whichever way fits that view better.
    """
    misses = [[] for _ in range(view_count)]
    for body, views_now in zip(joints, seen):
        for view, camera, xy, _, _ in views_now:
            for left, right in ALL_PAIRS:
                as_named = misses_of_pair(body, camera, xy, ((left, left), (right, right)))
                exchanged = misses_of_pair(body, camera, xy, ((left, right), (right, left)))
                misses[view] += min(as_named, exchanged, key=capped_total)
    return misses


def misses_of_pair(body: "Points3D", camera: "body3d.View", xy: "PixelPoints",
                   matches: "Pairs") -> "list[Metres]":
    """How far joints of the body are from joints in a picture; missing ones are left out.

    matches: (joint of the body, joint in the picture), twice.
    """
    return [np.linalg.norm(camera.px(body[in_body]) - xy[in_picture]) / camera.ppm
            for in_body, in_picture in matches if not np.isnan(body[in_body, 0])]


def capped_total(misses: "list[Metres]") -> "Metres":
    """Misses added up, none counted for more than MOST_MISS_COUNTED."""
    return sum(np.minimum(misses, MOST_MISS_COUNTED))


# The body: one pair of joints through the window --------------------------------------------------

class PairStep:
    """One instant on the way of a pair of joints through the window.

    instant   place in the times              left, right   for each choice, places in `points`
    points    where the joints could be       cost          of each choice, with the way to it
    before    for each choice, the best choice of the step before; None at the first step
    """

    def __init__(self, instant: int, points: "Points3D", left: "PairIndex", right: "PairIndex",
                 cost: "Costs") -> None:
        """cost: of each choice by itself."""
        self.instant = instant
        self.points = points
        self.left = left
        self.right = right
        self.cost = cost
        self.before = None


def follow_pair(joints: "JointsInTime", used: "ViewCounts", seen: "list[list[SeenBy]]",
                times: "Times", left: "JointNumber", right: "JointNumber",
                nearer_pair: "tuple[JointNumber, JointNumber] | None",
                lengths: "dict[JointNumber, Metres]", named: float = NAMED) -> None:
    """Place a pair of joints (both knees, say) at every instant. Fills in `joints` and `used`.

    nearer_pair: the joints they hang on (the hips), already placed, or None. lengths: his own limb
    lengths by left joint. If this limb's is not known yet it is learned from the first way through,
    and the pair is placed once more with it.
    """
    steps = steps_of_pair(joints, seen, times, left, right, nearer_pair, lengths, named)
    if not steps:
        return
    place_cheapest_way(joints, used, seen, steps, left, right)
    if nearer_pair is None or left in lengths:
        return
    length = own_length(joints, left, right, nearer_pair)
    if length is None:
        return
    lengths[left] = length
    joints[:, [left, right]], used[:, [left, right]] = np.nan, 0
    follow_pair(joints, used, seen, times, left, right, nearer_pair, lengths, named)


def steps_of_pair(joints: "JointsInTime", seen: "list[list[SeenBy]]", times: "Times",
                  left: "JointNumber", right: "JointNumber",
                  nearer_pair: "tuple[JointNumber, JointNumber] | None",
                  lengths: "dict[JointNumber, Metres]", named: float) -> list[PairStep]:
    """Every choice for the pair at every instant that has one, with the cheapest way to it.

    The arguments are those of `follow_pair`.
    """
    steps = []
    for instant, views_now in enumerate(seen):
        points = candidates(views_now, left, right)
        if not len(points):
            continue
        # every point with every point, also with itself
        left_choice, right_choice = np.indices((len(points), len(points))).reshape(2, -1)
        cost = cost_in_pictures(points, left_choice, right_choice, views_now, left, right, named)
        if nearer_pair is not None:
            for nearer, choice in zip(nearer_pair, (left_choice, right_choice)):
                if not np.isnan(joints[instant, nearer, 0]):
                    cost += cost_of_length(points[choice], joints[instant, nearer], left, lengths)
        step = PairStep(instant, points, left_choice, right_choice, cost)
        if steps:
            add_cheapest_way(step, steps[-1], times)
        steps.append(step)
    return steps


def cost_in_pictures(points: "Points3D", left_choice: "PairIndex", right_choice: "PairIndex",
                     views_now: "list[SeenBy]", left: "JointNumber", right: "JointNumber",
                     named: float) -> "Costs":
    """What each choice of two points costs in the pictures of one instant.

    A view may have left and right the wrong way round, which costs a little (`named`). Two points
    in one place cost more: that is one joint seen twice.
    """
    distances = np.linalg.norm(points[left_choice] - points[right_choice], axis=1)
    cost = SAME_POINT_COST * (distances < SAME_POINT)
    for _, camera, xy, _, weights in views_now:
        to_left, to_right = (
            weights[joint] * cost_of_misses(misses_in_view(camera, points, xy[joint]))
            for joint in (left, right))
        as_named = to_left[left_choice] + to_right[right_choice]
        cost_of_exchange = named * (weights[left] + weights[right]) / 2
        exchanged = to_right[left_choice] + to_left[right_choice] + cost_of_exchange
        cost += np.minimum(as_named, exchanged)
    return cost


def cost_of_misses(misses: "Numbers") -> "Costs":
    """From 0 for no miss to 1 for body3d.LIMIT metres or more: past that, further is no worse."""
    return np.minimum((misses / body3d.LIMIT) ** 2, 1)


def misses_in_view(camera: "body3d.View", points: "Points3D", pixel: "Numbers") -> "Numbers":
    """How far each of many points is from one pixel, in metres at the player."""
    return np.linalg.norm(camera.px(points) - pixel, axis=1) / camera.ppm


def cost_of_length(points: "Points3D", nearer: "Point3D", left: "JointNumber",
                   lengths: "dict[JointNumber, Metres]") -> "Costs":
    """What it costs that a limb from `nearer` to each point is not as long as it should be.

    left: the left joint at the limb's far end. lengths: his own, where known; else any human
    length is free.
    """
    length = np.linalg.norm(points - nearer, axis=1)
    if left in lengths:
        off = np.abs(length - lengths[left])
    else:
        shortest, longest = LIMB[left]
        off = np.maximum(np.maximum(shortest - length, length - longest), 0)
    return np.minimum((off / LIMB_OFF) ** 2, MOST_LIMB_COST) * LIMB_COST


def add_cheapest_way(step: PairStep, last: PairStep, times: "Times") -> None:
    """Add to each choice of a step the cheapest way there from the step before (Viterbi)."""
    sixtieths = max(1.0, (times[step.instant] - times[last.instant]) * STEP_RATE)
    jumps = np.linalg.norm(step.points[:, None] - last.points[None], axis=2) / sixtieths ** 0.5
    jump_costs = np.minimum((jumps / LARGE_JUMP) ** 2, MOST_JUMP_COST) * JUMP_COST
    # rows: the choices here; columns: the choices before
    ways = (last.cost[None] + jump_costs[step.left[:, None], last.left[None]]
            + jump_costs[step.right[:, None], last.right[None]])
    step.before = ways.argmin(1)
    step.cost = step.cost + ways[np.arange(len(step.cost)), step.before]


def place_cheapest_way(joints: "JointsInTime", used: "ViewCounts", seen: "list[list[SeenBy]]",
                       steps: list[PairStep], left: "JointNumber", right: "JointNumber") -> None:
    """Go back along the cheapest way and place the pair at each step. Fills in `joints`, `used`."""
    choice = int(steps[-1].cost.argmin())
    for step in reversed(steps):
        settle(joints, used, seen[step.instant], step.instant, left, right,
               step.points[step.left[choice]], step.points[step.right[choice]])
        if step.before is not None:
            choice = int(step.before[choice])


def own_length(joints: "JointsInTime", left: "JointNumber", right: "JointNumber",
               nearer_pair: "tuple[JointNumber, JointNumber]") -> "Metres | None":
    """The middle length of a limb over the window, left and right together, or None if it is seen
    at too few instants."""
    limb_lengths = np.concatenate([
        np.linalg.norm(joints[:, far] - joints[:, nearer], axis=1)
        for far, nearer in zip((left, right), nearer_pair)])
    if (~np.isnan(limb_lengths)).sum() < LENGTHS_NEEDED:
        return None
    return float(np.nanmedian(limb_lengths))


def candidates(views_now: "list[SeenBy]", left: "JointNumber", right: "JointNumber",
               most: int = MOST_CANDIDATES) -> "Points3D":
    """Points where two views' left or right joints could be the same joint, best supported first.

    Returns at most `most` points, none within CANDIDATES_APART of another.
    """
    points = meeting_points(views_now, left, right)
    if not points:
        return np.zeros((0, 3))
    points = np.array(points)
    support = np.zeros(len(points))
    for _, camera, xy, _, weights in views_now:
        misses = np.stack([misses_in_view(camera, points, xy[joint]) for joint in (left, right)])
        closeness = np.maximum(0, 1 - (misses / body3d.LIMIT) ** 2)
        support += (closeness * weights[[left, right], None]).max(0)
    kept = []
    for place in np.argsort(-support):
        if all(np.linalg.norm(points[place] - points[other]) > CANDIDATES_APART
               for other in kept):
            kept.append(place)
        if len(kept) == most:
            break
    return points[kept]


def meeting_points(views_now: "list[SeenBy]", left: "JointNumber", right: "JointNumber",
                   ) -> "list[Point3D]":
    """Where the lines of sight of every two views meet, each joint of one with each of the other.

    Views from one place are not paired.
    """
    points = []
    for one, other in itertools.combinations(views_now, 2):
        (_, camera_1, _, rays_1, weights_1), (_, camera_2, _, rays_2, weights_2) = one, other
        if np.linalg.norm(camera_1.pos - camera_2.pos) < SAME_PLACE:
            continue
        for joint_1, joint_2 in itertools.product((left, right), repeat=2):
            if min(weights_1[joint_1], weights_2[joint_2]) > LEAST_PAIR_WEIGHT:
                points.append(body3d.meet(camera_1.pos, rays_1[joint_1],
                                          camera_2.pos, rays_2[joint_2]))
    return points


def settle(joints: "JointsInTime", used: "ViewCounts", views_now: "list[SeenBy]", instant: int,
           left: "JointNumber", right: "JointNumber", left_point: "Point3D",
           right_point: "Point3D") -> None:
    """Move two points to where the lines of sight of the views that agree with them come nearest.

    Fills in `joints` and `used` at one instant; a point too few views agree with is left out.
    """
    sightings = {left: [], right: []}
    for _, camera, xy, rays, weights in views_now:
        in_picture = joints_nearest(camera, xy, (left, right), (left_point, right_point))
        for joint, seen_as in zip((left, right), in_picture):
            if float(weights[seen_as]) > LEAST_PAIR_WEIGHT:
                sightings[joint].append((camera, xy[seen_as], rays[seen_as],
                                         float(weights[seen_as])))
    for joint, start in ((left, left_point), (right, right_point)):
        point, view_count = refine_point(start, sightings[joint])
        if view_count >= LEAST_VIEWS:
            joints[instant, joint], used[instant, joint] = point, view_count


def joints_nearest(camera: "body3d.View", xy: "PixelPoints",
                   pair: "tuple[JointNumber, JointNumber]", points: "tuple[Point3D, Point3D]",
                   ) -> "tuple[JointNumber, JointNumber]":
    """Which joints of a picture belong to two points: the pair as named or exchanged."""
    misses = []
    for point in points:
        pixel = camera.px(point)
        misses.append([np.linalg.norm(pixel - xy[joint]) / camera.ppm for joint in pair])
    left_point, right_point = np.minimum(misses, body3d.LIMIT)
    miss_as_named = left_point[0] + right_point[1]
    miss_exchanged = left_point[1] + right_point[0]
    left, right = pair
    return (left, right) if miss_as_named <= miss_exchanged else (right, left)


def refine_point(point: "Point3D", sightings: "list[body3d.Sighting]") -> "tuple[Point3D, int]":
    """Move a point to where it is nearest to the lines of sight that agree on it.

    Not the same as body3d.refine_point: a view that is off counts for less here, and the point
    stays where it is once too few views agree. Returns it, and how many views agree with it.
    """
    if len(sightings) < LEAST_VIEWS:
        return point, 0
    places = np.array([sighting[0].pos for sighting in sightings])
    rays = np.array([sighting[2] for sighting in sightings])
    weights = np.array([sighting[3] for sighting in sightings])
    across_lines = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
    for _ in range(REFINING_ROUNDS):
        misses = misses_of_sightings(sightings, point)
        agrees = misses < body3d.LIMIT
        if agrees.sum() < LEAST_VIEWS:
            break
        less_for_miss = 1 + (misses / SOFT_MISS) ** 2
        counts = weights * agrees / less_for_miss
        weighed = across_lines * counts[:, None, None]
        point = np.linalg.solve(weighed.sum(0) + NOT_ZERO * np.eye(3),
                                (weighed @ places[:, :, None]).sum(0)[:, 0])
    return point, int((misses_of_sightings(sightings, point) < body3d.LIMIT).sum())


def misses_of_sightings(sightings: "list[body3d.Sighting]", point: "Point3D") -> "Numbers":
    """How far each sighting is from a point, in metres at the player."""
    return np.array([body3d.miss_of_point(sighting, point) for sighting in sightings])


def camera_at(one: Track, reading: float) -> "body3d.View":
    """The camera of a view at a clock reading between two pictures, in proportion."""
    later = int(np.clip(np.searchsorted(one.c, reading), 1, len(one.c) - 1))
    before, after = one.cam[later - 1], one.cam[later]
    hole = one.c[later] - one.c[later - 1]
    part = float(np.clip((reading - one.c[later - 1]) / hole, 0, 1))
    # the mean of two rotations is not quite one: the nearest that is
    left_vectors, _, right_vectors = np.linalg.svd(before.R * (1 - part) + after.R * part)
    camera = dict(position=before.pos, rotation=left_vectors @ right_vectors,
                  focal=before.f * (1 - part) + after.f * part,
                  k1=before.k1 * (1 - part) + after.k1 * part)
    return body3d.View(dict(shot=one.shot, people=[], score=one.score, camera=camera))


# Toes ---------------------------------------------------------------------------------------------

def ask_toes(shots: "list[Shot]") -> int:
    """Toes for every picture that has joints and an ankle and no toes yet, all in one request.

    Fills in the `toes` of the shots. Returns how many pictures were asked for.
    """
    wanted = [(shot, offset) for shot in shots for offset in sorted(shot.joints)
              if needs_toes(shot, offset)]
    if not wanted:
        return 0
    pictures = [(shot.keep[offset], around(*shot.joints[offset]), shot.turns[offset])
                for shot, offset in wanted]
    for (shot, offset), seen in zip(wanted, pose.toes(pictures)):
        shot.toes[offset] = pose.own_toes(*shot.joints[offset], seen)
    return len(wanted)


def needs_toes(shot: "Shot", offset: "Offset") -> bool:
    """Whether a picture has an ankle the model is sure enough of, and has not been asked for."""
    _, confidences = shot.joints[offset]
    return offset not in shot.toes and confidences[ANKLES].max() >= body3d.LEAST_CONF


def toes(tracks: "list[Track]", timings: "list[Timing]", times: "Times", fps: "FrameRate",
         near: "Point3D", joints: "JointsInTime", trust: list[float],
         ) -> "tuple[ToesInTime, ViewCounts]":
    """The two toes at every instant, for finished ankles.

    near: about where he is, metres. trust: what each view is weighed by.
    Returns the points, and how many views count for each. The tracks get their toes.
    """
    points = np.full((len(times), 2, 3), np.nan)
    used = np.zeros((len(times), 2), int)
    seen = []
    for one, (speed, shift) in zip(tracks, timings):
        take_toes(one)
        readings = times * fps / speed + shift
        seen.append((readings, *(one.at(readings, field, GAP)
                                 for field in ("xy", "toe", "toe_conf"))))
    for instant in range(len(times)):
        ankles, sightings = joints[instant, ANKLES], ([], [])
        for one, weight, (readings, xy, toe_tips, confidences) in zip(tracks, trust, seen):
            if np.isnan(xy[instant, ANKLES[0], 0]):
                continue
            camera = camera_at(one, readings[instant])
            camera.scale(near)
            tips = toe_tips[instant]
            for side, own_side in feet_on_ankles(camera, ankles, xy[instant, ANKLES]):
                if not np.isnan(tips[own_side, 0]):
                    certainty = float(confidences[instant, own_side] * one.score * weight)
                    sightings[side].append((camera, tips[own_side], camera.ray(tips[own_side]),
                                            certainty))
        for side in SIDES:
            ankle = None if np.isnan(ankles[side, 0]) else ankles[side]
            point, agreeing, _ = body3d.toe(sightings[side], ankle)
            if point is not None:
                points[instant, side], used[instant, side] = point, len(agreeing)
    return points, used


def take_toes(one: Track) -> None:
    """Give a track the toes of its pictures, left and right as the track has them now."""
    nothing = (np.full((2, 2), np.nan), np.zeros(2))
    own = [one.owner.toes.get(offset) or nothing for offset in one.k]
    exchanged = one.swapped["legs"]
    tips = [tips[::-1] if exchange else tips for (tips, _), exchange in zip(own, exchanged)]
    confidences = [confidence[::-1] if exchange else confidence
                   for (_, confidence), exchange in zip(own, exchanged)]
    one.toe = np.array(tips).reshape(-1, 2, 2)
    one.toe_conf = np.array(confidences).reshape(-1, 2)


def feet_on_ankles(camera: "body3d.View", ankles: "Points3D", ankles_in_picture: "PixelPoints",
                   ) -> list[tuple[int, int]]:
    """Which foot of a view belongs to which 3D ankle, whatever the view calls left.

    ankles: (2, 3), metres. ankles_in_picture: (2, 2), pixels. Returns (side of the 3D ankle, side
    in the view) pairs; an ankle that is off is left out, and its toe does not count.
    """
    # rows: the 3D ankles; columns: the ankles of the view; nan where there is no 3D ankle
    misses = np.linalg.norm(camera.px(ankles)[:, None] - ankles_in_picture[None], axis=2)
    misses = misses / camera.ppm
    misses = np.where(np.isnan(misses), MOST_MISS_COUNTED, np.minimum(misses, MOST_MISS_COUNTED))
    as_named = misses[0, 0] + misses[1, 1] <= misses[0, 1] + misses[1, 0]
    own_sides = (0, 1) if as_named else (1, 0)
    return [(side, own_side) for side, own_side in zip(SIDES, own_sides)
            if misses[side, own_side] < body3d.LIMIT]


# The kicking foot at contact ----------------------------------------------------------------------

def struck(joints: "JointsInTime", toe_points: "ToesInTime", times: "Times",
           foot: "JointNumber") -> "dict[str, Any] | None":
    """The kicking foot at contact: which way it points, how it moves, and which side goes first.

    That side is where it would meet something in its way; the ball is not looked at here.
    foot: the ankle of the kicking foot. Returns foot, vector, heading_deg, up_deg, leading_part
    and, where they are known, speed (m/s) and leading_shares; None without an ankle and a toe.
    """
    contact, side = int(np.argmin(np.abs(times))), foot - ANKLES[0]
    ankle, toe_tip = joints[contact, foot], toe_points[contact, side]
    if np.isnan(toe_tip[0]) or np.isnan(ankle[0]):
        return None
    about = dict(foot=("left", "right")[side], **body3d.direction(ankle, toe_tip),
                 leading_part=None)
    knee = joints[contact, foot - 2]
    velocity = velocity_of_foot(joints[:, foot], toe_points[:, side], times, contact)
    if velocity is None or np.isnan(knee[0]):
        return about
    about["speed"] = round(float(np.linalg.norm(velocity)), 1)
    directions = directions_of_foot(ankle, toe_tip, knee, side)
    if directions is None:
        return about
    velocity = velocity / max(NOT_ZERO, np.linalg.norm(velocity))
    shares = shares_of_parts(velocity, *directions)
    about["leading_part"] = max(shares, key=shares.get)
    about["leading_shares"] = {part: round(float(share), 2) for part, share in shares.items()
                               if share > 0}
    return about


def velocity_of_foot(ankle: "MovingPoint", toe_tip: "MovingPoint", times: "Times",
                     contact: int) -> "Point3D | None":
    """How the middle of a foot moves up to contact, in metres a second, or None if not known."""
    start = max(0, contact - STRIKE_STEP)
    middles = (ankle[[start, contact]] + toe_tip[[start, contact]]) / 2
    if start == contact or np.isnan(middles).any():
        return None
    return (middles[1] - middles[0]) / (times[contact] - times[start])


def directions_of_foot(ankle: "Point3D", toe_tip: "Point3D", knee: "Point3D", side: int,
                       ) -> "tuple[Point3D, Point3D, Point3D] | None":
    """Ahead, up out of the laces and out of the inside of a foot, as unit vectors.

    None if the foot is stretched in line with the shin: laces, inside and outside cannot be told
    apart then. side: 0 left, 1 right.
    """
    ahead = np.array(toe_tip - ankle)
    ahead /= np.linalg.norm(ahead)
    shin = knee - ankle
    laces = shin - (shin @ ahead) * ahead
    if np.linalg.norm(laces) < LACES_IN_LINE * np.linalg.norm(shin):
        return None
    laces /= np.linalg.norm(laces)
    # to his left for the right foot, to his right for the left one
    inside = np.cross(ahead, laces) * (1 if side == 1 else -1)
    return ahead, laces, inside


def shares_of_parts(velocity: "Point3D", ahead: "Point3D", laces: "Point3D", inside: "Point3D",
                    ) -> dict[str, float]:
    """How much each part of the foot goes first, from -1 to 1. All arguments are unit vectors."""
    return {"toe": velocity @ ahead, "heel end": -velocity @ ahead,
            "laces": velocity @ laces, "sole": -velocity @ laces,
            "inside": velocity @ inside, "outside": -velocity @ inside}


# Smoothing ----------------------------------------------------------------------------------------

def smooth(joints: "JointsInTime", reach: int = SMOOTH_REACH, off: "Metres" = OUTLIER_LIMIT,
           ) -> "tuple[JointsInTime, JointsInTime, int]":
    """Take out points that are far off, then smooth what is left over time.

    joints: (instants, points, 3), metres, nan where not known. reach: instants on either side that
    a smoothed point is fitted to. off: see `is_far_off`.
    Returns the smoothed points, those left before smoothing, and how many were taken out.
    """
    kept, taken_out = take_out_far_points(joints, off)
    smoothed = np.full_like(joints, np.nan)
    for number in range(joints.shape[1]):
        for instant in range(len(joints)):
            smoothed[instant, number] = smoothed_point(kept[:, number], instant, reach)
    return smoothed, kept, taken_out


def take_out_far_points(joints: "JointsInTime", off: "Metres") -> "tuple[JointsInTime, int]":
    """The points without those that are far off, and how many those were.

    Done twice, as a point far off also spoils what its neighbours say.
    """
    kept, taken_out = joints.copy(), 0
    for _ in range(OUTLIER_ROUNDS):
        far = [(number, instant)
               for number, instant in itertools.product(range(joints.shape[1]), range(len(joints)))
               if is_far_off(kept[:, number], instant, off)]
        for number, instant in far:
            kept[instant, number] = np.nan
        taken_out += len(far)
        if not far:
            break
    return kept, taken_out


def is_far_off(positions: "MovingPoint", instant: int, off: "Metres") -> bool:
    """Whether a point is not where its neighbours in time say it should be.

    positions: one joint through the window. off: metres that are always allowed; half of the usual
    step from picture to picture is allowed as well. False if there are too few neighbours.
    """
    # KNOWN ISSUE (2026-12-28): this drops the fast-moving ankle of the kicking foot at contact as
    # an outlier: its path there bends more than half a usual step allows.
    if np.isnan(positions[instant, 0]):
        return False
    neighbours = [other for other in known_instants(positions, instant, OUTLIER_REACH)
                  if other != instant]
    earlier = [other for other in neighbours if other < instant]
    later = [other for other in neighbours if other > instant]
    if len(neighbours) < OUTLIER_NEIGHBOURS or not earlier or not later:
        return False
    if neighbours[-1] - neighbours[0] < OUTLIER_SPAN:
        return False
    expected = np.median([point_between(positions, before, after, instant)
                          for before, after in itertools.product(earlier, later)], 0)
    steps = np.linalg.norm(np.diff(positions[neighbours], axis=0), axis=1)
    allowed = off + 0.5 * np.median(steps)
    return np.linalg.norm(positions[instant] - expected) > allowed


def known_instants(positions: "MovingPoint", instant: int, reach: int) -> list[int]:
    """The instants within `reach` of one, itself included, at which a point is known."""
    nearby = range(max(0, instant - reach), min(len(positions), instant + reach + 1))
    return [other for other in nearby if not np.isnan(positions[other, 0])]


def point_between(positions: "MovingPoint", before: int, after: int, instant: int) -> "Point3D":
    """Where a point would be at an instant if it went straight from one instant to another."""
    way = positions[after] - positions[before]
    return positions[before] + way * (instant - before) / (after - before)


def smoothed_point(positions: "MovingPoint", instant: int, reach: int) -> "Point3D":
    """A straight-to-curved fit through a point's near neighbours in time, read off at an instant.

    The point as it is where there are too few neighbours, or nan where it is not known.
    """
    nearby = known_instants(positions, instant, reach)
    if len(nearby) < 3 or not nearby[0] <= instant <= nearby[-1]:
        return positions[instant] if instant in nearby else np.full(3, np.nan)
    distance = (np.array(nearby) - instant) / (reach + 1)
    weights = np.sqrt((1 - np.abs(distance) ** 3) ** 3)
    # three points make a line, more a curve
    powers = [np.ones(len(nearby)), distance, distance ** 2][:3 if len(nearby) > 3 else 2]
    design = np.stack(powers, 1)
    fit = np.linalg.lstsq(design * weights[:, None], positions[nearby] * weights[:, None],
                          rcond=None)
    return fit[0][0]


# Which side is left -------------------------------------------------------------------------------

def name(tracks: "list[Track]", timings: "list[Timing]", times: "Times", fps: "FrameRate",
         joints: "JointsInTime") -> "tuple[JointsInTime, NDArray[np.int64], dict[str, float]]":
    """Settle which side is left, once for the whole window.

    It goes by the model's own names in every picture, the face, the knees, and shoulders against
    hips. Returns the joints with the right names, the order they were put in, and what each of
    these says for it, from -1 to 1.
    """
    names = {group: own_names_say(tracks, timings, times, fps, joints, group) for group in GROUPS}
    cues = cues_of_bodies(joints)

    def support(signs: tuple[int, int]) -> float:
        """What speaks for keeping (1) or exchanging (-1) the arms and the legs."""
        arms, legs = signs
        for_arms = names["arms"] + CUE_WEIGHT * cues["face"]
        for_legs = names["legs"] + CUE_WEIGHT * cues["knees"]
        return arms * for_arms + legs * for_legs + arms * legs * cues["twist"]

    arms, legs = max(itertools.product((1, -1), repeat=2), key=support)
    order = body3d.order(arms < 0, legs < 0)
    says = {"names, arms": arms * names["arms"], "names, legs": legs * names["legs"],
            "face": arms * cues["face"], "knees": legs * cues["knees"],
            "shoulders with hips": arms * legs * cues["twist"]}
    return joints[:, order], order, says


def own_names_say(tracks: "list[Track]", timings: "list[Timing]", times: "Times",
                  fps: "FrameRate", joints: "JointsInTime", group: str) -> float:
    """Whether the model's own names of the arms or legs fit the joints: 1 all, -1 none."""
    in_favour = total = 0.0
    for one, timing in zip(tracks, timings):
        for vote, weight in votes_of_view(one, timing, times, fps, joints, group):
            in_favour += weight * vote
            total += weight
    return in_favour / total if total else 0.0


def votes_of_view(one: Track, timing: "Timing", times: "Times", fps: "FrameRate",
                  joints: "JointsInTime", group: str) -> "Iterator[tuple[float, float]]":
    """For each picture and pair of joints: 1 if the model's names fit, -1 if not, and a weight."""
    speed, shift = timing
    picture_times = (one.c - shift) * speed / fps
    pairs = GROUPS[group]
    for picture, camera in enumerate(one.cam):
        instant = int(np.argmin(np.abs(times - picture_times[picture])))
        if abs(times[instant] - picture_times[picture]) > SAME_INSTANT / fps:
            continue
        for left, right in pairs:
            if np.isnan(joints[instant, [left, right], 0]).any():
                continue
            # `inner` is only there after sides.py
            exchanged = (getattr(one, "inner", one.swapped) if (left, right) == pairs[0]
                         else one.swapped)[group][picture]
            # the model's own names, before `steady`
            own = [right, left] if exchanged else [left, right]
            pixels, seen = camera.px(joints[instant, [left, right]]), one.xy[picture]
            as_named = np.linalg.norm(pixels - seen[own], axis=1).sum()
            other_way = np.linalg.norm(pixels - seen[own[::-1]], axis=1).sum()
            confidence = float(one.conf[picture][[left, right]].min())
            clearness = (confidence * abs(as_named - other_way)
                         / max(as_named + other_way, SMALLEST_DISTANCE))
            yield np.sign(other_way - as_named), clearness


class AnyoneInView:
    """One sure person, for body3d.sides: only what it says of the body itself is used."""

    people = [{"score": 1.0}]


def cues_of_bodies(joints: "JointsInTime") -> dict[str, float]:
    """What face, knees, and shoulders against hips ("twist") say of left and right: the mean over
    the instants with a whole trunk, from -1 to 1, or 0 if there is none."""
    cues = {"face": [], "knees": [], "twist": []}
    for body in joints:
        points = [None if np.isnan(point[0]) else point for point in body]
        turn = body3d.twist(points)
        if turn is None:
            continue
        signs = body3d.sides([AnyoneInView], {0: (0, (0, 0))}, points)
        for cue in ("face", "knees"):
            if cue in signs:
                cues[cue].append(signs[cue])
        cues["twist"].append(turn)
    return {cue: float(np.mean(values)) if values else 0.0 for cue, values in cues.items()}


# The pictures of one view -------------------------------------------------------------------------

class Shot:
    """Pictures, cameras and joints of one view around contact. Everything goes by offset.

    video, fps, pool    the film, its rate, and the processes that check cameras
    hosted  our hosted model, or None for ViTPose
    legs    pictures between two checks of the camera on the way out; None: only at the far end
    v       the view as given        shot, contact   its number and its contact frame
    lo, hi  the first and last offset the shot has
    start   the camera at contact    view   the same as a body3d.View
    box     the box round the 3D body at contact
    grey    all pictures read, grey  keep   those with joints to find, in colour
    cams    cameras                  facts  what the following of the background says of each
    joints  (pixels, confidences)    turns  how the crop was turned    toes   toe tips
    jobs    checks of cameras against the painted lines, under way
    stops   {-1 or 1: (offset, why the cameras stopped), "him -1" or "him +1": why he was lost}
    reach   {-1, 1: how far out the background has been followed}
    ready   tells waiting threads of new pictures; done: no more are coming; failed: why not
    """

    def __init__(self, video: "Any", v: "GivenView", body: "JointsInTime", fps: "FrameRate",
                 pool: "Executor", hosted: "Hosted | None" = None, legs: int | None = None) -> None:
        """video: anything with grab(frames), as finish.stored_video. body: the 17 joints of the 3D
        body at contact, metres, nan where not known."""
        self.hosted, self.legs = hosted, legs
        self.video, self.v, self.fps, self.pool = video, v, fps, pool
        self.shot, self.contact = v["shot"], v["frame"]
        first, last = v["range"][:2]
        self.lo, self.hi = first - self.contact, last - self.contact
        self.start = track.from_json(v["camera"])
        self.view = body3d.View(dict(shot=v["shot"], people=[], camera=v["camera"],
                                     score=v["score"]))
        # without joints that cannot be his
        pixels = self.view.px(body[body3d.own(body)])
        self.box = around(pixels, np.ones(len(pixels)), CONTACT_BOX_MARGIN)
        self.cams, self.grey, self.joints = {0: self.start}, {}, {}
        self.jobs, self.stops, self.facts = {}, {}, {}
        self.reach = {-1: 0, 1: 0}
        self.keep, self.turns, self.toes = {}, {}, {}
        self.ready, self.failed = threading.Condition(), None

    def look(self, back: "Offset", ahead: "Offset", wanted: "set[Offset]") -> None:
        """Read the pictures out to `back` and `ahead`, follow the background through them, and ask
        for the checks of the cameras. wanted: the offsets whose pictures are kept in colour."""
        try:
            self.look_one_way(-1, max(back, self.lo), wanted)
            self.look_one_way(1, min(ahead, self.hi), wanted)
        except Exception as error:  # noqa: BLE001
            self.failed = "failed: %s" % str(error)[:LONGEST_FAILURE]
        with self.ready:
            self.done = True
            self.ready.notify_all()

    def look_one_way(self, side: int, end: "Offset", wanted: "set[Offset]") -> None:
        """`look` on one side of contact. side: -1 before, 1 after. end: how far to go."""
        near = self.reach[side]
        if side * (end - near) <= 0 or side in self.stops:
            return
        offsets_to_read = list(range(near + side, end + side, side))
        pictures = self.read_pictures(offsets_to_read, wanted)
        margin = HIDDEN_MARGIN * max(self.box[2] - self.box[0], self.box[3] - self.box[1])
        hide = self.box + np.array([-margin, -margin, margin, margin])
        if self.legs:
            offsets_to_read, near = self.leg_by_leg(offsets_to_read, near, side, pictures, hide)
            if not offsets_to_read:         # a check was refused on the way: no further here
                self.reach[side] = near
                return
        cameras, facts, why = self.follow_background(near, offsets_to_read, hide)
        self.cams.update(dict(zip(offsets_to_read, cameras[1:])))
        self.facts.update(dict(zip(offsets_to_read, facts[1:])))
        self.reach[side] = end
        if why:
            self.stops[side] = (offsets_to_read[len(cameras) - 1], why)
        last = near + side * (len(cameras) - 1)
        if last != near:
            self.jobs[last] = self.check_camera(pictures[last], self.cams[last])

    def read_pictures(self, offsets_to_read: "list[Offset]", wanted: "set[Offset]",
                      ) -> "dict[Offset, ColourImage]":
        """Read pictures from the film, and the one at contact with the first of them."""
        with_contact = offsets_to_read if 0 in self.grey else [0, *offsets_to_read]
        frames = self.video.grab([self.contact + offset for offset in with_contact])
        pictures = {frame - self.contact: at_full_size(picture)
                    for frame, picture in frames.items()}
        with self.ready:
            for offset, picture in pictures.items():
                self.grey[offset] = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
                if offset in wanted or offset == 0:
                    self.keep[offset] = picture
            self.ready.notify_all()
        return pictures

    def follow_background(self, near: "Offset", onwards: "list[Offset]", hide: "Box",
                          ) -> "tuple[list[Camera], list[dict[str, Any]], str | None]":
        """The cameras from one picture on through others: see ptz_track.follow. near: the offset
        whose camera is known. hide: the box that is not background."""
        pictures = [self.grey[offset] for offset in (near, *onwards)]
        return track.follow(pictures, self.cams[near], hide)

    def check_camera(self, picture: "ColourImage", camera: "Camera") -> "Future[Anchor]":
        """Have a camera checked against the painted lines, in another process."""
        return self.pool.submit(track.anchor, picture, track.to_json(camera))

    def leg_by_leg(self, onwards: "list[Offset]", near: "Offset", side: int,
                   pictures: "dict[Offset, ColourImage]", hide: "Box",
                   ) -> "tuple[list[Offset], Offset]":
        """Follow the background up to the last leg, with a check of the camera after each.

        After each leg an accepted check becomes the camera the next leg starts from, and its
        correction is spread over the leg. A check that is not accepted changes nothing; one that
        is `off` ends this side (`settled` cuts it back). Every check is kept for the report.
        side is not used. Returns what is left to follow, and where from.
        """
        while len(onwards) > self.legs:
            leg = onwards[:self.legs]
            end = leg[-1]
            cameras, facts, why = self.follow_background(near, leg, hide)
            if why:             # `look_one_way` meets the same end and notes it
                break
            cameras = dict(zip([near, *leg], cameras))
            self.jobs[end] = self.check_camera(pictures[end], cameras[end])
            anchor = self.jobs[end].result()
            if is_accepted(anchor):
                fixed = {near: cameras[near], end: track.from_json(anchor["camera"])}
                cameras = track.correct(cameras, fixed)
            self.cams.update({offset: cameras[offset] for offset in leg})
            self.facts.update(dict(zip(leg, facts[1:])))
            onwards, near = onwards[self.legs:], end
            if self.off(anchor):
                return [], near
        return onwards, near

    @staticmethod
    def off(anchor: "Anchor") -> bool:
        """Enough painted lines to judge by, and they are too far from where the camera puts
        them."""
        return anchor["markings"] >= ENOUGH_LINES and anchor["pull_px"] > track.MOST_PULL

    def __getitem__(self, offset: "Offset") -> "ColourImage":
        """The picture at an offset, as soon as it has been read. Raises KeyError without one."""
        def is_settled() -> bool:
            """Whether the picture is there or will not come."""
            return offset in self.keep or self.failed or getattr(self, "done", False)

        with self.ready:
            self.ready.wait_for(is_settled, LONGEST_READ)
            if offset not in self.keep:
                raise KeyError(self.failed or "picture %+d is missing" % offset)
            return self.keep[offset]

    def people(self, order: "list[Offset]") -> None:
        """Find his joints along `order` (offsets outwards), going on from those already there."""
        side = np.sign(order[-1]) if order else 0
        on_this_side = [offset for offset in self.joints if offset * side >= 0]
        if on_this_side:
            furthest = self.joints[max(on_this_side, key=abs)]
            first, box = furthest[0], around(*furthest)
        else:
            first, box = None, self.box
        to_do = [offset for offset in order if offset not in self.joints]
        if self.hosted:
            found, why = follow(self, to_do, box, first, self.hosted.look,
                                chosen=self.hosted.chosen)
            # its best turn says nothing about how ViTPose, which finds the toes, sees him best
            self.turns.update(dict.fromkeys(found))
        else:
            found, why = follow(self, to_do, box, first, turns=self.turns)
        self.joints.update(found)
        if why:
            self.stops.setdefault("him %+d" % side, why)

    def outwards(self, order: "list[Offset]") -> None:
        """`people` both ways from contact.

        The hosted model is slow to answer but takes many calls at once: there the two ways go side
        by side, once contact itself is done.
        """
        before = [offset for offset in reversed(order) if offset < 0]
        at_contact = [offset for offset in order if offset == 0]
        after = [offset for offset in order if offset > 0]
        if not self.hosted:
            self.people(at_contact + before)
            self.people(after)
            return
        self.people(at_contact)
        with ThreadPoolExecutor(2) as workers:
            both_ways = [workers.submit(self.people, way) for way in (before, after)]
            for one_way in both_ways:
                one_way.result()

    def settled(self) -> "tuple[dict[Offset, Camera], dict[Offset, Anchor]]":
        """The cameras after the checks, and what the checks say.

        They are pulled onto the painted lines where a check was accepted. They are cut off where
        good lines say otherwise: half-way to there, or, with checks on the way, at the last one
        accepted.
        """
        fixed, checked, cameras = {0: self.start}, {}, dict(self.cams)
        for offset in sorted(self.jobs, key=abs):
            anchor = self.jobs[offset].result()
            checked[offset] = {key: anchor[key]
                               for key in ("accepted", "markings", "line_px", "pull_px")}
            if is_accepted(anchor):
                fixed[offset] = track.from_json(anchor["camera"])
            elif self.off(anchor):
                why = "the painted lines are %.0f px off" % anchor["pull_px"]
                self.stops.setdefault(int(np.sign(offset)), (offset, why))
                last = self.last_good_offset(offset, fixed)
                cameras = {other: camera for other, camera in cameras.items()
                           if not (other * offset > 0 and abs(other) > last)}
        fixed = {offset: camera for offset, camera in fixed.items() if offset in cameras}
        return track.correct(cameras, fixed), checked

    def last_good_offset(self, wrong: "Offset", fixed: "dict[Offset, Camera]") -> int:
        """How many pictures from contact the cameras can be kept if the one at `wrong` is off."""
        half_way = abs(wrong) // 2
        if not self.legs:
            return half_way
        return max((abs(offset) for offset in fixed if offset * wrong > 0), default=half_way)

    def clock(self) -> "tuple[dict[Offset, int], set[Offset]]":
        """This view's clock, from how much changes round him: see the function `clock`."""
        with_joints, change = sorted(self.joints), {}
        for offset in sorted(offset for offset in self.grey if offset - 1 in self.grey):
            nearest = min(with_joints, key=lambda other: abs(other - offset))
            columns, rows = surroundings(self.joints[nearest][0])
            difference = cv2.absdiff(self.grey[offset][rows, columns],
                                     self.grey[offset - 1][rows, columns])
            change[offset] = float(difference.mean())
        return clock(change)


def at_full_size(picture: "ColourImage") -> "ColourImage":
    """A picture at 1920x1080, enlarged or shrunk if it is not."""
    width, height = FULL_SIZE
    if picture.shape[:2] == (height, width):
        return picture
    return cv2.resize(picture, FULL_SIZE, interpolation=cv2.INTER_CUBIC)


def is_accepted(anchor: "Anchor") -> bool:
    """Whether a check of a camera passed the chain's rule and gave a better camera."""
    return bool(anchor["accepted"] and anchor["camera"])


def surroundings(xy: "PixelPoints") -> tuple[slice, slice]:
    """The columns and rows of the picture round his joints (pixels)."""
    top_left, bottom_right = xy.min(0), xy.max(0)
    margin = HIDDEN_MARGIN * (bottom_right - top_left).max()
    width, height = FULL_SIZE
    edges = np.clip([*(top_left - margin), *(bottom_right + margin)], 0,
                    [width - 1, height - 1] * 2)
    left, top, right, bottom = (int(edge) for edge in edges)
    return slice(left, right + 1), slice(top, bottom + 1)


def offsets(back: "Offset", ahead: "Offset", dense: int = DENSE, step: int = SPARSE,
            ) -> "list[Offset]":
    """The pictures looked at: every one near contact, fewer further out, and both ends."""
    return [offset for offset in range(back, ahead + 1)
            if abs(offset) <= dense or (abs(offset) - dense) % step == 0
            or offset in (back, ahead)]


# The whole of step 7 ------------------------------------------------------------------------------

def refuse(why: str, views: "Iterable[Row]" = (), **more: "Any") -> "MotionEvent":
    """The event when there is no motion. views: a row for each. more: further keys."""
    return dict(verdict="refused", why=[why], names=NAMES, times=[], joints=None,
                views=list(views), checks={}, **more)


def build(video: "Any", views: "list[GivenView]", body: "BodyEvent", pool: "Executor",
          fps: "FrameRate | None" = None,
          true: "dict[ShotNumber, dict[Offset, tuple[CameraDict, float]]] | None" = None,
          motion: str = "vitpose", sides: str = "view", before: "Seconds" = BEFORE,
          after: "Seconds" = AFTER) -> "MotionEvent":
    """`make`, with the joints from ViTPose or from a hosted model.

    motion: "vitpose", a name in HOSTED_MODELS or a Roboflow model id; with a hosted model the
    event also says so, in `motion_pose`. sides: "view", left and right without jumps view by view;
    "window", from all views over the whole window (sides.py). before, after: the window, in seconds
    of real time either side of contact. The others are those of `make`.
    """
    hosted = None if motion == "vitpose" else Hosted(motion)
    event = make(video, views, body, pool, fps, true, hosted, sides, before, after)
    about_model = dict(motion_pose=hosted.facts()) if hosted else {}
    return dict(event, **about_model, **body3d.left_out(body))


class WindowAsked:
    """What `make` was asked for, and what it notes on the way.

    shots   the Shots in use         fps          pictures a second
    back, ahead     the offsets of the window at full speed
    where   about where he is        true         cameras and clocks to use instead of our own
    sides   "view" or "window"       dropped      {shot: why it is not used}
    spent   {step: seconds}, for the event        toe_jobs, toe_worker   toes, asked meanwhile
    """

    def __init__(self, shots: "list[Shot]", fps: "FrameRate", back: "Offset", ahead: "Offset",
                 where: "Point3D", sides: str,
                 true: "dict[ShotNumber, dict[Offset, tuple[CameraDict, float]]] | None",
                 dropped: "dict[ShotNumber, str]") -> None:
        self.shots = shots
        self.fps = fps
        self.back, self.ahead = back, ahead
        self.where = where
        self.sides = sides
        self.true = true
        self.dropped = dropped
        self.spent = {}
        self.toe_worker, self.toe_jobs = ThreadPoolExecutor(1), []


class SolvedWindow:
    """The body at every instant of a window, and what it was made from.

    tracks, timings, facts   the views used, their timings, and what `speeds` said of them
    times    seconds             settled   what sides.py settled, or None if it was not asked
    joints, used, views, misses, trust     as `bodies` returns them
    says     what speaks for left being left, once `name_sides` has settled it
    """

    def __init__(self, tracks: list[Track], timings: "list[Timing]", facts: "dict[str, Any]",
                 times: "Times", settled: "dict[str, Any] | None",
                 solved: "tuple[Any, ...]") -> None:
        """solved: the five values of `bodies`."""
        self.tracks = tracks
        self.timings = timings
        self.facts = facts
        self.times = times
        self.settled = settled
        self.joints, self.used, self.views, self.misses, self.trust = solved
        self.says = None

    def name_sides(self, fps: "FrameRate") -> None:
        """Settle which side is left (`name`) and put the joints in that order."""
        self.joints, order, self.says = name(self.tracks, self.timings, self.times, fps,
                                             self.joints)
        self.used = self.used[:, order]


def make(video: "Any", views: "list[GivenView]", body: "BodyEvent", pool: "Executor",
         fps: "FrameRate | None" = None,
         true: "dict[ShotNumber, dict[Offset, tuple[CameraDict, float]]] | None" = None,
         hosted: "Hosted | None" = None, sides: str = "view", before: "Seconds" = BEFORE,
         after: "Seconds" = AFTER) -> "MotionEvent":
    """The body3d_seq event. Never raises for want of data: it refuses.

    views: [{shot, frame (contact), range [first, last], camera, score}]. body: the body3d event.
    true: for scoring only, {shot: {offset: (camera, real time in pictures)}} to use instead of our
    own cameras and speeds. hosted: the model for the joints, or None for ViTPose.
    """
    started = time.time()
    fps = fps or video.fps
    if not body or not body.get("joints"):
        return refuse("no 3D body at contact to start from")
    if len(views) < LEAST_VIEWS:
        return refuse("only %d view with a camera; at least 2 are needed" % len(views))
    at_contact = points_as_array(body["joints"])
    chosen, dropped = one_view_a_camera(views, body)
    if len(chosen) < LEAST_VIEWS:
        return refuse("all views are from one camera", unused_rows(views, dropped))
    copies = [dict(shot=shot, used=False, why=why) for shot, why in dropped.items()]
    nobody_left = body3d.nobody_left(at_contact)
    if nobody_left:
        return refuse(nobody_left, unused_rows(views, dropped))
    legs = round(CHECK_EVERY * fps) if before > BEFORE or after > AFTER else None
    shots = [Shot(video, view, at_contact, fps, pool, hosted, legs)
             for view in sorted(chosen, key=lambda view: view["shot"])]
    asked = WindowAsked(shots, fps, -round(before * fps), round(after * fps),
                        np.nanmean(at_contact[FIRST_BODY_JOINT:], 0), sides, true, dropped)
    try:
        look_at_shots(dict.fromkeys(shots, (asked.back, asked.ahead)))
    except (pose.PoseError, KeyError) as error:
        return refuse("no joints: %s" % str(error)[:LONGEST_FAILURE])
    asked.spent["pictures, cameras and joints"] = seconds_since(started)
    ask_toes_meanwhile(asked)
    solved = solve_window(asked)
    if solved is None:
        return refuse("fewer than 2 directions left", describe(shots, None, dropped, {}) + copies,
                      seconds=seconds_since(started))
    event = event_of_window(asked, solved, at_contact)
    trust = dict(zip([one.shot for one in solved.tracks], solved.trust))
    event["views"] = describe(shots, event.pop("rows"), dropped, trust) + copies
    moved = event["checks"].get("same body as at contact", {}).get("value")
    event.update(seconds=seconds_since(started), spent=asked.spent,
                 crops=sum(len(shot.joints) for shot in shots), fps=fps, contact_moved_cm=moved)
    return event


def seconds_since(started: float, digits: int = 1) -> "Seconds":
    """Seconds since a moment of time.time(), rounded for the event."""
    return round(time.time() - started, digits)


def points_as_array(points: "list[list[float] | None]") -> "Points3D":
    """Points of an event as an array, nan for those that are None."""
    return np.array([[np.nan] * 3 if point is None else point for point in points], float)


def one_view_a_camera(views: "list[GivenView]", body: "BodyEvent",
                      ) -> "tuple[list[GivenView], dict[ShotNumber, str]]":
    """Of views from one camera, the one that fits the body at contact best.

    Returns those views, best first, and why each other shot is left out.
    """
    misfits = {row["shot"]: row.get("miss_pct") or WORST_FIT_PERCENT for row in body["views"]}

    def misfit_of(view: "GivenView") -> float:
        """How far the body at contact is off in a view; the worst there is if it was not used."""
        return misfits.get(view["shot"], WORST_FIT_PERCENT)

    chosen, dropped = [], {}
    for view in sorted(views, key=misfit_of):
        twin = next((other for other in chosen if is_same_camera(other, view)), None)
        if twin is None:
            chosen.append(view)
        else:
            kind = "shot %d" if isinstance(twin["shot"], int) else "%s"
            dropped[view["shot"]] = "the same camera as " + kind % twin["shot"]
    return chosen, dropped


def is_same_camera(view: "GivenView", other: "GivenView") -> bool:
    """Whether two views are from one place."""
    way = np.subtract(view["camera"]["position"], other["camera"]["position"])
    return np.linalg.norm(way) < SAME_PLACE


def unused_rows(views: "list[GivenView]", dropped: "dict[ShotNumber, str]") -> "list[Row]":
    """The rows of an event that uses no view. dropped: why some were left out."""
    return [dict(shot=view["shot"], used=False, why=dropped.get(view["shot"])) for view in views]


def look_at_shots(windows: "dict[Shot, tuple[Offset, Offset]]") -> None:
    """Find the cameras and the joints of shots, side by side. windows: (back, ahead) for each."""
    with ThreadPoolExecutor(2 * len(windows)) as workers:
        wanted = {shot: offsets_to_look_at(shot, back, ahead)
                  for shot, (back, ahead) in windows.items()}
        for shot, (back, ahead) in windows.items():
            shot.done = False
            workers.submit(shot.look, back, ahead, set(wanted[shot]))
        waiting = [workers.submit(shot.outwards, wanted[shot]) for shot in windows]
        for job in waiting:
            job.result()


def offsets_to_look_at(shot: "Shot", back: "Offset", ahead: "Offset") -> "list[Offset]":
    """The offsets at which his joints are looked for.

    On a side where the following of the background has stopped before, `look` reads no more: there
    only the pictures already read.
    """
    return [offset for offset in offsets(max(back, shot.lo), min(ahead, shot.hi))
            if int(np.sign(offset)) not in shot.stops or offset in shot.keep]


def ask_toes_meanwhile(asked: WindowAsked) -> None:
    """Ask for toes in the background: they change nothing until the body is finished."""
    asked.toe_jobs.append(asked.toe_worker.submit(timed, ask_toes, asked.shots))


def solve_window(asked: WindowAsked) -> SolvedWindow | None:
    """The body over the window, from the views that fit each other; None if they are too few.

    Slow views are read further out once. The view that fits worst is dropped, one at a time.
    """
    started, further_out = time.time(), "further out in the slow views"
    tracks, has_looked_further = tracks_of(asked, asked.shots), False
    while True:
        if len(tracks) < LEAST_VIEWS or not has_two_places([one.pos for one in tracks]):
            return None
        known = [(1.0, 0.0)] * len(tracks) if asked.true else None
        timings, facts = speeds(tracks, asked.fps, asked.where, known)
        timings = against_real_speed(timings)
        if not has_looked_further:
            has_looked_further = True
            windows = wider_windows(asked, tracks, timings)
            if windows:
                looking = time.time()
                look_at_shots(windows)
                ask_toes_meanwhile(asked)
                asked.spent[further_out] = seconds_since(looking)
                tracks = tracks_of(asked, [one.owner for one in tracks])
                continue
        solved = solve_tracks(asked, tracks, timings, facts)
        misfit = worst_misfit(solved)
        if misfit is None:
            break
        view, miss = misfit
        asked.dropped[tracks[view].shot] = "does not fit the other views (%.0f cm off)" % (
            100 * miss)
        tracks = tracks_of(asked, [one.owner for one in tracks[:view] + tracks[view + 1:]])
    solved.name_sides(asked.fps)
    asked.spent["speeds and 3D"] = round(
        time.time() - started - asked.spent.get(further_out, 0), 1)
    return solved


def tracks_of(asked: WindowAsked, shots: "list[Shot]") -> list[Track]:
    """The Tracks of shots, left and right without jumps. Shots with too few pictures are
    dropped."""
    tracks = []
    for shot in shots:
        readings, repeated = shot.clock()
        cameras = {offset: track.to_json(camera) for offset, camera in shot.settled()[0].items()}
        if asked.true:
            given = asked.true[shot.shot]
            cameras = {offset: camera for offset, (camera, _) in given.items()}
            readings = {offset: reading for offset, (_, reading) in given.items()}
        one = Track(dict(shot=shot.shot, score=shot.v["score"], joints=shot.joints,
                         cameras=cameras, clock=readings))
        one.owner, one.same = shot, repeated
        if len(one.k) < FEWEST_PICTURES:
            why = "only %d pictures with a camera and joints" % len(one.k)
            asked.dropped[shot.shot] = why
            continue
        one.steady()
        tracks.append(one)
    return tracks


def against_real_speed(timings: "list[Timing]") -> "list[Timing]":
    """The timings against the fastest view, if the first shot was itself slowed down."""
    fastest = max(speed for speed, _ in timings)
    if fastest > FASTEST_VIEW:
        return [(speed / fastest, shift) for speed, shift in timings]
    return timings


def wider_windows(asked: WindowAsked, tracks: list[Track], timings: "list[Timing]",
                  ) -> "dict[Shot, tuple[Offset, Offset]]":
    """The slow replays, with how far out they must be read to cover the same time."""
    windows = {}
    for one, (speed, shift) in zip(tracks, timings):
        if speed < SLOW_VIEW:
            wider = round(asked.back / speed + shift), round(asked.ahead / speed + shift)
            if wider != (asked.back, asked.ahead):
                windows[one.owner] = wider
    return windows


def solve_tracks(asked: WindowAsked, tracks: list[Track], timings: "list[Timing]",
                 facts: "dict[str, Any]") -> SolvedWindow:
    """The body at every instant from these views, left and right settled as asked."""
    times = np.arange(asked.back, asked.ahead + 1) / asked.fps
    if asked.sides == "window":
        settled = window.settle(tracks, timings, times, asked.fps, asked.where, GROUPS, LIMB,
                                camera_at, GAP)
        solved = bodies(tracks, timings, times, asked.fps, asked.where, window.FIRM)
    else:
        settled = None
        solved = bodies(tracks, timings, times, asked.fps, asked.where)
    return SolvedWindow(tracks, timings, facts, times, settled, solved)


def worst_misfit(solved: SolvedWindow) -> "tuple[int, Metres] | None":
    """The view to leave out because it does not fit the others, with its middle miss in metres.

    None if all fit, or if too little would be left without it.
    """
    middle_misses = [float(np.median(misses)) if misses else NO_MISS_KNOWN
                     for misses in solved.misses]
    worst = int(np.argmax(middle_misses))
    rest = solved.tracks[:worst] + solved.tracks[worst + 1:]
    # "not >", because a middle miss that is not-a-number must not drop the view; "<=" would
    if not middle_misses[worst] > WORST_VIEW or len(rest) < LEAST_VIEWS:
        return None
    if not has_two_places([one.pos for one in rest]):
        return None
    return worst, middle_misses[worst]


def event_of_window(asked: WindowAsked, solved: SolvedWindow, at_contact: "Points3D",
                    ) -> "MotionEvent":
    """The event of a solved window, its `rows` not yet put into `views`.

    at_contact: the joints of the 3D body at contact, metres.
    """
    tips, toe_note = toes_or_none(asked, solved)
    event = report(solved.tracks, solved.timings, solved.facts, solved.times, asked.fps,
                   solved.joints, solved.used, solved.views, solved.misses, solved.trust,
                   solved.says, at_contact, tips)
    event["toe_note"] = toe_note
    if solved.settled is not None:
        add_doubts_of_sides(event, solved, asked.fps)
    return event


def toes_or_none(asked: WindowAsked, solved: SolvedWindow,
                 ) -> "tuple[tuple[ToesInTime, ViewCounts], str | None]":
    """The toes as `toes` returns them, or none and why: never at the cost of the body."""
    started, spent = time.time(), asked.spent
    tips = (np.full((len(solved.times), 2, 3), np.nan), np.zeros((len(solved.times), 2), int))
    note = None
    try:
        jobs = [job.result() for job in asked.toe_jobs]
        spent["waiting for toes"] = seconds_since(started, 2)
        spent["toes, meanwhile"] = round(sum(seconds for _, seconds in jobs), 2)
        tips = toes(solved.tracks, solved.timings, solved.times, asked.fps, asked.where,
                    solved.joints, solved.trust)
    except Exception as error:  # noqa: BLE001
        note = str(error)[:LONGEST_TOE_NOTE]
    spent["toes, added"] = seconds_since(started, 2)
    return tips, note


def add_doubts_of_sides(event: "MotionEvent", solved: SolvedWindow, fps: "FrameRate") -> None:
    """Add what sides.py says of left and right to an event, and lower its verdict for doubts."""
    doubtful = {group: window.stretches(solved.tracks, solved.timings, solved.times, fps,
                                        solved.joints, pairs, group)
                for group, pairs in GROUPS.items()}
    shown = np.array([points_as_array(body) for body in event["joints"] or []], float)
    shown = shown.reshape(-1, JOINT_COUNT, 3)
    lost = {group: window.holes(np.array(event["times"][:len(shown)]), shown, GROUPS[group],
                                about["turns"]) for group, about in solved.settled.items()}
    event["sides"] = dict(how="window", **solved.settled, doubtful=doubtful, lost=lost)
    if any(doubtful.values()):
        stretches = {group: found for group, found in doubtful.items() if found}
        add_doubt(event, "left and right may be exchanged for a stretch: %s" % stretches)
    if lost.get("legs"):
        add_doubt(event, "knees or ankles are lost where a view changes left and right, the legs "
                         "may change places there: %s" % lost["legs"])
    if event["verdict"] != "refused" and event["peak_foot_speed"] < window.STILL:
        refuse_still_foot(event)


def add_doubt(event: "MotionEvent", why: str) -> None:
    """Add a reason to an event; a good one is then only rough."""
    event["why"].append(why)
    if event["verdict"] == "good":
        event["verdict"] = "rough"


def refuse_still_foot(event: "MotionEvent") -> None:
    """Take the body out of an event whose kicking foot hardly moves: it was not followed."""
    why = ("the kicking foot was not followed near contact: %.1f m/s at most"
           % event["peak_foot_speed"])
    for toe_name in pose.TOE_NAMES:
        event[toe_name] = [None] * len(event["times"])
    event.update(joints=None, kicking_foot_at_contact=None, verdict="refused",
                 why=[why, *event["why"]])


def timed(function: "Callable[..., Any]", *arguments: "Any") -> "tuple[Any, Seconds]":
    """What a function returns, whatever that is, and how long it took."""
    started = time.time()
    return function(*arguments), time.time() - started


# The report: the views ----------------------------------------------------------------------------

def describe(shots: "list[Shot]", rows: "dict[ShotNumber, Row] | None",
             dropped: "dict[ShotNumber, str]", trust: "dict[ShotNumber, float]") -> "list[Row]":
    """What the event says of every shot, used or not.

    rows: what `report` says of those that are used. dropped: why others are not. trust is not
    used: it is in the rows.
    """
    return [{**row_of_shot(shot, rows, dropped), **(rows or {}).get(shot.shot, {})}
            for shot in shots]


def row_of_shot(shot: "Shot", rows: "dict[ShotNumber, Row] | None",
                dropped: "dict[ShotNumber, str]") -> "Row":
    """What is known of a shot whether it is used or not. The arguments are those of `describe`."""
    stopped = [("%+d: %s" % stop if isinstance(stop, tuple) else stop)
               for stop in shot.stops.values()]
    anchors = shot.settled()[1] if shot.jobs else {}
    accepted = sum(anchor["accepted"] for anchor in anchors.values())
    return dict(shot=shot.shot, used=bool(rows and shot.shot in rows), why=dropped.get(shot.shot),
                contact=shot.contact, stopped=stopped,
                camera=dict(first=min(shot.cams), last=max(shot.cams),
                            lines_checked=len(anchors), lines_accepted=accepted,
                            anchors={str(offset): anchor for offset, anchor in anchors.items()}))


def pictures_shown(one: Track, cameras: "dict[Offset, Camera]", readings: "ClockReadings",
                   ) -> "list[Offset | None]":
    """The offset of the picture to show at each instant, or None if none is near.

    Any picture with a camera will do, not only those with joints. readings: the clock readings of
    the instants.
    """
    clock_readings = one.owner.clock()[0]
    shown = []
    for reading in readings:
        # of two pictures as near in time, the one nearer to contact
        distances = {offset: (abs(clock_readings.get(offset, NO_CLOCK) - reading), abs(offset))
                     for offset in cameras}
        nearest = min(distances, key=distances.get)
        shown.append(nearest if distances[nearest][0] <= SHOWN_WITHIN else None)
    return shown


def pack(camera: "Camera") -> list[float]:
    """Position 3, rotation by rows 9, focal, k1: what the page draws with."""
    return [*body3d.rounded_numbers(camera.position, 5),
            *body3d.rounded_numbers(np.ravel(camera.rotation), 7),
            round(float(camera.focal), 2), round(float(camera.k1), 6)]


def limb_speed(tracks: list[Track], timings: "list[Timing]", fps: "FrameRate",
               ) -> "dict[ShotNumber, float | None]":
    """A cross-check of the speeds that uses no other view's lines of sight.

    How fast the ankles, knees and wrists move in each view, in body sizes a picture, against the
    first view over the same stretch of time. Views from other sides see other parts of the
    movement, so it is only a rough number.
    """
    shortest, longest = LIMB_SPEED_WINDOW
    covered = [min(-(one.c[0] - shift), one.c[-1] - shift) * speed / fps
               for one, (speed, shift) in zip(tracks, timings)]
    half = max(min(longest, *covered), shortest)
    paces = [pace_of_limbs(one, timing, fps, half) for one, timing in zip(tracks, timings)]
    first_speed, first_pace = timings[0][0], paces[0]
    return {one.shot: round(first_speed * pace / first_pace, 2) if pace and first_pace else None
            for one, pace in zip(tracks, paces)}


def pace_of_limbs(one: Track, timing: "Timing", fps: "FrameRate", half: "Seconds",
                  ) -> float | None:
    """How far arms and legs move against the trunk in a view, in body sizes a new picture.

    half: the seconds either side of contact that count. None with too few pictures.
    """
    speed, shift = timing
    picture_times = (one.c - shift) * speed / fps
    paces = []
    for picture in range(1, len(one.k)):
        if abs(picture_times[picture]) <= half:
            here, before = one.xy[picture], one.xy[picture - 1]
            moved = (here[ELBOWS_TO_ANKLES] - here[FIRST_BODY_JOINT:].mean(0)
                     - before[ELBOWS_TO_ANKLES] + before[FIRST_BODY_JOINT:].mean(0))
            paces.append(np.median(np.linalg.norm(moved, axis=1)) / body_size(here)
                         / (one.c[picture] - one.c[picture - 1]))
    return float(np.mean(paces)) if len(paces) >= LIMB_SPEED_PICTURES else None


# The report ---------------------------------------------------------------------------------------

def report(tracks: list[Track], timings: "list[Timing]", facts: "dict[str, Any]", times: "Times",
           fps: "FrameRate", joints: "JointsInTime", used: "ViewCounts", views: list[list[int]],
           misses: "list[list[Metres]]", trust: list[float], says: dict[str, float],
           at_contact: "Points3D", tips: "tuple[ToesInTime, ViewCounts]") -> "MotionEvent":
    """The event: the body smoothed over time, the checks and the verdict.

    facts: what `speeds` said. used, views, misses, trust: see `bodies`. says: see `name`.
    at_contact: the joints of the 3D body at contact, metres. tips: see `toes`.
    `rows` in the event, {shot: row}, is for `describe`.
    """
    stretch = stretch_around_contact(joints, times)
    if stretch is None:
        return dict(refuse("no body at contact in the sequence"), rows={})
    joints, used, views, times = joints[stretch], used[stretch], views[stretch], times[stretch]
    raw = joints
    joints, _, taken_out = smooth(raw)
    toe_points = toes_that_fit(smooth(tips[0][stretch])[0], joints)
    shake = shake_in_cm(raw)
    foot_speeds = {ankle: speed_of_point(joints[:, ankle], fps) for ankle in ANKLES}
    peaks = {ankle: peak_speed(speed, times) for ankle, speed in foot_speeds.items()}
    foot = kicking_foot(peaks)
    limbs = limbs_over_time(joints)
    limb_changes = changes_of_limbs(limbs)
    percents = {one.shot: miss_in_percent(misses_of_view)
                for one, misses_of_view in zip(tracks, misses) if misses_of_view}
    view_counts = [len(views_now) for views_now in views]
    height = standing_height(joints, limbs)
    checks = {**check_window(times, view_counts, percents, joints),
              **check_limbs(limbs, limb_changes),
              **check_shake(shake),
              **check_names(says),
              **check_speeds(facts["first"], peaks[foot]),
              **check_against_contact(joints, times, at_contact),
              **check_build(joints, height)}
    failed = [name_of_check for name_of_check, check in checks.items() if check["ok"] is False]
    hopeless = reasons_to_refuse(times, percents, limb_changes, height, shake)
    rows = rows_of_tracks(tracks, timings, times, fps, misses, trust, percents, facts["first"])
    return dict(verdict="refused" if hopeless else "rough" if failed else "good",
                why=hopeless + [reason_against(name_of_check, checks[name_of_check])
                                for name_of_check in failed],
                names=NAMES, times=body3d.rounded_numbers(times, 4),
                joints=None if hopeless else [plain_points(body) for body in joints],
                **{toe_name: [None] * len(times) if hopeless else plain_points(toe_points[:, side])
                   for side, toe_name in enumerate(pose.TOE_NAMES)},
                toe_views=tips[1][stretch].tolist(),
                kicking_foot_at_contact=(None if hopeless
                                         else struck(joints, toe_points, times, foot)),
                n_views=view_counts, joint_views=used.tolist(), kicking_foot=NAMES[foot],
                # a speed needs the instant before: the first has none
                foot_speed=[None, *(None if np.isnan(speed) else round(float(speed), 1)
                                    for speed in foot_speeds[foot])],
                peak_foot_speed=round(peaks[foot], 1), taken_out=taken_out,
                pair_miss_cm=facts["pair_miss_cm"], reference_shot=tracks[0].shot, checks=checks,
                rows=rows)


def reason_against(name_of_check: str, check: "body3d.Check") -> str:
    """Why a check is not met, in words."""
    return "%s: %s (should be %s)" % (name_of_check, check["value"], check["limit"])


def plain_points(points: "Points3D") -> "list[list[float] | None]":
    """Points for the event, to the millimetre, None where not known."""
    return [None if np.isnan(point[0]) else body3d.rounded_numbers(point, 3) for point in points]


def instant_of_contact(times: "Times") -> int:
    """The place of the instant nearest to contact."""
    return int(np.argmin(np.abs(times)))


def stretch_around_contact(joints: "JointsInTime", times: "Times") -> slice | None:
    """The instants round contact without a hole of LONGEST_HOLE or more, or None if there is no
    body at contact."""
    has_body = (~np.isnan(joints[:, FIRST_BODY_JOINT:, 0])).sum(1) >= BODY_THERE
    first = last = instant_of_contact(times)
    # KNOWN ISSUE (2026-12-28): with contact at the very first instant this slice is empty, and the
    # step refuses although there may be a body.
    if not has_body[first - 1:first + 2].any():
        return None
    while first > 0 and has_body[max(0, first - LONGEST_HOLE):first].any():
        first -= 1
    while last < len(times) - 1 and has_body[last + 1:last + 1 + LONGEST_HOLE].any():
        last += 1
    while not has_body[first]:
        first += 1
    while not has_body[last]:
        last -= 1
    return slice(first, last + 1)


def toes_that_fit(toe_points: "ToesInTime", joints: "JointsInTime") -> "ToesInTime":
    """The toes without those that cannot hang on their ankle, now that both are smoothed."""
    fitting = toe_points.copy()
    for instant, side in itertools.product(range(len(toe_points)), SIDES):
        point, ankle = toe_points[instant, side], joints[instant, ANKLES[side]]
        if not np.isnan(point[0]) and (np.isnan(ankle[0]) or body3d.fits(point, ankle)):
            fitting[instant, side] = np.nan
    return fitting


def shake_in_cm(joints: "JointsInTime") -> "NDArray[np.float64]":
    """How far each body joint is from the middle of its neighbours in time, in cm."""
    body = joints[:, FIRST_BODY_JOINT:]
    return 100 * np.linalg.norm(body[1:-1] - (body[2:] + body[:-2]) / 2, axis=2)


# The report: the kicking foot

def speed_of_point(positions: "MovingPoint", fps: "FrameRate") -> "Numbers":
    """The speed of a point from each instant to the next, in metres a second, nan if not known."""
    time_step = 1 / fps
    return np.linalg.norm(np.diff(positions, axis=0), axis=1) / time_step


def peak_speed(speed: "Numbers", times: "Times") -> float:
    """The highest speed of a foot round contact, in metres a second.

    speed: from each instant to the next, so one shorter than `times`.
    """
    earliest, latest = STRIKE_WINDOW
    known = (times[1:] > earliest) & (times[1:] <= latest) & ~np.isnan(speed)
    # KNOWN ISSUE (2026-12-28): a foot without a speed here counts as standing still. If `smooth`
    # has dropped the kicking ankle at contact, the other foot is then taken for the kicking foot.
    return float(speed[known].max()) if known.any() else 0.0


def kicking_foot(peaks: "dict[JointNumber, float]") -> "JointNumber":
    """The ankle that is faster at contact; the left one if both are as fast."""
    return max(peaks, key=peaks.get)


# The report: the limbs

def limbs_over_time(joints: "JointsInTime") -> "dict[str, list[list[float] | None]]":
    """For each limb, left and right: [its middle length in metres, how far off that it is in 8 of
    10 instants, in cm], or None if it is never seen."""
    limbs = {}
    for limb, (upper, lower) in body3d.PAIRS.items():
        limbs[limb] = [length_over_time(joints[:, upper + side] - joints[:, lower + side])
                       for side in SIDES]
    return limbs


def length_over_time(limb: "MovingPoint") -> list[float] | None:
    """One entry of `limbs_over_time`. limb: from its lower to its upper end, metres."""
    lengths = np.linalg.norm(limb, axis=1)
    if np.isnan(lengths).all():
        return None
    middle = np.nanmedian(lengths)
    usual_change = float(np.nanpercentile(np.abs(lengths - middle), USUAL_INSTANTS))
    return [round(float(middle), 3), round(100 * usual_change, 1)]


def changes_of_limbs(limbs: "dict[str, list[list[float] | None]]") -> list[float]:
    """How much each limb changes its length, as a part of it. A limb not seen on both sides is
    left out."""
    changes = []
    for left_and_right in limbs.values():
        if None not in left_and_right:
            changes += [change_in_cm / 100 / length for length, change_in_cm in left_and_right]
    return changes


def standing_height(joints: "JointsInTime", limbs: "dict[str, list[list[float] | None]]",
                    ) -> "Metres | None":
    """How tall he would be standing up straight, or None if a leg is never seen."""
    legs = limbs["thigh"] + limbs["shin"]
    if None in legs:
        return None
    left_shoulder, right_shoulder, left_hip, right_hip = (
        joints[:, joint] for joint in body3d.TRUNK)
    trunk = (left_shoulder + right_shoulder - left_hip - right_hip) / 2
    trunk_length = float(np.nanmedian(np.linalg.norm(trunk, axis=1)))
    return FEET_AND_HEAD + sum(length for length, _ in legs) / 2 + trunk_length


# The report: checks. Each function returns {name of the check: its result}

def miss_in_percent(misses: "list[Metres]") -> float:
    """The middle miss of a view, in % of his height."""
    return round(100 * float(np.median(misses)) / USUAL_HEIGHT, 1)


def check_window(times: "Times", view_counts: list[int], percents: "dict[ShotNumber, float]",
                 joints: "JointsInTime") -> "Checks":
    """Enough time, views and joints, and a body that lies on the pictures."""
    start, end = GOOD_WINDOW
    enough_views = np.mean(np.array(view_counts) >= GOOD_VIEWS) >= GOOD_VIEW_SHARE
    most_in_middle, most_in_worst = GOOD_MISS_PERCENT
    small_misses = (np.median(list(percents.values())) <= most_in_middle
                    and max(percents.values()) <= most_in_worst)
    missing = np.isnan(joints[:, FIRST_BODY_JOINT:, 0]).mean()
    return {
        "length, s": body3d.check_result(times[0] <= start and times[-1] >= end,
                                         body3d.rounded_numbers(times[[0, -1]], 2),
                                         "from -0.30 or before to 0.10 or after"),
        "views at each instant": body3d.check_result(enough_views, view_counts,
                                                     "3 or more at 7 in 10 instants"),
        "miss against the pictures, % of his height": body3d.check_result(
            small_misses, percents, "middle view at most 4, worst at most 8"),
        "joints found": body3d.check_result(missing <= MOST_MISSING,
                                            round(100 * float(1 - missing)), "92% or more")}


def check_limbs(limbs: "dict[str, list[list[float] | None]]", limb_changes: list[float],
                ) -> "Checks":
    """Limbs that keep their length and are alike on both sides."""
    most_in_middle, most_in_worst = GOOD_LIMB_CHANGE
    steady = (bool(limb_changes) and np.median(limb_changes) <= most_in_middle
              and max(limb_changes) <= most_in_worst)
    odd_limbs = [limb for limb, (left, right) in limbs.items()
                 if left and right and body3d.uneven(left[0], right[0])]
    return {
        "limbs keep their length": body3d.check_result(
            steady, limbs, "8 in 10 instants within 8% (middle limb), 20% (worst); values: "
                           "metres, cm off"),
        "left and right limbs alike": body3d.check_result(not odd_limbs, odd_limbs, "within 25%")}


def check_shake(shake: "NDArray[np.float64]") -> "Checks":
    """A body that does not tremble. shake: see `shake_in_cm`."""
    middle, nearly_worst = np.nanmedian(shake), np.nanpercentile(shake, SHAKE_PERCENTILE)
    most_in_middle, most_in_worst = GOOD_SHAKE
    return {"shaking before smoothing, cm": body3d.check_result(
        middle <= most_in_middle and nearly_worst <= most_in_worst,
        body3d.rounded_numbers((middle, nearly_worst), 1),
        "middle at most 3, 9 in 10 within 10")}


def check_names(says: dict[str, float]) -> "Checks":
    """Left is left. says: see `name`."""
    is_sure = (says["names, arms"] + says["face"] > SURE_NAMES
               and says["names, legs"] + says["knees"] > SURE_NAMES
               and says["shoulders with hips"] > SURE_TWIST)
    return {"left is left": body3d.check_result(
        is_sure, {cue: round(float(sign), 2) for cue, sign in says.items()},
        "names with face, names with knees: together over 0.3; shoulders with hips over 0.2")}


def check_speeds(facts_of_views: "list[dict[str, Any]]", peak: float) -> "Checks":
    """The speed of each view, and that of the kicking foot.

    facts_of_views: see `timings_against_first`. peak: metres a second.
    """
    loose = [facts["shot"] for facts in facts_of_views
             if facts["nearly_as_good"][1] / facts["nearly_as_good"][0] > CLEAR_SPEED]
    slowest, fastest = GOOD_FOOT_SPEED
    return {
        "speed of each view is clear": body3d.check_result(
            not loose, loose, "no other speed more than 1.6 times apart fits nearly as well"),
        "kicking foot at its fastest, m/s": body3d.check_result(
            slowest <= peak <= fastest, round(peak, 1), "6 to 30, from 0.10 s before contact")}


def check_against_contact(joints: "JointsInTime", times: "Times", at_contact: "Points3D",
                          ) -> "Checks":
    """The body at contact is the one 3D body the sequence started from."""
    distances = distances_to_contact_body(joints[instant_of_contact(times)], at_contact)
    is_same = None
    if distances:
        is_same = (distances["as named"] <= SAME_BODY
                   and min(distances, key=distances.get) == "as named")
    return {"same body as at contact": body3d.check_result(
        is_same, {naming: round(distance) for naming, distance in distances.items()},
        "within 10 cm of the one 3D body, and closest with the names as they are")}


def distances_to_contact_body(body: "Points3D", at_contact: "Points3D") -> dict[str, float]:
    """The middle distance of the joints of two bodies in cm, with every naming of the first.

    Both are (17, 3), metres. Empty if too few joints are in both.
    """
    first = FIRST_BODY_JOINT
    in_both = ~np.isnan(body[first:, 0]) & ~np.isnan(at_contact[first:, 0])
    if in_both.sum() < JOINTS_TO_COMPARE:
        return {}
    distances = {}
    for naming, swap in (("as named", (0, 0)), ("legs swapped", (0, 1)),
                         ("arms swapped", (1, 0)), ("both swapped", (1, 1))):
        order = body3d.order(*swap)[first:]
        compared = in_both[order - first] & in_both
        away = np.linalg.norm(body[order][compared] - at_contact[first:][compared], axis=1)
        distances[naming] = 100 * float(np.median(away))
    return distances


def check_build(joints: "JointsInTime", height: "Metres | None") -> "Checks":
    """Feet on the grass and a human height (metres)."""
    lowest = float(np.nanmin(joints[:, ANKLES, 2]))
    shortest, tallest = GOOD_HEIGHT
    return {
        "feet not below the grass, m": body3d.check_result(
            lowest >= LOWEST_ANKLE, round(lowest, 2), "ankles above -0.10"),
        "standing height, m": body3d.check_result(
            None if height is None else shortest <= height <= tallest,
            None if height is None else round(height, 2), "1.5 to 2.0")}


def reasons_to_refuse(times: "Times", percents: "dict[ShotNumber, float]",
                      limb_changes: list[float], height: "Metres | None",
                      shake: "NDArray[np.float64]") -> list[str]:
    """Why there is no motion to show at all; empty if there is one."""
    duration = times[-1] - times[0]
    shortest, tallest = POSSIBLE_HEIGHT
    is_so = {
        "too short: %.2f s" % duration: duration < SHORTEST_WINDOW,
        "off the pictures": np.median(list(percents.values())) > HOPELESS_MISS_PERCENT,
        "limbs change their length": (bool(limb_changes)
                                      and np.median(limb_changes) > HOPELESS_LIMB_CHANGE),
        "not a person's height": height is not None and not shortest <= height <= tallest,
        "it shakes": np.nanpercentile(shake, SHAKE_PERCENTILE) > HOPELESS_SHAKE}
    return [why for why, holds in is_so.items() if holds]


def rows_of_tracks(tracks: list[Track], timings: "list[Timing]", times: "Times",
                   fps: "FrameRate", misses: "list[list[Metres]]", trust: list[float],
                   percents: "dict[ShotNumber, float]", facts_of_views: "list[dict[str, Any]]",
                   ) -> "dict[ShotNumber, Row]":
    """What the event says of the views that are used. The arguments are those of `report`."""
    speed_ranges = {facts["shot"]: facts["nearly_as_good"] for facts in facts_of_views}
    from_limbs = limb_speed(tracks, timings, fps)
    rows = {}
    for one, (speed, shift), misses_of_view, weight in zip(tracks, timings, misses, trust):
        readings = times * fps / speed + shift
        cameras = one.owner.settled()[0]
        shown = pictures_shown(one, cameras, readings)
        with_joints = sum(np.abs(one.c - reading).min() <= JOINTS_WITHIN for reading in readings)
        rows[one.shot] = dict(
            speed=round(speed, 3), shift=round(shift, 2), speed_range=speed_ranges.get(one.shot),
            speed_from_limbs=from_limbs.get(one.shot), repeated=len(one.same),
            trust=round(weight, 2), miss_cm=round(100 * float(np.median(misses_of_view)), 1),
            miss_pct=percents.get(one.shot), pictures_with_joints=len(one.k),
            instants=int(with_joints),
            frames=[None if offset is None else one.owner.contact + offset for offset in shown],
            cameras=[None if offset is None else pack(cameras[offset]) for offset in shown])
    return rows


# Clearer names for functions that other files use, for when those files change with them:
#   around: padded_joint_box, differ: mean_body_joint_distance, name: assign_left_and_right,
#   settle: refine_joint_pair, struck: kicking_foot_at_contact, follow: track_player,
#   clock: picture_clock, speeds: align_view_timings, bodies: reconstruct_motion,
#   candidates: candidate_joint_positions, toes: reconstruct_toes, pack: camera_for_display,
#   make: build_motion_event, Shot.off: camera_disagrees_with_markings,
#   Hosted.ask: request_pose_with_retry
