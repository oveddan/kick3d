"""Video in; the kicker's 3D motion, the ball and one scene out, with every step a Workflow.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 \\
        pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/run.py VIDEO --out DIR [--cuts hosted]

Every step is a call to a Workflow definition: hosted by Roboflow, or run by the same engine on this
laptop. STEPS says which runs where. This file only calls: it says which definition comes next,
hands the answers on, waits, and writes events and files.

DIR gets events.jsonl, contact_N.jpg, camera_*.jpg and sheets/ in the layout the page reads, and
scene.json, requests.jsonl, timing.json, motion.json.
--cuts hosted: the video goes to Roboflow in pieces of at most 14 MB and the cuts are found there,
instead of on this laptop.
--early (or KICK3D_EARLY=1): work on every shot starts before the pick is in; see EarlyKickChain.
--per-shot (or KICK3D_PER_SHOT=1): one pipeline a shot from its cut on; see PerShotKickChain.
KICK3D_EARLY_CUTOFF=SECONDS: a shot whose exact contact takes longer than this is left out once
VIEWS_ENOUGH others are ready; see `wait_for_shots`.
KICK3D_BODY_SOLVER=1: one jointed body is fitted to the motion, in any order; see `BodySolver`.
KICK3D_BODY_SOLVER=hosted: the same, at Roboflow instead of on this laptop.
KICK3D_POSE=rfdetr: our RF-DETR Pose at Roboflow draws the joints, not ViTPose on this laptop.
--wait: load everything, then wait for one line of JSON that names the video; see `wait_for_video`.
All of these are off unless set. README.md has every switch, those of other programs too. The first
event of a run, `settings`, says which were on.

The parts: `Workflows` makes the calls, `Events` writes what happened, `KickChain` has the steps, and
`EarlyKickChain` and `PerShotKickChain` start them in another order.
Many calls run side by side, each in a thread. `asked_definitions` is everywhere the list of the
definitions that were really asked for one event; an event names them.
"""
import argparse
import base64
import functools
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import queue
import re
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, TypedDict

STARTED_AT = time.time()
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# ---- types
ShotNumber = int  # shots are counted from 0
FrameNumber = int  # a picture of the whole video, counted from 0
AskedDefinitions = list[str]  # names of definitions, in the order they answered

# What the definitions take and give and the page reads: nested JSON of mixed values. The inputs and
# outputs of each are listed in its own file.
Answer = dict[str, Any]
Event = dict[str, Any]
Point = list[float] | None  # x, y, z in metres, or None for a joint that was not found


class View(TypedDict, total=False):
    """One shot with a camera, as contact-to-camera gives it; `people` is added here."""

    shot: ShotNumber
    contact: FrameNumber
    range: list[FrameNumber]
    camera: dict[str, Any]  # {position, rotation, focal, k1}
    score: float
    box: list[float]  # the kicker's at contact, pixels of 1920 x 1080
    people: list[dict[str, Any]]  # everybody seen in the contact picture, best first


class Contact(TypedDict):
    """What kick3d-contact-exact answers."""

    frame: FrameNumber | None
    confidence: float | None
    why: str | None
    kicker_box: list[float] | None  # top, left, bottom, right in thousandths of the picture
    ball: str | None  # where it is in that picture: "at the boot", "gone", "not yet" or "not seen"
    boxes_seen: dict[str, Any]  # every box Gemini gave: {six_frames, contact_frame}, [frame, box] each


class ContactSettings(NamedTuple):
    """What is on in the contact step. All off: it asks what it always asked.

    goal_words: the rough and the exact step are told which contact is meant, and a shot may have
    none. judge: the rough step names up to three moments a shot, all are judged side by side, and a
    shot where none is right is asked about once more. The first question is then not that of
    goal_words, which may answer "none".
    rough_prompt, judge_prompt: other texts for the input `prompt` of kick3d-contact-goal and
    kick3d-contact-judge than their defaults.
    """

    goal_words: bool = False
    judge: bool = False
    rough_prompt: str | None = None
    judge_prompt: str | None = None


class ContactsFound(NamedTuple):
    """What the contact step found: see `find_contacts`."""

    contacts: dict[int, dict[str, Any]]  # by shot: {frame, why, coarse, kicker_box, ...}
    corrections: list[dict[str, Any]]  # what the judge said of each, and what came of it


class LoadedModules(NamedTuple):
    """The modules that can only be imported while the program runs: see `load_modules`."""

    kit: ModuleType
    client: ModuleType
    engine: ModuleType
    hosted: ModuleType


class RememberedView(NamedTuple):
    """What there was about one shot before its contact was moved: `KickChain.remember_view`."""

    contact: dict[str, Any]  # the fields of its event
    told: dict[str, Event]  # the last event of each of STEPS_OF_A_VIEW
    facts: list[tuple[bool, Any]]  # for each of `facts_by_shot`: whether it is there, and what it is
    is_in_sets: list[bool]  # for each of `sets_of_shots`


class MotionResult(NamedTuple):
    """What came of the motion step."""

    event: Event  # without joints that are too far away; `answer` still has them
    answer: Answer | None  # of kick3d-motion-further, or None if the step failed
    views_in_numbers: list[Answer]  # the views in numbers, as they were sent
    further: dict[ShotNumber, list[int]] = {}  # the views that were followed further out


# ---- constants
HOSTED, LOCAL = "workflow, hosted", "workflow, local"
STEPS = {  # definition: (where it runs, its file)
    "video-to-shots": (LOCAL, "workflows_local/video-to-shots.json"),
    "video-to-pieces": (LOCAL, "workflows_run/local/video-to-pieces.json"),
    "kick3d-piece-cuts": (HOSTED, "workflows_run/hosted/kick3d-piece-cuts.json"),
    "kick3d-join-cuts": (HOSTED, "workflows_run/hosted/kick3d-join-cuts.json"),
    "sheet-frames": (LOCAL, "workflows_run/local/sheet-frames.json"),
    "kick3d-sheets": (LOCAL, "workflows_run/hosted/kick3d-sheets.json"),
    "kick3d-pick": (HOSTED, "workflows_hosted/kick3d-pick.json"),
    "kick3d-contact": (HOSTED, "workflows_hosted/kick3d-contact.json"),
    "kick3d-contact-goal": (HOSTED, "workflows_hosted/kick3d-contact-goal.json"),
    "contact-frames": (LOCAL, "workflows_run/local/contact-frames.json"),
    "kick3d-contact-exact": (HOSTED, "workflows_hosted/contact_exact/kick3d-contact-exact.json"),
    "judge-sheet": (LOCAL, "workflows_run/local/judge-sheet.json"),
    "kick3d-contact-judge": (HOSTED, "workflows_hosted/kick3d-contact-judge.json"),
    "contact-to-camera": (LOCAL, "workflows_run/local/contact-to-camera.json"),
    "kick3d-picture": (HOSTED, "workflows_hosted/kick3d-picture.json"),
    "contact-toes": (LOCAL, "workflows_run/local/contact-toes.json"),
    "contact-joints": (LOCAL, "workflows_run/local/contact-joints.json"),
    "kick3d-body": (HOSTED, "workflows_hosted/kick3d-body.json"),
    "follow-camera": (LOCAL, "workflows_run/local/follow-camera.json"),
    "kicker-crops": (LOCAL, "workflows_run/local/kicker-crops.json"),
    "kick3d-motion-joints": (HOSTED, "workflows_hosted/motion/kick3d-motion-joints.json"),
    "kicker-joints": (LOCAL, "workflows_run/local/kicker-joints.json"),
    "view-to-numbers": (LOCAL, "workflows_run/local/view-to-numbers.json"),
    "kick3d-motion-further": (HOSTED, "workflows_run/hosted/kick3d-motion-further.json"),
    "body-solver": (LOCAL, "workflows_run/local/body-solver.json"),
    "kick3d-body-solver": (HOSTED, "workflows_run/hosted/kick3d-body-solver.json"),
    "ball-crops": (LOCAL, "workflows_run/local/ball-crops.json"),
    "kick3d-ball-looks": (HOSTED, "workflows_run/hosted/kick3d-ball-looks.json"),
    "kick3d-ball": (HOSTED, "workflows_hosted/motion/kick3d-ball.json"),
    "kick3d-ball-streaks": (HOSTED, "workflows_hosted/motion/kick3d-ball-streaks.json"),
    "kick3d-combine": (HOSTED, "workflows_run/hosted/kick3d-combine.json"),
}

PIECE = 14_000_000  # bytes of video in a request: about 20 MB as text
# letters of base64 in one request (pipeline/workflows_hosted/motion/run.py)
MOST_LETTERS_IN_REQUEST = 18_000_000
MOST_PICTURES_IN_REQUEST = 40  # in one request (pipeline/workflows_hosted/motion/run.py)
BYTES_PER_MB = 1e6

# The key helper's own count of calls at which this program stops: 9,000 for the whole job, and
# 1,640 were there before.
MOST_CALLS = int(os.environ.get("KICK3D_MOST_CALLS", 10_600))

# KICK3D_BODY_SOLVER: after the motion, one jointed body is fitted to it, and sent as one more event,
# `body3d_solved`. "1": by body-solver, on this laptop. "hosted": by the same definition at Roboflow.
WHERE_BODIES_ARE_SOLVED = os.environ.get("KICK3D_BODY_SOLVER", "")
BODY_SOLVER_ON = WHERE_BODIES_ARE_SOLVED not in ("", "0")
BODY_SOLVER = "kick3d-body-solver" if WHERE_BODIES_ARE_SOLVED == "hosted" else "body-solver"
MOST_SECONDS_OF_BODY_SOLVER = 10

# KICK3D_POSE: "vitpose", as without it, has the joints and toes drawn in one look by a ViTPose of
# this run's own (pose_server.py). If it does not answer for a shot, our model at Roboflow draws them,
# as it does for all shots with "rfdetr". The older chain, pipeline/live/run.py, calls our model "ours".
POSE_ASKED_FOR = os.environ.get("KICK3D_POSE") or "vitpose"
POSES = ("vitpose", "rfdetr", "ours")
VITPOSE_DRAWS = POSE_ASKED_FOR == "vitpose"

# ViTPose draws somebody in any box. It saw a player if it is this sure of the surest few of his joints:
# not of most of them, or a real kicker who is cut off by the edge would not count. Its fifth surest
# joint of 17 had 0.41 or more in every box measured on a kicker, and 0.23 or less in 152 of 156 on
# empty grass (the other 4 were beside a player or on a line). The page has the same numbers:
# app/explorer/src/live/kicker_found.ts.
LEAST_CONFIDENCE_OF_KICKER = 0.3
SUREST_JOINTS = 5
KICKER_NOT_FOUND = "kicker not found"

REQUESTS_AT_ONCE = 64
LOCAL_AT_ONCE = 8  # of those, on this laptop

# With KICK3D_EARLY_CUTOFF: this many views with a camera and joints are enough to stop waiting.
# Measured by taking views away from stored runs: with 5 left the motion was lost in 1 of 12 cases,
# with 4 in 4 of 21, with 3 in 6 of 32.
VIEWS_ENOUGH = 5
SECONDS_BETWEEN_LOOKS = 0.25  # at the clock, while waiting for the shots

# With --early: when a body from the views so far is good enough to be shown. Measured on 14 stored
# runs, 406 bodies from some of the views against the one from all: two views agree in the pictures
# even where the body is wrong (up to 75 cm). With these limits the middle joint was at most 10 cm
# off and the worst 26 cm, in 55 bodies. In ten live runs afterwards: 15 cm and 53 cm.
VIEWS_FOR_EARLY_BODY = 3
SAME_PLACE = 3.0  # metres: cameras nearer than this are one, as in pipeline/live/sequence.py
MOST_DOUBTFUL_IN_EARLY_BODY = 6  # of 12 joints
# One of these checks of kick3d-body may fail, and no other.
MILD_CHECKS = {"left and right limbs alike", "joints without enough agreement",
               "left is left in every view"}

STREAK_ROUNDS = 2  # as many as pipeline/live/ball.py
# left and right are settled over the whole window (pipeline/live/sides.py)
SIDES_OVER_WHOLE_WINDOW = "window"

# The sheet of small tiles that kick3d-sheets draws for the rough contact (blocks_hosted.py).
ROUGH_SHEET_COLUMNS = 6
ROUGH_CELL_WIDTH, ROUGH_CELL_HEIGHT = 480, 270  # pixels

# No joint is farther than this from the middle of the hips. In 135,000 joints of stored runs the
# farthest right one was at 1.44 m, and the nearest of the wrong ones, up to 65 m away, at 1.94 m.
FARTHEST_JOINT = 1.6  # metres
WIDEST_HIPS = 0.6  # metres; hips farther apart are not trusted to say where the body is
TOES = ("left_toe", "right_toe")  # fields of their own beside `joints`

# Names of the models, as the page shows them.
POSE_NAME = "RF-DETR Pose, fine-tuned"
MOTION_POSE_NAME = "RF-DETR Pose, fine-tuned (training c)"
TOES_FROM = "ViTPose whole-body (this model has no toes)"
VITPOSE, VITPOSE_NAME = "vitpose", "ViTPose whole-body"

# How often the exact contact frame of a shot is asked for, all at once. The earliest answer counts:
# where two differ by much, the later one is mostly some pictures after the contact.
CONTACT_ASKS = int(os.environ.get("KICK3D_CONTACT_ASKS") or 1)
# One of the asks has these words where the pick has not said yet what happens in the shot.
WORDS_ABOUT_THE_GOAL = (
    "The main kick is the touch that sends the ball into the goal, or at it: the last one by an"
    " attacker before the ball reaches the goal or the goalkeeper. A pass or a cross to him before"
    " that is not it.")
# KICK3D_CONTACT_GOAL_WORDS=1: the rough step asks kick3d-contact-goal, and the exact step has the
# same definition of the contact in place of the description. KICK3D_CONTACT_JUDGE=1: contact_judge.py.
CONTACT_SETTINGS = ContactSettings(goal_words=os.environ.get("KICK3D_CONTACT_GOAL_WORDS") == "1",
                                   judge=os.environ.get("KICK3D_CONTACT_JUDGE") == "1")
# For the exact step: the sentences of workflows_hosted/prompts/scoring_contact.txt.
WORDS_ABOUT_THE_SCORING_CONTACT = (
    "The main kick is the scoring contact: the touch by an attacker that produces the goal this"
    " highlight is about. It may be a kick, a header or a penalty, and it still counts if the ball is"
    " then deflected in by a defender or the goalkeeper. For an own goal it is the defender's touch"
    " that sends the ball in. These are NOT it: a pass or a cross to the scorer before it, a dribbling"
    " touch, an earlier attempt that is saved or blocked before someone else scores, a touch by the"
    " goalkeeper.")
# Why a shot has no rough contact, by what kick3d-contact-goal says it shows.
SEEN_INSTEAD = {"pass_or_cross_only": "only a pass or a cross is seen",
                "other_touch_only": "only other touches are seen", "no_touch": "no touch is seen",
                "uncertain": "it cannot be told", "scoring_contact": "no tile was named"}
# With the judge the rough step names up to three moments a shot, and the judge chooses.
FILE_OF_QUESTION_FOR_CANDIDATES = "workflows_hosted/prompts/scoring_contact_candidates.txt"
MOST_CANDIDATES = 3
CORRECTIONS_FILE = "contact_corrections.json"  # of a run; contact_corrections.py adds them up
TRIES_WITH_THE_JUDGE = 2  # of its requests, and of a search after its word, if one fails
SECONDS_LATER = 0.8  # the stretch of the last ask: a rough frame at a cross is before the shot
PICTURES_OF_ONE_ANSWER = 2
# kick3d-contact-exact looks once more at the picture it named. If it sees that the ball has left the
# boot by then, the contact was earlier: it is asked again with only the pictures before that one.
BALL_IS_GONE = "gone"
WHY_NO_TILE = "kick3d-contact named no tile"
USUAL_LOOKS_BACK = 2
# So often at most, a shot. 0: never, the first answer counts.
LOOKS_BACK = int(os.environ.get("KICK3D_CONTACT_LOOKS_BACK") or USUAL_LOOKS_BACK)
FEWEST_PICTURES_FOR_CONTACT = 24  # as many as its last sheet shows
HEIGHTS_RUN_IN_A_PICTURE = 0.2  # of his own: 9 meters a second, 25 pictures a second
SECONDS_FOR_OTHER_ANSWERS = 8  # once one ask has found a contact
# A contact frame that disagrees with the other views is moved to the picture that fits them.
CONTACT_BY_VIEWS = os.environ.get("KICK3D_CONTACT_BY_VIEWS") == "1"
# 1: with no ball at the foot the motion says kicks, it is looked for at both feet.
BALL_AT_BOTH_FEET = os.environ.get("KICK3D_BALL_AT_BOTH_FEET") == "1"
# 1: a view without the ball at contact is tried one picture earlier and later. The motion places a
# view in time to about half a picture, and a ball moves its own width in less.
BALL_IN_STEP = os.environ.get("KICK3D_BALL_IN_STEP") == "1"
# 1, with --early: each shot is labelled by a request of its own, so its label does not wait for the
# others. kick3d-pick then compares no shots: what it calls live or a replay may differ.
PICK_EACH = os.environ.get("KICK3D_PICK_EACH") == "1"
MOST_POINTS_OF_OUTLINE = 16  # of SAM 3's ball, in the event

# A second opinion on a view: the joints of our fine-tuned model beside those of ViTPose.
SECOND_OPINION_ON = VITPOSE_DRAWS and os.environ.get("KICK3D_POSE_SECOND") == "1"
VIEWS_ENOUGH = 3  # a body or motion from fewer views is thin
# A motion that fails this has the legs exchanged, or none that kicks.
CHECK_OF_KICKING_FOOT = "kicking foot at its fastest, m/s"

# Letters of an error or event that are kept.
LETTERS_OF_FAILURE = 300
LETTERS_OF_NOTE = 200
LETTERS_IN_REQUESTS = 600
LETTERS_OF_LAST_ERROR = 400
LETTERS_PRINTED = 400

# Where results of earlier runs and answer keys are. This program may open none of them.
FOLDERS_WITH_STORED_RESULTS = ("pipeline/live/out", "pipeline/live/checked", "pipeline/workflows_hosted",
                               "pipeline/workflows_run/out", "pipeline/workflows_local/out",
                               "training/labels", "experiments/fresh", "pipeline/step1/testset",
                               "handmarks", "scene", "pipeline/passer")
# code and definitions in those folders
CODE_OR_DEFINITION_FILE = r".*\.(py|pyc)|.*/kick3d-[a-z-]+\.json"


# With --per-shot.
HOSTED_AT_ONCE = 48  # requests at Roboflow at a time
# This many views are enough to show a body. Two views always fail the two checks that count views;
# with every other check passed the middle joint was at most 20 cm off in 35 such bodies.
VIEWS_FOR_FIRST_BODY = 2
CHECKS_THAT_COUNT_VIEWS = {"views", "joints without enough agreement"}
# An early motion is shown if its middle joint at contact is this near the last body that was shown.
MOTION_NEAR_BODY = 0.25  # metres
# When no shot has finished for this long, and so many views are ready, the others are left out.
SECONDS_AFTER_THE_OTHERS = 20
VIEWS_WITHOUT_STRAGGLERS = 3
# Asked for early and again for the final result. The same question is not sent twice.
REMEMBERED = {"kick3d-body", "kick3d-motion-further", "ball-crops", "kick3d-ball-looks",
              "kick3d-ball", "kick3d-ball-streaks"}
STEPS_OF_A_VIEW = ("camera", "joints")  # their events rest on the contact frame of one shot
STEPS_SHOWN_EARLY = ("body3d", "body3d_seq", "ball")
# Roboflow's own refusals, in the text of an error, and what they mean.
REFUSED_BY_ROBOFLOW = re.compile(r"\bHTTP (?:Error )?(402|429)\b")
WHY_REFUSED = {"402": "the workspace is out of credits", "429": "too many calls at once"}
FIELDS_WITH_REASONS = {"why", "failed", "error", "toe_note"}  # of an event
VERDICTS = ("refused", "rough", "good")  # from worst to best
# The check of the body at contact that a view can fail, and its limits as in pipeline/live/body3d.py.
CHECK_OF_MISSES = "miss against the pictures, % of his height"
MOST_MISS_OF_MIDDLE_VIEW, MOST_MISS_OF_A_VIEW = 4, 8  # % of his height
# Gemini gives a box in thousandths of the picture; everything after counts in these pixels.
FULL_WIDTH, FULL_HEIGHT, BOX_UNITS = 1920, 1080, 1000


# ---- small things
def seconds_since_start() -> float:
    """Seconds since the program started."""
    return time.time() - STARTED_AT


def start_the_clock_at(moment: float) -> None:
    """Seconds count from here: a program that waited for its video begins when that is given."""
    global STARTED_AT
    STARTED_AT = moment


def megabytes_of_text(value: Any) -> float:
    """The text in a request's inputs, MB: nearly all of it is pictures."""
    if isinstance(value, str):
        return len(value) / BYTES_PER_MB
    if isinstance(value, dict):
        return sum(map(megabytes_of_text, value.values()))
    if isinstance(value, (list, tuple)):
        return sum(map(megabytes_of_text, value))
    return 0


def describe_failure(error: Exception, letters: int = LETTERS_OF_FAILURE) -> str:
    """An error as an event tells it."""
    return "failed: %s" % str(error)[:letters]


def in_plain_words(reason: str) -> str:
    """The reason a step ended with, as the page may show it: a refusal by Roboflow in a sentence,
    the same as in pipeline/whole_move/run.py."""
    refused = REFUSED_BY_ROBOFLOW.search(reason)
    return "Roboflow refused the call: " + WHY_REFUSED[refused.group(1)] if refused else reason


def with_plain_words(event: Event) -> Event:
    """An event with its reasons in plain words. What they were before goes into `detail`."""
    changed, raw_reasons = {}, []
    for field in FIELDS_WITH_REASONS & set(event):
        value = event[field]
        is_list = isinstance(value, list)
        reasons = value if is_list else [value]
        raw = [reason for reason in reasons
               if isinstance(reason, str) and in_plain_words(reason) != reason]
        if raw:
            raw_reasons += raw
            plain = [in_plain_words(reason) if reason in raw else reason for reason in reasons]
            changed[field] = plain if is_list else plain[0]
    if not changed:
        return event
    return dict(event, **changed, detail="; ".join(dict.fromkeys(raw_reasons)))


def refused_event(why: str, **more: Any) -> Event:
    """The event of a step without a result."""
    return with_plain_words(
        dict(verdict="refused", joints=None, views=[], checks={}, why=[why], **more))


def split_into_requests(rows: list[Answer]) -> list[list[Answer]]:
    """The rows, one a picture, in as few requests as fit. Each has its picture in `image`."""
    requests, size = [], 0
    for row in rows:
        letters = len(row["image"]["value"])
        is_full = bool(requests) and (size + letters > MOST_LETTERS_IN_REQUEST
                                      or len(requests[-1]) >= MOST_PICTURES_IN_REQUEST)
        if not requests or is_full:
            requests.append([])
            size = 0
        requests[-1].append(row)
        size += letters
    return requests


def middle_of_body(points: dict[str, Point]) -> Point:
    """The middle of the hips, or of all joints if the hips are missing or too far apart."""
    left, right = points.get("left_hip"), points.get("right_hip")
    if is_place(left) and is_place(right) and math.dist(left, right) <= WIDEST_HIPS:
        return [(one + other) / 2 for one, other in zip(left, right)]
    found = [point for point in points.values() if is_place(point)]
    return [sorted(along_axis)[len(found) // 2] for along_axis in zip(*found)] if found else None


def is_place(point: Point) -> bool:
    """Whether a joint has a place: a missing one is None or has None in it."""
    return bool(point) and None not in point


def views_that_miss(body: Event) -> list[Event]:
    """The views for which a body at contact fails its check against the pictures, worst first:
    [{shot, miss_pct, limit_pct}]. Empty if it passes."""
    if (body.get("checks") or {}).get(CHECK_OF_MISSES, {}).get("ok") is not False:
        return []
    misses = sorted(((row["miss_pct"], row["shot"]) for row in body["views"]
                     if row.get("used") and row.get("miss_pct") is not None), reverse=True)
    for limit in (MOST_MISS_OF_A_VIEW, MOST_MISS_OF_MIDDLE_VIEW):
        over = [dict(shot=shot, miss_pct=miss, limit_pct=limit)
                for miss, shot in misses if miss > limit]
        if over:
            return over
    return []


def without_far_joints(event: Event) -> Event:
    """A body or a motion in which every joint and toe that no body can reach is missing.

    Two views that look along nearly the same line can put a wrist 65 m away. Such a joint is None,
    is named in `doubtful`, and in `too_far`: {name: its instants, counted from 0}. An event without
    any comes back as it is.
    """
    names = event.get("names")
    if not names or not event.get("joints"):
        return event
    is_motion = "times" in event
    instants = event["joints"] if is_motion else [event["joints"]]
    toes = {toe: event[toe] if is_motion else [event[toe]] for toe in TOES if event.get(toe)}
    points_by_instant = [dict(zip(names, joints)) for joints in instants]
    too_far: dict[str, list[int]] = {}
    for instant, points in enumerate(points_by_instant):
        points.update({toe: places[instant] for toe, places in toes.items()})
        middle = middle_of_body(points)
        for name, point in points.items():
            if is_place(point) and math.dist(point, middle) > FARTHEST_JOINT:
                points[name] = None
                too_far.setdefault(name, []).append(instant)
    if not too_far:
        return event
    joints = [[points[name] for name in names] for points in points_by_instant]
    kept_toes = {toe: [points[toe] for points in points_by_instant] for toe in toes}
    if not is_motion:
        joints, kept_toes = joints[0], {toe: places[0] for toe, places in kept_toes.items()}
    doubtful = list(dict.fromkeys([*event.get("doubtful", []), *too_far]))
    return dict(event, joints=joints, **kept_toes, doubtful=doubtful, too_far=too_far)


def count_camera_positions(positions: Iterable[list[float]]) -> int:
    """From how many places these cameras look, as the motion counts them. Two shots from one place
    are two pictures, but one line of sight."""
    places = []
    for position in positions:
        if all(math.dist(position, place) >= SAME_PLACE for place in places):
            places.append(position)
    return len(places)


def may_be_shown_early(body: Event) -> bool:
    """Whether a body from only some of the views is sure enough to be shown."""
    if body["verdict"] == "refused" or not body["joints"]:
        return False
    failed = {name for name, check in body["checks"].items() if check["ok"] is False}
    return (body["n_views"] >= VIEWS_FOR_EARLY_BODY and len(failed) <= 1 and failed <= MILD_CHECKS
            and len(body["doubtful"]) <= MOST_DOUBTFUL_IN_EARLY_BODY)


def may_be_shown_from_two_views(body: Event) -> bool:
    """Whether a body on which only two views agree is sure enough: every check is passed but those
    that two views cannot pass."""
    if body["verdict"] == "refused" or not body["joints"] or body["n_views"] != 2:
        return False
    failed = {name for name, check in body["checks"].items() if check["ok"] is False}
    return failed <= CHECKS_THAT_COUNT_VIEWS


def used_shots_of(event: Event) -> list[ShotNumber]:
    """The shots that a body or motion is made from."""
    return [row["shot"] for row in event.get("views", []) if row.get("used")]


def is_thin(event: Event) -> bool:
    """Whether a body or motion is refused, or made from too few views."""
    return event["verdict"] == "refused" or len(used_shots_of(event)) < VIEWS_ENOUGH


def how_good(event: Event) -> tuple[int, int, int]:
    """To compare two bodies or two motions: the verdict, then the views used, then the checks."""
    return VERDICTS.index(event["verdict"]), len(used_shots_of(event)), -len(event["why"])


def is_better(event: Event, other: Event) -> bool:
    """Whether a body or motion is better than another. With the same verdict it may not lie further
    from its worst view, unless that is within the limit."""
    if how_good(event) <= how_good(other):
        return False
    return event["verdict"] != other["verdict"] or worst_miss(event) <= max(
        worst_miss(other), MOST_MISS_OF_A_VIEW)


def worst_miss(event: Event) -> float:
    """How far a body or motion lies from its worst view, in % of his height."""
    return max((row.get("miss_pct") or 0 for row in event.get("views", []) if row.get("used")),
               default=0)


def has_kicking_foot(motion: Event) -> bool:
    """Whether a motion is not refused and its kicking foot is as fast as one that kicks."""
    return (motion["verdict"] != "refused"
            and motion["checks"].get(CHECK_OF_KICKING_FOOT, {}).get("ok") is not False)


def is_near_body(motion: Event, body: Event) -> bool:
    """Whether the middle joint of the motion at contact is where the body has it."""
    times, joints = motion.get("times"), motion.get("joints")
    if not times or not joints:
        return False
    at_contact = joints[min(range(len(times)), key=lambda instant: abs(times[instant]))]
    distances = sorted(math.dist(one, other) for one, other in zip(at_contact, body["joints"])
                       if one and other and None not in one and None not in other)
    return bool(distances) and distances[len(distances) // 2] <= MOTION_NEAR_BODY


def which_model(shots: Iterable[ShotNumber], shots_of_vitpose: set[ShotNumber], pose: str,
                pose_name: str) -> Event:
    """Which model drew the joints of these shots. pose, pose_name: of the one that is not ViTPose.
    With no shot, the one that was to draw them."""
    by_vitpose = {shot in shots_of_vitpose for shot in shots} or {VITPOSE_DRAWS}
    if by_vitpose == {True}:
        return dict(pose=VITPOSE, pose_name=VITPOSE_NAME)
    names = [VITPOSE_NAME, pose_name] if True in by_vitpose else [pose_name]
    return dict(pose=pose, pose_name=" and ".join(names))


def is_kicker(person: Answer) -> bool:
    """Whether ViTPose was sure enough of these joints for them to be a player's."""
    surest = sorted(person.get("conf") or [], reverse=True)[:SUREST_JOINTS]
    return not surest or surest[-1] >= LEAST_CONFIDENCE_OF_KICKER


def box_in_pixels(kicker_box: list[float]) -> list[float]:
    """[left, top, right, bottom] in pixels, as contact-to-camera makes it of
    kick3d-contact-exact's box."""
    top, left, bottom, right = kicker_box
    across, down = FULL_WIDTH / BOX_UNITS, FULL_HEIGHT / BOX_UNITS
    return [left * across, top * down, right * across, bottom * down]


# ---- the calls
class Refused(Exception):
    """The key helper would not send a call, or the workspace is out of credits. Not tried again and
    not sent another way."""


def load_modules(with_cameras: bool = True) -> LoadedModules:
    """Imports the engine and the clients, and starts the camera workers.

    Not at the top of the file: each camera worker imports this file again and needs none of it. The
    order counts: the workers load while the engine is imported, and importing changes `sys.path`,
    which `kit.paths` puts right.
    """
    folders = (HERE, ROOT / "workflows_local", ROOT / "workflows_hosted", ROOT.parent / "tools/keyhelper")
    sys.path[:0] = [str(folder) for folder in folders]
    import kit
    if with_cameras:
        kit.start()
    import client
    import engine
    import hosted
    kit.paths()
    return LoadedModules(kit, client, engine, hosted)


def start_everything(log_of_poses: Path) -> LoadedModules:
    """What a run needs before its first step: the modules, the camera workers and ViTPose."""
    modules = load_modules()
    if VITPOSE_DRAWS:
        modules.kit.start_poses(log_of_poses)
    return modules


class Workflows:
    """Calls Workflow definitions, here or at Roboflow. Writes requests.jsonl, a line a call, and
    two `call` events, one when it starts and one when it ends.

    thread_pool: the threads for calls side by side.
    """

    def __init__(self, out: Path, events: "Events",
                 modules: LoadedModules | None = None) -> None:
        """out: the folder of this run. modules: if they are loaded already, else they are now."""
        self.events = events
        self.call_numbers = itertools.count(1)
        self.requests = open(out / "requests.jsonl", "w")
        self.requests_lock = threading.Lock()
        self.thread_pool = ThreadPoolExecutor(REQUESTS_AT_ONCE)
        self.laptop_slots = threading.Semaphore(LOCAL_AT_ONCE)
        self.camera_slots = self.laptop_slots  # for contact-to-camera, which takes longest
        self.hosted_slots = threading.Semaphore(REQUESTS_AT_ONCE)
        # {question: its answers}, for the definitions in `remembered`
        self.remembered: set[str] = set()
        self.answers_by_question: dict[tuple[str, str], Future] = {}
        self.answers_lock = threading.Lock()
        self.why_refused = None  # why a call was refused for good: then no other is sent
        self.is_out_of_credits = False
        self.modules = modules or start_everything(out / "pose_server.txt")
        self.definitions = {name: json.loads((ROOT / file).read_text())
                            for name, (_, file) in STEPS.items()}
        self.calls_before: int | None = None  # set when the run begins

    def calls_counted(self) -> int:
        """The Roboflow calls the key helper has counted, those of other programs included."""
        return self.modules.client.status()["services"]["roboflow"]["calls"]

    def calls_of_this_run(self) -> int | None:
        """The calls since the run began, or None if the key helper does not say."""
        try:
            return self.calls_counted() - self.calls_before
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return None

    def as_picture_input(self, jpeg_text: str) -> dict[str, str]:
        """A JPEG, given as base64 text, as a hosted definition takes a picture."""
        return dict(type="base64", value=jpeg_text)

    def stop_workers(self) -> None:
        """Kills the camera workers."""
        self.modules.kit.stop()

    def ask(self, name: str, inputs: dict[str, Any], asked_definitions: AskedDefinitions) -> Answer:
        """The answer of a definition to one picture or question. Adds its name."""
        return self.ask_rows(name, inputs, asked_definitions)[0]

    def ask_rows(self, name: str, inputs: dict[str, Any],
                 asked_definitions: AskedDefinitions) -> list[Answer]:
        """The answers of a definition, one a picture given. Adds its name."""
        if name not in self.remembered:
            return self._ask_now(name, inputs, asked_definitions)
        question = name, hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        with self.answers_lock:
            answer, is_new = self.answers_by_question.get(question), False
            if answer is None:
                answer, is_new = Future(), True
                self.answers_by_question[question] = answer
        if not is_new:
            asked_definitions.append(name)
            return answer.result()
        try:
            answer.set_result(self._ask_now(name, inputs, asked_definitions))
        except Exception as problem:
            with self.answers_lock:  # a later question may be luckier
                del self.answers_by_question[question]
            answer.set_exception(problem)
        return answer.result()

    def ask_contact_picture(self, video: str, frame: FrameNumber,
                            asked_definitions: AskedDefinitions) -> dict[str, str]:
        """The contact picture without its camera: contact-to-camera cut off after its first step,
        which reads the picture. The file of the definition stays as it is."""
        name = "contact-to-camera"
        whole = self.definitions[name]
        picture_output = [output for output in whole["outputs"] if output["name"] == "jpeg"]
        first_step = dict(whole, steps=whole["steps"][:1], outputs=picture_output)
        with self.laptop_slots:
            answer = self.modules.engine.run(first_step, dict(path=video, frame=frame))[0]
        asked_definitions.append(name)
        return self.modules.engine.plain(answer)[0]["jpeg"]

    def _ask_now(self, name: str, inputs: dict[str, Any],
                 asked_definitions: AskedDefinitions) -> list[Answer]:
        """Asks, and writes a line about it."""
        where, file = STEPS[name]
        slots = (self.hosted_slots if where == HOSTED else
                 self.camera_slots if name == "contact-to-camera" else self.laptop_slots)
        with slots:  # the wait for a turn does not count
            started, error = seconds_since_start(), None
            call = dict(id=next(self.call_numbers), workflow=name, where=where,
                        start=round(started, 2))
            self.events.write_call(call)
            try:
                if where == HOSTED:
                    return self._send_with_second_try(file, inputs)
                return self._run_here(name, inputs)
            except Exception as problem:
                error = "%s: %s" % (type(problem).__name__, str(problem)[:LETTERS_IN_REQUESTS])
                raise
            finally:
                asked_definitions.append(name)
                seconds = round(seconds_since_start() - started, 2)
                self._write_request(name, inputs, call["start"], seconds, error)
                self.events.write_call(dict(call, seconds=seconds,
                                            error=error and in_plain_words(error)))

    def ask_in_batches(self, name: str, rows: list[Answer], fields: dict[str, str],
                       asked_definitions: AskedDefinitions) -> list[Answer]:
        """The answers for all rows, one a picture and in order, asked in few requests side by side.

        fields: {input of the definition: field of a row}.
        """
        jobs = []
        for request in split_into_requests(rows):
            inputs = {wanted: [row[field] for row in request] for wanted, field in fields.items()}
            jobs.append(self.thread_pool.submit(self.ask_rows, name, inputs, asked_definitions))
        return [answer for job in jobs for answer in job.result()]

    def _run_here(self, name: str, inputs: dict[str, Any]) -> list[Answer]:
        """Runs a definition with the engine on this laptop."""
        engine = self.modules.engine
        return engine.plain(engine.run(self.definitions[name], inputs)[0])

    def _send_with_second_try(self, file: str, inputs: dict[str, Any]) -> list[Answer]:
        """Sends a definition to Roboflow, a second time if it fails, but never after a refusal."""
        try:
            return self._send_once(file, inputs)
        except self.modules.client.KeyHelperError:
            return self._send_once(file, inputs)

    def _send_once(self, file: str, inputs: dict[str, Any]) -> list[Answer]:
        """Sends a definition to Roboflow. Raises Refused if the key helper refuses or did, or if
        the workspace is out of credits."""
        hosted, client = self.modules.hosted, self.modules.client
        if self.why_refused:
            raise Refused(self.why_refused)
        try:
            return hosted.run("../" + file.removesuffix(".json"), inputs)[0]
        except client.KeyHelperError as error:
            if not error.refused:
                raise
            self.why_refused = "the key helper refused POST %s: %s" % (hosted.URL, error)
            raise Refused(self.why_refused)
        except RuntimeError as error:
            refused = REFUSED_BY_ROBOFLOW.search(str(error))
            if not refused or refused.group(1) != "402":
                raise
            self.why_refused, self.is_out_of_credits = str(error), True
            raise Refused(self.why_refused)

    def _write_request(
        self, name: str, inputs: dict[str, Any], start: float, seconds: float, error: str | None
    ) -> None:
        """One line of requests.jsonl. start: seconds from the start of the program."""
        where, _ = STEPS[name]
        row = dict(workflow=name, where=where, start=start, seconds=seconds, error=error)
        if where == HOSTED:
            row["sent_mb"] = round(megabytes_of_text(inputs), 2)
        with self.requests_lock:
            self.requests.write(json.dumps(row) + "\n")
            self.requests.flush()


# ---- the events
class Events:
    """Writes events.jsonl, which the page follows, and prints the start of each event."""

    def __init__(self, out: Path) -> None:
        """out: the folder of this run."""
        self.file = open(out / "events.jsonl", "w")
        self.events_lock = threading.Lock()
        self.last_time_of_step = {}  # {step: seconds from the start to its last event}
        # Shots worked on before their pick event: their events say `provisional`.
        self.unconfirmed_shots: set[ShotNumber] = set()
        # Shots that no longer count: nothing more is written about them.
        self.left_out_shots: set[ShotNumber] = set()
        # Of STEPS_SHOWN_EARLY, those with their final event: then no early one is written any more.
        self.final_steps: set[str] = set()
        # The best body at contact shown so far, the last of equals: {verdict, from_shots}.
        self.best_early_body: Event | None = None
        self.told_of_view: dict[ShotNumber, dict[str, Event]] = {}  # the last of STEPS_OF_A_VIEW

    def write(self, step: str, asked_definitions: AskedDefinitions, main: str | None = None, /,
              **data: Any) -> None:
        """Writes one event.

        Its `where` is that of the definition that gave the answer: `main` if it was really called,
        else the last one that was. `parts` are the others. An event without calls has neither.
        """
        with self.events_lock:
            shot = data.get("shot")
            if step in STEPS_SHOWN_EARLY:
                if not data.get("provisional"):
                    self.final_steps.add(step)
                elif step in self.final_steps:
                    return
            if step == "body3d":
                data = self._compared_with_early_bodies(data)
            if step == "pick":
                self.unconfirmed_shots.discard(shot)
                if not data["picked"]:
                    self.left_out_shots.add(shot)
            elif shot in self.left_out_shots:
                return
            elif shot in self.unconfirmed_shots and step != "late":
                data["provisional"] = True
            data = with_plain_words(data)
            if "detail" in data:
                print("%s: %s" % (step, data["detail"]), file=sys.stderr, flush=True)
            line = json.dumps({
                "t": round(seconds_since_start(), 2),
                "step": step,
                **data,
                **self._fields_about_definitions(list(asked_definitions), main)
            })
            self.last_time_of_step[step] = round(seconds_since_start(), 1)
            if step in STEPS_OF_A_VIEW:
                self.told_of_view.setdefault(shot, {})[step] = json.loads(line)
            self._write_line(line)

    def tell_again(self, told: dict[str, Event]) -> None:
        """Writes events of a view once more, as they were: its old contact counts again."""
        with self.events_lock:
            for step, event in told.items():
                self.told_of_view.setdefault(event["shot"], {})[step] = event
                again = {name: value for name, value in event.items() if name != "provisional"}
                self._write_line(json.dumps({**again, "t": round(seconds_since_start(), 2)}))

    def forget_early_body(self, shot: ShotNumber) -> None:
        """A provisional body made with this view is no longer one to compare with."""
        with self.events_lock:
            if self.best_early_body and shot in (self.best_early_body["from_shots"] or []):
                self.best_early_body = None

    def write_call(self, call: Event) -> None:
        """That a call has started, or has ended: then with its `seconds` and `error`. Nothing is
        written after `done`: a call for a shot that was left out can take longer than the run."""
        with self.events_lock:
            if "done" not in self.last_time_of_step:
                self._write_line(json.dumps(
                    {"t": round(seconds_since_start(), 2), "step": "call", **call}))

    def _write_line(self, line: str) -> None:
        """Only while holding `events_lock`. The page server reads the file at each printed line."""
        self.file.write(line + "\n")
        self.file.flush()
        print(line[:LETTERS_PRINTED], flush=True)

    def _compared_with_early_bodies(self, body: Event) -> Event:
        """Remembers a provisional body. A final one that is worse than the best of them says so,
        in `replaces_provisional`."""
        best, rank = self.best_early_body, VERDICTS.index(body["verdict"])
        rank_of_best = VERDICTS.index(best["verdict"]) if best else -1
        if body.get("provisional"):
            if rank >= rank_of_best:
                self.best_early_body = {key: body.get(key) for key in ("verdict", "from_shots")}
            return body
        return dict(body, replaces_provisional=best) if rank < rank_of_best else body

    def leave_out(self, shot: ShotNumber) -> None:
        """From now on nothing is written about this shot."""
        with self.events_lock:
            self.left_out_shots.add(shot)

    @staticmethod
    def _fields_about_definitions(asked_definitions: AskedDefinitions, main: str | None) -> Event:
        """The fields of an event that say which definitions are behind it, and where they ran."""
        if not asked_definitions:
            return {}
        answered = main if main in asked_definitions else asked_definitions[-1]
        others = [name for name in dict.fromkeys(asked_definitions) if name != answered]
        return dict(where=STEPS[answered][0], workflow=answered,
                    parts={name: STEPS[name][0] for name in others})


# ---- the steps
def looks_to_show(seen: list[Answer], ball: Event) -> list[dict[str, Any]]:
    """The `looks` of the `ball` event: what was found in each picture where it was looked for.

    seen: the answers of kick3d-ball-looks. In each row `detector` and `sam3` are what that model
    found (of several the one that was used, else the surest), or None; `xy` is the centre that the
    3D used, or None; `centre_from` who found that: "detector", "sam3", or "streak" for a blurred
    ball found by what moved, without a model.
    """
    used_places = {(view["shot"], place["frame"]): place["xy"]
                   for view in ball.get("views") or [] for place in view.get("flight") or []}
    used_places.update({(view["shot"], view["frame"]): view["xy"]
                        for view in ball.get("views") or [] if view.get("xy")})
    rows = []
    for answer in seen:
        look = answer["found"]
        used = used_places.get((look["shot"], look["frame"]))
        by_model, centre_from = {}, "streak" if used else None
        for model in ("detector", "sam3"):
            outlines = [find for find in look["finds"] if find["by"] == model]
            best = max(outlines, key=lambda find: (holds(find["ring"], used), find["conf"]),
                       default=None)
            by_model[model] = best and outline_to_show(best, with_ring=model == "sam3")
        # both may hold the centre: it is the one whose middle is nearer
        holding = [find for find in look["finds"] if holds(find["ring"], used)]
        if holding:
            centre_from = min(holding, key=lambda find: distance_of_middle(find, used))["by"]
        rows.append(dict(shot=look["shot"], frame=look["frame"], **by_model,
                         asked_sam3=bool(answer.get("asked_sam3")), xy=used,
                         centre_from=centre_from))
    return rows


def moved_in_time(motion: Event, shot: ShotNumber, pictures: int) -> Event | None:
    """The motion with one view taken some pictures later. None if the view is not in the motion,
    or is a slow replay: there a picture is not an instant."""
    row = next((row for row in motion.get("views") or [] if row["shot"] == shot), None)
    if not row or not row.get("frames") or row.get("speed") != 1 or row.get("repeated"):
        return None
    nothing = [None] * abs(pictures)
    moved = dict(row, shift=row["shift"] + pictures)
    for name in ("frames", "cameras"):
        moved[name] = (row[name][pictures:] + nothing if pictures > 0
                       else nothing + row[name][:pictures])
    return dict(motion, views=[moved if other is row else other for other in motion["views"]])


def nearest_ankle(body: Event, place: list[float]) -> str:
    """The name of the ankle of the body that is nearest to a place, metres."""
    joint_by_name = dict(zip(body["names"], body["joints"]))
    return min((name for name in ("left_ankle", "right_ankle") if joint_by_name[name]),
               key=lambda name: math.dist(joint_by_name[name], place))


def box_around(ring: list[list[float]]) -> list[float]:
    """[left, top, right, bottom] of an outline."""
    across, down = [point[0] for point in ring], [point[1] for point in ring]
    return [min(across), min(down), max(across), max(down)]


def holds(ring: list[list[float]], place: list[float] | None) -> bool:
    """Whether a place lies in the box round this outline; False without a place."""
    if not place:
        return False
    left, top, right, bottom = box_around(ring)
    return left <= place[0] <= right and top <= place[1] <= bottom


def distance_of_middle(find: Answer, place: list[float]) -> float:
    """From the middle of the box round a find to this place, pixels."""
    left, top, right, bottom = box_around(find["ring"])
    return math.hypot((left + right) / 2 - place[0], (top + bottom) / 2 - place[1])


def outline_to_show(find: Answer, with_ring: bool) -> dict[str, Any]:
    """A find for the page: its box, and with_ring also some points of its outline."""
    shown = dict(box=[round(edge, 1) for edge in box_around(find["ring"])],
                 conf=round(find["conf"], 2))
    if with_ring:
        ring = find["ring"]
        step = math.ceil(len(ring) / MOST_POINTS_OF_OUTLINE)
        shown["outline"] = [[round(edge, 1) for edge in point] for point in ring[::step]]
    return shown


class KickChain:
    """The steps from a video to a scene.

    shots, pictures_per_second: of the video, once the cuts are found.
    By shot number, for the picked shots with a camera: view_by_shot; looks_by_shot,
    what the pose model saw so far; failure_by_shot, why a shot could not be followed to the end.
    vitpose_at_contact, vitpose_in_motion: the shots whose joints ViTPose drew.
    picture_by_shot: the contact pictures. asked_again: the shots with a second opinion.
    better_by_second: those where the other views agree better with it.
    body_job: the search for the one body at contact, once it has begun.
    without_result: which of "motion" and "ball" did not come out; None until both were tried.
    exact_asked_at: {shot: when its exact contact was asked for}, while the answer is awaited.
    shots_looking_back: those whose contact is asked for again in the pictures before the first
    answer, once for each such request under way.
    late_shots: left out because that answer took too long.
    without_kicker: the shots in whose box ViTPose saw no player. No 3D is made from them.
    With a judge of the contacts: waiting_for_judge, where the shots wait for it; corrections, what
    it said; rough_sheet_by_shot, {shot: (sheet, frames of its tiles)}, to ask again.
    """

    def __init__(self, video: Path, out: Path, cuts: str, workflows: Workflows,
                 events: Events, cutoff_seconds: float | None = None,
                 contact_settings: ContactSettings = CONTACT_SETTINGS) -> None:
        """cuts: "hosted" or "local", where the cuts are found. cutoff_seconds: None waits for
        every shot; see `wait_for_shots`."""
        self.contact_settings = contact_settings
        self.waiting_for_judge: Any = None  # contact_judge.py `WaitingForJudge`
        self.judged_so_far: Any = None  # contact_judge.py `JudgedSoFar`
        self.corrections: list[dict[str, Any]] = []
        self.rough_sheet_by_shot: dict[ShotNumber, tuple[dict[str, str], list[FrameNumber]]] = {}
        self.why_no_rough_contact: dict[ShotNumber, str] = {}
        # with the judge, by shot: the rough candidates, and then the contacts beside the first
        self.rough_candidates: dict[ShotNumber, list[Answer]] = {}
        self.other_contacts: dict[ShotNumber, list[Contact]] = {}
        self.video, self.out, self.where_cuts_are_found = str(video), out, cuts
        self.workflows, self.events = workflows, events
        self.thread_pool = workflows.thread_pool
        self.shots: list[list[Any]] = []  # of each: first frame, last frame, how it begins
        self.pictures_per_second = None
        self.view_by_shot: dict[ShotNumber, View] = {}
        self.looks_by_shot: dict[ShotNumber, list[Answer]] = {}
        self.failure_by_shot: dict[ShotNumber, str] = {}
        self.vitpose_at_contact: set[ShotNumber] = set()
        self.vitpose_in_motion: set[ShotNumber] = set()
        self.picture_by_shot: dict[ShotNumber, dict[str, str]] = {}
        self.asked_again: set[ShotNumber] = set()
        self.better_by_second: list[ShotNumber] = []
        self.body_job: Future | None = None
        self.contact_by_shot: dict[ShotNumber, dict[str, Any]] = {}  # the events' fields
        self.camera_found_by_shot: dict[ShotNumber, dict[str, Any]] = {}
        self.without_result: list[str] | None = None
        self.cutoff_seconds = cutoff_seconds
        self.exact_asked_at: dict[ShotNumber, float] = {}
        self.shots_looking_back: list[ShotNumber] = []
        self.late_shots: list[ShotNumber] = []
        self.without_kicker: set[ShotNumber] = set()
        self.why_no_3d: str | None = None  # the judge left too few views
        if CONTACT_BY_VIEWS:  # where nothing moves, the same body is asked for twice
            self.workflows.remembered = {"kick3d-body"}

    def run(self) -> None:
        """All steps."""
        self.find_shots()
        self.settle_contacts()
        self.combine_views()

    def settle_contacts(self) -> None:
        """The contact of each view, for good. The order in which one is settled:

        1. The model names the event in each shot: roughly over the whole shot, then exactly.
        2. With the judge: all contacts side by side, and a wrong one is asked for again from 1.
           No camera and no joints are made before its word.
        3. With CONTACT_BY_VIEWS: a view that shows another moment of the same kick is moved. That
           takes cameras and joints, so they are made of the contacts of 2; those of a moved view
           are thrown away and made again (`forget_view`).

        The body, the motion and the ball that count are worked out only after this.
        """
        self.find_kicks()
        # TIMING CHECK: a step that times a contact from the ball and the boot belongs here. A frame
        # it changes goes through write_contact and work_from_contact, as in move_contact.
        if CONTACT_BY_VIEWS:
            self.move_contacts()

    def stop_if_out_of_credits(self) -> None:
        """Ends the run once Roboflow has refused a call for want of credits: `done` says so."""
        if self.workflows.is_out_of_credits:
            raise Refused(self.workflows.why_refused)

    def save_picture(self, name: str, text: str) -> None:
        """Writes a JPEG given as base64 text into the output folder."""
        (self.out / name).write_bytes(base64.b64decode(text))

    def is_left_out(self, shot: ShotNumber) -> bool:
        """Whether this shot no longer counts: not picked, or too late."""
        return shot in self.events.left_out_shots

    def used_shots(self) -> list[ShotNumber]:
        """The shots with a camera that count, in order."""
        return sorted(shot for shot in list(self.view_by_shot) if not self.is_left_out(shot))

    # ---- the cuts
    def find_shots(self) -> None:
        """The shots of the video."""
        asked_definitions = []
        if self.where_cuts_are_found == "hosted":
            found = self.shots_from_pieces(asked_definitions)
        else:
            found = self.workflows.ask("video-to-shots", dict(path=self.video), asked_definitions)
        self.shots, self.pictures_per_second = found["shots"], found["fps"]
        self.events.write("cuts", asked_definitions, partial=False, shots=self.shots,
                          frames_read=found["frames"], fps=self.pictures_per_second)

    def shots_from_pieces(self, asked_definitions: AskedDefinitions) -> Answer:
        """The shots, found by Roboflow in pieces of the video: {shots, fps, frames}."""
        video_pieces = self.workflows.ask("video-to-pieces", dict(path=self.video, most=PIECE),
                                          asked_definitions)
        jobs = [
            self.thread_pool.submit(self.workflows.ask, "kick3d-piece-cuts", dict(piece=piece),
                                    asked_definitions) for piece in video_pieces["pieces"]
        ]
        found = [job.result() for job in jobs]
        candidates = [cut for piece in found for cut in piece["candidates"]]
        joined = self.workflows.ask(
            "kick3d-join-cuts",
            dict(candidates=candidates, fps=video_pieces["fps"], frames=video_pieces["frames"]),
            asked_definitions)
        return dict(shots=joined["shots"], fps=video_pieces["fps"], frames=video_pieces["frames"])

    # ---- which shots show the kick
    def find_kicks(self) -> None:
        """Picks the shots that show the kick, and works on each until its joints are there."""
        asked_definitions = []
        self.expect_judge()
        sheet_jobs, rough_contact_jobs, asked_for_rough = self.start_sheets_and_rough_contacts(
            asked_definitions)
        jobs = {}
        # shots that wait for the judge must not take the threads of those it waits for
        threads = (ThreadPoolExecutor(max(len(self.shots), 1)) if self.waiting_for_judge
                   else self.thread_pool)
        for pick in self.pick_shots([job.result() for job in sheet_jobs], asked_definitions):
            self.write_pick(asked_definitions, pick)
            if pick["picked"]:
                shot = pick["shot"]
                jobs[shot] = threads.submit(self.work_on_shot, shot, pick["description"],
                                            rough_contact_jobs[shot], asked_for_rough[shot])
        self.wait_for_shots(jobs)

    def write_pick(self, asked_definitions: AskedDefinitions, pick: Answer) -> None:
        """The event of a label, which the judge waits for too."""
        self.events.write("pick", asked_definitions, "kick3d-pick", **pick)
        if self.waiting_for_judge:
            self.waiting_for_judge.note_pick(pick["shot"], pick["picked"])

    def start_sheets_and_rough_contacts(
        self, asked_definitions: AskedDefinitions
    ) -> tuple[list[Future], list[Future], list[AskedDefinitions]]:
        """Of every shot: the job of its sheets, that of its rough contact, and the definitions
        asked for the second. asked_definitions: those asked for the sheets."""
        numbers = range(len(self.shots))
        sheet_jobs = [
            self.thread_pool.submit(self.draw_sheets, shot, asked_definitions) for shot in numbers
        ]
        # the rough contact of every shot does not wait for the pick
        asked_for_rough = [[] for _ in numbers]
        rough_contact_jobs = [
            self.thread_pool.submit(self.find_rough_contact, shot, sheet_jobs[shot],
                                    asked_for_rough[shot]) for shot in numbers
        ]
        return sheet_jobs, rough_contact_jobs, asked_for_rough

    def wait_for_shots(self, jobs: dict[ShotNumber, Future]) -> None:
        """Waits until the picked shots are ready. jobs: {shot: the work on it}.

        With `cutoff_seconds` it stops as soon as VIEWS_ENOUGH views are ready and every other shot
        has waited longer than that for its exact contact. Those shots are left out.
        """
        waiting = dict(jobs)
        while waiting:
            wait(waiting.values(), SECONDS_BETWEEN_LOOKS, FIRST_COMPLETED)
            self.stop_if_out_of_credits()
            for shot in [shot for shot, job in waiting.items() if job.done()]:
                waiting.pop(shot).result()
            ready_views = [shot for shot in self.used_shots() if shot not in waiting]
            if waiting:
                self.show_views_so_far(ready_views)
            if waiting and self.may_stop_waiting(sorted(waiting), ready_views):
                self.leave_out_late_shots(sorted(waiting))
                return

    def may_stop_waiting(self, waiting: list[ShotNumber], ready_views: list[ShotNumber]) -> bool:
        """Whether the shots still waited for are left out now."""
        return (self.cutoff_seconds is not None and len(ready_views) >= VIEWS_ENOUGH
                and all(self.is_exact_contact_late(shot) for shot in waiting))

    def show_views_so_far(self, ready_views: list[ShotNumber]) -> None:
        """Called again and again while shots are waited for. Nothing here; see EarlyKickChain."""

    def is_exact_contact_late(self, shot: ShotNumber) -> bool:
        """Whether this shot has waited longer than `cutoff_seconds` for its exact contact."""
        asked_at = self.exact_asked_at.get(shot)
        return asked_at is not None and seconds_since_start() - asked_at > self.cutoff_seconds

    def leave_out_late_shots(self, shots: list[ShotNumber]) -> None:
        """Goes on without these shots, and tells the page why they get no camera."""
        for shot in shots:
            self.write_missing_camera(shot, [], None, "left out: the exact contact took longer "
                                      "than %g seconds" % self.cutoff_seconds)
            self.events.leave_out(shot)
        self.late_shots = shots

    def draw_sheets(self, shot: ShotNumber, asked_definitions: AskedDefinitions) -> Answer:
        """The two sheets of a shot: kick3d-sheets' answer, with the `frames` of the tiles."""
        shot_pictures = self.workflows.ask("sheet-frames",
                                           dict(path=self.video, n=shot, shot=self.shots[shot]),
                                           asked_definitions)
        sheets_of_shot = self.workflows.ask(
            "kick3d-sheets", dict(pictures=shot_pictures["pictures"], row=shot_pictures["row"]),
            asked_definitions)
        self.save_picture("sheets/shot_%d.jpg" % shot, sheets_of_shot["sheet"])
        self.save_picture("sheets/coarse_%d.jpg" % shot, sheets_of_shot["coarse"])
        self.events.write("sheet", asked_definitions, "kick3d-sheets", shot=shot,
                          sheet="sheets/shot_%d.jpg" % shot)
        return dict(sheets_of_shot, frames=shot_pictures["row"]["frames"])

    def pick_shots(self, sheets: list[Answer], asked_definitions: AskedDefinitions) -> list[Answer]:
        """Which shots show the kick: one row a shot."""
        pictures = [
            self.workflows.as_picture_input(sheets_of_shot["sheet"])
            for sheets_of_shot in sheets
        ]
        answer = self.workflows.ask(
            "kick3d-pick",
            dict(sheets=pictures, shots=[sheets_of_shot["shot"] for sheets_of_shot in sheets],
                 fps=self.pictures_per_second), asked_definitions)
        return answer["picks"]

    def find_rough_contact(self, shot: ShotNumber, sheet_job: Future,
                           asked_definitions: AskedDefinitions) -> FrameNumber | None:
        """The frame of the tile nearest to contact, or None if no tile was named."""
        sheets_of_shot = sheet_job.result()
        frames = sheets_of_shot["frames"]
        sheet = dict(type="base64", value=sheets_of_shot["coarse"])
        self.rough_sheet_by_shot[shot] = sheet, frames
        try:
            if self.contact_settings.judge:
                frame, why = self.ask_rough_candidates(shot, asked_definitions)
            elif self.contact_settings.goal_words:
                frame, why = self.ask_rough_scoring_contact(shot, asked_definitions)
            else:
                frame = self.workflows.ask("kick3d-contact", dict(sheet=[sheet], frames=[frames]),
                                           asked_definitions)["frame"]
                why = WHY_NO_TILE if frame is None else None
        except Exception as error:
            self.write_rough_contact(shot, None, frames, describe_failure(error),
                                     asked_definitions)
            raise
        if frame is None:
            self.why_no_rough_contact[shot] = why
        self.write_rough_contact(shot, frame, frames, why, asked_definitions)
        return frame

    def ask_rough_candidates(self, shot: ShotNumber, asked_definitions: AskedDefinitions
                             ) -> tuple[FrameNumber | None, str | None]:
        """The likeliest rough frame, or None and why there is none. All go to `rough_candidates`."""
        import contact_judge
        sheet, frames = self.rough_sheet_by_shot[shot]
        question = self.contact_settings.rough_prompt or question_for_candidates()
        named = self.workflows.ask(
            "kick3d-contact-goal", dict(sheet=[sheet], frames=[frames], prompt=question),
            asked_definitions)["candidates"]
        if not named:
            return None, WHY_NO_TILE
        different = contact_judge.different_moments(
            [one["frame"] for one in named], self.pictures_per_second, contact_judge.SECONDS_APART)
        self.rough_candidates[shot] = [named[place] for place in different[:MOST_CANDIDATES]]
        return named[0]["frame"], None

    def ask_rough_scoring_contact(
        self, shot: ShotNumber, asked_definitions: AskedDefinitions, feedback: str = ""
    ) -> tuple[FrameNumber | None, str | None]:
        """The rough frame of the scoring contact, or None and why this shot has none.

        feedback: what was wrong with a first answer; it is put behind the question.
        """
        sheet, frames = self.rough_sheet_by_shot[shot]
        question = self.prompt_of("kick3d-contact-goal", self.contact_settings.rough_prompt)
        answer = self.workflows.ask(
            "kick3d-contact-goal",
            dict(sheet=[sheet], frames=[frames], prompt=with_feedback(question, feedback)),
            asked_definitions)
        if answer["frame"] is not None:
            return answer["frame"], None
        seen = SEEN_INSTEAD.get(answer["seen"], "the answer cannot be read")
        return None, "no scoring contact in this shot: " + seen

    def prompt_of(self, name: str, given: str | None) -> str:
        """The text for the input `prompt` of a definition: the given one, else its default."""
        return given or next(wanted["default_value"]
                             for wanted in self.workflows.definitions[name]["inputs"]
                             if wanted["name"] == "prompt")

    def write_rough_contact(self, shot: ShotNumber, frame: FrameNumber | None,
                            frames: list[FrameNumber], why: str | None,
                            asked_definitions: AskedDefinitions) -> None:
        """The event of a rough contact. Its picture is a tile of a sheet: `tile_box` is the place,
        [left, top, width, height] in pixels. frames: those of all tiles."""
        tile_box = None
        if frame in frames:
            row, column = divmod(frames.index(frame), ROUGH_SHEET_COLUMNS)
            tile_box = [column * ROUGH_CELL_WIDTH, row * ROUGH_CELL_HEIGHT, ROUGH_CELL_WIDTH,
                        ROUGH_CELL_HEIGHT]
        self.events.write("rough_contact", asked_definitions, "kick3d-contact", shot=shot,
                          frame=frame, sheet="sheets/coarse_%d.jpg" % shot, tile_box=tile_box,
                          why=why)

    # ---- one picked shot. No shot waits for another
    def work_on_shot(self, shot: ShotNumber, description: str | None, rough_contact_job: Future,
                     asked_definitions: AskedDefinitions) -> None:
        """One picked shot: contact, camera, joints.

        rough_contact_job: gives its rough contact frame. asked_definitions: those asked for it.
        """
        contact = self.find_contact(shot, description, rough_contact_job, asked_definitions)
        if self.is_left_out(shot):
            return
        if contact["frame"] is None:
            self.write_missing_camera(shot, [], None, "no contact frame")
            return
        self.work_from_contact(shot, contact)

    def work_from_contact(self, shot: ShotNumber, contact: Contact) -> None:
        """Everything about one shot that is worked out from its contact frame. A view whose contact
        was moved comes here again."""
        view, picture = self.find_view(shot, contact)
        if not view:
            return
        at_contact = self.thread_pool.submit(self.look_at_contact, view, picture)
        try:
            self.follow_kicker(view, [])
        finally:  # nothing about this contact is told after this has ended
            wait([at_contact])
        at_contact.result()

    def find_view(self, shot: ShotNumber,
                  contact: Contact) -> tuple[View | None, dict[str, str] | None]:
        """The camera of one shot, for `work_from_contact`. Returns its view, empty or None without
        a camera or if the shot no longer counts, and the contact picture."""
        view, picture = self.find_camera(shot, contact)
        if not view or self.is_left_out(shot):
            return None, None
        self.looks_by_shot[shot] = []
        self.view_by_shot[shot] = view
        return view, picture

    def forget_view(self, shot: ShotNumber) -> None:
        """Throws away everything that was worked out from the contact frame of this shot."""
        if shot in self.view_by_shot:
            self.events.forget_early_body(shot)
        for of_each_shot in self.facts_by_shot():
            of_each_shot.pop(shot, None)
        for shots in self.sets_of_shots():
            shots.discard(shot)
        if shot in self.better_by_second:
            self.better_by_second.remove(shot)

    def facts_by_shot(self) -> list[dict[ShotNumber, Any]]:
        """Every {shot: what follows from its contact frame}."""
        return [self.view_by_shot, self.looks_by_shot, self.failure_by_shot, self.picture_by_shot,
                self.camera_found_by_shot]

    def sets_of_shots(self) -> list[set[ShotNumber]]:
        """Every set of shots that follows from their contact frames."""
        return [self.vitpose_at_contact, self.vitpose_in_motion, self.asked_again,
                self.without_kicker]

    def find_contact(self, shot: ShotNumber, description: str | None, rough_contact_job: Future,
                     asked_definitions: AskedDefinitions) -> Contact:
        """The exact contact frame, and the kicker's box in it.

        If it was not found, `why` says so and the rest is None.
        """
        missing_contact = dict(frame=None, confidence=None, kicker_box=None)
        coarse = None
        try:
            coarse = rough_contact_job.result()
            if coarse is None:
                contact = dict(missing_contact,
                               why=self.why_no_rough_contact.get(shot, WHY_NO_TILE))
            elif self.contact_settings.judge:
                contact = self.find_candidates(shot, description, asked_definitions)
                coarse = contact.get("coarse", coarse)
            else:
                contact = self.ask_exact_contact(shot, description, coarse, asked_definitions)
        except Exception as error:  # noqa: BLE001
            contact = dict(missing_contact, why=describe_failure(error))
        self.write_contact(shot, contact, coarse, asked_definitions)
        if self.waiting_for_judge is None:
            return contact
        judged = self.waiting_for_judge.outcome_of(shot, contact)
        if judged is not contact and not self.is_left_out(shot):
            # of a dropped one the coarse frame stays as it was first found
            self.write_contact(shot, judged, judged.get("coarse", coarse),
                               ["kick3d-contact-judge"], judged=True)
        return judged

    def find_candidates(self, shot: ShotNumber, description: str | None,
                        asked_definitions: AskedDefinitions) -> Contact:
        """The exact contact of every rough candidate, side by side. Returns the likeliest that was
        found; the others go to `other_contacts`, for the judge."""
        import contact_judge

        def find(candidate: Answer) -> Contact:
            """One of them. A failure is an answer without a frame."""
            try:
                contact = self.ask_exact_contact(shot, description, candidate["frame"],
                                                 asked_definitions)
            except Exception as error:  # noqa: BLE001
                contact = dict(frame=None, confidence=None, kicker_box=None,
                               why=describe_failure(error))
            return dict(contact, coarse=candidate["frame"], shows=candidate["shows"])

        candidates = self.rough_candidates[shot]
        with ThreadPoolExecutor(len(candidates)) as own_pool:
            answers = list(own_pool.map(find, candidates))
        found = [contact for contact in answers if contact["frame"] is not None]
        if not found:
            return answers[0]
        different = contact_judge.different_moments(
            [contact["frame"] for contact in found], self.pictures_per_second,
            contact_judge.SECONDS_OF_ONE_CONTACT)
        self.other_contacts[shot] = [found[place] for place in different[1:]]
        return found[0]

    def write_contact(self, shot: ShotNumber, contact: Contact, coarse: FrameNumber | None,
                      asked_definitions: AskedDefinitions, **more: Any) -> None:
        """The event of a contact, and its trace. more: further fields.

        Every contact is written here, so here everything from an earlier one of the shot ends.
        """
        self.forget_view(shot)
        exact = "kick3d-contact-exact"
        rough = "kick3d-contact-goal" if self.contact_settings.goal_words else "kick3d-contact"
        fields = self.contact_by_shot[shot] = dict(
            method=exact if exact in asked_definitions or more else rough,
            frame=contact["frame"], confidence=contact["confidence"], why=contact["why"],
            coarse=coarse,
            # top, left, bottom, right in thousandths of the whole picture
            kicker_box=contact["kicker_box"])
        fields.update({name: contact[name] for name in ("ball", "boxes_seen", "looked_back_from")
                       if contact.get(name)})
        fields.update(more)
        self.events.write("contact", asked_definitions, exact, shot=shot, **fields)
        if contact["frame"] is not None:
            self.write_trace(shot, contact, coarse)
        elif more:  # the trace of the answer that no longer counts
            (self.out / ("trace_%d.json" % shot)).unlink(missing_ok=True)

    # ---- the judge: all contacts side by side, then one more try for the wrong ones
    def expect_judge(self) -> None:
        """With a judge, every picked shot waits for it after its contact."""
        if self.contact_settings.judge:
            import contact_judge
            self.judged_so_far = contact_judge.JudgedSoFar()
            longest = self.cutoff_seconds
            self.waiting_for_judge = contact_judge.WaitingForJudge(
                range(len(self.shots)), self.judge_contacts,
                SECONDS_AFTER_THE_OTHERS if longest is None else longest)

    def judge_contacts(self, contacts: dict[ShotNumber, Contact]) -> dict[ShotNumber, Contact]:
        """The contacts that count: of each shot the candidate that shows the scoring contact, else
        what a second search found.

        contacts: of every picked shot, or in a later pass of those that came late. Those are
        compared with the right ones of the passes before. Writes a `contact_judged` event a shot
        and CORRECTIONS_FILE.
        """
        import contact_judge
        started, asked_definitions, so_far = time.time(), [], self.judged_so_far
        contacts = {shot: contact for shot, contact in contacts.items() if not self.is_left_out(shot)}
        so_far.passes += 1
        so_far.contacts.update(contacts)
        candidates = {shot: [contact, *self.other_contacts.get(shot, [])]
                      for shot, contact in contacts.items() if contact["frame"] is not None}
        if not candidates:
            return contacts
        right_before = {shot: [contact] for shot, contact in so_far.right.items()}
        verdicts, same = self.judge_candidates(candidates, right_before, asked_definitions)
        wrong = {shot: contact_judge.feedback_sentence(said[0]) for shot, said in verdicts.items()
                 if contact_judge.choose(said) is None}
        second, second_verdicts = {}, {}
        if wrong:
            with ThreadPoolExecutor(len(wrong)) as own_pool:
                answers = own_pool.map(lambda shot: self.find_contact_again(shot, wrong[shot]), wrong)
                second = dict(zip(wrong, answers))
            found_again = {shot: [contact] for shot, contact in second.items()
                           if contact["frame"] is not None}
            if found_again:
                # beside those that were right, to compare; what is said of these now does not count
                beside = {shot: [candidates[shot][contact_judge.choose(said)]]
                          for shot, said in verdicts.items() if shot not in wrong}
                said_again, _ = self.ask_judge(found_again, {**right_before, **beside}, "second",
                                               asked_definitions)
                second_verdicts = {shot: said_again[shot][0] for shot in found_again}
        judged, corrections = contact_judge.decide_between(candidates, verdicts, second,
                                                           second_verdicts)
        so_far.add(judged, corrections, same, time.time() - started)
        self.corrections = so_far.corrections
        self.why_no_3d = contact_judge.why_too_few({**so_far.contacts, **so_far.judged},
                                                   so_far.corrections)
        self.write_corrections(corrections, wrong, second, asked_definitions)
        return {**contacts, **judged}

    def judge_candidates(self, candidates: dict[ShotNumber, list[Contact]],
                         right_before: dict[ShotNumber, list[Contact]],
                         asked_definitions: AskedDefinitions
                         ) -> tuple[dict[ShotNumber, list[Answer]], bool | None]:
        """The verdicts on the candidates of each shot, and whether all rows show the same contact.

        All at once if they fit one sheet. Else the first of each shot, and then the others of those
        shots whose first is not the scoring contact, beside the right ones. right_before: the right
        contacts of an earlier pass.
        """
        import contact_judge
        if contact_judge.is_one_sheet(sum(map(len, candidates.values())), len(right_before)):
            return self.ask_judge(candidates, right_before, "first", asked_definitions)
        verdicts, same = self.ask_judge({shot: some[:1] for shot, some in candidates.items()},
                                        right_before, "first", asked_definitions)
        is_right = {shot: said[0]["event"] == contact_judge.SCORING_CONTACT
                    for shot, said in verdicts.items()}
        others = {shot: some[1:] for shot, some in candidates.items()
                  if some[1:] and not is_right[shot]}
        if others:
            beside = {shot: some[:1] for shot, some in candidates.items() if is_right[shot]}
            said, _ = self.ask_judge(others, {**right_before, **beside}, "candidates",
                                     asked_definitions)
            for shot in others:
                verdicts[shot] = verdicts[shot] + said[shot]
        return verdicts, same

    def ask_judge(self, contacts: dict[ShotNumber, list[Contact]],
                  beside: dict[ShotNumber, list[Contact]], which: str,
                  asked_definitions: AskedDefinitions
                  ) -> tuple[dict[ShotNumber, list[Answer]], bool | None]:
        """The verdict on each of these contacts, and whether all show the same one.

        beside: right contacts, to compare with. which: "first", "candidates" or "second", for the
        names of the sheets' files. With too many rows for one sheet, a request a sheet. Every sheet
        has some of `beside`. If there are none, the first sheet is judged alone, and the contacts it
        is surest of stand on all others; without such a one the sheets cannot be compared.
        """
        import contact_judge
        rows_by_shot = {shot: len(some) for shot, some in contacts.items()}
        sheets = contact_judge.plan_sheets(rows_by_shot, sorted(beside))
        name = which + ("_pass%d" % self.judged_so_far.passes if self.judged_so_far.passes > 1 else "")
        verdicts, same = {}, []
        if len(sheets) > 1 and not beside:
            shots = sheets[0]
            verdicts, same_on_first = self.ask_about_sheet_twice(
                {shot: contacts[shot] for shot in shots}, name, asked_definitions)
            same.append(same_on_first)
            beside = {shot: [contacts[shot][place]]
                      for shot, place in contact_judge.surest(verdicts).items()}
            sheets = [shots, *contact_judge.plan_sheets(
                {shot: rows for shot, rows in rows_by_shot.items() if shot not in shots},
                sorted(beside))]
        asked_before, shown = len(same), {**contacts, **beside}
        with ThreadPoolExecutor(len(sheets)) as own_pool:
            answers = list(own_pool.map(lambda number: self.ask_about_sheet_twice(
                {shot: shown[shot] for shot in sheets[number]},
                name + ("_%d" % (number + 1) if number else ""), asked_definitions),
                range(asked_before, len(sheets))))
        for of_sheet, same_on_sheet in answers:
            same.append(same_on_sheet)
            verdicts.update({shot: said for shot, said in of_sheet.items() if shot not in beside})
        are_tied = beside or len(sheets) == 1 and self.judged_so_far.passes == 1
        return verdicts, contact_judge.all_same([*same, *([] if are_tied else [None])])

    def ask_about_sheet_twice(self, contacts: dict[ShotNumber, list[Contact]], name: str,
                              asked_definitions: AskedDefinitions
                              ) -> tuple[dict[ShotNumber, list[Answer]], bool | None]:
        """As `ask_about_sheet`. A request that fails is made once more; then the verdicts say that
        it failed."""
        import contact_judge
        for _ in range(TRIES_WITH_THE_JUDGE):
            try:
                return self.ask_about_sheet(contacts, name, asked_definitions)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        return {shot: [contact_judge.failed_request()] * len(some)
                for shot, some in contacts.items()}, None

    def ask_about_sheet(self, contacts: dict[ShotNumber, list[Contact]], name: str,
                        asked_definitions: AskedDefinitions
                        ) -> tuple[dict[ShotNumber, list[Answer]], bool | None]:
        """One request to the judge. name: of the sheet's file."""
        import contact_judge
        shots = sorted(contacts)
        rows = [dict(contact_judge.plan_row(contact, self.shots[shot], self.pictures_per_second),
                     view=view)
                for view, shot in enumerate(shots, start=1) for contact in contacts[shot]]
        sheet = self.workflows.ask("judge-sheet", dict(path=self.video, rows=rows),
                                   asked_definitions)["sheet"]
        self.save_picture("sheets/judge_%s.jpg" % name, sheet["value"])
        question = self.prompt_of("kick3d-contact-judge", self.contact_settings.judge_prompt)
        answer = self.workflows.ask("kick3d-contact-judge", dict(sheet=[sheet], prompt=question),
                                    asked_definitions)
        verdicts = iter(contact_judge.read_verdicts(answer["rows"], len(rows)))
        return ({shot: list(itertools.islice(verdicts, len(contacts[shot]))) for shot in shots},
                answer["same_contact_in_all_rows"])

    def find_contact_again(self, shot: ShotNumber, feedback: str) -> Contact:
        """Rough and exact contact once more, told what was wrong. Has the rough frame in `coarse`.

        A request that fails is made once more; then the answer has `request_failed`.
        """
        missing_contact = dict(frame=None, confidence=None, kicker_box=None)
        for _ in range(TRIES_WITH_THE_JUDGE):
            coarse, asked_definitions = None, []
            try:
                coarse, why = self.ask_rough_scoring_contact(shot, asked_definitions, feedback)
                if coarse is None:
                    return dict(missing_contact, why=why, coarse=None)
                contact = self.ask_exact_contact(shot, None, coarse, asked_definitions, feedback)
                return dict(contact, coarse=coarse)
            except Exception as error:  # noqa: BLE001
                why = describe_failure(error)
        return dict(missing_contact, why=why, coarse=coarse, request_failed=True)

    def write_corrections(self, corrections: list[Event], wrong: dict[ShotNumber, str],
                          second: dict[ShotNumber, Contact],
                          asked_definitions: AskedDefinitions) -> None:
        """What the judge said and what came of it: an event for each shot of this pass, and one file
        for all passes."""
        import contact_judge
        so_far = self.judged_so_far
        for row in corrections:
            shot = row["shot"]
            row.update(first_coarse=self.contact_by_shot[shot]["coarse"],
                       second_coarse=second.get(shot, {}).get("coarse"),
                       added_to_prompt=wrong.get(shot),
                       second_why=second.get(shot, {}).get("why"), judged_in_pass=so_far.passes)
            self.events.write("contact_judged", asked_definitions, "kick3d-contact-judge", **row)
        content = dict(video=Path(self.video).name, seconds=round(so_far.seconds, 1),
                       same_contact_in_all_rows=contact_judge.all_same(so_far.same),
                       goal_words=self.contact_settings.goal_words, why_no_3d=self.why_no_3d,
                       shots=so_far.corrections,
                       without_contact=[dict(shot=shot, why=contact["why"])
                                        for shot, contact in sorted(so_far.contacts.items())
                                        if shot not in so_far.judged])
        (self.out / CORRECTIONS_FILE).write_text(json.dumps(content, indent=1) + "\n")

    def contacts_of(self, descriptions: dict[ShotNumber, str | None]) -> ContactsFound:
        """The contact step alone, for `find_contacts`. descriptions: of each picked shot, or None."""
        self.expect_judge()
        own_pool = ThreadPoolExecutor(max(2 * len(descriptions), 1))  # these wait for each other

        def find(shot: ShotNumber, description: str | None) -> None:
            sheet_job, asked_definitions = Future(), []
            try:
                sheet_job.set_result(self.draw_sheets(shot, []))
            except Exception as error:  # noqa: BLE001
                sheet_job.set_exception(error)
            rough_contact_job = own_pool.submit(self.find_rough_contact, shot, sheet_job,
                                                asked_definitions)
            self.find_contact(shot, description, rough_contact_job, asked_definitions)

        if self.waiting_for_judge:
            for shot in range(len(self.shots)):
                self.waiting_for_judge.note_pick(shot, shot in descriptions)
        for job in [own_pool.submit(find, *item) for item in descriptions.items()]:
            job.result()
        return ContactsFound({shot: self.contact_by_shot[shot] for shot in sorted(descriptions)},
                             self.corrections)

    def words_for_exact(self, description: str | None, feedback: str) -> str:
        """What the exact step is told about the kick: with the goal words these, for every shot."""
        if self.contact_settings.goal_words or feedback:
            return with_feedback(WORDS_ABOUT_THE_SCORING_CONTACT, feedback)
        return description or ""

    def ask_exact_contact(self, shot: ShotNumber, description: str | None, coarse: FrameNumber,
                          asked_definitions: AskedDefinitions, feedback: str = "") -> Contact:
        """The exact contact frame, from every picture round the rough one. feedback: what was
        wrong with a first answer."""
        words = self.words_for_exact(description, feedback)
        try:
            if CONTACT_ASKS > 1:
                return self.ask_contact_often(shot, words, coarse, asked_definitions)
            return self.ask_contact_once(shot, words, coarse, asked_definitions)
        finally:
            self.exact_asked_at.pop(shot, None)

    def ask_contact_once(self, shot: ShotNumber, words: str | None, coarse: FrameNumber,
                         asked_definitions: AskedDefinitions) -> Contact:
        """The contact frame in the stretch round `coarse`. words: what the kick looks like.

        If the ball has left the boot in the picture named, only those before it are looked at again.
        Without an answer there, or with one about another player, the one before stays.
        `looked_back_from`: the frames that were too late.
        """
        pictures_around = self.workflows.ask(
            "contact-frames", dict(path=self.video, shot=self.shots[shot], coarse=coarse),
            asked_definitions)
        self.exact_asked_at.setdefault(shot, seconds_since_start())
        pictures, numbers = pictures_around["pictures"], pictures_around["numbers"]

        def ask_about_first(count: int) -> Contact:
            return self.workflows.ask(
                "kick3d-contact-exact",
                dict(frames=pictures[:count], numbers=numbers[:count], words=words or ""),
                asked_definitions)

        def look_back(count: int) -> Contact:
            self.shots_looking_back.append(shot)
            try:
                return ask_about_first(count)
            finally:
                self.shots_looking_back.remove(shot)

        return contact_with_ball_at_boot(ask_about_first(len(numbers)), look_back, numbers)

    def ask_contact_often(self, shot: ShotNumber, words: str, coarse: FrameNumber,
                          asked_definitions: AskedDefinitions) -> Contact:
        """The earliest contact of several asks at once, the last of them in a later stretch; see
        `earliest_contact`.

        All are told that the touch towards the goal is meant. When two answers differ, the later
        one is mostly wrong: the ball has left by then. Without a contact in any, the first answer.
        """
        if not words.startswith(WORDS_ABOUT_THE_SCORING_CONTACT):  # these say it already
            words = " ".join([words, WORDS_ABOUT_THE_GOAL] if words else [WORDS_ABOUT_THE_GOAL])
        later = coarse + round(SECONDS_LATER * self.pictures_per_second)
        own_pool = ThreadPoolExecutor(CONTACT_ASKS)
        jobs = [own_pool.submit(self.ask_contact_once, shot, words, middle, asked_definitions)
                for middle in [coarse] * (CONTACT_ASKS - 1) + [later]]
        own_pool.shutdown(wait=False)
        waiting, last_moment = set(jobs), None
        while waiting:
            seconds = None if last_moment is None else max(last_moment - time.time(), 0)
            done, waiting = wait(waiting, timeout=seconds, return_when=FIRST_COMPLETED)
            if not done:
                break
            if last_moment is None and any(has_contact(job) for job in done):
                last_moment = time.time() + SECONDS_FOR_OTHER_ANSWERS
        found = [job.result() for job in jobs if job.done() and has_contact(job)]
        return earliest_contact(found) if found else jobs[0].result()

    def write_trace(self, shot: ShotNumber, contact: Contact, coarse: FrameNumber) -> None:
        """trace_N.json, in the layout of the laptop chain, which has a box in three pictures."""
        trace = dict(centre=contact["frame"], box=[contact["kicker_box"]] * 3, coarse=coarse,
                     note="one box, at the contact frame, repeated")
        (self.out / ("trace_%d.json" % shot)).write_text(json.dumps(trace))

    def find_camera(
        self, shot: ShotNumber, contact: Contact
    ) -> tuple[View | None, dict[str, str] | None]:
        """The camera of the contact picture. Returns its view, empty or None without a camera, and
        the picture."""
        asked_definitions, frame = [], contact["frame"]
        # %s stays in the name: the solver puts the name of its method there
        drawing = str(self.out / ("camera_%d_%d_%%s.jpg" % (shot, frame)))
        try:
            answer = self.workflows.ask(
                "contact-to-camera",
                dict(path=self.video, n=shot, shot=self.shots[shot], frame=frame,
                     kicker_box=contact["kicker_box"], drawing=drawing), asked_definitions)
        except Exception as error:  # noqa: BLE001
            self.write_missing_camera(shot, asked_definitions, frame, describe_failure(error))
            return None, None
        self.save_picture("contact_%d.jpg" % shot, answer["jpeg"]["value"])
        self.camera_found_by_shot[shot] = answer["found"]
        self.events.write("camera", asked_definitions, shot=shot, **answer["found"])
        return answer["view"], answer["jpeg"]

    def write_missing_camera(self, shot: ShotNumber, asked_definitions: AskedDefinitions,
                             frame: FrameNumber | None, why: str) -> None:
        """The event of a shot whose camera could not be looked for."""
        self.events.write("camera", asked_definitions, shot=shot, frame=frame, accepted=False,
                          camera=None, score=None, why=[why])

    def look_at_contact(self, view: View, picture: dict[str, str]) -> None:
        """Joints, toes and ball in the contact picture, for the one body at contact and the page.

        Puts the people seen into the view.
        """
        asked_definitions, pose_note = [], None
        self.picture_by_shot[view["shot"]] = picture
        if VITPOSE_DRAWS:
            try:
                answer = self.workflows.ask("contact-joints", dict(path=self.video, view=view),
                                            asked_definitions)
                view["people"] = [person for person in answer["people"] if is_kicker(person)]
                self.vitpose_at_contact.add(view["shot"])
                unsure = {}
                if answer["people"] and not view["people"]:
                    self.without_kicker.add(view["shot"])
                    unsure = dict(conf=answer["people"][0]["conf"])
                self.write_joints(view, None, KICKER_NOT_FOUND if unsure else None,
                                  asked_definitions, **unsure)
                return
            except Exception as error:  # noqa: BLE001
                pose_note = "RF-DETR was used: " + describe_failure(error, LETTERS_OF_NOTE)
        people, ball, note = self.look_with_our_model(view, picture, asked_definitions)
        # KNOWN ISSUE (2026-12-28): `follow_kicker` may be sending this view at the same moment, so
        # whether `people` is in the input of follow-camera depends on which thread is first.
        view["people"] = people
        self.write_joints(view, ball, note, asked_definitions, pose_note)

    def look_with_our_model(
        self, view: View, picture: dict[str, str], asked_definitions: AskedDefinitions
    ) -> tuple[list[Answer], Answer | None, str | None]:
        """The people and the ball in the contact picture, from our fine-tuned RF-DETR Pose, and a
        note if something went wrong."""
        people, ball, note = [], None, None
        try:
            answer = self.workflows.ask("kick3d-picture",
                                        dict(image=[picture], kicker_box=[view["box"]]),
                                        asked_definitions)
            people, ball = answer["people"], answer["ball"]
            answer = self.workflows.ask("contact-toes",
                                        dict(path=self.video, view=view, people=people),
                                        asked_definitions)
            people, note = answer["people"], answer["note"]
        except Exception as error:  # noqa: BLE001
            note = describe_failure(error, LETTERS_OF_NOTE)
        return people, ball, note

    def model_at_contact(self, shots: Iterable[ShotNumber]) -> Event:
        """Which model drew the joints at contact in these shots: `pose` and `pose_name`."""
        return which_model(shots, self.vitpose_at_contact, "ours", POSE_NAME)

    def write_joints(self, view: View, ball: Answer | None, note: str | None,
                     asked_definitions: AskedDefinitions, pose_note: str | None = None,
                     **more: Any) -> None:
        """The event with the kicker's joints at contact: he is the best of the people seen."""
        people = view["people"]
        kicker = people[0] if people else {}
        why = None if kicker else note or "nobody found where the kicker should be"
        toe_tips = kicker.get("toes") or [[None], [None]]
        left_toe, right_toe = (None if tip[0] is None else tip for tip in toe_tips)
        fields = dict(xy=kicker.get("xy"), conf=kicker.get("conf"), score=kicker.get("score"),
                      turn=kicker.get("turn"), crop=None, people=len(people), why=why,
                      left_toe=left_toe, right_toe=right_toe, toe_conf=kicker.get("toe_conf"),
                      toe_note=note or None, ball_in_picture=ball)
        self.events.write("joints", asked_definitions, "kick3d-picture", shot=view["shot"],
                          frame=view["contact"], **self.model_at_contact([view["shot"]]),
                          pose_note=pose_note, **dict(fields, **more))

    def follow_kicker(self, view: View, reach: list[int], by_our_model: bool = False) -> None:
        """The camera out to `reach`, then his joints ring by ring.

        Each ring's answers place the crops of the next. reach: [offset back, offset ahead], or []
        for the usual window. A failure ends only this shot's following: what was seen stays.
        """
        shot, asked_definitions = view["shot"], []
        try:
            offsets_already_asked = [look["offset"] for look in self.looks_by_shot[shot]]
            followed = self.workflows.ask(
                "follow-camera", dict(path=self.video, view=view, reach=reach,
                                      asked=offsets_already_asked), asked_definitions)
            if followed["failed"]:
                raise RuntimeError(followed["failed"])
            if (VITPOSE_DRAWS and not by_our_model
                    and self.follow_with_vitpose(view, followed["rings"], asked_definitions)):
                return
            for ring in followed["rings"]:
                self.looks_by_shot[shot] = self.looks_by_shot[shot] + self.look_at_ring(
                    view, ring, asked_definitions)
        except Exception as error:  # noqa: BLE001
            failure = str(error)[:LETTERS_OF_FAILURE]
            self.failure_by_shot[shot] = in_plain_words(failure)
            self.events.write("following", asked_definitions, shot=shot, failed=failure)

    def follow_with_vitpose(self, view: View, rings: list[list[int]],
                            asked_definitions: AskedDefinitions) -> bool:
        """His joints in all these pictures, from ViTPose. False if it did not answer."""
        shot = view["shot"]
        offsets = [offset for ring in rings for offset in ring]
        try:
            looks = self.workflows.ask("kicker-joints",
                                       dict(path=self.video, view=view, offsets=offsets,
                                            seen=self.looks_by_shot[shot]),
                                       asked_definitions)["looks"]
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return False
        self.looks_by_shot[shot] = self.looks_by_shot[shot] + looks
        self.vitpose_in_motion.add(shot)
        return True

    def look_at_ring(self, view: View, ring: list[int],
                     asked_definitions: AskedDefinitions) -> list[Answer]:
        """Everybody the pose model sees in one ring of pictures, one row a picture."""
        rows = self.workflows.ask(
            "kicker-crops",
            dict(path=self.video, view=view, ring=ring, seen=self.looks_by_shot[view["shot"]]),
            asked_definitions)["rows"]
        found = self.workflows.ask_in_batches("kick3d-motion-joints", rows,
                                              dict(image="image", kicker_box="box"),
                                              asked_definitions)
        return [dict(offset=row["offset"], corner=row["corner"], expected=row["expected"],
                     people=answer["people"]) for row, answer in zip(rows, found)]

    # ---- all views together
    def combine_views(self) -> None:
        """All views at once: the body at contact, the motion, the ball, the scene.

        With no view the Workflows are asked all the same: they say why they refuse.
        """
        self.stop_if_out_of_credits()
        views = [self.view_by_shot[shot] for shot in self.used_shots()]
        self.body_job = self.thread_pool.submit(self.find_body, views)
        self.events.write("body3d_seq_started", [])
        motion = self.find_motion([view for view in views
                                   if view["shot"] not in self.without_kicker])
        if self.workflows.is_out_of_credits:
            self.body_job.result()  # it may have been asked in time
            self.stop_if_out_of_credits()
        body_solver = BodySolver(self.workflows, self.events) if BODY_SOLVER_ON else None
        if body_solver:
            body_solver.start(motion)
        ball = self.find_ball(motion)
        results = {"motion": motion.event, "ball": ball}
        self.without_result = [name for name, event in results.items()
                               if event["verdict"] == "refused"]
        body = self.body_job.result()
        self.make_scene(views, motion.event, body, ball)
        parts = dict(motion=motion.event, body=body, ball=ball, given=motion.views_in_numbers)
        (self.out / "motion.json").write_text(json.dumps(parts))
        if body_solver:
            body_solver.stop()
        self.stop_if_out_of_credits()

    def find_body(self, views: list[View]) -> Event:
        """The one 3D body at contact."""
        asked_definitions = []
        body, seconds = self.ask_for_body(views, asked_definitions)
        unclear_views = self.unclear_views(body, views) if SECOND_OPINION_ON else []
        if unclear_views:
            if body["verdict"] != "refused":
                self.write_body(body, seconds, asked_definitions, provisional=True,
                                from_shots=[view["shot"] for view in views])
            started = time.time()
            body = self.body_with_second_opinion(views, unclear_views, body, asked_definitions)
            seconds = round(seconds + time.time() - started, 2)
        self.write_body(body, seconds, asked_definitions)
        return body

    # ---- a second opinion
    @staticmethod
    def unclear_views(body: Event, views: list[View]) -> list[View]:
        """The views to ask our own model about: those that ViTPose's body does not use or uses
        with left and right exchanged; all of them if that body is thin."""
        if is_thin(body):
            return views
        clear = {row["shot"] for row in body["views"] if row["used"] and not row.get("swapped")}
        return [view for view in views if view["shot"] not in clear]

    def body_with_second_opinion(self, views: list[View], unclear_views: list[View], body: Event,
                                 asked_definitions: AskedDefinitions) -> Event:
        """The body when the unclear views have the people of both models to choose from.

        kick3d-body takes in each view the person who agrees best with the other views. Its answer
        replaces `body` only if it is better. `better_by_second`: where it took our model's.
        """
        # a pool of its own: this runs in the common one, which may be full of waiting jobs
        with ThreadPoolExecutor(len(unclear_views)) as own_pool:
            looks = list(own_pool.map(
                lambda view: self.look_with_our_model(view, self.picture_by_shot[view["shot"]],
                                                      asked_definitions), unclear_views))
        look_by_shot = {view["shot"]: look for view, look in zip(unclear_views, looks) if look[0]}
        self.asked_again.update(look_by_shot)
        if not look_by_shot:
            return body
        both = [View(view, people=[*(view.get("people") or []),
                                   *look_by_shot.get(view["shot"], [[]])[0]]) for view in views]
        second_body, _ = self.ask_for_body(both, asked_definitions)
        replaces_first = is_better(second_body, body)
        for row in second_body["views"]:
            view = self.view_by_shot[row["shot"]]
            number_of_ours = (row.get("person") or 0) - len(view.get("people") or [])
            if not row["used"] or number_of_ours < 0:
                continue
            self.better_by_second.append(row["shot"])
            if replaces_first:
                people, ball, note = look_by_shot[row["shot"]]
                chosen = people[number_of_ours]
                view["people"] = [chosen, *(one for one in people if one is not chosen)]
                row["person"] = 0
                self.vitpose_at_contact.discard(row["shot"])
                self.write_joints(view, ball, note, ["kick3d-picture"], second_opinion=True)
        return second_body if replaces_first else body

    def motion_with_second_opinion(self, views: list[View], found: MotionResult,
                                   asked_definitions: AskedDefinitions) -> MotionResult:
        """A thin motion once more, with the kicker followed by our own model in the views where the
        body at contact agreed better with it: in all of them, else in one. The first motion that is
        better and has a foot that kicks replaces `found`."""
        shots = sorted(self.better_by_second)
        if not shots:
            return found
        looks_of_vitpose = {shot: self.looks_by_shot[shot] for shot in shots}

        def try_in(tried: list[ShotNumber]) -> MotionResult | None:
            """The motion with our model in these views, or None if the request failed."""
            views_in_numbers = [numbers[view["shot"]] if view["shot"] in tried else first
                                for view, first in zip(views, found.views_in_numbers)]
            try:
                answer = self.ask_motion(views_in_numbers, asked_definitions)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                return None
            return MotionResult(without_far_joints(answer["motion"]), answer, views_in_numbers,
                                found.further)

        # a pool of its own, as for the body
        with ThreadPoolExecutor(len(shots) + 1) as own_pool:
            numbers = dict(zip(shots, own_pool.map(
                lambda shot: self.follow_with_our_model(shot, found.further.get(shot)), shots)))
            choices = [shots, *([shot] for shot in shots if len(shots) > 1)]
            tries = list(own_pool.map(try_in, choices))
        for tried, motion in zip(choices, tries):
            if (motion and has_kicking_foot(motion.event)
                    and is_better(motion.event, found.event)):
                self.vitpose_in_motion.difference_update(tried)
                self.looks_by_shot.update({shot: looks_of_vitpose[shot]
                                           for shot in shots if shot not in tried})
                return motion
        self.looks_by_shot.update(looks_of_vitpose)
        return found

    def follow_with_our_model(self, shot: ShotNumber, reach: list[int] | None) -> Answer:
        """The kicker followed again, by our own model, and the numbers of the view."""
        view = self.view_by_shot[shot]
        self.looks_by_shot[shot] = []
        self.follow_kicker(view, [], by_our_model=True)
        if reach:
            self.follow_kicker(view, reach, by_our_model=True)
        return self.ask_for_numbers(view, [])["numbers"]

    def models_of_views(self, rows: list[Event], shots_of_vitpose: set[ShotNumber]) -> list[Event]:
        """The rows of a body or motion with the model that drew each view."""
        if not SECOND_OPINION_ON:
            return rows
        return [dict(row, pose=which_model([row["shot"]], shots_of_vitpose, "ours", "")["pose"],
                     second_opinion=row["shot"] in self.asked_again) for row in rows]

    def ask_for_body(self, views: list[View],
                     asked_definitions: AskedDefinitions) -> tuple[Event, float]:
        """The body at contact from these views, and the seconds it took."""
        started = time.time()
        if self.why_no_3d:
            return refused_event(self.why_no_3d), 0.0
        try:
            contact_views = [
                dict(shot=view["shot"], camera=view["camera"], score=view["score"],
                     people=view.get("people") or []) for view in views
            ]
            body = self.workflows.ask("kick3d-body", dict(views=contact_views),
                                      asked_definitions)["body"]
        except Exception as error:  # noqa: BLE001
            body = refused_event(describe_failure(error))
        for row in body["views"]:
            row["frame"] = self.view_by_shot[row["shot"]]["contact"]
            if row["shot"] in self.without_kicker and not row["used"]:
                row["why"] = KICKER_NOT_FOUND
        return without_far_joints(body), round(time.time() - started, 2)

    def write_body(self, body: Event, seconds: float, asked_definitions: AskedDefinitions,
                   **more: Any) -> None:
        """The event of a body at contact."""
        misses = views_that_miss(body)
        shots = [row["shot"] for row in body["views"]]
        cameras = [self.view_by_shot[row["shot"]]["camera"] for row in body["views"] if row["used"]]
        more["camera_positions"] = count_camera_positions(camera["position"] for camera in cameras)
        if misses:
            more["views_that_miss"] = misses
        self.events.write("body3d", asked_definitions,
                          **dict(body, **self.model_at_contact(shots), seconds=seconds, **more,
                                 views=self.models_of_views(body["views"],
                                                            self.vitpose_at_contact)))

    def find_motion(self, views: list[View]) -> MotionResult:
        """The 3D motion of the whole window.

        A view that plays slower needs pictures further from contact: then it is followed further
        out, and the motion is worked out once more.
        """
        started, asked_definitions, toe_notes = time.time(), [], []
        found = self.work_out_motion(views, asked_definitions, toe_notes)
        if SECOND_OPINION_ON and found.views_in_numbers and is_thin(found.event):
            self.body_job.result()  # it says where our model agrees better
            if self.better_by_second and found.event["verdict"] != "refused":
                self.write_motion(found.event, started, asked_definitions, toe_notes,
                                  found.further, provisional=True)
            found = self.motion_with_second_opinion(views, found, asked_definitions)
        self.write_motion(found.event, started, asked_definitions, toe_notes, found.further)
        return found

    def work_out_motion(self, views: list[View], asked_definitions: AskedDefinitions,
                        toe_notes: list[str]) -> MotionResult:
        """The motion, with the views followed further out if it asks for that."""
        views_in_numbers, further = [], {}
        if self.why_no_3d:
            return MotionResult(refused_event(self.why_no_3d, times=[]), None, [], {})
        try:
            views_in_numbers = self.views_as_numbers(views, asked_definitions, toe_notes)
            answer = self.ask_motion(views_in_numbers, asked_definitions)
            further = {
                int(shot): reach
                for shot, reach in answer["further"].items()
                if int(shot) in self.view_by_shot
            }
            if further:
                self.follow_further(further)
                views_in_numbers = self.views_as_numbers(views, asked_definitions, toe_notes)
                answer = self.ask_motion(views_in_numbers, asked_definitions)
            motion = without_far_joints(answer["motion"])
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            motion, further, answer = refused_event(describe_failure(error), times=[]), {}, None
        return MotionResult(motion, answer, views_in_numbers, further)

    # ---- contact frames corrected by the other views
    def move_contacts(self) -> None:
        """Moves the contact of each view that shows another moment than the others (see
        contact_in_step.py), and works that view out again from its new contact.

        A failure moves nothing: the contacts stay as they were found.
        """
        import contact_in_step
        views = [self.view_by_shot[shot] for shot in self.used_shots()]
        asked_definitions = []

        def solve(sets_of_views: list[list[Answer]]) -> list[Event]:
            """The bodies of several sets of views, asked for at once."""
            with ThreadPoolExecutor(len(sets_of_views)) as own_pool:
                return list(own_pool.map(
                    lambda some: self.workflows.ask("kick3d-body", dict(views=some),
                                                    asked_definitions)["body"], sets_of_views))

        try:
            body, _ = self.ask_for_body(views, asked_definitions)
            if body["verdict"] == "good":  # nothing to mend, so no need to wait for the numbers
                return
            views_in_numbers = self.views_as_numbers(
                [view for view in views if view["shot"] not in self.without_kicker],
                asked_definitions, [])
            moves = contact_in_step.find_moves(views_in_numbers, body, solve)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return
        if not moves:
            return
        self.wait_for_early_work()  # it still uses the views as they are
        numbers = {row["shot"]: row for row in views_in_numbers}
        with ThreadPoolExecutor(len(moves)) as own_pool:
            list(own_pool.map(lambda shot: self.move_contact(shot, moves[shot], numbers[shot]),
                              moves))

    def wait_for_early_work(self) -> None:
        """Waits for what is worked out from the views so far, for the page: nothing here."""

    def move_contact(self, shot: ShotNumber, offset: int, numbers: Answer) -> None:
        """Makes the picture `offset` pictures away the contact of this view. All that follows from a
        contact is made and told again. If that gives no view, the contact stays as it was found.

        Of the old answers only one thing is used: where the kicker is in the new picture.
        """
        import contact_in_step
        before = self.remember_view(shot)
        try:
            view = self.view_by_shot[shot]
            box = contact_in_step.moved_box(view["box"], numbers["people"], offset)
            contact = Contact(frame=view["contact"] + offset, confidence=None, why=None,
                              kicker_box=contact_in_step.in_thousandths(box))
            self.write_contact(shot, contact, before.contact["coarse"], ["kick3d-body"],
                               method="the other views", moved_by=offset)
            self.work_from_contact(shot, contact)
            why = self.why_move_failed(shot)
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            why = describe_failure(error)
        if why:
            self.take_back_move(shot, before, dict(moved_by=offset, why=why))

    def why_move_failed(self, shot: ShotNumber) -> str | None:
        """Why there is no view at the contact it was moved to, or None if there is one."""
        if shot not in self.view_by_shot:
            return "no camera was found there"
        return "no player was found there" if shot in self.without_kicker else None

    def remember_view(self, shot: ShotNumber) -> RememberedView:
        """All there is about a view, to come back to."""
        return RememberedView(
            self.contact_by_shot[shot], dict(self.events.told_of_view.get(shot, {})),
            [(shot in of_each_shot, of_each_shot.get(shot)) for of_each_shot in self.facts_by_shot()],
            [shot in shots for shots in self.sets_of_shots()])

    def take_back_move(self, shot: ShotNumber, before: RememberedView, move_undone: Event) -> None:
        """Makes the contact count that was found first, with its camera and joints as they were.
        Nothing is asked again. move_undone: {moved_by, why}, for the event."""
        found = before.contact
        more = {name: value for name, value in found.items()
                if name not in ("frame", "confidence", "why", "coarse", "kicker_box")}
        self.write_contact(shot, found, found["coarse"], ["kick3d-body"],
                           **dict(more, move_undone=move_undone))
        for of_each_shot, (is_there, fact) in zip(self.facts_by_shot(), before.facts):
            if is_there:
                of_each_shot[shot] = fact
        for shots, is_in in zip(self.sets_of_shots(), before.is_in_sets):
            if is_in:
                shots.add(shot)
        if shot in self.picture_by_shot:
            self.save_picture("contact_%d.jpg" % shot, self.picture_by_shot[shot]["value"])
        self.events.tell_again(before.told)

    def write_motion(self, motion: Event, started: float, asked_definitions: AskedDefinitions,
                     toe_notes: list[str], further: dict[ShotNumber, list[int]],
                     **more: Any) -> None:
        """The event of a motion. started: time.time() at its start."""
        model = which_model([row["shot"] for row in motion.get("views", []) if row.get("used")],
                            self.vitpose_in_motion, "ours-c", MOTION_POSE_NAME)
        toes_from = VITPOSE_NAME if model["pose"] == VITPOSE else TOES_FROM
        self.events.write(
            "body3d_seq", asked_definitions, "kick3d-motion-further",
            **dict(motion, views=self.models_of_views(motion.get("views", []),
                                                      self.vitpose_in_motion),
                   seconds=round(time.time() - started, 2),
                   motion_pose=dict(model, toes_from=None if toe_notes else toes_from),
                   toe_note=toe_notes[0] if toe_notes else None, looked_further_out=further,
                   **more))

    def views_as_numbers(self, views: list[View], asked_definitions: AskedDefinitions,
                         toe_notes: list[str]) -> list[Answer]:
        """The views without their pictures. Why one has no toes is added to `toe_notes`."""

        def one_in_numbers(view: View) -> Answer:
            """One view without its pictures."""
            answer = self.ask_for_numbers(view, asked_definitions)
            if answer["toe_note"]:
                # KNOWN ISSUE (2026-12-28): the event shows the first note, that of whichever view
                # answered first.
                toe_notes.append(answer["toe_note"])
            return answer["numbers"]

        return list(self.thread_pool.map(one_in_numbers, views))

    def ask_for_numbers(self, view: View, asked_definitions: AskedDefinitions) -> Answer:
        """The answer of view-to-numbers about one view, with what was seen of it so far."""
        shot = view["shot"]
        return self.workflows.ask(
            "view-to-numbers",
            dict(path=self.video, view=view, seen=self.looks_by_shot[shot],
                 failed=self.failure_by_shot.get(shot, "")), asked_definitions)

    def ask_motion(self, views_in_numbers: list[Answer],
                   asked_definitions: AskedDefinitions) -> Answer:
        """The motion from the views in numbers, and which views to follow `further` out."""
        return self.workflows.ask(
            "kick3d-motion-further",
            dict(views=views_in_numbers, fps=self.pictures_per_second,
                 sides=SIDES_OVER_WHOLE_WINDOW, body={}), asked_definitions)

    def follow_further(self, further: dict[ShotNumber, list[int]]) -> None:
        """Follows the kicker further out in some views. further: {shot: how far}."""
        jobs = [
            self.thread_pool.submit(self.follow_kicker, self.view_by_shot[shot], reach)
            for shot, reach in further.items()
        ]
        for job in jobs:
            job.result()

    # ---- the ball and the scene
    def find_ball(self, motion: MotionResult) -> Event:
        """The ball at contact, its flight and speed."""
        started, asked_definitions, seen = time.time(), [], []
        no_ball = dict(contact=None, launch=None, track=[])
        if motion.answer is None:
            ball = refused_event(self.why_no_3d or "no motion step to look from", **no_ball)
        else:
            try:
                ball = self.look_for_ball(motion.answer, motion.views_in_numbers, asked_definitions,
                                          seen)
            except Exception as error:  # noqa: BLE001
                traceback.print_exc()
                ball = refused_event(describe_failure(error), **no_ball)
        looks = dict(looks=looks_to_show(seen, ball)) if seen else {}
        self.write_ball(ball, started, asked_definitions, **looks)
        return ball

    def write_ball(self, ball: Event, started: float, asked_definitions: AskedDefinitions,
                   **more: Any) -> None:
        """The event of a ball. started: time.time() at its start."""
        self.events.write(
            "ball", asked_definitions, "kick3d-ball",
            **dict(ball, finder="both", seconds=round(time.time() - started, 2), **more))

    def look_for_ball(self, answer: Answer, views_in_numbers: list[Answer],
                      asked_definitions: AskedDefinitions, seen: list[Answer]) -> Event:
        """The ball, from the places the motion step named, then from blurred balls on its flight.

        answer: of the motion step. views_in_numbers: as they were sent for that. seen: what the
        models saw in each of those places is added to it.
        """
        motion, body = answer["motion"], answer["body"]
        numbers = dict(views=views_in_numbers, motion=motion, body=body,
                       fps=self.pictures_per_second)
        finds = []
        if answer["ball_looks"]:
            seen += self.find_in_pictures(answer["ball_looks"], asked_definitions)
            finds = [answer_of_look["found"] for answer_of_look in seen]
        ball = self.fit_ball(numbers, finds, asked_definitions)
        if (BALL_AT_BOTH_FEET and not ball.get("contact") and motion.get("kicking_foot")
                and (body or {}).get("joints")):
            at_both_feet = dict(numbers, motion=dict(motion, kicking_foot=None))
            ball_at_both = self.fit_ball(at_both_feet, finds, asked_definitions)
            if ball_at_both.get("contact"):
                ball, numbers = ball_at_both, at_both_feet
        if BALL_IN_STEP and ball["verdict"] != "good":
            ball = self.ball_in_step(ball, numbers, finds, asked_definitions)
        if numbers["motion"] is not motion:
            ball = dict(ball, kicking_foot=nearest_ankle(body, ball["ankle"]),
                        foot_of_motion=motion["kicking_foot"])
        return ball

    def ball_in_step(self, ball: Event, numbers: Answer, finds: list[Answer],
                     asked_definitions: AskedDefinitions) -> Event:
        """The ball with one view a picture earlier or later, if it passes every check so; else as
        it was. Only views without the ball at contact are tried. Nothing is looked at again."""
        tries = []
        for view in ball.get("views") or []:
            for pictures in (-1, 1):
                moved = moved_in_time(numbers["motion"], view["shot"], pictures)
                if moved and not view["at_contact"]:
                    tries.append((view["shot"], pictures, dict(numbers, motion=moved)))
        with ThreadPoolExecutor(max(len(tries), 1)) as pool:
            balls = list(pool.map(
                lambda one_try: self.fit_ball(one_try[2], finds, asked_definitions), tries))
        good = [dict(moved_ball, moved_view=dict(shot=shot, pictures=pictures))
                for (shot, pictures, _), moved_ball in zip(tries, balls)
                if moved_ball["verdict"] == "good"]
        return min(good, key=lambda one: one["contact"]["miss_cm"], default=ball)

    def fit_ball(self, numbers: Answer, finds: list[Answer],
                 asked_definitions: AskedDefinitions) -> Event:
        """The ball from what the models saw, then again with blurred balls along its flight."""
        streaks = []
        found = self.workflows.ask("kick3d-ball", dict(numbers, finds=finds, streaks=[]),
                                   asked_definitions)
        for _ in range(STREAK_ROUNDS):
            if not found["streak_looks"]:
                break
            streaks.append(
                self.find_streaks(found["streak_looks"], found["flight"], asked_definitions))
            found = self.workflows.ask("kick3d-ball", dict(numbers, finds=finds, streaks=streaks),
                                       asked_definitions)
        return found["ball"]

    def crop_looks(self, looks: list[Answer], asked_definitions: AskedDefinitions) -> list[Answer]:
        """The parts of the pictures that are looked at, one row a look."""
        return self.workflows.ask("ball-crops", dict(path=self.video, looks=looks),
                                  asked_definitions)["rows"]

    def find_in_pictures(self, looks: list[Answer],
                         asked_definitions: AskedDefinitions) -> list[Answer]:
        """What the ball detector and SAM 3 see in these places, one answer a look: `found`, and
        `asked_sam3`, whether SAM 3 looked too."""
        return self.workflows.ask_in_batches(
            "kick3d-ball-looks", self.crop_looks(looks, asked_definitions),
            dict(image="image", crop="crop", sam3_rule="rule", corner="corner", place="place"),
            asked_definitions)

    def find_streaks(self, looks: list[Answer], flight: Answer,
                     asked_definitions: AskedDefinitions) -> list[Answer]:
        """Blurred balls along a rough flight, all pictures in one request."""
        rows = self.crop_looks(looks, asked_definitions)
        return self.workflows.ask(
            "kick3d-ball-streaks",
            dict(image=[row["image"] for row in rows], look=[row["look"] for row in rows],
                 flight=flight), asked_definitions)["streaks"]

    def make_scene(self, views: list[View], motion: Event, body: Event, ball: Event) -> None:
        """scene.json and its event: kick, ball and cameras on one clock, for the page."""
        asked_definitions = []
        without_people = [{key: value for key, value in view.items() if key != "people"}
                          for view in views]
        try:
            scene = self.workflows.ask(
                "kick3d-combine",
                dict(motion=motion, body=body, ball=ball, views=without_people,
                     fps=self.pictures_per_second), asked_definitions)["scene"]
            (self.out / "scene.json").write_text(json.dumps(scene))
            self.events.write("scene", asked_definitions, scene=scene)
        except Exception as error:  # noqa: BLE001
            self.events.write("scene", asked_definitions, scene=None, why=[describe_failure(error)])


# ---- the body solver
class BodySolver:
    """Has one jointed body fitted to the finished motion, beside the search for the ball.

    It writes `body3d_solved`: the motion with that body in it, and what it was `before`; or
    `body_solver_failed`, which says why there is none. The run never waits for it.
    """

    def __init__(self, workflows: Workflows, events: Events) -> None:
        """Nothing begins yet."""
        self.workflows, self.events = workflows, events
        self.definition = BODY_SOLVER
        # The first thing put in counts: the answer, why there is none, or that the run is over.
        self.outcomes: queue.Queue[Event | Exception] = queue.Queue()
        self.thread: threading.Thread | None = None

    def start(self, motion: MotionResult) -> None:
        """Begins, unless there is no motion to fit a body to."""
        if motion.event["verdict"] == "refused" or not motion.event.get("joints"):
            return
        threading.Thread(target=self.solve, args=(motion,), daemon=True).start()
        self.thread = threading.Thread(target=self.write_outcome, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        """No longer waits for the solver: the rest of the run is done."""
        self.outcomes.put(RuntimeError("stopped: the rest of the run was done first"))
        if self.thread:
            self.thread.join(timeout=1)  # to write its event

    def solve(self, motion: MotionResult) -> None:
        """Asks the Workflow."""
        # the body that the motion step itself compares its motion with
        at_contact = ((motion.answer or {}).get("body") or {}).get("joints")
        inputs = dict(motion=motion.event, views=motion.views_in_numbers, at_contact=at_contact)
        try:
            solved = self.workflows.ask(self.definition, inputs, [])["event"]
            if solved["verdict"] == "refused":
                raise RuntimeError("the fitted body is refused: " + "; ".join(solved["why"]))
            solved.pop("where", None)  # pipeline/body_solver/fit.py's own; `Events` says where it really ran
            self.outcomes.put(without_far_joints(solved))
        except Exception as error:  # noqa: BLE001
            self.outcomes.put(RuntimeError("failed: %s" % error))

    def write_outcome(self) -> None:
        """Writes one event, whatever happens."""
        try:
            outcome = self.outcomes.get(timeout=MOST_SECONDS_OF_BODY_SOLVER)
        except queue.Empty:
            outcome = RuntimeError("took over %g seconds" % MOST_SECONDS_OF_BODY_SOLVER)
        if isinstance(outcome, Exception):
            why = str(outcome)[:LETTERS_OF_FAILURE]
            self.events.write("body_solver_failed", [self.definition], why=[why])
        else:
            self.events.write("body3d_solved", [self.definition], **outcome)


# ---- the same steps, started earlier
class EarlyKickChain(KickChain):
    """The same steps in another order: no step waits for an answer that it does not need.

    - Every shot is worked on as soon as its rough contact is in. When the pick arrives, the shots it
      does not pick are left out: their work is ignored. Until then their events are `provisional`.
      One input differs: the pick describes each shot in words, and the exact contact is now asked
      without them.
    - The body at contact starts when every picked shot has its camera and its joints at contact. It
      does not wait for the pictures round contact.
    - The numbers of a view are worked out as soon as it has been followed.
    - While picked shots are still waited for, a body from the views so far is shown, if it is sure
      enough: a `provisional` body3d event. Nothing is worked out from it.
    """

    def __init__(self, *arguments: Any, **named_arguments: Any) -> None:
        """As KickChain."""
        super().__init__(*arguments, **named_arguments)
        # {shot: the job that follows the kicker and then asks for the numbers of the view}
        self.numbers_job_by_shot: dict[ShotNumber, Future] = {}
        self.early_body_job: Future | None = None
        self.shots_of_early_body: list[ShotNumber] = []

    def find_kicks(self) -> None:
        """Works on every shot, and waits for the contact pictures of those that are picked."""
        asked_definitions = []
        self.expect_judge()
        self.events.unconfirmed_shots.update(range(len(self.shots)))
        sheet_jobs, rough_contact_jobs, asked_for_rough = self.start_sheets_and_rough_contacts(
            asked_definitions)
        # a thread of its own for each shot: these wait most of the time
        thread_of_each_shot = ThreadPoolExecutor(max(len(self.shots), 1))
        jobs = {
            shot: thread_of_each_shot.submit(self.work_on_shot, shot, None, rough_contact_job,
                                             asked_for_rough[shot])
            for shot, rough_contact_job in enumerate(rough_contact_jobs)
        }
        if PICK_EACH:
            picked = self.label_each_shot(sheet_jobs)
        else:
            picked = []
            for pick in self.pick_shots([job.result() for job in sheet_jobs], asked_definitions):
                self.write_pick(asked_definitions, pick)
                if pick["picked"]:
                    picked.append(pick["shot"])
        self.wait_for_shots({shot: jobs[shot] for shot in picked})

    def label_each_shot(self, sheet_jobs: list[Future]) -> list[ShotNumber]:
        """The picked shots. Each is labelled as soon as its sheet is there, all side by side."""
        with ThreadPoolExecutor(max(len(sheet_jobs), 1)) as own_pool:
            is_picked = list(own_pool.map(
                lambda shot: self.label_shot(shot, sheet_jobs[shot].result(), []),
                range(len(sheet_jobs))))
        return [shot for shot, picked in enumerate(is_picked) if picked]

    def label_shot(self, shot: ShotNumber, sheets_of_shot: Answer,
                   asked_definitions: AskedDefinitions) -> bool:
        """Whether this shot shows the kick, asked about it alone. Without an answer it is kept, as
        kick3d-pick itself does."""
        try:
            label = self.pick_shots([sheets_of_shot], asked_definitions)[0]
        except Exception as error:  # noqa: BLE001
            label = dict(shot=shot, picked=True, kind=None, description=None,
                         why="no label, kept: " + describe_failure(error))
        self.write_pick(asked_definitions, label)
        return label["picked"]

    def work_from_contact(self, shot: ShotNumber, contact: Contact) -> None:
        """Camera and joints at contact. What `views_as_numbers` needs goes on after."""
        view, picture = self.find_view(shot, contact)
        if not view:
            return
        # a copy: `look_at_contact` adds the people to the view at the same time
        self.numbers_job_by_shot[shot] = self.thread_pool.submit(self.follow_and_ask_for_numbers,
                                                                 View(**view))
        self.look_at_contact(view, picture)

    def facts_by_shot(self) -> list[dict[ShotNumber, Any]]:
        """Also the numbers that were asked for early."""
        return [*super().facts_by_shot(), self.numbers_job_by_shot]

    def why_move_failed(self, shot: ShotNumber) -> str | None:
        """Also if its numbers, asked for early, cannot be had: that raises their error."""
        numbers_job = self.numbers_job_by_shot.get(shot)
        if numbers_job:
            numbers_job.result()
        return super().why_move_failed(shot)

    def take_back_move(self, shot: ShotNumber, before: RememberedView, move_undone: Event) -> None:
        """Not while the numbers at the other contact are still being made."""
        numbers_job = self.numbers_job_by_shot.get(shot)
        if numbers_job:
            wait([numbers_job])
        super().take_back_move(shot, before, move_undone)

    def wait_for_early_work(self) -> None:
        """For the body that is shown early."""
        if self.early_body_job:
            wait([self.early_body_job])

    def show_views_so_far(self, ready_views: list[ShotNumber]) -> None:
        """Asks for a body if there are new views and the last such request has ended."""
        views = [self.view_by_shot[shot] for shot in ready_views]
        shots = [view["shot"] for view in views if view.get("people")]
        if len(shots) < VIEWS_FOR_EARLY_BODY or shots == self.shots_of_early_body:
            return
        if self.early_body_job is None or self.early_body_job.done():
            self.shots_of_early_body = shots
            self.early_body_job = self.thread_pool.submit(self.show_early_body, shots)

    def show_early_body(self, shots: list[ShotNumber]) -> None:
        """The body from these shots, for the page only, if it is sure enough."""
        asked_definitions = []
        views = [self.view_by_shot[shot] for shot in shots]
        body, seconds = self.ask_for_body(views, asked_definitions)
        if may_be_shown_early(body):
            self.write_body(body, seconds, asked_definitions, provisional=True, from_shots=shots)

    def follow_and_ask_for_numbers(self, view: View) -> Answer:
        """The usual window round contact, and then the view in numbers."""
        self.follow_kicker(view, [])
        return super().ask_for_numbers(view, [])

    def ask_for_numbers(self, view: View, asked_definitions: AskedDefinitions) -> Answer:
        """The answer that was asked for early; a new one if he was followed further out since."""
        early_job = self.numbers_job_by_shot.pop(view["shot"], None)
        if early_job is None:
            return super().ask_for_numbers(view, asked_definitions)
        asked_definitions.append("view-to-numbers")
        return early_job.result()


# ---- one pipeline a shot
class PerShotKickChain(EarlyKickChain):
    """The same steps with a pipeline a shot: from its cut on, no shot waits for another.

    - A shot's sheets, then side by side its label and its rough contact; the exact contact; then
      side by side its camera and its joints at contact. The label is kick3d-pick, asked about this
      shot alone: it confirms the shot or drops it whenever it comes.
    - Body, motion and ball are worked out from the confirmed views so far, again and again, and
      shown as `provisional` if they are sure enough. The final ones are worked out as in the other
      orders; where the question is the same as an early one, that answer is used.
    - `may_stop_waiting`: shots that come long after the others are left out.
    """

    def __init__(self, *arguments: Any, **named_arguments: Any) -> None:
        """As KickChain."""
        super().__init__(*arguments, **named_arguments)
        self.workflows.remembered = REMEMBERED
        self.workflows.hosted_slots = threading.Semaphore(HOSTED_AT_ONCE)
        # joints and small steps do not wait behind the cameras
        self.workflows.camera_slots = threading.Semaphore(LOCAL_AT_ONCE)
        self.count_of_waiting: int | None = None
        self.last_finished_at = 0.0  # seconds since the start
        self.shown_body: Event | None = None  # the last early body
        self.early_motion_job: Future | None = None
        self.early_ball_job: Future | None = None
        self.shots_of_early_motion: list[ShotNumber] = []

    def find_kicks(self) -> None:
        """Runs the pipeline of every shot, and waits for them."""
        shots = range(len(self.shots))
        self.expect_judge()
        self.events.unconfirmed_shots.update(shots)
        # threads of their own for work that waits for other work: at most four a shot
        self.waiting_threads = ThreadPoolExecutor(max(4 * len(shots), 1))
        self.wait_for_shots({
            shot: self.waiting_threads.submit(self.run_pipeline, shot) for shot in shots
        })

    def run_pipeline(self, shot: ShotNumber) -> None:
        """Everything about one shot. Ends when it is dropped, or labelled and worked on."""
        asked_definitions, asked_for_rough, sheet_job = [], [], Future()
        try:
            sheet_job.set_result(self.draw_sheets(shot, asked_definitions))
        except Exception as error:  # noqa: BLE001
            self.write_pick(asked_definitions, dict(shot=shot, picked=False, kind=None,
                                                    description=None, why=describe_failure(error)))
            return
        rough_contact_job = self.thread_pool.submit(self.find_rough_contact, shot, sheet_job,
                                                    asked_for_rough)
        work = self.waiting_threads.submit(self.work_on_shot, shot, None, rough_contact_job,
                                           asked_for_rough)
        if self.label_shot(shot, sheet_job.result(), asked_definitions):
            work.result()

    def ask_exact_contact(self, shot: ShotNumber, description: str | None, coarse: FrameNumber,
                          asked_definitions: AskedDefinitions, feedback: str = "") -> Contact:
        """As before, but not for a shot that was dropped in the meantime."""
        if self.is_left_out(shot):
            raise RuntimeError("the shot was dropped")
        return super().ask_exact_contact(shot, description, coarse, asked_definitions, feedback)

    def work_from_contact(self, shot: ShotNumber, contact: Contact) -> None:
        """Camera and joints side by side. The numbers of the view go on after."""
        seen_at_contact = View(shot=shot, contact=contact["frame"],
                               box=box_in_pixels(contact["kicker_box"]))
        joints_job = self.waiting_threads.submit(self.find_joints_at_contact, seen_at_contact)
        try:
            view, _ = self.find_camera(shot, contact)
        except Exception:  # nothing about this contact is told after this has ended
            wait([joints_job])
            raise
        if view and not self.is_left_out(shot):
            self.looks_by_shot[shot] = []
            self.numbers_job_by_shot[shot] = self.waiting_threads.submit(
                self.follow_and_ask_for_numbers, View(**view))
        joints_job.result()
        if view:
            view["people"] = seen_at_contact["people"]
            self.view_by_shot[shot] = view

    def find_joints_at_contact(self, seen_at_contact: View) -> None:
        """Contact picture and joints, without the camera. Puts the people seen into the view."""
        asked_definitions = []
        try:
            picture = self.workflows.ask_contact_picture(self.video, seen_at_contact["contact"],
                                                         asked_definitions)
        except Exception as error:  # noqa: BLE001
            seen_at_contact["people"] = []
            self.write_joints(seen_at_contact, None, describe_failure(error, LETTERS_OF_NOTE),
                              asked_definitions)
            return
        if not self.is_left_out(seen_at_contact["shot"]):
            self.save_picture("contact_%d.jpg" % seen_at_contact["shot"], picture["value"])
        self.look_at_contact(seen_at_contact, picture)

    # ---- the last shots
    def may_stop_waiting(self, waiting: list[ShotNumber], ready_views: list[ShotNumber]) -> bool:
        """Whether nothing has finished for SECONDS_AFTER_THE_OTHERS and enough views are ready.

        While a shot looks back for its contact the time does not run: it is late by design, and has
        its camera and joints still to come.
        """
        if (len(waiting) != self.count_of_waiting
                or any(shot in waiting for shot in list(self.shots_looking_back))):
            self.count_of_waiting, self.last_finished_at = len(waiting), seconds_since_start()
        quiet_for = seconds_since_start() - self.last_finished_at
        return (len(ready_views) >= VIEWS_WITHOUT_STRAGGLERS
                and quiet_for > SECONDS_AFTER_THE_OTHERS)

    def leave_out_late_shots(self, shots: list[ShotNumber]) -> None:
        """Goes on without these shots, and says so: a `late` event each."""
        for shot in shots:
            self.events.write("late", [], shot=shot, why="left out: not finished %g seconds after "
                              "the other shots" % SECONDS_AFTER_THE_OTHERS)
            self.events.leave_out(shot)
        self.late_shots = shots

    # ---- body, motion and ball from the views so far
    def wait_for_early_work(self) -> None:
        """Also for the early motion, and then the early ball, which that one starts."""
        super().wait_for_early_work()
        if self.early_motion_job:
            wait([self.early_motion_job])
        if self.early_ball_job:
            wait([self.early_ball_job])

    def show_views_so_far(self, ready_views: list[ShotNumber]) -> None:
        """Starts what there are new views for. Of each step one at a time."""
        shots = [shot for shot in ready_views if self.view_by_shot[shot].get("people")]
        if (len(shots) >= VIEWS_FOR_FIRST_BODY and shots != self.shots_of_early_body
                and is_free(self.early_body_job)):
            self.shots_of_early_body = shots
            self.early_body_job = self.thread_pool.submit(self.show_early_body, shots)
        # without joints at contact a view still counts for the motion, but not without the kicker
        followed = [shot for shot in ready_views if self.numbers_job_by_shot[shot].done()
                    and shot not in self.without_kicker]
        if (len(followed) >= VIEWS_FOR_FIRST_BODY and followed != self.shots_of_early_motion
                and is_free(self.early_motion_job)):
            self.shots_of_early_motion = followed
            self.early_motion_job = self.thread_pool.submit(self.show_early_motion, followed)

    def show_early_body(self, shots: list[ShotNumber]) -> None:
        """The body from these shots, for the page only, if it is sure enough."""
        asked_definitions = []
        body, seconds = self.ask_for_body([self.view_by_shot[shot] for shot in shots],
                                          asked_definitions)
        if may_be_shown_early(body) or may_be_shown_from_two_views(body):
            self.shown_body = body
            self.write_body(body, seconds, asked_definitions, provisional=True, from_shots=shots)

    def show_early_motion(self, shots: list[ShotNumber]) -> None:
        """The motion from these shots, for the page only, if it is near the body shown last. Then
        the ball, if no other early ball is being looked for."""
        started, asked_definitions = time.time(), []
        answers = [self.numbers_job_by_shot[shot].result() for shot in shots]
        views_in_numbers = [answer["numbers"] for answer in answers]
        toe_notes = [answer["toe_note"] for answer in answers if answer["toe_note"]]
        answer = self.ask_motion(views_in_numbers, asked_definitions)
        motion = without_far_joints(answer["motion"])
        if (motion["verdict"] == "refused" or self.shown_body is None
                or not is_near_body(motion, self.shown_body)):
            return
        self.write_motion(motion, started, asked_definitions, toe_notes, {}, provisional=True,
                          from_shots=shots)
        if is_free(self.early_ball_job):
            self.early_ball_job = self.thread_pool.submit(self.show_early_ball, answer,
                                                          views_in_numbers, shots)

    def show_early_ball(self, answer: Answer, views_in_numbers: list[Answer],
                        shots: list[ShotNumber]) -> None:
        """The ball from these shots, for the page only, unless it is refused."""
        started, asked_definitions, seen = time.time(), [], []
        ball = self.look_for_ball(answer, views_in_numbers, asked_definitions, seen)
        if ball["verdict"] != "refused":
            looks = dict(looks=looks_to_show(seen, ball)) if seen else {}
            self.write_ball(ball, started, asked_definitions, provisional=True, from_shots=shots,
                            **looks)


# ---- the contact step by itself
def find_contacts(video: Path, shots: list[list[Any]], pictures_per_second: float, out: Path,
                  settings: ContactSettings = CONTACT_SETTINGS,
                  picked: dict[ShotNumber, str | None] | None = None,
                  workflows: Workflows | None = None) -> ContactsFound:
    """The contact of each picked shot, or why it has none, and what the judge said.

    The chain's own steps (`KickChain.find_contact`, `judge_contacts`), without anything before or
    after. shots: [first frame, last frame, ...] of each. out: an empty folder for events, sheets and
    CORRECTIONS_FILE. picked: {shot: its description or None}; None takes every shot, without one.
    workflows: to make the calls another way; else as the chain, without its camera workers.
    """
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    if workflows is None:
        workflows = Workflows(out, Events(out), load_modules(with_cameras=False))
    chain = KickChain(video, out, "local", workflows, workflows.events, contact_settings=settings)
    chain.shots, chain.pictures_per_second = shots, pictures_per_second
    return chain.contacts_of(dict.fromkeys(range(len(shots))) if picked is None else picked)


def with_feedback(text: str, feedback: str) -> str:
    """A prompt or words with what was wrong with the first answer behind it."""
    return "%s\n%s" % (text, feedback) if feedback else text


def has_contact(job: Future) -> bool:
    """Whether this finished ask found a contact."""
    return job.exception() is None and job.result()["frame"] is not None


def contact_with_ball_at_boot(contact: Contact, look_back: Callable[[int], Contact],
                              numbers: list[FrameNumber]) -> Contact:
    """This contact; where the ball is gone already, one from the pictures before.

    contact: the answer about all pictures. look_back: asks about only the first so many of them.
    numbers: the frames of the pictures.
    """
    refused: list[FrameNumber] = []
    while (contact["frame"] is not None and contact.get("ball") == BALL_IS_GONE
           and len(refused) < LOOKS_BACK):
        count = numbers.index(contact["frame"])
        if count < FEWEST_PICTURES_FOR_CONTACT:
            break
        try:
            before = look_back(count)
        except Exception:  # noqa: BLE001
            break  # the calls of the run say what failed. There is an answer already
        if before["frame"] is None or not can_be_same_player(before, contact):
            break
        refused.append(contact["frame"])
        contact = before
    return dict(contact, looked_back_from=refused) if refused else contact


def can_be_same_player(before: Contact, after: Contact) -> bool:
    """Whether a player can get from one box to the other in the pictures between them."""
    def middle_and_height(box: list[float]) -> tuple[float, float, float]:
        top, left, bottom, right = box  # 0..1000 of a picture that is 16:9
        return (left + right) / 2 * 16 / 9, (top + bottom) / 2, bottom - top

    x_before, y_before, height_before = middle_and_height(before["kicker_box"])
    x_after, y_after, height_after = middle_and_height(after["kicker_box"])
    moved = math.hypot(x_after - x_before, y_after - y_before) / max(height_before, height_after, 1)
    return moved <= 1 + HEIGHTS_RUN_IN_A_PICTURE * (after["frame"] - before["frame"])


def earliest_contact(found: list[Contact]) -> Contact:
    """The earliest contact. Those up to PICTURES_OF_ONE_ANSWER later say the same: of them, the
    middle one."""
    in_order = sorted(found, key=lambda contact: contact["frame"])
    last_of_same = in_order[0]["frame"] + PICTURES_OF_ONE_ANSWER
    same = [contact for contact in in_order if contact["frame"] <= last_of_same]
    return same[len(same) // 2]


def is_free(job: Future | None) -> bool:
    """Whether no such job is running."""
    return job is None or job.done()


# ---- the whole program
@functools.cache
def question_for_candidates() -> str:
    """Only for runs with the judge. They read it before `forbid_stored_runs`; from then on no such
    file can be opened."""
    return (ROOT / FILE_OF_QUESTION_FOR_CANDIDATES).read_text()


def forbid_stored_runs(out: Path) -> None:
    """Stops the program if this process opens a file of any earlier run or an answer key.

    out: the folder of this run, which it may open.
    """
    stored = tuple(str(ROOT.parent / folder) for folder in FOLDERS_WITH_STORED_RESULTS)

    def is_forbidden(path: str) -> bool:
        """Whether this is a result of an earlier run, or an answer key."""
        is_stored = path.startswith(stored) and not path.startswith(str(out))
        return is_stored and not re.fullmatch(CODE_OR_DEFINITION_FILE, path)

    # Any: each event has its own
    def stop_if_forbidden(event: str, arguments: tuple[Any, ...]) -> None:
        """Python calls this for everything it audits; the first argument of "open" is the path."""
        if event != "open" or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = os.path.abspath(os.fsdecode(arguments[0]))
        if is_forbidden(path):
            raise RuntimeError("opened a file of a stored run: " + path)

    sys.addaudithook(stop_if_forbidden)


def make_empty_folder(out: Path) -> None:
    """Makes the output folder, and removes what an earlier run left in it."""
    sheets = out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("*.jpg"), *out.glob("*.json*"), *sheets.glob("*.jpg")]:
        old.unlink()


def add_up_timings(requests: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The lines of requests.jsonl added up by definition: seconds, and counts of calls."""
    timing_by_step = {}
    for request in requests:
        start, seconds = request["start"], request["seconds"]
        nothing_yet = dict(where=request["where"], times=0, first_start=start, last_end=0,
                           longest=0, added_up=0, failed=0)
        so_far = timing_by_step.get(request["workflow"]) or nothing_yet
        # KNOWN ISSUE (2026-12-28): `added_up` is rounded at every request, so it drifts where a
        # definition is asked for many short ones.
        timing_by_step[request["workflow"]] = dict(
            where=so_far["where"],
            times=so_far["times"] + 1,
            first_start=min(so_far["first_start"], start),
            last_end=round(max(so_far["last_end"], start + seconds), 1),
            longest=max(so_far["longest"], seconds),
            added_up=round(so_far["added_up"] + seconds, 1),
            failed=so_far["failed"] + bool(request["error"]),
        )
    return timing_by_step


def write_end_of_run(kick_chain: KickChain, ready_after: float, error: str | None) -> None:
    """The last event and timing.json. ready_after: when the first step could begin."""
    seconds = round(seconds_since_start(), 1)
    call_count = kick_chain.workflows.calls_of_this_run()
    kick_chain.events.write("done", [], seconds=seconds, cost_usd=None, calls=call_count,
                            usable_shots=kick_chain.used_shots(),
                            refused=kick_chain.without_result,
                            last_event_of_step=dict(kick_chain.events.last_time_of_step),
                            **({"late_shots": kick_chain.late_shots}
                               if kick_chain.cutoff_seconds is not None or kick_chain.late_shots
                               else {}),
                            **({"error": error} if error else {}))
    lines = (kick_chain.out / "requests.jsonl").read_text().splitlines()
    timing = dict(seconds=seconds, ready=ready_after, calls=call_count,
                  refused=kick_chain.without_result,
                  steps=add_up_timings([json.loads(line) for line in lines]))
    (kick_chain.out / "timing.json").write_text(json.dumps(timing, indent=1))


def write_settings(events: Events, arguments: argparse.Namespace) -> None:
    """The first event: what is on in this run.

    The whole move and the goalkeeper are not made here. The variables are those that
    app/explorer/serve_live.py and pipeline/whole_move/goalkeeper_side.py read.
    """
    makes_whole_move = os.environ.get("KICK3D_WHOLE_MOVE") == "1"
    events.write("settings", [],
                 order="per-shot" if arguments.per_shot else "early" if arguments.early else "normal",
                 pose="vitpose" if VITPOSE_DRAWS else "rfdetr",
                 pose_name=VITPOSE_NAME if VITPOSE_DRAWS else POSE_NAME,
                 **(dict(second_opinion=POSE_NAME) if SECOND_OPINION_ON else {}),
                 **(dict(contact_asks=CONTACT_ASKS) if CONTACT_ASKS > 1 else {}),
                 **(dict(contact_looks_back=LOOKS_BACK) if LOOKS_BACK != USUAL_LOOKS_BACK else {}),
                 **(dict(contact_by_views=True) if CONTACT_BY_VIEWS else {}),
                 **(dict(contact_goal_words=True) if CONTACT_SETTINGS.goal_words else {}),
                 **(dict(contact_judge=True) if CONTACT_SETTINGS.judge else {}),
                 **(dict(ball_at_both_feet=True) if BALL_AT_BOTH_FEET else {}),
                 **(dict(ball_in_step=True) if BALL_IN_STEP else {}),
                 **(dict(pick_each=True) if PICK_EACH and arguments.early else {}),
                 body_solver=BODY_SOLVER_ON, whole_move=makes_whole_move,
                 goalkeeper=makes_whole_move and os.environ.get("KICK3D_GOALKEEPER") != "0")


def read_arguments() -> argparse.Namespace:
    """The command line. Ends the program if there is no such video."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--wait", action="store_true", help="load everything, then take the video"
                        " from one line of JSON: {video, out, errors, asked_at}")
    parser.add_argument("--cuts", choices=("local", "hosted"), default="local")
    parser.add_argument("--early", action="store_true",
                        default=os.environ.get("KICK3D_EARLY", "") not in ("", "0"))
    parser.add_argument("--per-shot", action="store_true",
                        default=os.environ.get("KICK3D_PER_SHOT", "") not in ("", "0"))
    arguments = parser.parse_args()
    if POSE_ASKED_FOR not in POSES:
        parser.error("KICK3D_POSE is %s, not one of %s" % (POSE_ASKED_FOR, ", ".join(POSES)))
    if arguments.wait:
        return arguments
    if not arguments.video or not arguments.out:
        parser.error("a video and --out are needed, or --wait")
    if not arguments.video.is_file():
        parser.error("no such video: %s" % arguments.video)
    return arguments


def wait_for_video(arguments: argparse.Namespace) -> LoadedModules:
    """Loads everything, then waits for the video, and puts it into `arguments`.

    One line of JSON comes on the standard input: video; out, the folder of the run; errors, the
    file for error messages from then on; asked_at, when the run began, in seconds since 1970. Ends
    the program if the input closes before that: nobody will ask any more.
    """
    with tempfile.NamedTemporaryFile(prefix="kick3d-poses-", suffix=".txt") as log_of_poses:
        modules = start_everything(Path(log_of_poses.name))
        line = sys.stdin.readline()
        if not line:
            modules.kit.stop()
            os._exit(0)
    order = json.loads(line)
    errors = os.open(order["errors"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    os.dup2(errors, sys.stderr.fileno())
    start_the_clock_at(order["asked_at"])
    arguments.video, arguments.out = Path(order["video"]), Path(order["out"])
    return modules


def main() -> None:
    """Runs the chain. Exit code 1 if it stopped before the end; events.jsonl then says why."""
    arguments = read_arguments()
    modules = wait_for_video(arguments) if arguments.wait else None
    out = arguments.out.resolve()
    if CONTACT_SETTINGS.judge:
        question_for_candidates()
    forbid_stored_runs(out)
    make_empty_folder(out)
    events = Events(out)
    write_settings(events, arguments)
    workflows = Workflows(out, events, modules)
    ready_after = round(seconds_since_start(), 1)
    chain_class = (PerShotKickChain if arguments.per_shot else
                   EarlyKickChain if arguments.early else KickChain)
    cutoff = os.environ.get("KICK3D_EARLY_CUTOFF")
    kick_chain = chain_class(arguments.video.resolve(), out, arguments.cuts, workflows, events,
                             float(cutoff) if cutoff else None)
    error = None
    try:
        workflows.calls_before = workflows.calls_counted()
        if workflows.calls_before > MOST_CALLS:
            raise RuntimeError(
                "the key helper has counted %d Roboflow calls already" % workflows.calls_before)
        kick_chain.run()
    except BaseException as problem:  # noqa: BLE001
        traceback.print_exc()
        error = str(problem)[:LETTERS_OF_LAST_ERROR]
    try:
        write_end_of_run(kick_chain, ready_after, error)
    except Exception as problem:  # noqa: BLE001
        traceback.print_exc()
        error = error or str(problem)
    finally:
        try:
            workflows.stop_workers()
        finally:
            # not a plain exit: that would wait for threads and workers that nobody needs any more
            os._exit(1 if error else 0)


if __name__ == "__main__":
    # the default on a Mac; on Linux a worker would otherwise copy this process, threads and all
    multiprocessing.set_start_method("spawn")
    main()
