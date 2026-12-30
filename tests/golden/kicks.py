"""The stored kicks the recording is made from, cut down to what fits in git, and the original
chain replayed on them.

Only record.py uses this file. It uses private names of the original code, because it only ever
runs against it.
"""
import functools
import inspect
import itertools
import json
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import codec
import names
from stand_ins import RecordedShot

# Decoded JSON, or the names a block's code is run with.
Json = dict[str, Any]
Namespace = dict[str, Any]

PEOPLE_KEPT = 2         # people a picture, the highest scores: wrong choices stay possible
VIEWS_KEPT = 4          # views of the kicks in FEWER_VIEWS, which have five or six
FEWER_VIEWS = ("bellingham", "seriea", "yamal")
CAMERA_DIGITS = 9       # decimals kept of a followed camera, to save space
# These runs also stored where the ball was seen.
END_TO_END = "pipeline/workflows_hosted/e2e/out/run1/%s/motion.json"
CLIPS = ("bellingham", "debruyne", "pulisic", "ronaldo", "seriea", "vinicius", "yamal")
# Serie A, where the motion and the ball were both refused.
FAILING_RUN = "app/explorer/runs/20261228-120005-ebd9dc/out/motion.json"
KICKS = {**{clip: END_TO_END % clip for clip in CLIPS}, "seriea_failing": FAILING_RUN}
FRAME_RATES = {"seriea_failing": 50.0}      # pictures a second, where the run did not store it
TRACKED_KICKS = ("vinicius", "debruyne", "seriea_failing")          # 2, 4 and 6 views


# ---- the inputs
def _cut_down(view: Json) -> Json:
    """The view with fewer digits, and without the people the pose model was least sure of."""
    people = {offset: sorted(some, key=lambda person: -person["score"])[:PEOPLE_KEPT]
              for offset, some in view["people"].items()}
    cameras = {offset: [round(number, CAMERA_DIGITS) for number in numbers]
               for offset, numbers in view["cameras"].items()}
    return dict(view, people=people, cameras=cameras)


def stored_kick(data_root: Path, name: str) -> Json:
    """{views, fps, finds, streaks} of one stored run."""
    stored = json.loads((data_root / KICKS[name]).read_text())
    views = stored["given"][:VIEWS_KEPT] if name in FEWER_VIEWS else stored["given"]
    shots = {view["shot"] for view in views}
    rounds = [_of_shots(looks, shots) for looks in stored.get("streaks") or []]
    return {"views": [_cut_down(view) for view in views],
            "fps": stored["motion"].get("fps") or FRAME_RATES.get(name),
            "finds": _of_shots(stored.get("finds") or [], shots), "streaks": rounds}


def _of_shots(looks: list[Json], shots: set[int]) -> list[Json]:
    """The looks for the ball in these shots."""
    return [look for look in looks if look["shot"] in shots]


# ---- the original chain on them
class StillClock:
    """In place of the module `time`: the block writes how long it took into its answer."""

    @staticmethod
    def time() -> float:
        """Always the same moment."""
        return 0.0


def block_namespace() -> Namespace:
    """The hosted motion block's functions, using the live modules instead of their text."""
    build = names.module("pipeline/workflows_hosted/motion/build.py")
    space = {"np": np, "cv2": cv2, "itertools": itertools,
             "__name__": "motion_block"}
    source = compile(build.files(), "motion_block.py", "exec")
    exec(source, space)      # noqa: S102  (the project's own block)
    space["time"] = StillClock      # after its own `import time`
    joints, sides = names.module(names.JOINTS), names.module("pipeline/live/sides.py")
    body3d, sequence, ball = (names.module(file)
                              for file in (names.BODY3D, names.SEQUENCE, names.BALL))
    ball.space = vars(ball)
    space["_live"] = lambda: (joints, body3d, sides, sequence, ball)
    return space


def replay(space: Namespace, kick: Json) -> None:
    """Motion, body and ball of one kick, through every live function the chain uses."""
    ball = names.module(names.BALL)
    kept = {name: vars(ball).get(name) for name in ("flight", "streaks")}
    views, fps = kick["views"], kick["fps"]
    motion = space["run_motion"](None, views, fps, "window", {})
    try:
        space["run_ball3d"](None, views, motion["motion"], motion["body"], kick["finds"], fps,
                            kick["streaks"])
    finally:                    # the block puts its own two functions and a `range` into ball.py
        vars(ball).update(kept)
        vars(ball).pop("range", None)


# ---- the tracks in the middle of it
def _recorded_shot(owner: Any) -> RecordedShot:
    """The block's own shot as the plain stand-in the codec can write."""
    return RecordedShot(shot=owner.shot, contact=owner.contact, cams=owner.cams,
                        clock_readings=owner.clk, repeated=owner.repeated, joints={},
                        toes=owner.toes, jobs=owner.jobs, stops=owner.stops)


def _written_tracks(tracks: list[Any], fps: float, where: Any) -> Json:
    """The arguments of `speeds` as the codec writes them."""
    owners = [track.owner for track in tracks]
    for track in tracks:
        track.owner = _recorded_shot(track.owner)
    written = codec.encode({"tracks": tracks, "fps": fps, "where": where})
    for track, owner in zip(tracks, owners):
        track.owner = owner
    return written


def tracks_of(space: Namespace, kick: Json) -> Json:
    """What `speeds` is given in the replay of one kick, before it changes the tracks, and the
    joints at contact that `report` is given later."""
    sequence, kept = names.module(names.SEQUENCE), []
    real_speeds, real_report = sequence.speeds, sequence.report

    def speeds(tracks: list[Any], fps: float, where: Any, fixed: Any = None) -> Any:
        """Keeps its arguments and goes on."""
        kept.append(_written_tracks(tracks, fps, where))
        return real_speeds(tracks, fps, where, fixed)

    def report(*arguments: Any) -> Any:
        """Keeps the joints at contact, its twelfth argument, and goes on."""
        kept[0]["contact_joints"] = codec.encode(arguments[11])
        return real_report(*arguments)
    sequence.speeds, sequence.report = speeds, report
    try:
        replay(space, kick)
    finally:
        sequence.speeds, sequence.report = real_speeds, real_report
    return kept[0]


# ---- single calls
class CallRecorder:
    """Wraps the pinned functions and keeps a few calls of each: arguments, answer, and the
    arguments afterwards if the function changed them."""

    LOOKED_AT = (1, 5, 40, 300)     # which calls of a function in one replay may be kept
    KEPT_PER_FUNCTION = 3
    LONGEST = 6_000                 # characters of a call, once a function has one
    LONGEST_FIRST = 45_000          # characters of its first call

    def __init__(self) -> None:
        """Starts with no calls."""
        self.calls: dict[str, list[Json]] = {}
        self.counts: dict[str, int] = {}

    def wrap(self, file: str, name: str) -> None:
        """Puts a recording function in the module in place of `name`."""
        module = names.module(file)
        real, key = getattr(module, name), "%s.%s" % (module.__name__, name)
        signature = inspect.signature(real)

        @functools.wraps(real)
        def recording(*arguments: Any, **named: Any) -> Any:
            """The real function; now and then its call is kept."""
            self.counts[key] = self.counts.get(key, 0) + 1
            bound = signature.bind(*arguments, **named)
            if self.counts[key] not in self.LOOKED_AT or bound.kwargs:
                return real(*arguments, **named)
            return self._keep_call(key, real, list(bound.args))
        setattr(module, name, recording)

    def _keep_call(self, key: str, real: Callable, arguments: list[Any]) -> Any:
        """Calls the function and keeps the call if it can be written and is not too long."""
        before = _as_text(arguments)
        answer = real(*arguments)
        written = _as_text(answer, brief=True)
        if before is None or written is None:
            return answer
        after = _as_text(arguments, brief=True)
        unchanged = after == _as_text(codec.decode(json.loads(before)), brief=True)
        call = {"arguments": json.loads(before), "answer": json.loads(written),
                "afterwards": None if unchanged else json.loads(after)}
        kept = self.calls.setdefault(key, [])
        size = len(before) + len(written) + (0 if unchanged else len(after))
        limit = self.LONGEST if kept else self.LONGEST_FIRST
        if size < limit and len(kept) < self.KEPT_PER_FUNCTION and call not in kept:
            kept.append(call)
        return answer

    def start_new_replay(self) -> None:
        """Counts the calls of each function from the beginning again."""
        self.counts = {}


def _as_text(value: Any, brief: bool = False) -> str | None:
    """The written form as text, or None for what the codec cannot write."""
    try:
        return json.dumps(codec.encode(value, brief=brief), separators=(",", ":"))
    except codec.CannotRecord:
        return None


def recorded_calls(space: Namespace, stored: dict[str, Json]) -> dict[str, list[Json]]:
    """{"module.function": calls} from the replay of all kicks."""
    recorder, originals = CallRecorder(), {}
    for file, functions in names.PINNED_BY_CALLS.items():
        module: types.ModuleType = names.module(file)
        originals[file] = dict(vars(module))
        for name in functions:
            recorder.wrap(file, name)
    try:
        for kick in stored.values():
            recorder.start_new_replay()
            replay(space, kick)
    finally:
        for file, content in originals.items():
            vars(names.module(file)).update(content)
    return recorder.calls
