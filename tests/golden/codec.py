"""Python values to JSON and back, exactly: floats to the last bit, NaN, tuples, sets, arrays,
numpy numbers with their type, and the project's View and Track.

Dictionaries and objects that appear twice in one value are written once and pointed to, because
pipeline/live/ball.py compares masks and pictures by identity and links each mask to its picture and back.
A NamedTuple is written as the plain tuple it is, so that turning a tuple into one is no difference.
"""
import json
import math
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

import names
from stand_ins import PlainCamera, RecordedShot

# Any value of the code under test, and its written form (decoded JSON).
Value = Any
Written = Any

MARK = "$"          # keys that start with this are the codec's own
DIFFERENCES_SHOWN = 4


class CannotRecord(TypeError):
    """A value with no exact text form, such as a function."""


def _is_shared_kind(value: Value) -> bool:
    """Things that may be met more than once in one value, where that matters."""
    return isinstance(value, (dict, RecordedShot)) or type(value).__name__ in ("View", "Track")


def _is_camera(value: Value) -> bool:
    """Any object with a camera's attributes."""
    return hasattr(value, "rotation") and hasattr(value, "focal")


def _view_attribute(view: Value, original_name: str) -> Value:
    """An attribute of a View by its original name."""
    return getattr(view, names.VIEW_ATTRIBUTES[original_name], None)


class Encoder:
    """Writes one value.

    `brief` is for answers: a View as its shot and scale only (its camera is in the arguments), and
    no numbering, so that the order in which a dictionary was filled is not a difference."""

    def __init__(self, brief: bool = False) -> None:
        """brief: see above."""
        self.brief = brief
        self.open: list[Value] = []         # brief only: what is being written, to stop at loops
        self.numbers: dict[int, int] = {}   # id of a thing already written: its number
        self.alive: list[Value] = []        # keeps things alive, so that no id is used twice

    def encode(self, value: Value) -> Written:
        """The written form of any value."""
        if value is None or isinstance(value, (bool, str)):
            return value
        if isinstance(value, np.generic):   # its run-time type is part of what is pinned
            return {"$scalar": value.dtype.str, "value": value.item()}
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, np.ndarray):
            return {"$array": list(value.shape), "type": value.dtype.str,
                    "values": value.ravel().tolist()}
        if _is_shared_kind(value):
            return self._encode_briefly(value) if self.brief else self._encode_numbered(value)
        if _is_camera(value):
            rotation = self.encode(np.asarray(value.rotation))
            return {"$camera": [self.encode(value.position), rotation, value.focal, value.k1]}
        return self._encode_collection(value)

    def _encode_collection(self, value: Value) -> Written:
        """Tuples, lists, the values of a dictionary, and sets."""
        if isinstance(value, tuple):
            return {"$tuple": [self.encode(item) for item in value]}
        if isinstance(value, (list, type({}.values()))):
            return [self.encode(item) for item in value]
        if isinstance(value, (set, frozenset)):
            return {"$set": [self.encode(item) for item in sorted(value, key=repr)]}
        raise CannotRecord(type(value).__name__)

    def _encode_numbered(self, value: Value) -> Written:
        """A shared thing: the first time in full with a number, then only the number."""
        if id(value) in self.numbers:
            return {"$again": self.numbers[id(value)]}
        number = self.numbers[id(value)] = len(self.numbers)
        self.alive.append(value)
        if isinstance(value, dict):
            return self._encode_dictionary(value, number)
        return dict(self._encode_object(value), number=number)

    def _encode_briefly(self, value: Value) -> Written:
        """A shared thing in full each time, except inside itself."""
        if any(value is one for one in self.open):
            return {"$loop": len(self.open)}
        self.open.append(value)
        written = (self._encode_dictionary(value, None) if isinstance(value, dict)
                   else self._encode_object(value))
        self.open.pop()
        return written

    def _encode_dictionary(self, value: dict, number: int | None) -> Written:
        """Keys that are plain text stay readable; any other dictionary becomes a list of pairs."""
        if all(isinstance(key, str) and not key.startswith(MARK) for key in value):
            written = {key: self.encode(item) for key, item in value.items()}
            return written if number is None else {"$number": number, **written}
        pairs = [[self.encode(key), self.encode(item)] for key, item in value.items()]
        return {"$pairs": pairs} if number is None else {"$pairs": pairs, "number": number}

    def _encode_object(self, value: Value) -> Written:
        """A RecordedShot, a View or a Track."""
        if isinstance(value, RecordedShot):
            fields = {name: self.encode(getattr(value, name)) for name in RecordedShot.FIELDS}
            return {"$shot": value.shot if self.brief else fields}
        if type(value).__name__ == "View":
            return {"$view": self._view_fields(value)}
        return {"$track": {name: self.encode(getattr(value, attribute))
                           for name, attribute in names.TRACK_ATTRIBUTES.items()
                           if hasattr(value, attribute)}}

    def _view_fields(self, view: Value) -> dict[str, Written]:
        """Shot and scale of a View, and unless brief its camera and people."""
        fields = {name: self.encode(_view_attribute(view, name)) for name in ("shot", "ppm")}
        if not self.brief:
            fields["camera"] = [self.encode(_view_attribute(view, name))
                                for name in ("pos", "R", "f", "k1")]
            fields.update({name: self.encode(_view_attribute(view, name))
                           for name in ("score", "people")})
        return fields


class Decoder:
    """Reads back what `Encoder` wrote (not briefly)."""

    def __init__(self) -> None:
        """Starts with nothing read."""
        self.things: dict[int | None, Value] = {}       # number: the thing written under it
        self.readers: dict[str, Callable[[dict], Value]] = {
            "$scalar": self._scalar, "$array": self._array, "$tuple": self._tuple,
            "$set": self._set, "$again": self._again, "$camera": self._camera,
            "$view": self._view, "$track": self._track, "$shot": self._shot,
            "$pairs": self._pairs}

    def decode(self, written: Written) -> Value:
        """The value that was written."""
        if isinstance(written, list):
            return [self.decode(item) for item in written]
        if not isinstance(written, dict):
            return written
        reader = next((self.readers[key] for key in written if key in self.readers),
                      self._plain_dictionary)
        return reader(written)

    def _scalar(self, written: dict) -> np.generic:
        """A numpy number with its type."""
        return np.dtype(written["$scalar"]).type(written["value"])

    def _array(self, written: dict) -> np.ndarray:
        """An array with its shape and type."""
        return np.array(written["values"], dtype=written["type"]).reshape(written["$array"])

    def _tuple(self, written: dict) -> tuple:
        """A tuple."""
        return tuple(self.decode(item) for item in written["$tuple"])

    def _set(self, written: dict) -> set:
        """A set."""
        return {self.decode(item) for item in written["$set"]}

    def _again(self, written: dict) -> Value:
        """The very thing met before."""
        return self.things[written["$again"]]

    def _camera(self, written: dict) -> PlainCamera:
        """A camera."""
        return PlainCamera(*(self.decode(part) for part in written["$camera"]))

    def _shot(self, written: dict) -> RecordedShot:
        """The owner of a Track."""
        fields = {name: self.decode(item) for name, item in written["$shot"].items()}
        return self._keep(written, RecordedShot(**fields))

    def _keep(self, written: dict, thing: Value) -> Value:
        """Remembers the thing under its number."""
        self.things[written["number"]] = thing
        return thing

    def _pairs(self, written: dict) -> dict:
        """A dictionary with keys other than plain text."""
        thing = self._keep(written, {}) if "number" in written else {}
        thing.update((self.decode(key), self.decode(item)) for key, item in written["$pairs"])
        return thing

    def _plain_dictionary(self, written: dict) -> dict:
        """A dictionary; it is remembered before its contents, which may point back to it."""
        thing: dict = {}
        self.things[written.get("$number")] = thing
        for key, item in written.items():
            if key != "$number":
                thing[key] = self.decode(item)
        return thing

    def _view(self, written: dict) -> Value:
        """A View from its own constructor, then its scale."""
        fields = {name: item for name, item in written["$view"].items() if name != "camera"}
        parts = [self.decode(part) for part in written["$view"]["camera"]]
        camera = dict(zip(("position", "rotation", "focal", "k1"), parts))
        shot, scale, score, people = (self.decode(fields[name])
                                      for name in ("shot", "ppm", "score", "people"))
        view_class = names.look_up(names.BODY3D, "View")
        view = view_class({"shot": shot, "camera": camera, "people": people, "score": score})
        setattr(view, names.VIEW_ATTRIBUTES["ppm"], scale)
        return self._keep(written, view)

    def _track(self, written: dict) -> Value:
        """A Track from its own constructor, then its later state."""
        fields = {name: self.decode(item) for name, item in written["$track"].items()}
        offsets = fields["k"]
        joints = {offset: (fields["xy"][n], fields["conf"][n]) for n, offset in enumerate(offsets)}
        cameras = {offset: _camera_of_view(view) for offset, view in zip(offsets, fields["cam"])}
        clock = dict(zip(offsets, fields["c"].tolist()))
        track = names.look_up(names.SEQUENCE, "Track")(
            {"shot": fields["shot"], "score": fields["score"], "joints": joints,
             "cameras": cameras, "clock": clock})
        for name in ("cam", "swapped", "inner", "owner", "same", "toe", "toe_conf"):
            if name in fields:
                setattr(track, names.TRACK_ATTRIBUTES[name], fields[name])
        return self._keep(written, track)


def _camera_of_view(view: Value) -> dict[str, Value]:
    """The camera of a View in the form Track's constructor takes."""
    return {"position": _view_attribute(view, "pos"), "rotation": _view_attribute(view, "R"),
            "focal": _view_attribute(view, "f"), "k1": _view_attribute(view, "k1")}


def encode(value: Value, brief: bool = False) -> Written:
    """`value` as JSON-ready lists and dictionaries."""
    return Encoder(brief).encode(value)


def decode(written: Written) -> Value:
    """The value `encode` was given."""
    return Decoder().decode(written)


def through_text(written: Written) -> Written:
    """What a fixture file would hold, read back: the form both sides of a comparison take."""
    return json.loads(json.dumps(written))



def _chip() -> str:
    """The name of a Mac's chip; empty elsewhere, and if it cannot be read."""
    if sys.platform != "darwin":
        return ""
    try:
        told = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], stdout=subprocess.PIPE, text=True)
    except OSError:
        return ""
    return told.stdout.strip()


# The last bits of a sum depend on the processor and on numpy's arithmetic library, even between two Apple chips. Only on
# the chip that answers as recorded are numbers compared to the last bit; elsewhere up to this much, relative.
RECORDING_CHIP = "Apple M5 Max"
CHIP = _chip()
IS_RECORDING_MACHINE = CHIP == RECORDING_CHIP
SAME_NUMBER_ELSEWHERE = 1e-6
# A number near zero is the rest of a subtraction, so it is allowed this much whatever its size. The checks on GitHub need 6.0e-15 on
# Ubuntu and nothing on macOS; the rest is room for the other processors that GitHub may give.
SAME_NEAR_ZERO = 1e-13
# By test: the largest difference that only SAME_NEAR_ZERO let pass. conftest.py sets the test, and the end of a run tells the largest.
passed_near_zero: dict[str, float] = {}
test_now = ""


def how_exact(leave_out: Callable[[str], bool]) -> str:
    """One line for the end of a test run. leave_out: tests whose differences do not count."""
    most = max((largest for test, largest in passed_near_zero.items() if not leave_out(test)), default=0)
    if IS_RECORDING_MACHINE:
        return "golden tests: numbers compared to the last bit (%s)" % CHIP
    chip = CHIP or ("a Mac whose chip could not be read" if sys.platform == "darwin" else "another system")
    return "golden tests: LENIENT, as this is %s, not an %s: numbers may differ by %g of their size, or by %g near zero; the most that needed: %.1e" % (
        chip, RECORDING_CHIP, SAME_NUMBER_ELSEWHERE, SAME_NEAR_ZERO, most)


def _is_same_value(got: Written, wanted: Written) -> bool:
    """Same type and value; two missing numbers (NaN) are the same."""
    if type(got) is not type(wanted):
        return False
    if isinstance(got, float) and not IS_RECORDING_MACHINE:
        if math.isclose(got, wanted, rel_tol=SAME_NUMBER_ELSEWHERE):
            return True
        if abs(got - wanted) <= SAME_NEAR_ZERO:
            passed_near_zero[test_now] = max(abs(got - wanted), passed_near_zero.get(test_now, 0))
            return True
    both_missing = isinstance(got, float) and math.isnan(got) and math.isnan(wanted)
    return both_missing or got == wanted


def _differences_in_dictionary(got: dict, wanted: dict, place: str) -> list[str]:
    """Keys on one side only, and differences under the keys of both."""
    found = []
    for key in dict.fromkeys([*wanted, *got]):
        if key in got and key in wanted:
            found += differences(got[key], wanted[key], "%s/%s" % (place, key))
        else:
            side = "new answer" if key in got else "recording"
            found.append("%s/%s: only in the %s" % (place, key, side))
    return found


def differences(got: Written, wanted: Written, place: str = "answer") -> list[str]:
    """Every place where two written values differ, as "place: got X, recorded Y"."""
    if isinstance(got, dict) and isinstance(wanted, dict):
        return _differences_in_dictionary(got, wanted, place)
    if isinstance(got, list) and isinstance(wanted, list):
        if len(got) != len(wanted):
            return ["%s: %d long, recorded %d" % (place, len(got), len(wanted))]
        return [one for number, pair in enumerate(zip(got, wanted))
                for one in differences(*pair, "%s/%d" % (place, number))]
    if _is_same_value(got, wanted):
        return []
    return ["%s: got %r, recorded %r" % (place, got, wanted)]


def assert_same(got: Value, wanted: Written, what: str) -> None:
    """Fails with the first few differences. `got` is a plain value, `wanted` is from a fixture."""
    found = differences(through_text(encode(got, brief=True)), wanted)
    assert not found, "DIFFERENT RESULT in %s: %d differences, the first: %s" % (
        what, len(found), found[:DIFFERENCES_SHOWN])
