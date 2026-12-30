"""The private functions of the original pipeline/live/body3d.py and pipeline/live/sequence.py whose arguments or
answers changed in the refactor, in terms of the refactored ones.

Each function here repacks arguments and answers and calculates nothing. It is used only where the
original name is gone, so the same tests serve the original code. A function that was only renamed
belongs in RENAMED in names.py instead."""
from collections.abc import Callable
from typing import Any
from unittest import mock

import names
from numpy.typing import NDArray

# Objects of the code under test (View, Track, ...) and the dictionaries it hands around.
Anything = Any
Json = dict[str, Any]


def _solve_joints(views: list[Anything], choice: Json) -> tuple:
    """body3d.work_out: joints, views used for each, how good it is."""
    body = names.module(names.BODY3D).solve_joints(views, choice)
    return body.joints, body.used, body.value


def _report(given: list[Json], views: list[Anything], choice: Json, joints: list,
            shots: list[list[int]], signs: dict[str, float], about: Json) -> Json:
    """body3d.report."""
    body3d = names.module(names.BODY3D)
    return body3d.report(given, body3d.Answer(views, choice, joints, shots, about, signs))


def _shared(track_a: Anything, track_b: Anything, speed_a: NDArray, shift_a: NDArray,
            speed_b: NDArray, shift_b: NDArray, frame_rate: float) -> tuple:
    """sequence.shared; the frame rate was never used."""
    return names.module(names.SEQUENCE).shared_instants(track_a, track_b, (speed_a, shift_a),
                                                        (speed_b, shift_b))


def _apart(track_a: Anything, track_b: Anything, readings_a: NDArray, readings_b: NDArray,
           depth: float) -> dict[str, list]:
    """sequence.apart, which was given the clock readings instead of the timings."""
    sequence = names.module(names.SEQUENCE)
    with mock.patch.object(sequence, "shared_instants", return_value=(readings_a, readings_b)):
        lines = sequence.LinesOfTwoViews(track_a, track_b, (1, 0), (1, 0), depth)
    return {group: list(lines.miss_of_group(group)) for group in sequence.GROUPS}


# {(file, original name): function with the original arguments and answer}
ADAPTERS: dict[tuple[str, str], Callable] = {
    (names.BODY3D, "work_out"): _solve_joints, (names.BODY3D, "report"): _report,
    (names.SEQUENCE, "shared"): _shared, (names.SEQUENCE, "apart"): _apart}
# `report` kept its name, so the presence of this class tells which of the two it is.
CLASS_OF_NEW_REPORT = "Answer"


def look_up(file: str, original_name: str) -> Anything:
    """As names.look_up, for the functions of pipeline/live/ that a test calls itself."""
    adapter, loaded = ADAPTERS.get((file, original_name)), names.module(file)
    new_report = original_name == "report" and hasattr(loaded, CLASS_OF_NEW_REPORT)
    if adapter and (new_report or not hasattr(loaded, original_name)):
        return adapter
    return names.look_up(file, original_name)
