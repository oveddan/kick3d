"""Objects the golden tests hand to the code under test in place of real films and services."""
import concurrent.futures
from collections.abc import Callable, Iterable, Iterator
from typing import Any, NoReturn

import numpy as np
from numpy.typing import ArrayLike


class RecordedShot:
    """What a Track asks of its owner (pipeline/live/sequence.py `Shot`), given as numbers."""

    FIELDS = ("shot", "contact", "cams", "clock_readings", "repeated", "joints", "toes", "jobs",
              "stops")

    def __init__(self, **fields: Any) -> None:
        """One value for each name in FIELDS."""
        for name in self.FIELDS:
            setattr(self, name, fields[name])

    def settled(self) -> tuple[dict[int, Any], dict]:
        """The final cameras by offset, and no facts about checks on painted lines."""
        return self.cams, {}

    def clock(self) -> tuple[dict[int, int], set[int]]:
        """New pictures since contact for every offset, and the offsets that repeat a picture."""
        return self.clock_readings, self.repeated


class PlainCamera:
    """A camera as attributes: position (m), rotation, focal length (pixels), k1 (lens bend)."""

    def __init__(self, position: ArrayLike, rotation: ArrayLike, focal: float, k1: float) -> None:
        """position in metres, focal length in pixels."""
        self.position = position
        self.rotation = np.asarray(rotation, float)
        self.focal = focal
        self.k1 = k1


class PoolThatWorksAtOnce:
    """A thread pool that does each job when it is handed in, so that the order never varies."""

    def __init__(self, workers: int = 1) -> None:
        """The number of workers is ignored."""

    def submit(self, function: Callable, *arguments: Any) -> concurrent.futures.Future:
        """Does the job now; a failure is kept for `result`, as in a real pool."""
        job: concurrent.futures.Future = concurrent.futures.Future()
        try:
            job.set_result(function(*arguments))
        except Exception as error:  # noqa: BLE001
            job.set_exception(error)
        return job

    def map(self, function: Callable, *collections: Iterable) -> Iterator:
        """All answers, in order."""
        jobs = [self.submit(function, *arguments) for arguments in zip(*collections)]
        return (job.result() for job in jobs)


def refuse_to_call(*arguments: Any, **named_arguments: Any) -> NoReturn:
    """Stands in for every function that would reach a network."""
    raise AssertionError("a golden test tried to reach a network")
