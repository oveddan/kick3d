"""Workers of a process pool that end when the program that started them does, however it ended.

They wait for work without noticing that nobody is left to give them any: a program that is killed
leaves all of them behind, and with them the helper process of Python's multiprocessing.
"""
import multiprocessing
import os
import threading
from collections.abc import Callable
from multiprocessing.connection import wait
from typing import Any


def begin(prepare: Callable[[], Any] | None = None) -> None:
    """The `initializer` of a process pool. prepare: what the worker loads first, if anything."""
    threading.Thread(target=_end_with_parent, daemon=True).start()
    if prepare:
        prepare()


def _end_with_parent() -> None:
    """Waits for the parent to end, then ends this process."""
    wait([multiprocessing.parent_process().sentinel])
    os._exit(0)
