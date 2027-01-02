"""Starts a program of the pipeline, and ends it with everything it started when this command ends, however that is:
what it started sends paid requests too. As `end_group` in app/explorer/serve_live.py."""
import os
import signal
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType
from typing import Any

import services

ENDINGS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
SECONDS_TO_END = {signal.SIGTERM: 5.0, signal.SIGKILL: 5.0}
LOOK_EVERY = 0.05  # seconds


def raise_interrupt(_number: int, _frame: FrameType | None) -> None:
    """Ends this command as Ctrl-C does, so that every `finally` runs."""
    raise KeyboardInterrupt


def end_orderly() -> None:
    """From now on a signal to end, or a terminal that closes, is as Ctrl-C. One that is ignored (nohup) stays so."""
    for number in ENDINGS:
        if signal.getsignal(number) != signal.SIG_IGN:
            signal.signal(number, raise_interrupt)


@contextmanager
def signals_held() -> Iterator[None]:
    """Signals to end that come meanwhile count only after it."""
    came: list[int] = []
    before = {number: signal.getsignal(number) for number in ENDINGS}
    for number, handler in before.items():
        if handler != signal.SIG_IGN:
            signal.signal(number, lambda number, _frame: came.append(number))
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
    if came:
        raise KeyboardInterrupt


def is_group_alive(program: "subprocess.Popen[str]") -> bool:
    """Whether the program or anything it started still runs."""
    program.poll()  # else it stays in the group after its end
    try:
        os.killpg(program.pid, 0)
    except (ProcessLookupError, PermissionError):  # a Mac says the second of a group whose programs have all ended
        return False
    return True


def end_group(program: "subprocess.Popen[str]") -> None:
    """Ends a program and all that it started, the hard way if it does not listen, and waits for that."""
    for number, patience in SECONDS_TO_END.items():
        if not is_group_alive(program):
            break
        try:
            os.killpg(program.pid, number)
        except (ProcessLookupError, PermissionError):
            break
        until = time.monotonic() + patience
        while is_group_alive(program) and time.monotonic() < until:
            time.sleep(LOOK_EVERY)
    program.wait()


@contextmanager
def started(command: list[str], environment: dict[str, str], **streams: Any) -> "Iterator[subprocess.Popen[str]]":
    """A program of the pipeline, in the Python environment of the project. Its errors go where ours do. At the
    end of the `with` nothing of it is left."""
    program = None
    try:
        with signals_held():
            program = subprocess.Popen([str(services.PYTHON), "-B", "-u", *command], cwd=services.PROJECT, env=environment,
                                       text=True, start_new_session=True, **streams)
        yield program
    finally:
        if program:
            with signals_held():
                end_group(program)
