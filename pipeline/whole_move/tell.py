"""Says what was just made, while the whole move is still running: README.md, "Events".

A line goes into FOLDER/events.jsonl; run.py prints it. Any step and any of its worker processes may
call `tell`: a line is added in one write, so lines of two processes do not mix.
"""
import json
import math
import os
import time
from pathlib import Path
from typing import Any

HOSTED_WORKFLOW = "Roboflow, hosted Workflow"
HOSTED_MODEL = "Roboflow, hosted model"
LAPTOP = "This laptop, local code"
LOCAL_WORKFLOW = "This laptop, local Workflow"
FILE_NAME = "events.jsonl"
STARTED = "KICK3D_WHOLE_STARTED"  # the environment variable with the moment run.py began
STEP_STARTED = "KICK3D_WHOLE_STEP_STARTED"  # and the one with the moment run.py started this step


def plain(value: Any) -> Any:
    """Numbers of numpy as Python's, short, and null for what is not a number."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(key): plain(each) for key, each in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(each) for each in value]
    if isinstance(value, float):
        return round(value, 3) if math.isfinite(value) else None
    return value


def tell(step: str, where: str, what: str, workflow: list[str] | None = None, **fields: Any) -> None:
    """Adds one event, with how long its step has taken so far.

    Does nothing for a step that is run by hand, without run.py.
    """
    if STARTED not in os.environ:
        return
    began, now = float(os.environ[STARTED]), time.time()
    event = dict(t=round(now - began, 2), step=step, where=where)
    if STEP_STARTED in os.environ:
        step_began = float(os.environ[STEP_STARTED])
        event.update(start=round(step_began - began, 2), seconds=round(now - step_began, 2))
    if workflow:
        event["workflow"] = workflow
    line = json.dumps(dict(event, what=what, **plain(fields))) + "\n"
    file = os.open(Path(os.environ["KICK3D_WHOLE_MOVE"]) / FILE_NAME,
                   os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(file, line.encode())
    finally:
        os.close(file)
