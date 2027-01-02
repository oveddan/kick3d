"""Joints and 3D again from the contact frames and cameras of a stored run, by the older chain (pipeline/live/run.py).

Free, but for the ball. That chain has more options and switches, some of them for paid models: none is handed on,
and the one that costs something is named here.
"""
import os
from pathlib import Path
from typing import NamedTuple

import programs
import services
from chain_steps import PIPELINE
from run_chain import FAILED, FINISHED, REFUSED, CannotStart, check_answers, check_out, check_video, reserve_out
from run_folder import last_event, last_event_of_each_shot, read_run

OLDER_CHAIN = PIPELINE / "live/run.py"
MADE_AGAIN = ("body3d", "body3d_seq", "ball")  # the events with a verdict
POSE_SERVICE, KEY_HELPER = services.check.parts.POSE_VARIABLE, services.check.parts.HELPER_VARIABLE


class Wanted(NamedTuple):
    """What is made beside the joints and the body at contact."""

    sequence: bool  # the motion through the kick
    ball: bool  # the ball at contact: paid
    before: float | None  # seconds of the motion before contact, None for the usual ones
    after: float | None


def check_run(run_folder: Path) -> None:
    """Whether the stored run has what joints and 3D are made from."""
    if not (run_folder / "events.jsonl").is_file():
        raise CannotStart("no events.jsonl in %s" % run_folder)
    events = read_run(run_folder).events
    if not last_event(events, "done") or not last_event(events, "cuts"):
        raise CannotStart("the run in %s did not come to its end" % run_folder)
    if not any(event.get("accepted") for event in last_event_of_each_shot(events, "camera").values()):
        raise CannotStart("the run in %s has no camera" % run_folder)


def make_environment(wanted: Wanted) -> dict[str, str]:
    """Without the switches of this shell, and without the key helper unless the ball is wanted: a picture that
    ViTPose does not answer would else go to a paid model (`look_with` in pipeline/live/joints.py)."""
    kept = (POSE_SERVICE, KEY_HELPER) if wanted.ball else (POSE_SERVICE,)
    return {name: value for name, value in os.environ.items() if not name.startswith("KICK3D_") or name in kept}


def make_again(run_folder: Path, out: Path, video: Path | None, wanted: Wanted) -> int:
    """Returns the exit status."""
    run_folder, out = run_folder.resolve(), out.resolve()
    check_run(run_folder)
    check_out(out)
    if video:
        check_video(video)
    elif wanted.sequence or wanted.ball:
        raise CannotStart("--sequence and --ball need --video")
    check_answers(services.missing_pose_service() or (services.missing_key_helper() if wanted.ball else None)
                  or services.missing_environment())
    reserve_out(out)
    command = [str(OLDER_CHAIN), *([str(video.resolve())] if video else []), "--from-run", str(run_folder), "--out", str(out),
               "--pose", "vitpose", "--motion-pose", "vitpose", "--sequence" if wanted.sequence else "--no-sequence",
               "--ball" if wanted.ball else "--no-ball"]
    for option, seconds in (("--before", wanted.before), ("--after", wanted.after)):
        command += [option, str(seconds)] if seconds is not None else []
    with programs.started(command, make_environment(wanted)) as program:
        status = program.wait()
    if status or not (out / "events.jsonl").is_file():
        return FAILED
    made = [last_event(read_run(out).events, step) for step in MADE_AGAIN]  # it keeps no old event of these
    is_refused = not made[0] or any(event and event.get("verdict") == "refused" for event in made)
    return REFUSED if is_refused else FINISHED
