"""The Python block of cuts_stream.py: the cut finder of pipeline/cuts_cloud/cut_chunk.py, fed one frame at a
time.

Not imported: cuts_stream.py pastes that finder, as the hosted piece Workflow has it, in front of
this, so `cv2`, `fingerprint`, `frames_for` and `run_cut_chunk` come from there. `run_cut_chunk` is
called unchanged on the few frames round the one being judged, so rule and thresholds are its own.
"""
import os
import time
from types import SimpleNamespace

RUN = "NAME_OF_THIS_RUN"    # cuts_stream.py writes a new one for each session: a sandbox still warm
                            # from an earlier session must not go on from there
FINGERPRINT_SIZE = (64, 36)                 # pixels, as in the finder
# seconds, and the least number of frames whatever the frame rate: the finder's own defaults
DISSOLVE_SECONDS, DISSOLVE_FRAMES = 0.1, 3  # its span_seconds
FLASH_SECONDS, FLASH_FRAMES = 0.1, 2        # its flash_seconds
SHORTEST_SHOT_SECONDS, SHORTEST_SHOT_FRAMES = 0.2, 3

# What is kept from frame to frame. It has to be a variable of the module: the sandbox makes a new
# `self` for each frame.
# next: the number of the frame that is due. prints: the fingerprints of the last frames, oldest
# first. last: the frame at which the last shot began.
STATE = {"next": 0, "prints": [], "last": 0}

fingerprint_of_picture = fingerprint


def fingerprint(kept: tuple) -> tuple:
    """In place of the finder's function of this name, which it calls for every frame it is given.
    Here they are already fingerprints, each worked out once, when its frame came."""
    return kept


def run_stream_cuts(self: object, image: "WorkflowImageData", fps: float) -> dict[str, dict]:
    """Judges one frame of the video, a little behind the frame that comes in: a frame can be judged
    once the frames after it that the rule looks at have come.

    Returns {"cut": {frame: the frame that came in, judged: the one that was judged or None,
    candidate: "cut", "dissolve" or None, cut_starts_here, measure: its change score (1 is the
    threshold), rest: the candidates [frame, kind] that would follow if this were the last frame,
    ms: milliseconds this took, region}}. Frames count from 0. Raises if a frame was missed.
    """
    start = time.time()
    frame = image.video_metadata.frame_number - 1   # the worker counts from 1, the finder from 0
    expect(frame)
    ahead, behind = frames_looked_at(fps)
    keep_fingerprint(image, behind + ahead + 1)
    judged = frame - ahead
    is_judged = judged >= 0                             # not while the first few frames come in

    first_kept = frame + 1 - len(STATE["prints"])
    answer = run_cut_chunk(None, [STATE["prints"]], first_kept, max(judged, 0), frame + 1, fps)
    kind = next((kind for index, kind in answer["candidates"] if index == judged), None)
    return {"cut": {
        "frame": frame,
        "judged": judged if is_judged else None,
        "candidate": kind,
        "cut_starts_here": starts_a_shot(judged, kind, fps),
        "measure": answer["change_scores"][0] if is_judged else None,
        "rest": [candidate for candidate in answer["candidates"] if candidate[0] > judged],
        "ms": round(1000 * (time.time() - start), 2),
        "region": os.environ.get("MODAL_REGION")}}


def expect(frame: int) -> None:
    """Raise if this is not the frame that follows the last one."""
    if frame != STATE["next"]:
        raise RuntimeError("frame %d came where %d was due: what was kept is lost"
                           % (frame, STATE["next"]))
    STATE["next"] = frame + 1


def frames_looked_at(fps: float) -> tuple[int, int]:
    """How many frames after and before a frame the rule looks at to judge it."""
    span = frames_for(DISSOLVE_SECONDS, fps, DISSOLVE_FRAMES)
    flash = frames_for(FLASH_SECONDS, fps, FLASH_FRAMES)
    return max(2 * span, flash), max(2 * span, flash + 1)


def keep_fingerprint(image: "WorkflowImageData", most: int) -> None:
    """Add a picture's fingerprint to those kept, of which there are at most so many."""
    small = cv2.resize(image.numpy_image, FINGERPRINT_SIZE, interpolation=cv2.INTER_AREA)
    # wrapped, because the finder takes `numpy_image` of whatever it is given
    kept = SimpleNamespace(numpy_image=fingerprint_of_picture(small))
    STATE["prints"] = (STATE["prints"] + [kept])[-most:]


def starts_a_shot(judged: int, kind: str | None, fps: float) -> bool:
    """Whether a new shot begins at the frame that was judged; if so, that is kept.

    kind: of the candidate at that frame, None if there is none.
    """
    shortest = frames_for(SHORTEST_SHOT_SECONDS, fps, SHORTEST_SHOT_FRAMES)
    is_start = kind is not None and judged - STATE["last"] >= shortest
    if is_start:
        STATE["last"] = judged
    return is_start
