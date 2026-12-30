"""The Python block "Compare" of kick3d-buffer-memory: this text runs on Roboflow's side.

It keeps nothing. The frame before comes in from outside, once from the Buffer block and once from
the Cache Get block.
"""
import os
import time
import uuid
from typing import Optional

LOADED = uuid.uuid4().hex[:8]       # new each time a sandbox loads this code


def compare(self: object, measured: dict, last_two: list, cached: object) -> dict[str, dict]:
    """This frame against the one before.

    last_two: from the Buffer block, newest first, None where there is none yet.
    cached: what was stored after the frame before; False if nothing was.
    """
    started_at = time.time()
    newest, buffered = last_two
    compared = {
        "frame": measured["frame"],
        "buffer_newest_frame": newest["frame"],
        **compare_with(measured, buffered, "buffer"),
        **compare_with(measured, cached or None, "cache"),
        "region": os.environ.get("MODAL_REGION"),
        "loaded": LOADED,
        "at": started_at}
    compared["ms"] = round(1000 * (time.time() - started_at), 2)
    # handed on to Cache Set: that it comes from here is what makes the set wait for the get
    to_store = {"frame": measured["frame"], "brightness": measured["brightness"]}
    return {"compared": compared, "to_store": to_store}


def compare_with(measured: dict, previous: Optional[dict], source: str) -> dict:
    """The earlier frame's number, the difference in brightness, and whether it is the one before."""
    if previous is None:
        return {source + "_previous_frame": None, source + "_difference": None,
                source + "_is_consecutive": False}
    return {source + "_previous_frame": previous["frame"],
            source + "_difference": measured["brightness"] - previous["brightness"],
            source + "_is_consecutive": measured["frame"] == previous["frame"] + 1}
